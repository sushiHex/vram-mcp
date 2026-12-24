"""NVML-based VRAM/process telemetry via nvidia-ml-py.

Pure module: the real ``pynvml`` (nvidia-ml-py) is injected as the ``nvml``
parameter, defaulting to the real package, so tests never need a real GPU or
driver. Every function degrades to ``None``/``[]``/``{}`` on ANY failure —
not just ``NVMLError`` but also e.g. ``AttributeError`` from the legacy
``pynvml`` PyPI package shadowing nvidia-ml-py (missing ``nvmlMemory_v2`` /
``*RunningProcesses_v3``) — never raises to the caller, except that
:func:`nvml_busy_map` raises :class:`Stalled`.

A driver can stall, and Python can't interrupt a thread inside a driver call.
So every driver read a tool call waits for goes through :func:`bounded`, and a
stall costs an abandoned thread rather than a hung call.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional

from ._util import bytes_to_mb, nvml_text
from .observations import Observation, gpu_scope

NVML_TIMEOUT_SECONDS = 5.0


class Stalled(TimeoutError):
    """The driver did not answer in time, or could not be asked."""


class _Read(threading.Thread):
    """One driver read on its own daemon thread, due by ``deadline``."""

    def __init__(self, read: Callable[[], object], deadline: float):
        super().__init__(name="vram-mcp-gpu", daemon=True)
        self._read, self.deadline = read, deadline
        self.result = self.error = None

    def run(self):
        try:
            self.result = self._read()
        except BaseException as exc:    # raised again in the caller
            self.error = exc


_reads_lock = threading.Lock()
_reads: dict[str, _Read] = {}


def bounded(kind: str, read: Callable[[], object], timeout: Optional[float] = None):
    """``read()`` on a worker thread, or :class:`Stalled` after ``timeout``
    seconds (:data:`NVML_TIMEOUT_SECONDS` by default).

    One read of each ``kind`` runs at a time, and none is shared: an eviction
    must not act on a reading taken before it asked. A read that misses its
    deadline is abandoned, not killed. Until it returns, further reads of its
    kind fail at once, so a stalled driver strands one thread per kind rather
    than one per call.
    """
    timeout = NVML_TIMEOUT_SECONDS if timeout is None else timeout
    deadline = time.monotonic() + timeout
    while True:
        with _reads_lock:
            job = _reads.get(kind)
            if job is None or not job.is_alive():
                job = _reads[kind] = _Read(read, deadline)
                try:
                    job.start()
                except Exception:
                    raise Stalled("no thread could be started for a GPU reading") from None
                break
        job.join(max(0.0, min(job.deadline, deadline) - time.monotonic()))
        if job.is_alive():
            raise Stalled("an earlier GPU reading has not returned")
    job.join(max(0.0, deadline - time.monotonic()))
    if job.is_alive():
        raise Stalled(f"GPU reading did not finish within {timeout:g} s")
    if job.error is not None:
        raise job.error
    return job.result


def error_text(exc: BaseException) -> str:
    """An exception as its class name, such as ``NVMLError_DriverNotLoaded``.

    Never its message: a dependency's message can carry a path (#50), and
    formatting an NVML error can call into the driver again.
    """
    return type(exc).__name__


@contextmanager
def session(nvml=None):
    """An initialized NVML (the real ``pynvml`` unless one is injected), always
    shut down. A missing package, a failed init and whatever the body raises
    all reach the caller, which decides what a failure means. A driver timeout
    that NVML itself reports is a stall like any other."""
    if nvml is None:
        import pynvml as nvml
    try:
        nvml.nvmlInit()
        try:
            yield nvml
        finally:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass
    except Exception as exc:
        if error_text(exc) == "NVMLError_Timeout":
            raise Stalled("NVML reported a driver timeout") from None
        raise


def _pci_bus_id(nvml, handle) -> Optional[str]:
    """The device's PCI bus ID, such as ``"00000000:2D:00.0"``; ``None`` if unknown."""
    try:
        return nvml_text(nvml.nvmlDeviceGetPciInfo(handle).busId)
    except Exception:
        return None


def pci_bus_id(device_index: int = 0, *, nvml=None) -> Optional[str]:
    """The device's PCI bus ID, or ``None`` if NVML can't say."""
    try:
        with session(nvml) as nvml:
            return _pci_bus_id(nvml, nvml.nvmlDeviceGetHandleByIndex(device_index))
    except Exception:
        return None


def observe_processes(
    index: int = 0, *, nvml=None,
) -> Observation[list[dict]]:
    """Every process holding VRAM on one GPU: compute AND graphics contexts.

    Rows are ``{"pid","size_mb","kind"}``; ``kind`` is ``"compute"`` or
    ``"graphics"``. ``size_mb`` is ``None`` when the driver doesn't report
    per-process memory (observed on Windows/WDDM — the PID/kind are still
    useful even without a size). A PID present in both lists is reported
    once, tagged ``"compute"``, with the first non-``None`` size from either
    entry (a WDDM ``None`` in the compute list must not shadow a real size
    in the graphics list).

    Successful empty results remain distinguishable from NVML initialization,
    device lookup, or query failures. Compute and graphics process queries are
    independent; either supported query is enough for a known observation.
    """
    def unavailable(error: str) -> Observation:
        return Observation.unavailable("nvml", error, scope=gpu_scope(index), coverage={
            "compute_processes": False, "graphics_processes": False})

    def read() -> Observation:
        coverage: dict[str, bool] = {}
        errors: list[str] = []
        rows: dict[int, dict] = {}
        with session(nvml) as lib:
            handle = lib.nvmlDeviceGetHandleByIndex(index)
            for kind, name in (("compute", "nvmlDeviceGetComputeRunningProcesses_v3"),
                               ("graphics", "nvmlDeviceGetGraphicsRunningProcesses_v3")):
                try:
                    processes = getattr(lib, name)(handle)
                    coverage[f"{kind}_processes"] = True
                except Exception as exc:
                    errors.append(f"{kind}: {error_text(exc)}")
                    coverage[f"{kind}_processes"] = False
                    continue
                for p in processes:
                    row, size_mb = rows.get(p.pid), bytes_to_mb(p.usedGpuMemory)
                    if row is None or row["kind"] == kind:
                        rows[p.pid] = {"pid": p.pid, "size_mb": size_mb, "kind": kind}
                    elif row["size_mb"] is None:
                        row["size_mb"] = size_mb
            if not any(coverage.values()):
                return unavailable(f"NVML process queries failed ({'; '.join(errors)})")
            return Observation(list(rows.values()), "nvml", scope=gpu_scope(index),
                               device=_pci_bus_id(lib, handle), coverage=coverage)

    try:
        return bounded("processes", read)
    except Stalled as exc:
        return unavailable(str(exc))
    except Exception as exc:
        return unavailable(f"NVML: {error_text(exc)}")


def nvml_busy_map(
    pids,
    index: int = 0,
    *,
    nvml=None,
    now_fn=time.time,
    recent_seconds: float = 5.0,
) -> dict:
    """Busy signal for MANY pids in ONE NVML session + ONE utilization-buffer fetch.

    Returns ``{pid: True|False|None}`` for every pid in ``pids``: ``True`` if
    ANY sample in NVML's internal buffer for that pid has ``smUtil > 0``,
    ``False`` if at least one sample exists but all are zero, ``None`` if the
    pid has no sample at all or NVML is unavailable — never guesses ``False``
    for a PID we simply have no data on. Empty ``pids`` returns ``{}``
    without touching NVML.

    Requests and independently filters samples newer than ``recent_seconds``.
    NVML timestamps are epoch microseconds. A PID represented only by stale
    samples remains ``None`` rather than being mislabeled busy or idle.

    Raises :class:`Stalled` when the driver does not answer. ``None`` protects
    nothing, so a stall must not read as it: that would evict a busy model.
    """
    verdicts: dict = dict.fromkeys(pids)
    if not verdicts:
        return {}

    def read() -> dict:
        cutoff_us = max(0, int((float(now_fn()) - recent_seconds) * 1_000_000))
        with session(nvml) as lib:
            handle = lib.nvmlDeviceGetHandleByIndex(index)
            for s in lib.nvmlDeviceGetProcessUtilization(handle, cutoff_us):
                timestamp = getattr(s, "timeStamp", None)
                if s.pid not in verdicts or timestamp is None or timestamp < cutoff_us:
                    continue
                verdicts[s.pid] = verdicts[s.pid] or s.smUtil > 0
        return verdicts

    try:
        return bounded("busy", read)
    except Stalled:
        raise
    except Exception:
        return dict.fromkeys(verdicts)
