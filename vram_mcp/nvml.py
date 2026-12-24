"""NVML-based VRAM/process telemetry via nvidia-ml-py.

Pure module: the real ``pynvml`` (nvidia-ml-py) is injected as the ``nvml``
parameter, defaulting to the real package, so tests never need a real GPU or
driver. Every function degrades to ``None``/``[]``/``{}`` on ANY failure —
not just ``NVMLError`` but also e.g. ``AttributeError`` from the legacy
``pynvml`` PyPI package shadowing nvidia-ml-py (missing ``nvmlMemory_v2`` /
``*RunningProcesses_v3``) — never raises to the caller.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Optional

from ._util import bytes_to_mb, nvml_text
from .observations import Observation, gpu_scope


@contextmanager
def session(nvml=None):
    """An initialized NVML (the real ``pynvml`` unless one is injected), always
    shut down. A missing package, a failed init and whatever the body raises
    all reach the caller, which decides what a failure means."""
    if nvml is None:
        import pynvml as nvml
    nvml.nvmlInit()
    try:
        yield nvml
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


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

    coverage: dict[str, bool] = {}
    errors: list[str] = []
    rows: dict[int, dict] = {}
    try:
        with session(nvml) as nvml:
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            for kind, name in (("compute", "nvmlDeviceGetComputeRunningProcesses_v3"),
                               ("graphics", "nvmlDeviceGetGraphicsRunningProcesses_v3")):
                try:
                    processes = getattr(nvml, name)(handle)
                    coverage[f"{kind}_processes"] = True
                except Exception as exc:
                    errors.append(str(exc))
                    coverage[f"{kind}_processes"] = False
                    continue
                for p in processes:
                    row, size_mb = rows.get(p.pid), bytes_to_mb(p.usedGpuMemory)
                    if row is None or row["kind"] == kind:
                        rows[p.pid] = {"pid": p.pid, "size_mb": size_mb, "kind": kind}
                    elif row["size_mb"] is None:
                        row["size_mb"] = size_mb
            if not any(coverage.values()):
                return unavailable("; ".join(filter(None, errors)) or "NVML process queries failed")
            return Observation(list(rows.values()), "nvml", scope=gpu_scope(index),
                               device=_pci_bus_id(nvml, handle), coverage=coverage)
    except Exception as exc:
        return unavailable(str(exc) or "Invalid NVML process response")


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
    """
    verdicts: dict = dict.fromkeys(pids)
    if not verdicts:
        return {}
    cutoff_us = max(0, int((float(now_fn()) - recent_seconds) * 1_000_000))
    try:
        with session(nvml) as nvml:
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            for s in nvml.nvmlDeviceGetProcessUtilization(handle, cutoff_us):
                timestamp = getattr(s, "timeStamp", None)
                if s.pid not in verdicts or timestamp is None or timestamp < cutoff_us:
                    continue
                verdicts[s.pid] = verdicts[s.pid] or s.smUtil > 0
        return verdicts
    except Exception:
        return dict.fromkeys(verdicts)
