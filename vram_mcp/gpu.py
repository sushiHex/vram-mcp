"""NVIDIA GPU VRAM inspection: in-process NVML, falling back to ``nvidia-smi``.

NVML is read in-process: no process spawn per status call, and no dependence
on the environment ``nvidia-smi`` needs (it fails NVML init under an MCP
client's minimal environment, without ``ProgramFiles``). A driver can stall
either one; one NVML read at a time runs on a worker thread with a deadline,
so a stall costs one abandoned thread rather than a hung status call, and
later reads fail fast until it returns. ``nvidia-smi`` is the fallback when
NVML fails for any other reason.

The observation API keeps an unavailable collector distinct from a successful
empty reading.  The legacy :func:`gpu_status` wrapper remains for callers that
still use ``[]`` as their unknown sentinel.
"""

from __future__ import annotations

import dataclasses
import subprocess
import threading
import time
from typing import Callable, Optional

from ._util import BYTES_PER_MB, bytes_to_mb
from .observations import Observation

NVML_TIMEOUT_SECONDS = 5.0


def _nvml_row(index: int, nvml=None) -> Optional[dict]:
    """One NVML session: the selected GPU's row, in :func:`_parse_line`'s shape.

    ``None`` when NVML lists no GPU at all, as ``nvidia-smi`` prints no row.
    ``used_mb`` is NVML's v2 ``used``, which on the validated RTX 3090 is
    v1's minus the driver-reserved memory, matching ``nvidia-smi``. Partial
    MiB round toward less headroom: ``used_mb`` up, ``free_mb`` down.
    """
    if nvml is None:
        import pynvml as nvml
    nvml.nvmlInit()
    try:
        count = nvml.nvmlDeviceGetCount()
        if count == 0:
            return None
        if not 0 <= index < count:
            raise _MissingIndex(index)
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        mem = nvml.nvmlDeviceGetMemoryInfo(handle, nvml.nvmlMemory_v2)
        name = nvml.nvmlDeviceGetName(handle)
        uuid = nvml.nvmlDeviceGetUUID(handle)
        return {
            "index": index,
            "uuid": uuid.decode() if isinstance(uuid, bytes) else uuid,
            "name": name.decode() if isinstance(name, bytes) else name,
            "total_mb": bytes_to_mb(mem.total),
            "used_mb": -(-mem.used // BYTES_PER_MB),
            "free_mb": bytes_to_mb(mem.free),
        }
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


class _MissingIndex(Exception):
    """NVML lists GPUs, but not the selected index."""


def _error_text(exc: BaseException) -> str:
    """An exception as its class name, such as ``NVMLError_DriverNotLoaded``.

    Never its message: a dependency's message can carry a path into the audit
    log (#50), and formatting an NVML error can call into the driver again.
    """
    return type(exc).__name__


def _collect(index: int, nvml, deadline: float) -> Observation[list[dict]]:
    """The whole GPU reading, run on the worker thread.

    NVML first; ``nvidia-smi`` when NVML fails for any reason but a missing
    index or a driver timeout, which ``nvidia-smi`` would only repeat, and
    only within what remains of the reading's ``deadline``.
    """
    scope = f"gpu:index={index}"
    try:
        row = _nvml_row(index, nvml)
    except _MissingIndex:
        return Observation(None, "nvml", error=f"GPU index {index} was not reported",
                           scope=scope)
    except Exception as exc:
        if _error_text(exc) == "NVMLError_Timeout":
            return Observation(None, "nvml", error="NVML reported a driver timeout",
                               scope=scope)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return Observation(None, "nvml", scope=scope,
                               error=f"NVML: {_error_text(exc)}; no time left for nvidia-smi")
        fallback = _observe_smi(index, lambda cmd: _run(cmd, timeout=remaining))
        if fallback.known:
            return fallback
        return Observation(None, "nvml+nvidia-smi", scope=scope,
                           error=f"NVML: {_error_text(exc)}; {fallback.error}")
    return Observation([row] if row else [], "nvml", scope=scope)


class _Read:
    """One GPU reading on its own daemon thread, due by ``deadline``."""

    def __init__(self, key, collect: Callable[[float], Observation], timeout: float,
                 scope: str):
        self.key = key
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        # Set once a caller's wait expires: then the reading has stalled,
        # whatever a coarse clock says about the deadline.
        self.stalled = False
        self.done = threading.Event()
        self.observation: Optional[Observation] = None
        self._scope = scope
        threading.Thread(target=self._run, args=(collect,), name="vram-mcp-gpu",
                         daemon=True).start()

    def _run(self, collect):
        try:
            self.observation = collect(self.deadline)
        except Exception as exc:  # a defect in collection, not a reading
            self.observation = Observation(None, "nvml", scope=self._scope,
                                           error=f"GPU reading failed: {_error_text(exc)}")
        finally:
            self.done.set()


_reads = threading.Lock()
_current: Optional[_Read] = None


def _bounded(key, collect: Callable[[float], Observation], timeout: float,
             scope: str) -> Observation:
    """``collect()`` on a worker thread, answered by its deadline.

    At most one reading runs at a time. A caller joins the one in flight for
    the same ``key`` and shares its deadline and its (immutable) result. A
    reading that misses its deadline is abandoned, not killed (Python can't
    interrupt a thread in a driver call); until it returns, callers are
    answered at once, so a stalled driver strands one thread, not one per call.
    """
    global _current
    with _reads:
        job = _current
        if job is None or job.done.is_set():
            job = _current = _Read(key, collect, timeout, scope)
        elif job.key != key or job.stalled or time.monotonic() >= job.deadline:
            return Observation(None, "nvml", scope=scope,
                               error="an earlier GPU reading has not returned")
    if not job.done.wait(max(0.0, job.deadline - time.monotonic())):
        job.stalled = True
        return Observation(None, "nvml", scope=scope,
                           error=f"GPU reading did not finish within {job.timeout:g} s")
    # Each caller gets its own rows: the observation is frozen, its rows are not.
    observation = job.observation
    if observation.data:
        observation = dataclasses.replace(
            observation, data=[dict(row) for row in observation.data])
    return observation

# The fields we request, in order, from nvidia-smi.
_QUERY_FIELDS = "index,uuid,name,memory.total,memory.used,memory.free"

_NVIDIA_SMI_CMD = [
    "nvidia-smi",
    f"--query-gpu={_QUERY_FIELDS}",
    "--format=csv,noheader,nounits",
]


def _run(cmd: list[str], timeout: float = 5) -> str:
    """Run ``cmd`` and return stdout. Raises on non-zero exit / missing binary.

    Isolated in its own function so tests can monkeypatch it (or callers can
    pass their own ``runner`` to :func:`gpu_status`).
    """
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return result.stdout


def _parse_line(line: str) -> Optional[dict]:
    """Parse one CSV row into a GPU dict, or ``None`` if it is malformed."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 6:
        return None
    index, uuid, name, total, used, free = parts
    return {
        "index": int(index),
        "uuid": uuid,
        "name": name,
        "total_mb": int(total),
        "used_mb": int(used),
        "free_mb": int(free),
    }


def observe_gpu(
    index: int = 0,
    runner: Optional[Callable[..., str]] = None,
    *,
    nvml=None,
    timeout: float = NVML_TIMEOUT_SECONDS,
) -> Observation[list[dict]]:
    """Observe VRAM for one explicitly selected GPU.

    Reads NVML (``nvml`` injects an implementation), or ``nvidia-smi`` when
    NVML fails; passing ``runner`` reads ``nvidia-smi`` only. A successful
    observation contains zero or one row. A failure has ``data=None`` so
    callers never mistake failed collection for an idle machine; a GPU index
    the device list lacks is unavailable with a configuration-oriented
    error. An NVML read that times out isn't retried through ``nvidia-smi``,
    which would stall on the same driver.
    """
    if runner is not None:
        return _observe_smi(index, runner)
    return _bounded((index, id(nvml)), lambda deadline: _collect(index, nvml, deadline), timeout,
                    f"gpu:index={index}")


def _observe_smi(index: int, run: Callable[..., str]) -> Observation[list[dict]]:
    """The selected GPU's row from ``nvidia-smi``."""
    source = "nvidia-smi"
    scope = f"gpu:index={index}"
    try:
        out = run(_NVIDIA_SMI_CMD)
    except FileNotFoundError:
        return Observation(None, source, error="nvidia-smi not found", scope=scope)
    except subprocess.TimeoutExpired:
        return Observation(None, source, error="nvidia-smi timed out", scope=scope)
    except subprocess.CalledProcessError as exc:
        return Observation(
            None, source, error=f"nvidia-smi exited with status {exc.returncode}",
            scope=scope,
        )
    except OSError as exc:
        return Observation(None, source, error=f"nvidia-smi failed: {_error_text(exc)}",
                           scope=scope)

    gpus: list[dict] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = _parse_line(line)
        except (ValueError, TypeError):
            parsed = None
        if parsed is None:
            return Observation(
                None, source, error="invalid nvidia-smi output", scope=scope,
            )
        gpus.append(parsed)

    selected = [gpu for gpu in gpus if gpu["index"] == index]
    if gpus and not selected:
        return Observation(
            None, source, error=f"GPU index {index} was not reported", scope=scope,
        )
    return Observation(selected, source, scope=scope)


def gpu_status(
    runner: Optional[Callable[..., str]] = None,
    device_index: int = 0,
) -> list[dict]:
    """Compatibility wrapper returning the selected GPU row or ``[]``.

    Each entry includes ``index``, stable ``uuid``, ``name``, and total/used/free
    MB. Only ``device_index`` is returned, preventing another GPU's free memory
    from satisfying a target for the selected device.

    Returns ``[]`` on any failure — ``nvidia-smi`` absent (FileNotFoundError),
    timeout, non-zero exit, or an unparseable line — which the caller reads as
    "VRAM unknown" while model operations still work.

    ``runner`` is an injectable ``cmd -> stdout`` callable for testing; defaults
    to the real subprocess-backed :func:`_run`.
    """
    observation = observe_gpu(device_index, runner)
    return observation.data or []


def max_free_mb(gpus: list[dict]) -> Optional[int]:
    """Free MB from a selected-GPU snapshot; ``None`` when unavailable.

    The historical name is retained for compatibility. Multiple rows are
    rejected because pooling or maximizing across unrelated devices makes an
    unsafe capacity decision.
    """
    if not gpus:
        return None
    if len(gpus) != 1:
        raise ValueError("expected telemetry for exactly one selected GPU")
    return gpus[0]["free_mb"]
