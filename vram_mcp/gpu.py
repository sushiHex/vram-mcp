"""NVIDIA GPU VRAM inspection: in-process NVML, falling back to ``nvidia-smi``.

NVML is read in-process: no process spawn per status call, and no dependence
on the environment ``nvidia-smi`` needs (it fails NVML init under an MCP
client's minimal environment, without ``ProgramFiles``). A driver can stall
either one; the NVML read runs on a worker thread with a deadline, so a stall
costs one abandoned thread rather than a hung status call, and later reads
fail fast until it returns. ``nvidia-smi`` is the fallback only when NVML
can't be used at all.

The observation API keeps an unavailable collector distinct from a successful
empty reading.  The legacy :func:`gpu_status` wrapper remains for callers that
still use ``[]`` as their unknown sentinel.
"""

from __future__ import annotations

import subprocess
import threading
from typing import Callable, Optional

from ._util import bytes_to_mb
from .observations import Observation

NVML_TIMEOUT_SECONDS = 5.0

# The worker thread of an NVML read that missed its deadline, while it lives.
_stalled: Optional[threading.Thread] = None


class _NvmlUnavailable(Exception):
    """NVML can't be used here; ``nvidia-smi`` may still work."""


def _nvml_row(index: int, nvml=None) -> dict:
    """One NVML session: the selected GPU's row, in :func:`_parse_line`'s shape.

    ``used_mb`` is NVML's v2 ``used``, which excludes driver-reserved memory,
    as ``nvidia-smi`` reports it; ``free_mb`` is the same in both.
    """
    try:
        if nvml is None:
            import pynvml as nvml
        nvml.nvmlInit()
    except Exception as exc:
        raise _NvmlUnavailable(str(exc) or type(exc).__name__) from None
    try:
        if not 0 <= index < nvml.nvmlDeviceGetCount():
            raise LookupError(f"GPU index {index} was not reported")
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        mem = nvml.nvmlDeviceGetMemoryInfo(handle, nvml.nvmlMemory_v2)
        name = nvml.nvmlDeviceGetName(handle)
        uuid = nvml.nvmlDeviceGetUUID(handle)
        return {
            "index": index,
            "uuid": uuid.decode() if isinstance(uuid, bytes) else uuid,
            "name": name.decode() if isinstance(name, bytes) else name,
            "total_mb": bytes_to_mb(mem.total),
            "used_mb": bytes_to_mb(mem.used),
            "free_mb": bytes_to_mb(mem.free),
        }
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def _bounded(read: Callable[[], dict], timeout: float) -> dict:
    """``read()`` on a daemon thread; ``TimeoutError`` past ``timeout``.

    A read that misses its deadline is abandoned, not killed: Python can't
    interrupt a thread inside a driver call. Until it returns, later reads
    raise at once instead of stranding a thread each.
    """
    global _stalled
    stalled = _stalled
    if stalled is not None and stalled.is_alive():
        raise TimeoutError("an earlier NVML read has not returned")
    box: dict = {}

    def work():
        try:
            box["row"] = read()
        except BaseException as exc:  # re-raised on the caller's thread
            box["exc"] = exc

    worker = threading.Thread(target=work, name="vram-mcp-nvml", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        _stalled = worker
        raise TimeoutError(f"NVML did not answer within {timeout:g} s")
    if "exc" in box:
        raise box["exc"]
    return box["row"]

# The fields we request, in order, from nvidia-smi.
_QUERY_FIELDS = "index,uuid,name,memory.total,memory.used,memory.free"

_NVIDIA_SMI_CMD = [
    "nvidia-smi",
    f"--query-gpu={_QUERY_FIELDS}",
    "--format=csv,noheader,nounits",
]


def _run(cmd: list[str], timeout: int = 5) -> str:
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
    NVML can't be used; passing ``runner`` reads ``nvidia-smi`` only. A
    successful observation contains zero or one row. A failure has
    ``data=None`` so callers never mistake failed collection for an idle
    machine; a GPU index the device list lacks is unavailable with a
    configuration-oriented error. An NVML read that times out isn't retried
    through ``nvidia-smi``, which would stall on the same driver.
    """
    if runner is not None:
        return _observe_smi(index, runner)
    scope = f"gpu:index={index}"
    try:
        row = _bounded(lambda: _nvml_row(index, nvml), timeout)
    except _NvmlUnavailable as exc:
        fallback = _observe_smi(index, _run)
        if fallback.known:
            return fallback
        return Observation(
            None, "nvml+nvidia-smi", error=f"NVML: {exc}; {fallback.error}", scope=scope,
        )
    except (TimeoutError, LookupError) as exc:
        return Observation(None, "nvml", error=str(exc), scope=scope)
    except Exception as exc:
        return Observation(None, "nvml", error=f"NVML query failed: {exc}", scope=scope)
    return Observation([row], "nvml", scope=scope)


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
        return Observation(None, source, error=str(exc), scope=scope)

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
