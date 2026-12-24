"""NVIDIA GPU VRAM inspection: in-process NVML, falling back to ``nvidia-smi``.

NVML is read in-process: no process spawn per status call, and no dependence
on the environment ``nvidia-smi`` needs (it fails NVML init under an MCP
client's minimal environment, without ``ProgramFiles``). A driver can stall
either one, so the whole reading runs under :func:`.nvml.bounded`.
``nvidia-smi`` is the fallback when NVML fails for any other reason.

An unavailable collector stays distinct from a successful empty reading.
"""

from __future__ import annotations

import subprocess
import time
from typing import Callable, Optional

from ._util import BYTES_PER_MB, bytes_to_mb, nvml_text, run_checked as _run
from .nvml import NVML_TIMEOUT_SECONDS, Stalled, bounded, error_text, session
from .observations import Observation, gpu_scope


def _nvml_row(index: int, nvml=None) -> Optional[dict]:
    """One NVML session: the selected GPU's row, in :func:`_parse_line`'s shape.

    ``None`` when NVML lists no GPU at all, as ``nvidia-smi`` prints no row.
    ``used_mb`` is NVML's v2 ``used``, which on the validated RTX 3090 is
    v1's minus the driver-reserved memory, matching ``nvidia-smi``. Partial
    MiB round toward less headroom: ``used_mb`` up, ``free_mb`` down.
    """
    with session(nvml) as nvml:
        count = nvml.nvmlDeviceGetCount()
        if count == 0:
            return None
        if not 0 <= index < count:
            raise _MissingIndex(index)
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        mem = nvml.nvmlDeviceGetMemoryInfo(handle, nvml.nvmlMemory_v2)
        return {
            "index": index,
            "uuid": nvml_text(nvml.nvmlDeviceGetUUID(handle)),
            "name": nvml_text(nvml.nvmlDeviceGetName(handle)),
            "total_mb": bytes_to_mb(mem.total),
            "used_mb": -(-mem.used // BYTES_PER_MB),  # garbage raises: falls back to nvidia-smi
            "free_mb": bytes_to_mb(mem.free),
        }


class _MissingIndex(Exception):
    """NVML lists GPUs, but not the selected index."""


def _collect(index: int, nvml, deadline: float) -> Observation[list[dict]]:
    """The whole GPU reading, run on the worker thread.

    NVML first; ``nvidia-smi`` when NVML fails for any reason but a missing
    index or a stalled driver, which ``nvidia-smi`` would only repeat, and
    only within what remains of the reading's ``deadline``.
    """
    scope = gpu_scope(index)
    try:
        row = _nvml_row(index, nvml)
    except _MissingIndex:
        return Observation.unavailable("nvml", f"GPU index {index} was not reported",
                                       scope=scope)
    except Stalled:
        raise
    except Exception as exc:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return Observation.unavailable(
                "nvml", f"NVML: {error_text(exc)}; no time left for nvidia-smi", scope=scope)
        fallback = _observe_smi(index, lambda cmd: _run(cmd, timeout=remaining))
        if fallback.known:
            return fallback
        return Observation.unavailable(
            "nvml+nvidia-smi", f"NVML: {error_text(exc)}; {fallback.error}", scope=scope)
    return Observation([row] if row else [], "nvml", scope=scope)


def observe_gpu(
    index: int = 0, *, nvml=None, timeout: float = NVML_TIMEOUT_SECONDS,
) -> Observation[list[dict]]:
    """Observe VRAM for one explicitly selected GPU.

    Reads NVML (``nvml`` injects an implementation), or ``nvidia-smi`` when
    NVML fails. A successful observation contains zero or one row. A failure
    has ``data=None`` so callers never mistake failed collection for an idle
    machine; a GPU index the device list lacks is unavailable with a
    configuration-oriented error. An NVML read that times out isn't retried
    through ``nvidia-smi``, which would stall on the same driver.
    """
    deadline = time.monotonic() + timeout
    try:
        return bounded("gpu", lambda: _collect(index, nvml, deadline), timeout)
    except Stalled as exc:
        error = str(exc)
    except Exception as exc:    # a defect in collection, not a reading
        error = f"GPU reading failed: {error_text(exc)}"
    return Observation.unavailable("nvml", error, scope=gpu_scope(index))


# The fields we request, in order, from nvidia-smi.
_QUERY_FIELDS = "index,uuid,name,memory.total,memory.used,memory.free"

_NVIDIA_SMI_CMD = [
    "nvidia-smi",
    f"--query-gpu={_QUERY_FIELDS}",
    "--format=csv,noheader,nounits",
]


def _parse_line(line: str) -> dict:
    """Parse one CSV row into a GPU dict; ``ValueError`` if it is malformed."""
    index, uuid, name, total, used, free = (p.strip() for p in line.split(","))
    return {
        "index": int(index),
        "uuid": uuid,
        "name": name,
        "total_mb": int(total),
        "used_mb": int(used),
        "free_mb": int(free),
    }


def _observe_smi(index: int, run: Callable[[list[str]], str]) -> Observation[list[dict]]:
    """The selected GPU's row from ``nvidia-smi``."""
    source = "nvidia-smi"
    scope = gpu_scope(index)

    def failed(error: str) -> Observation:
        return Observation.unavailable(source, error, scope=scope)

    try:
        out = run(_NVIDIA_SMI_CMD)
    except FileNotFoundError:
        return failed("nvidia-smi not found")
    except subprocess.TimeoutExpired:
        return failed("nvidia-smi timed out")
    except subprocess.CalledProcessError as exc:
        return failed(f"nvidia-smi exited with status {exc.returncode}")
    except OSError as exc:
        return failed(f"nvidia-smi failed: {error_text(exc)}")

    try:
        gpus = [_parse_line(line) for line in map(str.strip, out.splitlines()) if line]
    except ValueError:
        return failed("invalid nvidia-smi output")
    selected = [gpu for gpu in gpus if gpu["index"] == index]
    if gpus and not selected:
        return failed(f"GPU index {index} was not reported")
    return Observation(selected, source, scope=scope)
