"""What Ollama's names and sizes mean: model names as coordination keys, runner
process names, and how much of a loaded model is outside VRAM."""

from __future__ import annotations

from typing import Optional

from ._util import bytes_to_mb
from .validation import is_count, nonblank_text

# Ollama's llama.cpp runners (current, older), without Windows' ".exe".
RUNNER_NAMES = frozenset({"llama-server", "ollama_llama_server"})


def is_runner(process_name) -> bool:
    """Is this the process name of a llama.cpp runner?"""
    return (isinstance(process_name, str)
            and process_name.lower().removesuffix(".exe") in RUNNER_NAMES)


def offload(row: Optional[dict]) -> dict:
    """How much of a loaded model ``/api/ps`` places outside VRAM.

    Both fields are ``None`` unless the row reports ``size`` and ``size_vram``
    as byte counts with ``0 <= size_vram <= size`` and ``size > 0``: a loaded
    model reporting no size proves nothing about where it lives. Ollama reports
    the two as equal for a model wholly on the GPU, so any difference counts.
    """
    size, vram = (row or {}).get("size"), (row or {}).get("size_vram")
    if not all(map(is_count, (size, vram))) or vram > size or size == 0:
        return {"offloaded_mb": None, "partial_fit": None}
    return {"offloaded_mb": bytes_to_mb(size - vram), "partial_fit": vram < size}


def canonical_model(model: str) -> str:
    """Return a case-insensitive Ollama coordination key.

    This follows Ollama's name defaults and case-insensitive comparison:
    https://github.com/ollama/ollama/blob/main/types/model/name.go
    Untagged names gain ``:latest``; the default registry and ``library``
    namespace are removed. A registry port is only meaningful before the final
    path component, so it never creates a model tag.
    """
    model = nonblank_text(model, "model")
    lowered = model.lower()
    for scheme in ("https://", "http://"):
        if lowered.startswith(scheme):
            model = model[len(scheme):]
            break
    parts = model.split("/")
    if any(not part.strip() or part != part.strip() for part in parts):
        raise ValueError("model must not contain blank path segments")
    parts = [part.lower() for part in parts]
    if len(parts) == 3 and parts[0] == "registry.ollama.ai":
        parts.pop(0)
    if len(parts) == 2 and parts[0] == "library":
        parts.pop(0)
    final = parts[-1]
    if ":" in final:
        name, tag = final.rsplit(":", 1)
        if not name or not tag or ":" in name:
            raise ValueError("model tag must be non-blank")
    else:
        parts[-1] = f"{final}:latest"
    return "/".join(parts)
