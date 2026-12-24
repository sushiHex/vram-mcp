"""Map Ollama model tags to their ``llama-server`` runner PIDs.

Ollama spawns one ``llama-server`` OS subprocess per loaded model but exposes
no PID in its own API (``/api/ps`` has no ``pid`` field, confirmed against
Ollama 0.31.1). The only correlation path: scan the runner's command line for
blob-file digests (files named ``sha256-<64 hex>``), then search Ollama's
on-disk manifests for tags whose model-layer digest matches.

Two real-world wrinkles this design absorbs:

* A runner cmdline can contain **multiple** blob paths (``--model`` plus
  ``--mmproj`` for multimodal), and paths can contain spaces/quoting. Rather
  than parsing the ``--model`` argument, every sha256 digest found anywhere in
  the cmdline is tried — only model-layer digests exist in manifests, so a
  projector blob simply never matches.
* One blob digest can belong to **multiple** tags (``ollama cp``, re-tags,
  hf.co variants — verified live: 6 digest groups spanning 15 manifests). A
  single manifest walk builds digest → {all tags}, so any alias resolves.

This is inherently undocumented and version-dependent. Every function
degrades to ``None``/``{}`` on any parse/lookup failure rather than guessing,
so a future Ollama layout change only turns a model's ``busy`` signal into
"unknown," never breaks anything else.

A manifest's path spells the model's full name, which ``models.canonical_model``
turns into the coordination key every other source uses.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

from . import winproc
from ._util import run_capture
from .models import RUNNER_NAMES, canonical_model, is_runner

_BLOB_DIGEST_RE = re.compile(r"sha256-([0-9a-f]{64})", re.IGNORECASE)
_MODEL_LAYER_MEDIA_TYPE = "application/vnd.ollama.image.model"


def _default_manifests_root() -> Path:
    models_dir = os.environ.get("OLLAMA_MODELS")
    if models_dir:
        return Path(models_dir) / "manifests"
    return Path.home() / ".ollama" / "models" / "manifests"


def _list_llama_server_processes_windows() -> list[dict]:
    """``[{"pid": int, "cmdline": str}, ...]`` via :mod:`.winproc`. A runner
    whose command line Windows denies is skipped; ``[]`` on any failure."""
    try:
        out = []
        for pid, name in winproc.process_names().items():
            if not is_runner(name):
                continue
            cmdline = winproc.command_line(pid)
            if cmdline is not None:
                out.append({"pid": pid, "cmdline": cmdline})
        return out
    except OSError:
        return []


def _list_llama_server_processes_posix() -> list[dict]:
    """``[{"pid": int, "cmdline": str}, ...]`` via ``ps``. ``[]`` on failure."""
    stdout = run_capture(["ps", "-eo", "pid,args"], timeout=5)
    if stdout is None:
        return []
    out = []
    for line in stdout.splitlines()[1:]:
        line = line.strip()
        if not any(name in line for name in RUNNER_NAMES):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        out.append({"pid": int(parts[0]), "cmdline": parts[1]})
    return out


def _list_llama_server_processes() -> list[dict]:
    return (_list_llama_server_processes_windows() if sys.platform == "win32"
            else _list_llama_server_processes_posix())


def _extract_blob_digests(cmdline: str) -> list[str]:
    """Every sha256 blob digest found anywhere in a runner's command line.

    Deliberately ignores argument structure (``--model``/``--mmproj``,
    quoting, paths with spaces): only exact 64-hex digests are matched, and a
    non-model digest simply never appears in a manifest's model layer, so
    returning all of them is both simpler and immune to quoting issues.
    Lowercased; order preserved; duplicates removed.
    """
    return list(dict.fromkeys(map(str.lower, _BLOB_DIGEST_RE.findall(cmdline))))


def _digest_to_tags(manifests_root: Path) -> dict[str, set[str]]:
    """One manifest-tree walk → model-layer digest → all canonical names using it.

    A manifest's path relative to ``manifests_root`` is always
    ``<registry-host>/<namespace>/<name>/<tag>`` — Ollama's on-disk layout
    (e.g. ``registry.ollama.ai/library/qwen3/8b``, ``hf.co/NousResearch/
    Hermes-4.3-36B-GGUF/q4_K_M``, both verified live). A path that isn't
    exactly 4 levels deep is skipped, not guessed at. ``{}`` on any failure.
    """
    mapping: dict[str, set[str]] = {}
    try:
        if not manifests_root.is_dir():
            return {}
        # The layout is exactly four levels deep, so only that depth is walked.
        for manifest_path in manifests_root.glob("*/*/*/*"):
            if not manifest_path.is_file():
                continue
            *path, tag = manifest_path.relative_to(manifests_root).parts
            try:
                tag_name = canonical_model(f"{'/'.join(path)}:{tag}")
                doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            layers = doc.get("layers", [])
            if not isinstance(layers, list):
                continue
            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                if layer.get("mediaType") != _MODEL_LAYER_MEDIA_TYPE:
                    continue
                digest = layer.get("digest")
                if not isinstance(digest, str) or not digest.startswith("sha256:"):
                    continue
                hex_digest = digest[len("sha256:"):].lower()
                mapping.setdefault(hex_digest, set()).add(tag_name)
    except OSError:
        return {}
    return mapping


def runner_pid_map(*, list_processes=None,
                   manifests_root: Optional[Path] = None) -> dict[str, tuple[int, ...]]:
    """Map every Ollama model tag currently served by a llama-server runner to its runners' PIDs.
    ONE process listing + ONE manifest walk. A digest shared by several tags maps ALL those tags
    to the runner (any alias the caller asks about matches). A tag has several PIDs, in listing
    order, when nothing tells them apart: two servers running one model, or two models whose
    names differ only in case. {} on any failure."""
    try:
        processes = (list_processes or _list_llama_server_processes)()
        if not processes:
            return {}
        digest_tags = _digest_to_tags(manifests_root or _default_manifests_root())
        pids: dict[str, dict[int, None]] = {}    # a dict, as an ordered set
        for proc in processes:
            for digest in _extract_blob_digests(proc["cmdline"]):
                for tag in digest_tags.get(digest, ()):
                    pids.setdefault(tag, {})[proc["pid"]] = None
        return {tag: tuple(found) for tag, found in pids.items()}
    except Exception:
        return {}
