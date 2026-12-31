"""FastMCP server exposing VRAM-management tools.

This is the only module that imports ``mcp``. It wires the pure logic in
:mod:`vram_mcp.core` / :mod:`vram_mcp.gpu` / :mod:`vram_mcp.ollama` /
:mod:`vram_mcp.nvml` / :mod:`vram_mcp.ollama_correlate` /
:mod:`vram_mcp.claims` to MCP tools.

Every tool is ``async def`` and runs its blocking body (subprocess spawns,
NVML sessions, HTTP calls, file locks) in a worker thread via
``anyio.to_thread.run_sync`` — the installed FastMCP invokes sync tools
directly on the asyncio event loop, so a plain ``def`` tool would block the
whole server (pings included) for the duration of every GPU reading.
"""

from __future__ import annotations

import functools
import os
import math
import re
import sys
import threading

from datetime import timedelta
from typing import Annotated, Any, Optional, get_args, get_origin, get_type_hints

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult
from pydantic import Field

from . import __version__
from . import audit as _audit
from . import claims as _claims
from .claims import LEDGER_ERRORS
from . import core
from . import nvml as _nvml
from . import procinfo as _procinfo
from . import wddm as _wddm
from ._util import iso, utc_now
from .gpu import observe_gpu
from .models import canonical_model
from .observations import Observation, both_process_lists, gpu_scope
from .validation import nonblank_text
from .ollama import DEFAULT_BASE_URL, DEFAULT_RESIDENCY_TIMEOUT, OllamaClient
from .ollama_correlate import runner_pid_map
from .schemas import (
    ClaimResult, EnsureFreeResult, ListClaimsResult, ReleaseResult,
    RenewResult, ReserveResult, ResidencyResult, KokoroResult,
)


class _Server(FastMCP):
    """The SDK checks each result against its tool's output schema, and that
    constant schema against JSON Schema itself, on every call: ~70 ms for the
    largest. FastMCP has validated the result by then, and the SDK passes a
    finished ``CallToolResult`` through."""

    async def call_tool(self, name, arguments):
        result = await super().call_tool(name, arguments)
        if not isinstance(result, tuple):
            return result       # a tool without an output schema
        content, structured = result
        return CallToolResult(content=list(content), structuredContent=structured)


mcp = _Server("vram-mcp")
# FastMCP accepts no version, and the server beneath it otherwise announces the
# MCP SDK's own version to every client as if it were this server's.
mcp._mcp_server.version = __version__

_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)


def _numeric_env(name: str, default, *, whole: bool = False, allow_zero: bool = False):
    try:
        value = (int if whole else float)(os.environ.get(name, str(default)))
        if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
            raise ValueError
        return value
    except (ValueError, OverflowError) as exc:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} {'integer' if whole else 'number'}") from exc


_AUDIT_ON = os.environ.get("VRAM_MCP_AUDIT", "1") != "0"
_MEANINGFUL_MB = _numeric_env("VRAM_MCP_MEANINGFUL_MB", 512, whole=True)
_EVENT_CAP = _numeric_env("VRAM_MCP_EVENT_CAP", _audit.DEFAULT_EVENT_CAP, whole=True)
_SAMPLE_SECONDS = _numeric_env("VRAM_MCP_SAMPLE_SECONDS", _audit.SAMPLE_INTERVAL_SECONDS)
# trend() output lands in an agent's context window, so the raw rows are capped
# even though the SUMMARY is always computed over every row in the window.
_TREND_SAMPLE_CAP = 200
# vram_status() output lands there too, and a desktop's process table is mostly
# command lines: 71% of a 46-row table on the validated machine, where a
# Chromium GPU process alone carries over 1,000 characters of flags. The first
# 160 still name the program and, for Chromium, its process type.
_CMDLINE_CHARS = 160
_GPU_INDEX = _numeric_env("VRAM_MCP_GPU_INDEX", 0, whole=True, allow_zero=True)
# A residency request's read timeout. Ollama cancels a load whose client
# disconnects, and a Windows CUDA load with mmap disabled has been measured at
# 37-272 s (#46), so slow hosts raise it; the cap keeps a lease bounded.
_MAX_LOAD_TIMEOUT = 1800
# options.num_ctx is unbounded in Ollama; this only rejects absurd requests.
_MAX_NUM_CTX = 1 << 24
# OLLAMA_NUM_PARALLEL slots a caller may declare for the KV estimate.
_MAX_NUM_PARALLEL = 256


def _load_timeout_setting():
    value = _numeric_env("VRAM_MCP_LOAD_TIMEOUT", DEFAULT_RESIDENCY_TIMEOUT)
    if value > _MAX_LOAD_TIMEOUT:
        raise ValueError(f"VRAM_MCP_LOAD_TIMEOUT must be at most {_MAX_LOAD_TIMEOUT} seconds")
    return value


def _fit_margin_setting():
    """VRAM a strict-fit load must leave free: by default the `tight` threshold,
    so a strict load never itself makes pressure read `tight`."""
    return _numeric_env("VRAM_MCP_FIT_MARGIN_MB", core.TIGHT_MB, whole=True, allow_zero=True)


_LOAD_TIMEOUT = _load_timeout_setting()
_FIT_MARGIN_MB = _fit_margin_setting()
# How long ensure_free lets the driver release an evicted model before rereading.
_EVICTION_SETTLE_SECONDS = 0.5
_ollama = OllamaClient(base_url=_OLLAMA_BASE_URL, residency_timeout=_LOAD_TIMEOUT)
_kokoro_loader = None
_kokoro_lock = threading.Lock()


def _owned_kokoro():
    """Optional operator profile; importing the server never launches anything."""
    global _kokoro_loader
    with _kokoro_lock:
        if _kokoro_loader is None:
            from .kokoro_loader import KokoroLoader
            _kokoro_loader = KokoroLoader(os.environ.get("VRAM_MCP_KOKORO_PROFILE"),
                                          gpu_reading=lambda: _gpu_reading())
        return _kokoro_loader


@mcp.tool()
async def load_kokoro(owner: Any = None, request_id: Any = None, connect_port: Any = None,
                      auth_token: Any = None) -> KokoroResult:
    """Admit and own the configured Kokoro worker, without claiming GPU readiness.

    No command or path is accepted. auth_token is private one-use loopback
    authentication data: it is never returned or audited. The configured worker
    uses the admitted GPU exclusively through CUDA_VISIBLE_DEVICES. Hermes must
    independently validate the worker's authenticated CUDA-ready handshake.
    Reuse request_id with identical arguments after an uncertain response;
    never start a second operation as a timeout fallback.
    """
    # Validate inside the payload-free loader: SDK argument-validation errors
    # can otherwise render the entire argument dict, including auth_token.
    loader = _owned_kokoro()
    try:
        return await _in_thread(loader.load, owner, request_id, connect_port, auth_token)
    except BaseException:
        # Do not lose custody when an MCP client cancels while the launch thread
        # is finishing. No untrusted arguments or exception details are logged.
        with anyio.CancelScope(shield=True):
            await _in_thread(loader.cancel_request, owner, request_id)
        raise


@mcp.tool()
async def kokoro_status(owner: Any = None, operation_id: Any = None) -> KokoroResult:
    """Read only this server's owner-bound worker operation; never GPU-ready proof."""
    return await _in_thread(_owned_kokoro().status, owner, operation_id)


@mcp.tool()
async def stop_kokoro(owner: Any = None, operation_id: Any = None) -> KokoroResult:
    """Settle only the matching owned worker before releasing its capacity."""
    return await _in_thread(_owned_kokoro().stop, owner, operation_id)


def _gpu_reading():
    return observe_gpu(_GPU_INDEX)


# One per server: it keeps its counter query open, so a read costs ~0.2 ms.
_non_local = _wddm.NonLocalMemory(_GPU_INDEX) if sys.platform == "win32" else None
# Samples driver paging once a second from startup, so a status call reads a
# recent window instead of measuring one itself.
_paging = _wddm.PagingMonitor(_GPU_INDEX) if sys.platform == "win32" else None


def _procinfo_table():
    """Collect the configured device regardless of audit settings."""
    return _procinfo.observe_processes(_GPU_INDEX, non_local=_non_local)


def _run_detection(status: dict) -> None:
    """Audit consumes successful observations; unavailable sources keep their baseline."""
    if not _AUDIT_ON:
        return
    readings, loaded, others = status["observations"], status["loaded"], status.get("other_processes")

    def detect(holders: list[dict], reading: dict) -> None:
        _audit.detect_and_log(holders, scope=reading["scope"],
                              observed_at=reading["observed_at"], cap=_EVENT_CAP)

    try:
        if loaded is not None:
            detect(_audit.model_holders(loaded), readings["ollama"])
        # From one process list, the other's holders would read as gone.
        if others is not None and both_process_lists(readings["processes"].get("coverage")):
            detect(_audit.process_holders(others, _MEANINGFUL_MB), readings["processes"])
        if status["gpus"]:
            gpu, pressure = status["gpus"][0], status["pressure"]
            _audit.maybe_log_sample({
                "scope": status["scope"], "device_uuid": gpu["uuid"],
                "observed_at": readings["gpu"]["observed_at"],
                "free_mb": gpu["free_mb"], "used_mb": gpu["used_mb"], "total_mb": gpu["total_mb"],
                "spill_mb": pressure["unexplained_spill_mb"],
                "state": pressure["state"], "coverage": pressure["coverage"],
                "loaded_count": None if loaded is None else len(loaded),
            }, interval_seconds=_SAMPLE_SECONDS, cap=_EVENT_CAP)
    except Exception:
        pass  # the audit may never break a tool call


def _fmt_free(free_mb) -> str:
    return "unknown (GPU reading unavailable)" if free_mb is None else f"{free_mb} MB"


# One part of a Go duration ("5m", "1h30m", "0.5h"), and each unit in milliseconds.
_DURATION_PART = re.compile(r"([0-9]+(?:\.[0-9]+)?)(ns|us|ms|s|m|h)")
_MILLISECONDS = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1e3, "m": 60e3, "h": 3600e3}


def _valid_keep_alive(value) -> bool:
    """A keep-alive that keeps the model loaded: -1, or a part of at least 1 ms.
    Zero means evict, which is ``unload``'s job, not ``warm``'s, and Go reads
    "0.1ns" as zero. A millisecond stays well clear of how it rounds."""
    if value == "-1":
        return True
    return (isinstance(value, str) and _DURATION_PART.sub("", value) == ""
            and any(float(number) * _MILLISECONDS[unit] >= 1
                    for number, unit in _DURATION_PART.findall(value)))


def _latest_boundary(entries) -> str | None:
    """The latest ``pending_until`` among operation views or eviction attempts.
    ``claims`` writes them as UTC ISO timestamps, which sort as text."""
    return max(filter(None, (e["pending_until"] for e in entries)), default=None)


def _empty_for(annotation) -> Any:
    """The empty value a declared field type implies.

    Optionality is tested first, so ``list[X] | None`` fills as ``null`` rather
    than ``[]``: "this field does not apply here" and "it applies and is empty"
    are different answers, and callers branch on the difference.
    """
    if type(None) in get_args(annotation):
        return None
    return {bool: False, int: 0, float: 0.0, str: "",
            list: [], dict: {}}.get(get_origin(annotation) or annotation)


@functools.cache
def _schema_fields(schema: type) -> tuple:
    """A result schema's ``(field, annotation)`` pairs. The schemas use string
    annotations, so resolving them costs real time; they never change."""
    return tuple(get_type_hints(schema).items())


def _coordination_result(schema: type, result: dict) -> dict:
    """Project a tool's raw result onto exactly the fields ``schema`` declares.

    The schema is the single source of truth for the shape. Every declared
    field is present — filled from the producer or with the empty value its
    type implies — so a field can never be added to a schema and forgotten
    here, and two sibling schemas cannot silently drift apart.

    The reverse direction matters just as much and is not enforceable from
    inside this function: FastMCP validates against the schema and DROPS any
    key it does not declare, silently. A producer that emits an undeclared
    field therefore loses it in transit. ``tests/test_schema_contract.py``
    asserts the two key sets are equal, not merely compatible, so that class
    of loss fails a test instead of reaching an agent.
    """
    normalized = dict(result)
    normalized.setdefault("outcome", "succeeded" if normalized["ok"] else "refused")
    if normalized["outcome"] == "unknown":
        # An unverified outcome must always say why it could not be confirmed.
        normalized["reason"] = normalized.get("reason") or "outcome_unknown"
    if normalized.get("pending_until") and not normalized.get("retry_after"):
        # A stated boundary is a retry time whichever outcome produced it, so
        # "when may I try again" has one answer at the top level rather than
        # living in `operations[]` for refusals and here for unknowns.
        normalized["retry_after"] = normalized["pending_until"]
    for field, annotation in _schema_fields(schema):
        if field not in normalized:
            normalized[field] = _empty_for(annotation)
    return normalized


def _snapshot(correlate: bool = True) -> core.Snapshot:
    """Capture protection for one status view or one eviction decision.

    ``correlate=False`` reads the ledger alone, skipping the runner listing and
    NVML session that only loaded models need.
    """
    claims = _claims.list_claims()
    if not correlate:
        return core.Snapshot(claims, {}, {})
    pid_map = runner_pid_map()
    try:
        return core.Snapshot(claims, pid_map, _nvml.nvml_busy_map(
            sorted({pid for pids in pid_map.values() for pid in pids}), index=_GPU_INDEX))
    except _nvml.Stalled as exc:
        return core.Snapshot(claims, pid_map, {}, busy_error=str(exc))


def _coordination_note(status: dict) -> str:
    """Name an unreadable ledger, so "no claims" never reads as "unreadable"."""
    error = status["observations"]["coordination"].get("error")
    return "" if error is None else f" Coordination unavailable: {error.rstrip('.')}."


def _active_claims() -> list[dict] | None:
    """Active claims, or ``None`` when the ledger cannot be read."""
    try:
        return _claims.list_claims()
    except LEDGER_ERRORS:
        return None


def _full_status() -> dict:
    """The combined status with every collector attached."""
    return core.combined_status(
        _gpu_reading, _ollama,
        snapshot_fn=_snapshot,
        procinfo_fn=_procinfo_table,
        paging_fn=_paging.observe if _paging is not None else None,
    )


async def _in_thread(fn, *args, **kwargs):
    """Run a blocking tool body off the event loop."""
    return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))


# ── status tools ─────────────────────────────────────────────────────────────

def _cap_cmdlines(rows: list[dict] | None, chars: int | None) -> list[dict] | None:
    """Rows with each command line cut to its first ``chars`` characters plus "…".

    ``None`` keeps them whole. ``0`` removes the field instead of nulling it,
    because ``cmdline: null`` already means the command line could not be read.
    """
    if rows is None or chars is None:
        return rows
    capped = []
    for row in rows:
        row = dict(row)
        cmdline = row.get("cmdline")
        if chars == 0:
            row.pop("cmdline", None)
        elif isinstance(cmdline, str) and len(cmdline) > chars:
            row["cmdline"] = cmdline[:chars] + "…"
        capped.append(row)
    return capped


def _refused(summary: str, **fields) -> dict:
    """A request refused before any work, in the shape every tool reports it."""
    return {"ok": False, "outcome": "refused", "summary": summary, **fields}


def _vram_status_impl(cmdline_chars: int | None = _CMDLINE_CHARS) -> dict:
    status = _full_status()
    _run_detection(status)
    status["other_processes"] = _cap_cmdlines(status["other_processes"], cmdline_chars)
    n_loaded = "unknown" if status["loaded"] is None else len(status["loaded"])
    pressure = status["pressure"]
    status["summary"] = (
        f"{len(status['gpus'])} GPU(s), {n_loaded} model(s) loaded, "
        f"free: {_fmt_free(status['free_mb'])}, pressure: {pressure['state']}."
        # Every state but `ok` carries its reason, `unknown` above all: which
        # evidence was missing is the whole content of that answer.
        + ("" if pressure["state"] == "ok" else f" {pressure['detail']}")
        + _runtime_note(status["unmonitored_runtimes"])
        + _coordination_note(status)
    )
    return status


def _runtime_note(runtimes) -> str:
    if not runtimes:
        return ""
    names = ", ".join(f"{r['name']} (pid {r['pid']})" for r in runtimes)
    return (f" Model runtime(s) outside {_ollama.base_url} hold this GPU: {names};"
            " their models are not in `loaded`, so list_claims before acting on them.")


@mcp.tool()
async def vram_status(
    # Strict, so the SDK refuses true/false and "160" instead of coercing them
    # to 1, 0 and 160.
    cmdline_chars: Annotated[int | None, Field(ge=0, strict=True)] = _CMDLINE_CHARS,
) -> dict:
    """Report the selected GPU and server-wide Ollama model residency.

    Includes device identity, source health/timestamps/coverage, claims, recent
    GPU activity, and pressure (ok|tight|degraded|thrashing|unknown). Unavailable
    residency is null; unavailable telemetry never establishes an empty or
    healthy GPU. ``thrashing`` means the driver was measured paging VRAM.

    Each ``other_processes`` command line is cut to its first ``cmdline_chars``
    characters (default 160), ending in "…" when cut. ``0`` omits the field;
    ``null`` returns command lines whole.
    """
    return await _in_thread(_vram_status_impl, cmdline_chars)


def _list_loaded_impl() -> dict:
    status = core.combined_status(
        lambda: Observation.unavailable("gpu", "Not collected", scope=gpu_scope(_GPU_INDEX)),
        _ollama, snapshot_fn=_snapshot,
    )
    _run_detection(status)
    loaded = status["loaded"]
    return {"loaded": loaded, "observations": status["observations"],
            "summary": (f"{len(loaded)} model(s) loaded." if loaded is not None
                        else "Ollama residency is unavailable; loaded models are unknown.")
                       + _coordination_note(status)}


@mcp.tool()
async def list_loaded() -> dict:
    """List the models currently resident in VRAM, with claim/busy detail."""
    return await _in_thread(_list_loaded_impl)


# ── eviction tools ───────────────────────────────────────────────────────────

def _action_result(
    action: str, model: str, by: str, force: bool, result: dict, *,
    operation_id: str | None = None, pending_until: str | None = None,
    retry_count: int = 0,
) -> dict:
    result = _coordination_result(ResidencyResult, {
        **result, "model": model, "operation_id": operation_id,
        "pending_until": pending_until, "retry_count": retry_count})
    # The schema fills an absent summary with "", so test truthiness rather
    # than presence — an empty summary is as useless to a caller as none.
    if not result["summary"]:
        result["summary"] = (f"{action.capitalize()} '{model}': {result['outcome']}. "
                             + (result.get("detail") or result.get("reason") or ""))
    if _AUDIT_ON:
        # A ledger error's text can name a file, and the audit outlives the call (#50).
        detail = None if result["reason"] == "coordination_error" else result.get("detail")
        _audit.log_action(action=action, target=model, kind="ollama", actor=by,
                          force=force, outcome=result["outcome"],
                          detail=detail or result.get("reason") or "",
                          scope=_ollama.base_url, cap=_EVENT_CAP,
                          fields=_audit_fields(result))
    return result


# Numbers, flags and categories only: an audit event outlives the call, so it
# carries nothing a producer could fill with a path, a prompt or a command line.
_AUDIT_FIELDS = ("reason", "started_at", "elapsed_s", "exception", "timeout_seconds",
                 "free_mb", "reserved_mb", "headroom_mb", "additional_mb", "model_size_mb",
                 "kv_cache_mb", "num_ctx", "num_parallel", "strict_fit", "fit_margin_mb",
                 "resident", "offloaded_mb", "partial_fit")


def _audit_fields(result: dict) -> dict:
    """The decision's inputs and the final reading, for an audit to explain it."""
    fields = {key: result[key] for key in _AUDIT_FIELDS if result.get(key) is not None}
    observations = result.get("observations") or {}
    unavailable = sorted(name for name, meta in observations.items()
                         if isinstance(meta, dict) and meta.get("status") != "available")
    if unavailable:
        fields["unavailable"] = unavailable    # which source, never its error text
    return fields


def _mutate(model: str, kind: str, force: bool, by: str, perform,
            timeout: float = _LOAD_TIMEOUT) -> dict:
    """Hold an operation intent through decision, request and reconciliation.

    ``timeout`` is the request's read timeout; the lease outlasts it.
    """
    try:
        model = canonical_model(model)
        by = nonblank_text(by, "by")
        slot = _claims.begin_operation(
            model, kind, force, scope=gpu_scope(_GPU_INDEX), request_timeout=timeout)
        if not slot["ok"]:
            # Lift the blocking lease's boundary to the top level; the caller
            # asked when it may retry, not which record happens to hold it.
            return _action_result(kind, model, by, force, slot,
                                  pending_until=_latest_boundary(slot.get("operations", ())))
        operation_id = slot["operation_id"]
        result = {"ok": False, "outcome": "unknown", "detail": "Operation interrupted"}
        try:
            result = perform(model)
        except LEDGER_ERRORS as exc:
            result = {"ok": False, "outcome": "refused", "reason": "coordination_error",
                      "detail": str(exc)}
        finally:
            try:
                finished = _claims.finish_operation(
                    operation_id, uncertain=result["outcome"] == "unknown",
                    reason=result.get("reason"))
                slot["expires_at"] = finished.get("expires_at", slot["expires_at"])
            except LEDGER_ERRORS as exc:
                result["coordination_warning"] = f"Operation slot cleanup failed: {exc}"
        return _action_result(
            kind, model, by, force, result, operation_id=operation_id,
            # _coordination_result makes the boundary the retry time too.
            pending_until=slot["expires_at"] if result["outcome"] == "unknown" else None,
            retry_count=slot["retry_count"],
        )
    except LEDGER_ERRORS as exc:
        return _coordination_result(ResidencyResult, _refused(
            f"{kind.capitalize()} refused: {exc}", reason="coordination_error",
            detail=str(exc), model=model))


def _unload_impl(model: str, force: bool, by: str, *, action: str = "unload") -> dict:
    def perform(name):
        if not force:
            protected, detail = core.is_protected(name, _snapshot())
            if protected:
                return {"ok": False, "outcome": "refused", "protected": True, **detail,
                        "detail": f"{detail['detail']}; force=True overrides protection"}
        return _ollama.change_residency(name, 0, resident=False)
    return _mutate(model, action, force, by, perform)


@mcp.tool()
async def unload(model: str, force: bool = False, by: str = "unknown") -> ResidencyResult:
    """Evict a single model from VRAM now (Ollama ``keep_alive=0``).

    Refuses by default if ``model`` has an active claim or a best-effort busy
    signal — pass ``force=True`` to override (busy is windowed and can lag a few
    seconds past a generation). ``by`` records who requested the eviction in the
    audit log (see ``history``)."""
    return await _in_thread(_unload_impl, model, force, by)


def _ensure_free_impl(gb: float, force: bool, by: str) -> dict:
    try:
        nonblank_text(by, "by")
        result = core.ensure_free(
            gb, _gpu_reading, _ollama, settle=_EVICTION_SETTLE_SECONDS,
            evict_fn=lambda name: _unload_impl(name, force, by, action="ensure_free"),
        )
    except LEDGER_ERRORS as exc:
        return _coordination_result(EnsureFreeResult, _refused(
            f"Ensure free refused: {exc}", reason="coordination_error", detail=str(exc)))
    active = _active_claims()
    result["reserved_mb"] = None if active is None else core.reserved_mb(active)
    result["summary"] = (
        f"Target {gb} GB: {result['outcome']}; {_fmt_free(result['free_mb'])} free. "
        f"Unloaded: {', '.join(result['unloaded']) or 'none'}."
    )
    if result.get("detail"):
        result["summary"] += " " + result["detail"] + "."
    if result["declined"]:
        result["summary"] += " Skipped: " + ", ".join(d["name"] for d in result["declined"]) + "."
    if result["reserved_mb"] is None:
        result["summary"] += " Reserved capacity is unknown."
    elif result["reserved_mb"]:
        result["summary"] += f" {result['reserved_mb']} MB is reserved by other sessions."
    # ensure_free begins no operation of its own. Without the latest boundary
    # blocking an attempt, the top level would report "nothing pending" while an
    # eviction inside it was blocked until a lease lapsed: the caller would be
    # told to retry immediately, and be refused again.
    result["pending_until"] = _latest_boundary(result.get("attempts", ()))
    return _coordination_result(EnsureFreeResult, result)


@mcp.tool()
async def ensure_free(gb: float, force: bool = False, by: str = "unknown") -> EnsureFreeResult:
    """Free VRAM until at least ``gb`` GB is available. Skips claimed/busy models
    unless ``force=True``. ``by`` records the requester in the audit log.

    Also reports ``reserved_mb`` — how much of the resulting free VRAM other
    sessions have reserved for non-Ollama work (``None`` if unreadable)."""
    return await _in_thread(_ensure_free_impl, gb, force, by)


def _warm_refused(reason: str, detail: str, model) -> dict:
    return _coordination_result(ResidencyResult, _refused(
        detail, reason=reason, detail=detail, model=model))


def _admission_refusal_detail(admission: dict, observations: dict, size_gap,
                              strict: bool = False) -> str:
    """Say which reading the refusal rests on, so the audit keeps the cause.

    A strict-fit refusal never suggests force, which strict mode rejects.
    """
    reason = admission["reason"]
    reserved = admission["reserved_mb"]
    if reason == "free_unknown":
        why = (observations.get("gpu") or {}).get("error") or "no GPU capacity reading"
        return (f"Free VRAM is unknown ({why}), so the fit was not verified. "
                + ("strict_fit refuses an unverified fit" if strict
                   else "force=True loads without admission checks"))
    if strict:
        if reason == "size_unknown":
            return f"strict_fit needs a known size, and the load's size is unknown ({size_gap})"
        return (f"strict_fit: the estimated {admission['model_size_mb']} MB exceeds "
                f"{admission['headroom_mb']} MB ({admission['free_mb']} MB free - {reserved} MB "
                f"reserved - {_FIT_MARGIN_MB} MB margin). Free VRAM first, e.g. ensure_free")
    if reason == "size_unknown":
        return (f"{reserved} MB is reserved and the load's size is unknown ({size_gap}), "
                "so its headroom was not verified. force=True overrides reservations")
    return f"{reserved} MB is reserved; insufficient headroom. force=True overrides reservations"


def _warm_impl(model: str, keep_alive: str, by: str, force: bool,
               num_ctx: int | None = None, timeout_seconds: float | None = None,
               strict_fit: bool = False, num_parallel: int = 1) -> dict:
    # A zero duration is an eviction and must go through unload protection.
    if not _valid_keep_alive(keep_alive):
        return _warm_refused(
            "invalid_keep_alive",
            "keep_alive must be at least 1ms (e.g. 5m) or -1; use unload() to evict", model)
    if strict_fit and force:
        # Strict mode exists so a scoped caller's fit check cannot be skipped.
        return _warm_refused(
            "strict_fit_forced",
            "strict_fit cannot be combined with force=True; strict mode never skips its fit check",
            model)
    if strict_fit and num_ctx is None:
        # Without num_ctx Ollama uses its default context, which a client cannot
        # see and which can reload even a resident model, so nothing is sized.
        return _warm_refused(
            "num_ctx_required",
            "strict_fit needs num_ctx: the server's default context, and so its KV cache, "
            "is unknown", model)
    timeout = _LOAD_TIMEOUT if timeout_seconds is None else timeout_seconds
    margin = _FIT_MARGIN_MB
    # Reported on refusal and on success alike, so the two cannot drift.
    fit_inputs = {"num_ctx": num_ctx,
                  "num_parallel": num_parallel if num_ctx is not None else None,
                  "strict_fit": strict_fit, "fit_margin_mb": margin if strict_fit else None}

    def perform(name):
        admission = None
        observations = {}
        load = core.LoadEstimate(None, None, None, {})
        if not force:
            status = core.combined_status(_gpu_reading, _ollama)
            observations.update(status["observations"])
            active = _active_claims()
            if active is None or status["loaded"] is None:
                return {"ok": False, "outcome": "refused", "reason": "observation_unavailable",
                        "observations": observations,
                        "detail": "Cannot check residency or reservations; retry after the source recovers"}
            # Ollama reloads a model whose num_ctx changes, so residency at
            # another (or an unreported) context costs a whole new load.
            resident = any(row["name"] == name
                           and (num_ctx is None or row.get("context_length") == num_ctx)
                           for row in status["loaded"])
            if not resident:
                load = core.estimate_load(_ollama, name, num_ctx, num_parallel)
                observations.update(load.observations)
            allowed, admission = core.can_warm(
                free_mb=status["free_mb"], reserved_mb=core.reserved_mb(active),
                model_size_mb=load.size_mb, resident=resident, strict=strict_fit, margin_mb=margin,
            )
            if not allowed:
                return {"ok": False, "outcome": "refused", "refused": True, **admission,
                        "observations": observations, **fit_inputs, "kv_cache_mb": load.kv_mb,
                        "reservations": [r for r in active if r["kind"] == "reservation"],
                        "detail": _admission_refusal_detail(admission, observations, load.gap,
                                                            strict_fit)}
        result = _ollama.change_residency(name, keep_alive, resident=True,
                                          num_ctx=num_ctx, timeout=timeout)
        result.update(fit_inputs, keep_alive=keep_alive, kv_cache_mb=load.kv_mb)
        result["observations"] = {**observations, **result.get("observations", {})}
        if admission is not None:
            # The transport's reason (load_timeout, ...) describes the outcome;
            # admission's describes the decision, and must not hide it.
            transport_reason = result.get("reason")
            result.update(admission)
            result["reason"] = transport_reason or admission["reason"]
            result["size_verified"] = admission["reason"] == "fits"
            if load.kv_mb is not None:
                result["detail"] += (f"; KV cache estimate {load.kv_mb} MB for num_ctx={num_ctx} "
                                     f"(f16, {num_parallel} slot(s)) is not verified")
            elif num_ctx is not None and load.gap is not None:
                result["detail"] += f"; size not estimated ({load.gap})"
        if result.get("partial_fit"):
            # Still "succeeded": the model is resident. A caller that treats
            # CPU spill as failure reads partial_fit and unloads.
            offloaded = result["offloaded_mb"] or "under 1"
            result["detail"] += (f"; partial fit: {offloaded} MB of the model "
                                 "is outside VRAM (Ollama size_vram < size)")
        return result
    return _mutate(model, "warm", force, by, perform, timeout=timeout)


@mcp.tool()
async def warm(
    model: str, keep_alive: str = "5m", by: str = "unknown", force: bool = False,
    num_ctx: Annotated[int | None, Field(ge=1, le=_MAX_NUM_CTX, strict=True)] = None,
    timeout_seconds: Annotated[float | None, Field(gt=0, le=_MAX_LOAD_TIMEOUT, strict=True)] = None,
    strict_fit: bool = False,
    num_parallel: Annotated[int, Field(ge=1, le=_MAX_NUM_PARALLEL, strict=True)] = 1,
) -> ResidencyResult:
    """Load a model or refresh its keep-alive (e.g. "5m"; "-1" pins indefinitely).

    An already resident model requires zero additional capacity. New loads
    account for reservations using an approximate model size; size_verified
    describes that estimate, while outcome describes verified residency.
    Unknown free VRAM refuses a new load, as does an unknown size while a
    reservation needs headroom; force=True is the override.

    ``num_ctx`` requests that context (Ollama ``options.num_ctx``) and adds an
    estimated f16 KV cache (``kv_cache_mb``) to the admitted size; a model
    resident at another context counts as a new load. ``num_parallel``
    declares the server's OLLAMA_NUM_PARALLEL (default 1) and multiplies the
    KV estimate. ``timeout_seconds`` (default VRAM_MCP_LOAD_TIMEOUT, 110 s)
    bounds the wait for the load; a timeout returns unknown with reason
    "load_timeout".

    ``strict_fit=True`` checks the device fit even with nothing reserved: model
    size + KV must fit in free VRAM minus reservations minus
    VRAM_MCP_FIT_MARGIN_MB (default 1024). It requires ``num_ctx``, refuses an
    unknown free memory or size, and cannot be combined with force=True.

    Returns succeeded|refused|failed|unknown. On unknown, inspect residency and
    pending_until before retrying. force=True bypasses admission checks but
    cannot override a pending operation. Zero durations must use unload().
    """
    return await _in_thread(_warm_impl, model, keep_alive, by, force, num_ctx, timeout_seconds,
                            strict_fit, num_parallel)


# ── claim tools ──────────────────────────────────────────────────────────────

def _ledger_refusal(schema: type, verb: str, exc: Exception, **fields) -> dict:
    """A ledger fault or a rejected argument (``reserve(gb=-8)``), in the one
    shape every claim tool reports it."""
    text = f"{verb} failed: {exc}"
    return _coordination_result(
        schema, _refused(text, detail=text, reason="ledger_error", **fields))


def _claim_impl(model: str, owner: str, purpose: str, ttl_seconds: int) -> dict:
    try:
        claimed = _claims.claim(model, owner, purpose, ttl_seconds)
    except LEDGER_ERRORS as exc:
        return _ledger_refusal(ClaimResult, "Claim", exc)
    return _coordination_result(ClaimResult, {
        **claimed, "ok": True,
        "summary": f"Claimed '{claimed['model']}' for {owner} ({purpose}), "
                   f"expires {claimed['expires_at']}."})


@mcp.tool()
async def claim(model: str, owner: str, purpose: str, ttl_seconds: int = 3600) -> ClaimResult:
    """Declare that you're using ``model`` for ``purpose``.

    Lets other sessions see who's using a model and why before deciding to
    evict it. Renew before ``ttl_seconds`` elapses if still in use — an
    un-renewed claim simply expires, so a crashed session never leaves a
    permanently-stuck claim.
    """
    return await _in_thread(_claim_impl, model, owner, purpose, ttl_seconds)


def _reserve_impl(gb: float, owner: str, purpose: str, ttl_seconds: int,
                  pid: Optional[int]) -> dict:
    try:
        reserved = _claims.reserve(gb, owner, purpose, ttl_seconds, pid=pid)
    except LEDGER_ERRORS as exc:
        return _ledger_refusal(ReserveResult, "Reserve", exc)
    return _coordination_result(ReserveResult, {
        **reserved, "ok": True, "gb": gb,
        "summary": f"Reserved {gb} GB for {owner} ({purpose}), expires "
                   f"{reserved['expires_at']}. Other sessions' warm() calls will be refused "
                   "when this reservation leaves no headroom."})


@mcp.tool()
async def reserve(gb: float, owner: str, purpose: str, ttl_seconds: int = 3600,
                  pid: Optional[int] = None) -> ReserveResult:
    """Reserve ``gb`` GB of VRAM — a claim on capacity, not on a named model.

    Use this for non-Ollama GPU work (a training run, a diffusion job) so other
    sessions can see the VRAM is spoken for. ``pid`` is advisory. Reservations
    expire by TTL like claims, so a crashed session never leaves one stuck.

    COOPERATIVE: this gates vram-mcp's own ``warm()``, but vram-mcp cannot
    intercept an Ollama auto-load triggered by a direct /api/generate call
    from another process.
    """
    return await _in_thread(_reserve_impl, gb, owner, purpose, ttl_seconds, pid)


def _renew_impl(claim_id: str, ttl_seconds: Optional[int]) -> dict:
    try:
        renewed = _claims.renew(claim_id, ttl_seconds)
    except LEDGER_ERRORS as exc:
        return _ledger_refusal(RenewResult, "Renew", exc, claim_id=claim_id)
    ok = renewed["ok"]
    return _coordination_result(RenewResult, {
        **renewed, "claim_id": claim_id, "reason": None if ok else "claim_not_active",
        "summary": f"Renewed, expires {renewed['expires_at']}." if ok
                   else "No such claim (already expired or released?)."})


@mcp.tool()
async def renew(claim_id: str, ttl_seconds: Optional[int] = None) -> RenewResult:
    """Extend an existing claim's expiry before it lapses."""
    return await _in_thread(_renew_impl, claim_id, ttl_seconds)


def _release_impl(claim_id: str) -> dict:
    try:
        ok = _claims.release(claim_id)["ok"]
    except LEDGER_ERRORS as exc:
        return _ledger_refusal(ReleaseResult, "Release", exc, claim_id=claim_id)
    return _coordination_result(ReleaseResult, {
        "ok": ok, "claim_id": claim_id, "reason": None if ok else "claim_not_found",
        "summary": "Released." if ok else "No such claim."})


@mcp.tool()
async def release(claim_id: str) -> ReleaseResult:
    """Release a claim early, before its TTL would expire."""
    return await _in_thread(_release_impl, claim_id)


def _list_claims_impl(model: Optional[str]) -> dict:
    try:
        state = _claims.list_coordination(model)
    except LEDGER_ERRORS as exc:
        return _refused(f"List claims failed: {exc}", claims=[], operations=[])
    return {"ok": True, "outcome": "succeeded", **state,
            "summary": f"{len(state['claims'])} active claim(s), "
                       f"{len(state['operations'])} pending operation(s)."}


@mcp.tool()
async def list_claims(model: Optional[str] = None) -> ListClaimsResult:
    """See who's claiming what right now (all models, or one)."""
    return await _in_thread(_list_claims_impl, model)


# ── advice ───────────────────────────────────────────────────────────────────

def _advise_impl() -> dict:
    result = core.advise(_gpu_reading, _ollama)
    n = len(result["suggestions"])
    result["summary"] = (
        ("No VRAM issues detected." if result["known"] else "Telemetry is incomplete; health is unknown.")
        if n == 0 else f"{n} suggestion(s)."
    )
    return result


@mcp.tool()
async def advise() -> dict:
    """Suggest env/config changes to keep VRAM healthy (heuristics)."""
    return await _in_thread(_advise_impl)


# ── audit trail ──────────────────────────────────────────────────────────────

def _history_impl(model, type_, limit, since) -> dict:
    try:
        if not 1 <= limit <= 5000:
            raise ValueError("limit must be between 1 and 5000")
        if model is not None:       # or a process, by the label its events carry
            model = nonblank_text(model, "model")
        events = _audit.read_events(model=model, type=type_, limit=limit, since=since)
    except ValueError as exc:
        return _refused(str(exc))
    return {"events": events, "summary": f"{len(events)} event(s)."}


@mcp.tool()
async def history(model: str | None = None, type: str | None = None,
                  limit: int = 50, since: str | None = None) -> dict:
    """The VRAM audit trail, newest first: who ran unload/ensure_free/warm, and
    which models/processes appeared or disappeared (with a best-effort cause).
    Filter by ``model`` (or a process's ``target``), ``type``
    (action|disappeared|appeared), ``limit``, or an ISO ``since`` floor.
    Answers 'what happened to model X?'."""
    return await _in_thread(_history_impl, model, type, limit, since)


def _trend_impl(hours: float) -> dict:
    if not 0 < hours <= 876000:     # false for NaN too
        return _refused("hours must be positive, finite, and at most 876000")
    since = iso(utc_now() - timedelta(hours=hours))
    rows = _audit.read_events(type="sample", limit=None, since=since,
                              scope=gpu_scope(_GPU_INDEX), oldest_first=True)
    summary = _audit.summarize_samples(rows)
    if summary["count"] == 0:
        # Name every reason a window can be empty, not just the two knobs: a
        # status call with no GPU rows is never sampled either (see
        # _run_detection), which is the permanent state of a machine whose
        # GPU reading doesn't work — a user told to check the throttle and
        # VRAM_MCP_AUDIT would be chasing two causes that aren't theirs.
        text = (
            f"No VRAM samples in the last {hours}h. Samples are recorded only on "
            f"status calls that returned GPU readings, at most once per "
            f"{_SAMPLE_SECONDS:g}s (VRAM_MCP_SAMPLE_SECONDS). So: no status call "
            "in that window, sampling turned off by VRAM_MCP_AUDIT=0, or no "
            "usable GPU reading to record (NVML and nvidia-smi missing or failing)."
        )
    else:
        # "now unknown" rather than a stale number: latest_free_mb describes the
        # NEWEST sample, which may carry no reading at all.
        latest = summary["latest_free_mb"]
        now_text = "unknown" if latest is None else f"{latest} MB"
        text = (
            f"{summary['count']} sample(s) over {hours}h: free VRAM is "
            f"{summary['direction']} (min {summary['min_free_mb']} MB, "
            f"max {summary['max_free_mb']} MB, now {now_text}); "
            f"{summary['thrashing_samples']} sample(s) showed the driver "
            "paging VRAM."
        )
    # The summary above already covers EVERY row; only the raw rows are capped,
    # and the caller is told so rather than silently handed a subset.
    truncated = len(rows) > _TREND_SAMPLE_CAP
    if truncated:
        text += (
            f" Showing the {_TREND_SAMPLE_CAP} most recent raw samples of "
            f"{len(rows)} (the figures above cover all of them)."
        )
    return {**summary, "hours": hours, "samples": rows[-_TREND_SAMPLE_CAP:],
            "samples_truncated": truncated, "summary": text}


@mcp.tool()
async def trend(hours: float = 1.0) -> dict:
    """Free-VRAM trend over the last ``hours``, from the sampled audit log.

    Answers "was this a gradual erosion or a sudden spike?" — the question a
    point-in-time ``vram_status()`` cannot. Returns direction, min/max/latest
    free MB (``latest`` is ``null`` when the newest sample carries no reading),
    how many samples showed the driver paging VRAM, and the raw samples.

    ``samples`` holds at most the 200 most recent rows so a long window can't
    flood the caller's context; ``samples_truncated`` says whether older rows
    were dropped. Every summary figure is computed over the FULL window either
    way.
    """
    return await _in_thread(_trend_impl, hours)


def main() -> None:
    """Console entry point: run the MCP server over stdio."""
    if _paging is not None:
        _paging.start()
    try:
        mcp.run()
    finally:
        if _kokoro_loader is not None:
            _kokoro_loader.close()


if __name__ == "__main__":
    main()
