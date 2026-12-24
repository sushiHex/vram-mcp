"""Append-only, cause-attributed VRAM audit log + disappearance detector.

One typed ``events.jsonl`` plus scoped holder baselines in ``last_seen.json``.
Bounded (``cap`` events, pruned on append), crash-safe (atomic writes + the
shared file lock). The audit MUST NEVER break a tool call: every write is
best-effort. Pure w.r.t. time (``now_fn`` injected) and paths (injected in
tests).
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import get_args

from ._util import (
    STATE_DIR, append_jsonl_capped, iso, iter_jsonl_newest_first, load_json, locked, parse_iso,
    save_json_atomic, utc_now as _default_now,
)
from .models import canonical_model
from .schemas import Outcome
from .validation import is_finite_number

DEFAULT_EVENTS_PATH = STATE_DIR / "events.jsonl"
DEFAULT_LAST_SEEN_PATH = STATE_DIR / "last_seen.json"
DEFAULT_SAMPLE_PATH = STATE_DIR / "last_sample.json"
DEFAULT_EVENT_CAP = 5000
SAMPLE_INTERVAL_SECONDS = 60.0

_RECENT_ACTION_SECONDS = 10.0
_HOLDER_KINDS = frozenset({"ollama", "process"})
_ACTION_OUTCOMES = frozenset(get_args(Outcome))


def _canonical_target(target, kind: str):
    if kind != "ollama":
        return target
    try:
        return canonical_model(target)
    except (TypeError, ValueError):
        return target


def _normalized_outcome(outcome: str) -> str:
    # ``ok`` was written by releases before action outcomes were standardized.
    if outcome == "ok":
        return "succeeded"
    return outcome if outcome in _ACTION_OUTCOMES else "unknown"


_CORE_KEYS = frozenset({"ts", "type", "kind", "target", "action", "actor", "force",
                        "outcome", "detail", "scope"})
_TOKEN = re.compile(r"[A-Za-z0-9_.:+-]{1,64}")


def _is_audit_value(value) -> bool:
    if value is None or isinstance(value, bool) or is_finite_number(value):
        return True
    if isinstance(value, str):
        return _TOKEN.fullmatch(value) is not None
    if isinstance(value, list):
        return all(isinstance(v, str) and _TOKEN.fullmatch(v) for v in value)
    return False


def _append_events(path: Path, events: list[dict], cap: int) -> None:
    """Every writer of the log goes through its lock here, and takes it while
    holding no other."""
    with locked(path):
        for event in events:
            append_jsonl_capped(path, event, cap)


def log_action(*, action: str, target: str, kind: str, actor: str = "unknown",
               force: bool = False, outcome: str = "succeeded", detail: str = "",
               scope: str | None = None, fields: dict | None = None,
               now_fn=_default_now, path: Path = DEFAULT_EVENTS_PATH,
               cap: int = DEFAULT_EVENT_CAP) -> None:
    """Append one ``type="action"`` event. Best-effort — never raises.

    ``fields`` adds structured readings: numbers, flags, and short tokens
    (categories, class names, timestamps) or lists of them. Anything else is
    dropped, as is any field named like a core key, so a producer cannot write
    free text, a path or a prompt into the log through them.
    """
    try:
        event = {key: value for key, value in (fields or {}).items()
                 if key not in _CORE_KEYS and _is_audit_value(value)}
        event.update({"ts": iso(now_fn()), "type": "action", "kind": kind,
                      "target": _canonical_target(target, kind),
                      "action": action, "actor": actor, "force": force,
                      "outcome": _normalized_outcome(outcome), "detail": detail})
        if scope is not None:
            event["scope"] = scope
        _append_events(path, [event], cap)
    except Exception:
        pass  # the audit may never break a tool call


def read_events(*, model: str | None = None, type: str | None = None,
                limit: int | None = 50, since: str | None = None,
                scope: str | None = None, oldest_first: bool = False,
                path: Path = DEFAULT_EVENTS_PATH) -> list[dict]:
    """Recent events, newest-first unless ``oldest_first``, optionally
    filtered by their fields. ``limit=None`` returns every match.

    The log is walked newest-first and parsed lazily, so a small ``limit``
    decodes only as far back as its matches reach."""
    canonical = _canonical_target(model, "ollama") if model is not None else None

    def wanted(r) -> bool:
        return ((model is None
                 or (_canonical_target(r.get("target"), r.get("kind")) == canonical
                     if r.get("kind") == "ollama" else r.get("target") == model))
                and (type is None or r.get("type") == type)
                and (since is None or r.get("ts", "") >= since)  # ISO-Z sorts lexically
                and (scope is None or r.get("scope") == scope))

    rows = list(islice(filter(wanted, iter_jsonl_newest_first(path)), limit))
    if oldest_first:
        rows.reverse()
    return rows


def model_holders(loaded: list[dict]) -> list[dict]:
    """Every loaded Ollama model, as a holder worth tracking."""
    return [{"key": f"ollama:{m['name']}", "target": m["name"], "kind": "ollama",
             "size_mb": m["size_vram_mb"]} for m in loaded]


def process_holders(process_table: list[dict], threshold_mb: int) -> list[dict]:
    """Non-Ollama processes holding >= ``threshold_mb`` dedicated VRAM (size is
    the filter, not names)."""
    holders = []
    for p in process_table:
        size = p.get("size_mb")
        if size is not None and size >= threshold_mb:
            # Never the command line: it can carry credentials, and this label
            # is persisted and returned by history().
            label = f"{p['name']} (pid {p['pid']})" if p.get("name") else f"pid {p['pid']}"
            holders.append({"key": f"process:{p['pid']}", "target": label,
                            "kind": "process", "size_mb": size})
    return holders


def _recent_action_for(target: str, now: datetime, log_path: Path, scope: str):
    """The most recent unload/ensure_free action on ``target`` within the
    attribution window, else None. ``read_events`` is newest-first. An action
    against another Ollama endpoint cannot explain this ``scope``."""
    floor = now.timestamp() - _RECENT_ACTION_SECONDS
    for e in read_events(model=target, type="action", limit=None, scope=scope, path=log_path):
        if e.get("action") not in ("unload", "ensure_free"):
            continue
        if _normalized_outcome(e.get("outcome")) != "succeeded":
            continue
        try:
            when = parse_iso(e.get("ts")).timestamp()
        except ValueError:
            continue
        if floor <= when <= now.timestamp():
            return e
    return None


def _holder_event(type_: str, holder: dict, now: datetime, scope: str, **fields) -> dict:
    return {"ts": iso(now), "type": type_, "kind": holder["kind"],
            "target": holder["target"], "size_mb": holder.get("size_mb"), **fields,
            "scope": scope}


def _disappeared_event(holder: dict, now: datetime, log_path: Path, scope: str) -> dict:
    if holder["kind"] != "ollama":
        return _holder_event(
            "disappeared", holder, now, scope, cause="unattributed",
            detail="process exited or was killed; vram-mcp cannot observe the cause.")
    action = _recent_action_for(holder["target"], now, log_path, scope)
    if action is None:
        return _holder_event(
            "disappeared", holder, now, scope, cause="external",
            detail="no vram-mcp action recorded — Ollama idle-expiry, "
                   "memory-pressure eviction, or an external unload.")
    actor = action.get("actor", "unknown")
    return _holder_event("disappeared", holder, now, scope, cause="self_action",
                         actor=actor, detail=f"removed by {actor} via {action.get('action')}")


def _is_baseline(doc) -> bool:
    return isinstance(doc, dict) and isinstance(doc.get("holders"), dict)


def _scope_slot(state: dict, scope: str) -> dict:
    """Return ``state['scopes'][scope]``, replacing either level with an empty
    dict when it is missing or not a dict."""
    scopes = state.get("scopes")
    if not isinstance(scopes, dict):
        scopes = state["scopes"] = {}
    slot = scopes.get(scope)
    if not isinstance(slot, dict):
        slot = scopes[scope] = {}
    return slot


def _normalize_holder(holder: dict) -> dict:
    normalized = dict(holder)
    kind = normalized.get("kind")
    target = _canonical_target(normalized.get("target"), kind)
    normalized["target"] = target
    if kind == "ollama":
        normalized["key"] = f"ollama:{target}"
    return normalized


def _normalize_holder_map(holders) -> dict:
    """Valid holders keyed by identity; anything else is dropped."""
    normalized = {}
    for holder in holders:
        if not isinstance(holder, dict) or holder.get("kind") not in _HOLDER_KINDS:
            continue
        item = _normalize_holder(holder)
        key = item.get("key")
        if key:
            normalized[key] = item
    return normalized


def detect_and_log(current_holders: list[dict], *, kind: str, scope: str, observed_at: str,
                   last_seen_path: Path = DEFAULT_LAST_SEEN_PATH,
                   log_path: Path = DEFAULT_EVENTS_PATH, now_fn=_default_now,
                   cap: int = DEFAULT_EVENT_CAP) -> list[dict]:
    """Diff one successful reading of ``kind`` holders against the last-seen
    baseline of its ``scope``, and replace that kind's part of the baseline.

    A reading older than the baseline is ignored. Returns emitted events and
    never raises out to the caller.
    """
    emitted: list[dict] = []
    try:
        with locked(last_seen_path):
            now = now_fn()
            source_time = parse_iso(observed_at)
            state = load_json(last_seen_path, lambda: {"holders": {}}, _is_baseline)
            domain = _scope_slot(state, scope)
            if not _is_baseline(domain):
                domain.clear()
                domain.update(holders={}, observed_at={}, initialized_kinds=[])
            times = domain.get("observed_at")
            if not isinstance(times, dict):
                times = {}
            try:
                last = parse_iso(times.get(kind))
                if source_time < last.replace(tzinfo=last.tzinfo or timezone.utc):
                    return []
            except (TypeError, ValueError):
                pass    # no usable time to compare with
            initialized = domain.get("initialized_kinds")
            if not isinstance(initialized, list):
                # A baseline without this field recorded both kinds.
                initialized = _HOLDER_KINDS

            stored = _normalize_holder_map(domain["holders"].values())
            old = {key: h for key, h in stored.items() if h["kind"] == kind}
            new = _normalize_holder_map(current_holders)
            emitted += [_disappeared_event(h, now, log_path, scope)
                        for key, h in old.items() if key not in new]
            # A kind's first reading has nothing to compare with: it sets the
            # baseline without reporting every holder as newly appeared.
            if kind in initialized:
                emitted += [_holder_event("appeared", h, now, scope, detail="now holding VRAM")
                            for key, h in new.items() if key not in old]

            # Baseline is saved BEFORE we release the last_seen lock, so a
            # concurrent session already sees the holder gone and won't re-log it.
            domain["holders"] = {
                **{key: h for key, h in stored.items() if h["kind"] != kind}, **new}
            # Source precision, so near-concurrent reads order correctly.
            domain["observed_at"] = {**times, kind: iso(source_time, "microseconds")}
            domain["initialized_kinds"] = sorted(_HOLDER_KINDS & {*initialized, kind})
            save_json_atomic(last_seen_path, state)
        if emitted:     # outside the last_seen lock, so the two never nest
            _append_events(log_path, emitted, cap)
    except Exception:
        pass
    return emitted


def maybe_log_sample(sample: dict, *, interval_seconds: float = SAMPLE_INTERVAL_SECONDS,
                     state_path: Path = DEFAULT_SAMPLE_PATH,
                     log_path: Path = DEFAULT_EVENTS_PATH,
                     now_fn=_default_now, cap: int = DEFAULT_EVENT_CAP) -> bool:
    """Append one ``type="sample"`` event, at most once per ``interval_seconds``
    for each scope (the sample's own ``scope`` key) across all sessions.

    The throttle matters: ``events.jsonl`` is capped, and an unthrottled sample
    on every status call would evict the action/disappearance events that carry
    the real diagnostic value. The last-sample timestamp lives in its own small
    state file under the shared lock, so concurrent sessions agree on the rate
    independently for each GPU scope.

    Returns True if a sample was written. Best-effort — never raises.
    """
    try:
        now = now_fn()
        with locked(state_path):
            state = load_json(state_path, lambda: {},
                              lambda d: isinstance(d, dict))
            sample_state = _scope_slot(state, sample["scope"])
            last = sample_state.get("ts")
            if last:
                try:
                    elapsed = (now - parse_iso(last)).total_seconds()
                    if elapsed < interval_seconds:
                        return False
                except (ValueError, TypeError):
                    pass  # unparsable timestamp -> treat as never sampled
            sample_state["ts"] = iso(now)
            save_json_atomic(state_path, state)
        _append_events(log_path, [{**sample, "ts": iso(now), "type": "sample"}], cap)
    except Exception:
        return False
    return True


def summarize_samples(rows: list[dict]) -> dict:
    """Reduce ``type="sample"`` events to a trend. Pure — no IO.

    ``direction`` compares the mean of the first third against the last third,
    which is robust to a single spike in a way that first-vs-last is not. Rows
    are expected oldest-first.

    ``latest_free_mb`` describes the NEWEST row, not the newest row that
    happened to carry a number: callers render it as "now N MB", and a stale
    value presented as the current one is a lie, where ``None`` ("unknown") is
    merely a gap.
    """
    def free_mb(row):
        value = row.get("free_mb") if isinstance(row, dict) else None
        return value if isinstance(value, int) else None

    values = [v for r in rows if (v := free_mb(r)) is not None]
    thrashing = sum(1 for r in rows
                    if isinstance(r, dict) and r.get("state") == "thrashing")
    latest = free_mb(rows[-1]) if rows else None
    if not values:
        return {"count": len(rows), "direction": "unknown",
                "min_free_mb": None, "max_free_mb": None,
                "latest_free_mb": None, "thrashing_samples": thrashing}

    third = max(1, len(values) // 3)
    head = sum(values[:third]) / third
    tail = sum(values[-third:]) / third
    delta = tail - head
    # 10% of the starting level, floored at 128 MB, so ordinary jitter on a
    # quiet GPU doesn't read as a trend.
    threshold = max(128.0, abs(head) * 0.10)
    if delta <= -threshold:
        direction = "falling"
    elif delta >= threshold:
        direction = "rising"
    else:
        direction = "flat"

    return {
        "count": len(rows),
        "direction": direction,
        "min_free_mb": min(values),
        "max_free_mb": max(values),
        "latest_free_mb": latest,
        "thrashing_samples": thrashing,
    }
