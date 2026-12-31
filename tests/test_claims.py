"""Tests for vram_mcp.claims — real temp-dir file I/O (atomicity is the point)."""

import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest

from _fakes import Clock, kill_owner, on_disk
from vram_mcp import _util, claims, core

# Shared test epoch: every test pins the clock here (in the past relative to
# wall time — which is exactly why write paths must honor now_fn, never the
# real clock, or wall-clock pruning would eat these fixtures).
_T0 = datetime(2026, 7, 13, 18, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)


def test_claim_creates_and_list_claims_returns_it(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    result = claims.claim("llama3.2", "project-a", "narration",
                          ttl_seconds=3600, path=path, now_fn=now_fn)
    assert "claim_id" in result
    assert result["expires_at"] == "2026-07-13T19:00:00Z"

    active = claims.list_claims(path=path, now_fn=now_fn)
    assert len(active) == 1
    assert active[0]["model"] == "llama3.2:latest"
    assert active[0]["owner"] == "project-a"
    assert active[0]["purpose"] == "narration"


def test_list_claims_filters_by_model(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    claims.claim("llama3.2", "a", "x", path=path, now_fn=now_fn)
    claims.claim("qwen3:8b", "b", "y", path=path, now_fn=now_fn)

    assert len(claims.list_claims(path=path, now_fn=now_fn)) == 2
    only_qwen = claims.list_coordination("qwen3:8b", path=path, now_fn=now_fn)["claims"]
    assert len(only_qwen) == 1
    assert only_qwen[0]["owner"] == "b"


def test_read_snapshot_keeps_expired_operations_and_writes_nothing(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    claims.claim("llama3.2", "a", "x", path=path, now_fn=clock)
    started = claims.begin_operation("qwen3:8b", "unload", path=path, now_fn=clock)
    kill_owner(started["operation_id"])   # the record stays; only its lock goes
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)
    before = path.read_bytes()

    active, operations = claims.read_snapshot(path=path, now_fn=clock)

    assert [c["model"] for c in active] == ["llama3.2:latest"]
    assert [o["model"] for o in operations] == ["qwen3:8b"]
    assert path.read_bytes() == before


def test_claim_expires_after_ttl(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    claims.claim("llama3.2", "a", "x", ttl_seconds=60, path=path, now_fn=now_fn)

    now_fn.tick(30)
    assert len(claims.list_claims(path=path, now_fn=now_fn)) == 1

    now_fn.tick(31)  # 61s total -> past the 60s ttl
    assert claims.list_claims(path=path, now_fn=now_fn) == []


def test_renew_extends_expiry_with_original_ttl(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    created = claims.claim("llama3.2", "a", "x", ttl_seconds=60, path=path, now_fn=now_fn)

    now_fn.tick(50)
    result = claims.renew(created["claim_id"], path=path, now_fn=now_fn)
    assert result["ok"] is True
    assert result["expires_at"] == "2026-07-13T18:01:50Z"  # now(18:00:50) + 60s

    now_fn.tick(55)  # 105s since creation, 55s since renew -> still active
    assert len(claims.list_claims(path=path, now_fn=now_fn)) == 1


def test_renew_with_new_ttl_overrides(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    created = claims.claim("llama3.2", "a", "x", ttl_seconds=60, path=path, now_fn=now_fn)
    result = claims.renew(created["claim_id"], ttl_seconds=7200, path=path, now_fn=now_fn)
    assert result["expires_at"] == "2026-07-13T20:00:00Z"


def test_renew_unknown_claim_id_returns_not_ok(tmp_path):
    path = tmp_path / "claims.json"
    assert claims.renew("nonexistent-id", path=path) == {"ok": False}


def test_release_removes_claim(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    created = claims.claim("llama3.2", "a", "x", path=path, now_fn=now_fn)
    assert claims.release(created["claim_id"], path=path) == {"ok": True}
    assert claims.list_claims(path=path, now_fn=now_fn) == []


def test_release_unknown_claim_id_returns_not_ok(tmp_path):
    path = tmp_path / "claims.json"
    assert claims.release("nonexistent", path=path) == {"ok": False}


def test_multiple_claims_same_model_independent(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    claims.claim("llama3.2", "session-a", "reason-a", path=path, now_fn=now_fn)
    claims.claim("llama3.2", "session-b", "reason-b", path=path, now_fn=now_fn)
    active = claims.list_coordination("llama3.2", path=path, now_fn=now_fn)["claims"]
    assert {c["owner"] for c in active} == {"session-a", "session-b"}


# --- _save retries os.replace on Windows sharing violations


def test_save_gives_up_after_retries_and_cleans_tmp(tmp_path, monkeypatch):
    path = tmp_path / "claims.json"

    def always_fails(src, dst):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(_util.os, "replace", always_fails)
    monkeypatch.setattr(_util, "_REPLACE_RETRY_SLEEP", 0)
    now_fn = Clock(_T0)
    with pytest.raises(PermissionError):
        claims.claim("llama3.2", "a", "x", path=path, now_fn=now_fn)
    assert not path.with_suffix(path.suffix + ".tmp").exists()


# --- FIX 3: malformed records are tolerated, not fatal


def test_malformed_records_are_skipped_not_fatal(tmp_path):
    path = tmp_path / "claims.json"
    good = {
        "claim_id": "good", "model": "llama3.2", "owner": "a", "purpose": "x",
        "claimed_at": "2026-07-13T18:00:00Z", "renewed_at": "2026-07-13T18:00:00Z",
        "ttl_seconds": 3600, "expires_at": "2026-07-13T19:00:00Z",
    }
    bad_missing_key = {"claim_id": "b1", "model": "m"}  # no expires_at
    bad_unparsable = {"claim_id": "b2", "expires_at": "not-a-date"}
    bad_naive_dt = {"claim_id": "b3", "expires_at": "2026-07-13T19:00:00"}  # no tz
    bad_not_a_dict = "garbage"
    path.write_text(json.dumps({"claims": [
        good, bad_missing_key, bad_unparsable, bad_naive_dt, bad_not_a_dict,
    ]}), encoding="utf-8")

    now_fn = Clock(_T0)
    active = claims.list_claims(path=path, now_fn=now_fn)  # must not raise
    assert [r["claim_id"] for r in active] == ["good"]

    # Writes also survive: malformed records get pruned, good one kept.
    claims.claim("qwen3:8b", "b", "y", path=path, now_fn=now_fn)
    ledger = on_disk(path)
    assert len(ledger["claims"]) == 2
    assert {r["model"] for r in ledger["claims"]} == {"llama3.2", "qwen3:8b"}


# --- corrupt/wrong-shape ledgers fail closed


@pytest.mark.parametrize("content", ["[]", "{}", "{{{not json", '{"claims": 42}'])
def test_corrupt_file_raises_without_quarantining_or_overwriting(tmp_path, content):
    path = tmp_path / "claims.json"
    corrupt_path = path.with_suffix(path.suffix + ".corrupt")
    path.write_text(content, encoding="utf-8")

    now_fn = Clock(_T0)
    with pytest.raises(ValueError):
        claims.list_claims(path=path, now_fn=now_fn)
    assert path.read_text(encoding="utf-8") == content
    assert not corrupt_path.exists()


def test_missing_file_is_not_treated_as_corrupt(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    assert claims.list_claims(path=path, now_fn=now_fn) == []
    assert not path.with_suffix(path.suffix + ".corrupt").exists()


# --- FIX 5: renew doesn't resurrect expired claims; writes prune the file


def test_renew_of_expired_claim_returns_not_ok(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    created = claims.claim("llama3.2", "a", "x", ttl_seconds=60,
                           path=path, now_fn=now_fn)
    now_fn.tick(61)  # past the TTL
    assert claims.renew(created["claim_id"], path=path, now_fn=now_fn) == {"ok": False}
    assert claims.list_claims(path=path, now_fn=now_fn) == []


def test_expired_records_are_pruned_by_next_write(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    claims.claim("old-model", "a", "x", ttl_seconds=60, path=path, now_fn=now_fn)
    now_fn.tick(61)  # first claim expires
    claims.claim("new-model", "b", "y", ttl_seconds=60, path=path, now_fn=now_fn)

    ledger = on_disk(path)
    assert len(ledger["claims"]) == 1  # expired record physically removed
    assert ledger["claims"][0]["model"] == "new-model:latest"


def test_renew_prunes_expired_records_but_keeps_renewed_one(tmp_path):
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    claims.claim("doomed", "a", "x", ttl_seconds=60, path=path, now_fn=now_fn)
    keeper = claims.claim("keeper", "b", "y", ttl_seconds=7200,
                          path=path, now_fn=now_fn)
    now_fn.tick(61)  # "doomed" expires, "keeper" still active
    result = claims.renew(keeper["claim_id"], path=path, now_fn=now_fn)
    assert result["ok"] is True

    ledger = on_disk(path)
    assert [r["model"] for r in ledger["claims"]] == ["keeper:latest"]


def test_release_prunes_with_injected_clock_sibling_survives(tmp_path):
    """release() must prune with now_fn, not the wall clock: the test epoch is
    in the past relative to real time, so wall-clock pruning would silently
    destroy the surviving sibling claim."""
    path = tmp_path / "claims.json"
    now_fn = Clock(_T0)
    keeper = claims.claim("llama3.2", "keeper", "still-working",
                          ttl_seconds=3600, path=path, now_fn=now_fn)
    goner = claims.claim("qwen3:8b", "goner", "done", path=path, now_fn=now_fn)

    assert claims.release(goner["claim_id"], path=path, now_fn=now_fn) == {"ok": True}

    survivors = claims.list_claims(path=path, now_fn=now_fn)
    assert [c["claim_id"] for c in survivors] == [keeper["claim_id"]]


# --- reservations: a claim on GB of VRAM rather than on a named model


def test_reserve_round_trip(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    r = claims.reserve(8.0, "trainer", "dpo run", 3600,
                       pid=1234, path=path, now_fn=lambda: now)
    assert r["claim_id"]
    (rec,) = claims.list_claims(path=path, now_fn=lambda: now)
    assert rec["kind"] == "reservation"
    assert rec["gb"] == 8.0
    assert rec["pid"] == 1234
    assert rec["model"] is None


@pytest.mark.parametrize("gb", [0, -8.0, "eight", None, float("inf"), float("-inf"),
                                float("nan"), True, 10 ** 1000])
def test_reserve_rejects_invalid_gb(tmp_path, gb):
    """A negative reservation would subtract from another session's total, so
    one session could silently cancel another's. Reject it at the boundary and
    never let the record reach the shared ledger."""
    path = tmp_path / "claims.json"
    now = _T1
    with pytest.raises(ValueError):
        claims.reserve(gb, "sneaky", "cancel yours", 3600,
                       path=path, now_fn=lambda: now)
    assert claims.list_claims(path=path, now_fn=lambda: now) == []


@pytest.mark.parametrize("gb, counted", [
    ("eight", None), (-8.0, None), (0, None), (True, None), (None, None), ("8", 8.0), (2, 2.0)])
def test_a_hand_edited_size_counts_only_if_it_could_be_reserved(tmp_path, gb, counted):
    """A negative one would cancel another session's reservation."""
    path = tmp_path / "claims.json"
    good = claims.reserve(1, "trainer", "dpo", path=path, now_fn=lambda: _T1)
    ledger = on_disk(path)
    ledger["claims"].append({**ledger["claims"][0], "claim_id": "edited", "gb": gb})
    path.write_text(json.dumps(ledger), encoding="utf-8")
    rows = claims.list_claims(path=path, now_fn=lambda: _T1)
    assert [(r["claim_id"], r["gb"]) for r in rows] == [(good["claim_id"], 1.0), ("edited", counted)]
    assert core.reserved_mb(rows) == 1024 * (1 + (counted or 0))


@pytest.mark.parametrize("model", ["a//b", 5, "", "llama3"])
def test_a_reservation_never_names_a_model(tmp_path, model):
    """One with an unusable name made every status call fail while a model was
    loaded. Its capacity still counts."""
    path = tmp_path / "claims.json"
    claims.reserve(8, "trainer", "dpo", path=path, now_fn=lambda: _T1)
    ledger = on_disk(path)
    ledger["claims"][0]["model"] = model
    path.write_text(json.dumps(ledger), encoding="utf-8")
    [row] = claims.list_claims(path=path, now_fn=lambda: _T1)
    assert (row["kind"], row["model"], row["gb"]) == ("reservation", None, 8.0)
    assert core.Snapshot([row], {}, {}).claims_for("llama3:latest") == []


@pytest.mark.parametrize("read", [
    claims.list_claims, lambda **kw: claims.read_snapshot(**kw)[0]])
def test_a_claim_renewed_while_the_ledger_is_read_stays_visible(tmp_path, monkeypatch, read):
    """The copy just read holds the old expiry. Compared with a later time, it
    would hide a claim that never lapsed, and its model could be evicted."""
    path, clock, load = tmp_path / "claims.json", Clock(_T1), claims._load
    claims.reserve(8, "trainer", "dpo", ttl_seconds=60, path=path, now_fn=clock)
    clock.tick(59)

    def slow(ledger):
        data = load(ledger)
        clock.tick(2)
        return data

    monkeypatch.setattr(claims, "_load", slow)
    assert [r["gb"] for r in read(path=path, now_fn=clock)] == [8.0]


def test_reservation_expires_by_ttl(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    claims.reserve(8.0, "trainer", "dpo", 60, path=path, now_fn=lambda: now)
    later = now + timedelta(seconds=61)
    assert claims.list_claims(path=path, now_fn=lambda: later) == []


def test_claim_records_are_tagged_model(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    claims.claim("llama3", "me", "chat", 3600, path=path, now_fn=lambda: now)
    (rec,) = claims.list_claims(path=path, now_fn=lambda: now)
    assert rec["kind"] == "model"


def test_list_claims_by_model_excludes_reservations(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    claims.claim("llama3", "me", "chat", 3600, path=path, now_fn=lambda: now)
    claims.reserve(8.0, "trainer", "dpo", 3600, path=path, now_fn=lambda: now)
    got = claims.list_coordination("llama3", path=path, now_fn=lambda: now)["claims"]
    assert len(got) == 1
    assert got[0]["kind"] == "model"


def test_legacy_record_without_kind_still_lists(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    expires = _util.iso(now + timedelta(hours=1))
    path.write_text(json.dumps({"claims": [
        {"claim_id": "old", "model": "llama3", "owner": "me",
         "purpose": "chat", "ttl_seconds": 3600, "expires_at": expires},
    ]}), encoding="utf-8")
    got = claims.list_coordination("llama3", path=path, now_fn=lambda: now)["claims"]
    assert len(got) == 1


def test_reservation_can_be_released(tmp_path):
    path = tmp_path / "claims.json"
    now = _T1
    r = claims.reserve(8.0, "trainer", "dpo", 3600, path=path, now_fn=lambda: now)
    assert claims.release(r["claim_id"], path=path, now_fn=lambda: now)["ok"]
    assert claims.list_claims(path=path, now_fn=lambda: now) == []


def test_model_claims_canonicalize_bare_names_and_registry_ports(tmp_path):
    now = lambda: _T0
    path = tmp_path / "claims.json"
    claims.claim("  llama3.2  ", "owner", "work", path=path, now_fn=now)
    claims.claim("localhost:5000/library/foo", "owner", "work", path=path, now_fn=now)
    assert [r["model"] for r in claims.list_claims(path=path, now_fn=now)] == [
        "llama3.2:latest", "localhost:5000/library/foo:latest",
    ]
    assert len(claims.list_coordination("llama3.2", path=path, now_fn=now)["claims"]) == 1
    assert len(claims.list_coordination("localhost:5000/library/foo", path=path, now_fn=now)["claims"]) == 1


@pytest.mark.parametrize("alias", ["llama3", "library/llama3:latest",
                                   "registry.ollama.ai/library/llama3",
                                   "https://registry.ollama.ai/library/llama3:latest"])
def test_official_model_aliases_share_one_protection_key(tmp_path, alias):
    path = tmp_path / "claims.json"
    claims.claim(alias, "owner", "purpose", path=path, now_fn=lambda: _T0)
    result = claims.begin_operation("REGISTRY.OLLAMA.AI/library/LLAMA3", "unload",
                                    path=path, now_fn=lambda: _T0)
    assert result["reason"] == "model_claimed"
    assert result["claims"][0]["model"] == "llama3:latest"


@pytest.mark.parametrize("model", ["model:", "library//model", "https://registry.ollama.ai/"])
def test_claim_rejects_malformed_model_alias(tmp_path, model):
    with pytest.raises(ValueError):
        claims.claim(model, "owner", "purpose", path=tmp_path / "claims.json", now_fn=lambda: _T0)


@pytest.mark.parametrize("model, owner, purpose", [
    ("", "owner", "purpose"), ("model", " ", "purpose"),
    ("model", "owner", "\t"),
])
def test_claim_rejects_blank_coordination_identity(tmp_path, model, owner, purpose):
    with pytest.raises(ValueError):
        claims.claim(model, owner, purpose, path=tmp_path / "claims.json", now_fn=lambda: _T0)


@pytest.mark.parametrize("ttl", [0, -1, float("inf"), float("nan"), 0.5, 10 ** 20])
def test_claim_and_reservation_reject_invalid_ttl(tmp_path, ttl):
    path = tmp_path / "claims.json"
    with pytest.raises(ValueError):
        claims.claim("model", "owner", "purpose", ttl, path=path, now_fn=lambda: _T0)
    with pytest.raises(ValueError):
        claims.reserve(1, "owner", "purpose", ttl, path=path, now_fn=lambda: _T0)


def test_renew_rejects_invalid_ttl_without_expiring_live_claim(tmp_path):
    path = tmp_path / "claims.json"
    created = claims.claim("model", "owner", "purpose", path=path, now_fn=lambda: _T0)
    with pytest.raises(ValueError):
        claims.renew(created["claim_id"], -1, path=path, now_fn=lambda: _T0)
    assert len(claims.list_claims(path=path, now_fn=lambda: _T0)) == 1


def test_begin_operation_refuses_claimed_model_and_returns_claim_detail(tmp_path):
    path = tmp_path / "claims.json"
    claims.claim("model", "owner", "purpose", path=path, now_fn=lambda: _T0)
    result = claims.begin_operation("model", "unload", path=path, now_fn=lambda: _T0)
    assert result["ok"] is False
    assert result["reason"] == "model_claimed"
    assert result["claims"][0]["model"] == "model:latest"


def test_malformed_active_claim_still_blocks_and_is_visible(tmp_path):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": [{
        "claim_id": "claim", "model": "model:latest", "owner": "owner",
        "purpose": "purpose", "claimed_at": "2026-07-13T18:00:00Z",
        "renewed_at": "2026-07-13T18:00:00Z", "ttl_seconds": 3600.0,
        "expires_at": "2026-07-13T19:00:00Z",
    }]}), encoding="utf-8")

    listed = claims.list_coordination(path=path, now_fn=lambda: _T0)
    assert listed["claims"][0]["claim_id"] == "claim"
    assert listed["claims"][0]["ttl_seconds"] is None
    refused = claims.begin_operation("model", "unload", path=path, now_fn=lambda: _T0)
    assert refused["reason"] == "model_claimed"
    assert refused["claims"][0]["claim_id"] == "claim"


def test_pending_operation_refuses_claim_and_same_model_force_operation(tmp_path):
    path = tmp_path / "claims.json"
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=lambda: _T0)
    with pytest.raises(ValueError, match="operation pending"):
        claims.claim("model", "owner", "purpose", path=path, now_fn=lambda: _T0)
    refused = claims.begin_operation("model", "unload", force=True, path=path, now_fn=lambda: _T0)
    assert refused["reason"] == "operation_pending"
    assert claims.finish_operation(started["operation_id"], path=path, now_fn=lambda: _T0)["ok"]


def test_live_operation_owner_prevents_expired_lease_from_admitting_race(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)
    refused = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    assert refused["reason"] == "operation_pending"
    claims.finish_operation(started["operation_id"], path=path, now_fn=clock)
    assert claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)["ok"]


def test_uncertain_operation_releases_owner_lock_but_renews_durable_grace(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    finished = claims.finish_operation(started["operation_id"], uncertain=True, path=path, now_fn=clock)
    assert finished["ok"] is True
    assert finished["retained"] is True
    assert finished["expires_at"] == "2026-07-13T18:02:00Z"
    refused = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    assert refused["reason"] == "operation_pending"
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)
    assert claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)["ok"]


@pytest.mark.parametrize("operation", ["bad", {"operation_id": "op"},
                                         {"operation_id": "op", "model": "model"}])
def test_malformed_existing_operation_is_discarded_without_losing_claims(tmp_path, operation):
    path = tmp_path / "claims.json"
    valid_claim = {
        "claim_id": "claim", "model": "model:latest", "owner": "owner",
        "purpose": "purpose", "claimed_at": "2026-07-13T18:00:00Z",
        "renewed_at": "2026-07-13T18:00:00Z", "ttl_seconds": 3600,
        "expires_at": "2026-07-13T19:00:00Z",
    }
    path.write_text(json.dumps({"claims": [valid_claim], "operations": [operation]}), encoding="utf-8")
    assert [r["claim_id"] for r in claims.list_claims(path=path, now_fn=lambda: _T0)] == ["claim"]
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=lambda: _T0)
    claims.finish_operation(started["operation_id"], path=path, now_fn=lambda: _T0)
    ledger = on_disk(path)
    assert ledger["operations"] == []
    assert [r["claim_id"] for r in ledger["claims"]] == ["claim"]


# A record written by a later version under the same protocol: identity and lease
# are readable, but its lifecycle, outcome and retry vocabulary are ones this
# version lacks.
_FOREIGN_OPERATION = {
    "operation_id": "future-op", "model": "model:latest", "kind": "unload",
    "scope": "gpu:index=0", "started_at": "2026-07-13T17:59:00Z",
    "expires_at": "2026-07-13T19:00:00Z",
    "lifecycle": "draining", "outcome": "partially_evicted",
    "reason": {"structured": "not a string"}, "retry_count": "three",
    "some_future_field": {"nested": 1},
}


def _ledger_with_foreign_operation(path):
    path.write_text(json.dumps({"claims": [], "operations": [_FOREIGN_OPERATION]}),
                    encoding="utf-8")
    return path


def test_foreign_operation_survives_a_load_mutate_save_cycle(tmp_path):
    """Erasing another version's in-flight lease is the one thing a shared
    ledger must never do: the writer is still holding that model."""
    path = _ledger_with_foreign_operation(tmp_path / "claims.json")
    started = claims.begin_operation("other:model", "unload", force=True,
                                     path=path, now_fn=lambda: _T0)
    claims.finish_operation(started["operation_id"], path=path, now_fn=lambda: _T0)
    recorded_ops = on_disk(path)["operations"]
    assert [r["operation_id"] for r in recorded_ops] == ["future-op"]
    assert recorded_ops[0] == _FOREIGN_OPERATION      # byte-for-byte, fields included


def test_an_operation_on_a_name_with_no_utf8_form_blocks_nothing(tmp_path):
    """A lone surrogate is legal JSON, but its model has no lock file, so such a
    record once made every ledger write raise after its lease lapsed."""
    p = tmp_path / "claims.json"
    p.write_text(json.dumps({"claims": [], "operations": [{
        "operation_id": "op", "model": "\ud800", "kind": "warm", "started_at": "2020-01-01T00:00:00Z",
        "expires_at": "2020-01-01T00:02:00Z"}]}), encoding="utf-8")
    assert claims.claim("m", "me", "why", path=p)["model"] == "m:latest"
    assert claims.list_coordination(path=p)["operations"] == []


def test_foreign_operation_still_blocks_its_model(tmp_path):
    path = _ledger_with_foreign_operation(tmp_path / "claims.json")
    refused = claims.begin_operation("model:latest", "unload", force=True,
                                     path=path, now_fn=lambda: _T0)
    assert refused["ok"] is False
    assert refused["reason"] == "operation_pending"
    # Refusing without naming the holder leaves a caller no way to recover.
    assert [op["operation_id"] for op in refused["operations"]] == ["future-op"]


def test_foreign_operation_is_reported_without_being_interpreted(tmp_path):
    """Identity, scope and lease are facts we can read; lifecycle and outcome
    are a vocabulary we do not have, so they are null rather than guessed."""
    path = _ledger_with_foreign_operation(tmp_path / "claims.json")
    (op,) = claims.list_coordination(path=path, now_fn=lambda: _T0)["operations"]
    assert op["lifecycle"] == "unrecognized"
    assert (op["operation_id"], op["model"], op["kind"], op["scope"]) == (
        "future-op", "model:latest", "unload", "gpu:index=0")
    assert op["expires_at"] == "2026-07-13T19:00:00Z"
    assert op["lease_expired"] is False
    assert (op["outcome"], op["reason"], op["retry_after"]) == (None, None, None)
    assert op["retry_count"] == 0


def test_foreign_operation_lease_still_expires(tmp_path):
    """Preserving a record is not exempting it: the lease rules are version
    independent, so a lapsed lease with no live owner is still reclaimed."""
    path = _ledger_with_foreign_operation(tmp_path / "claims.json")
    later = datetime(2026, 7, 13, 19, 0, 1, tzinfo=timezone.utc)
    assert claims.list_coordination(path=path, now_fn=lambda: later)["operations"] == []
    assert claims.begin_operation("model:latest", "unload", force=True,
                                  path=path, now_fn=lambda: later)["ok"] is True


@pytest.mark.parametrize("operation", [
    "bad",                                                    # not a record
    {"operation_id": "op"},                                   # no model or lease
    {"operation_id": "", "model": "m", "kind": "unload",      # no identity
     "started_at": "2026-07-13T17:59:00Z",
     "expires_at": "2026-07-13T19:00:00Z"},
    {"operation_id": "op", "model": "m", "kind": "unload",    # unreadable lease
     "started_at": "2026-07-13T17:59:00Z", "expires_at": "not-a-timestamp"},
])
def test_operation_without_identity_or_lease_is_still_discarded(tmp_path, operation):
    """Preserving the uninterpretable does not mean preserving the unusable:
    with no model or no expiry there is nothing left to honour."""
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": [], "operations": [operation]}),
                    encoding="utf-8")
    assert claims.list_coordination(path=path, now_fn=lambda: _T0)["operations"] == []


def test_warm_operations_serialize_capacity_admission_by_scope(tmp_path):
    path = tmp_path / "claims.json"
    claims.begin_operation("one", "warm", force=True, path=path, now_fn=lambda: _T0)
    refused = claims.begin_operation("two", "warm", force=True, path=path, now_fn=lambda: _T0)
    assert refused["reason"] == "capacity_pending"
    assert claims.begin_operation("two", "warm", force=True, path=path,
                                  now_fn=lambda: _T0, scope="gpu:index=1")["ok"]


@pytest.mark.parametrize("timeout, until", [
    (0.5, "2026-07-13T18:02:00Z"), (110, "2026-07-13T18:02:00Z"),
    (600, "2026-07-13T18:10:10Z"), (1799.5, "2026-07-13T18:30:10Z"),
])
def test_an_operation_lease_outlasts_its_request(tmp_path, timeout, until):
    path = tmp_path / "claims.json"
    started = claims.begin_operation("model", "warm", force=True, path=path,
                                     now_fn=lambda: _T0, request_timeout=timeout)
    assert started["expires_at"] == until
    view = claims.list_coordination(path=path, now_fn=lambda: _T0)["operations"][0]
    assert view["pending_until"] == until


def test_live_aged_warm_owner_still_blocks_same_scope_admission(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    claims.begin_operation("one", "warm", force=True, path=path, now_fn=clock)
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)
    refused = claims.begin_operation("two", "warm", force=True, path=path, now_fn=clock)
    assert refused["reason"] == "capacity_pending"


def test_reservation_waits_for_any_warm_admission_to_resolve(tmp_path):
    path = tmp_path / "claims.json"
    started = claims.begin_operation("model", "warm", force=True, path=path, now_fn=lambda: _T0)
    with pytest.raises(ValueError, match="warm admission pending"):
        claims.reserve(8, "owner", "purpose", path=path, now_fn=lambda: _T0)
    claims.finish_operation(started["operation_id"], path=path, now_fn=lambda: _T0)
    assert claims.reserve(8, "owner", "purpose", path=path, now_fn=lambda: _T0)["claim_id"]


def test_list_coordination_returns_filtered_claims_and_operations(tmp_path):
    path = tmp_path / "claims.json"
    claims.claim("Llama3", "owner", "generation", path=path, now_fn=lambda: _T0)
    claims.reserve(4, "trainer", "lora", path=path, now_fn=lambda: _T0)
    started = claims.begin_operation(
        "llama3:latest", "unload", force=True, scope="gpu:index=1",
        path=path, now_fn=lambda: _T0,
    )
    state = claims.list_coordination(path=path, now_fn=lambda: _T0)
    assert len(state["claims"]) == 2
    assert len(state["operations"]) == 1
    operation = state["operations"][0]
    assert operation["operation_id"] == started["operation_id"]
    assert operation["model"] == "llama3:latest"
    assert operation["scope"] == "gpu:index=1"
    assert operation["lifecycle"] == "in_flight"
    assert operation["outcome"] is None
    assert operation["retry_count"] == 0
    assert operation["retry_after"] is None

    filtered = claims.list_coordination("LLAMA3", path=path, now_fn=lambda: _T0)
    assert [entry["model"] for entry in filtered["claims"]] == ["llama3:latest"]
    assert [entry["model"] for entry in filtered["operations"]] == ["llama3:latest"]


def test_list_coordination_reports_unknown_until_refreshed_expiry(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    finished = claims.finish_operation(
        started["operation_id"], uncertain=True, reason="request_interrupted",
        path=path, now_fn=clock,
    )
    state = claims.list_coordination(path=path, now_fn=clock)
    [operation] = state["operations"]
    assert operation["lifecycle"] == "unknown"
    assert operation["owner_live"] is False
    assert operation["lease_expired"] is False
    assert operation["outcome"] == "unknown"
    assert operation["reason"] == "request_interrupted"
    assert operation["pending_until"] == finished["expires_at"]
    assert operation["retry_after"] == finished["expires_at"]

    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)
    assert claims.list_coordination(path=path, now_fn=clock)["operations"] == []


def test_list_coordination_defaults_missing_pending_boundary(tmp_path):
    path = tmp_path / "claims.json"
    expires = "2026-07-13T18:02:00Z"
    path.write_text(json.dumps({"claims": [], "operations": [{
        "operation_id": "op", "model": "model:latest", "kind": "unload",
        "started_at": "2026-07-13T18:00:00Z", "expires_at": expires,
    }]}), encoding="utf-8")

    [operation] = claims.list_coordination(path=path, now_fn=lambda: _T0)["operations"]
    assert operation["pending_until"] == expires


def test_retry_count_survives_expiry_and_list_pruning(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    first = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    claims.finish_operation(first["operation_id"], uncertain=True, path=path, now_fn=clock)
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)

    # A polling read may prune the old unknown record before the retry starts.
    assert claims.list_coordination(path=path, now_fn=clock)["operations"] == []
    second = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    assert second["ok"] is True
    ledger = on_disk(path)
    assert ledger["operations"][0]["retry_count"] == 1


# ── retry memory ─────────────────────────────────────────────────────────────

_WINDOW = claims._RETRY_MEMORY_SECONDS


def _abandon(path, clock, model="model"):
    """Leave an operation whose outcome is unknown, then let its lease lapse."""
    started = claims.begin_operation(model, "unload", force=True, path=path, now_fn=clock)
    claims.finish_operation(started["operation_id"], uncertain=True, path=path, now_fn=clock)
    clock.tick(claims._OPERATION_LEASE_SECONDS + 1)


def _retry_memory_on_disk(path):
    return on_disk(path)["operation_retry_counts"]


def _next_retry_count(path, clock, model="model"):
    started = claims.begin_operation(model, "unload", force=True, path=path, now_fn=clock)
    claims.finish_operation(started["operation_id"], path=path, now_fn=clock)
    return started["retry_count"]


def test_a_reading_list_persists_the_abandonment_it_notices(tmp_path):
    """Pruning only retry memory is still a change; a poll must not redo it
    in memory forever without writing it down."""
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    _abandon(path, clock)
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path) == {"model:latest": {
        "count": 1, "expires_at": _util.iso(clock.now + timedelta(seconds=_WINDOW))}}


def test_an_abandonment_is_forgotten_once_its_window_passes(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    _abandon(path, clock)
    claims.list_coordination(path=path, now_fn=clock)
    clock.tick(_WINDOW)
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path) == {}
    assert _next_retry_count(path, clock) == 0


def test_an_abandonment_is_remembered_until_its_window_passes(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    _abandon(path, clock)
    claims.list_coordination(path=path, now_fn=clock)
    clock.tick(_WINDOW - 1)
    assert _next_retry_count(path, clock) == 1


def test_the_window_dates_from_when_abandonment_is_noticed(tmp_path):
    """An owner may stay live long past its nominal lease. Dating the memory
    from that lease would forget an abandonment the moment it happened."""
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    clock.tick(2 * _WINDOW)
    # The owner dies without finishing: its OS lock goes, its record stays.
    kill_owner(started["operation_id"])
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path) == {"model:latest": {
        "count": 1, "expires_at": _util.iso(clock.now + timedelta(seconds=_WINDOW))}}


def test_each_abandonment_continues_the_run_and_restarts_its_window(tmp_path):
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    _abandon(path, clock)
    claims.list_coordination(path=path, now_fn=clock)
    clock.tick(_WINDOW - 3600)
    _abandon(path, clock)
    claims.list_coordination(path=path, now_fn=clock)
    clock.tick(_WINDOW - 3600)
    assert _next_retry_count(path, clock) == 2


def test_an_attempt_that_outlives_its_run_starts_a_new_one(tmp_path):
    """The attempt inherited count 1, but its run was forgotten while it was
    still live. Counting from its copy would revive that run as 2."""
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    _abandon(path, clock)
    started = claims.begin_operation("model", "unload", force=True, path=path, now_fn=clock)
    assert started["retry_count"] == 1
    clock.tick(_WINDOW + 1)
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path) == {}
    kill_owner(started["operation_id"])
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path)["model:latest"]["count"] == 1


@pytest.mark.parametrize("kind, refused_call", [
    ("unload", lambda path: claims.claim("model", "a", "p", path=path, now_fn=lambda: _T0)),
    ("warm", lambda path: claims.reserve(4, "a", "p", path=path, now_fn=lambda: _T0)),
])
def test_a_refusal_still_reports_a_displaced_lock(tmp_path, monkeypatch, kind, refused_call):
    """Pruning can write before the refusal, so the lock's exit check must
    still run; an ordinary refusal must not stand in for displacement."""
    path = tmp_path / "claims.json"
    claims.begin_operation("model", kind, force=True, path=path, now_fn=lambda: _T0)
    answers = iter([True, False])           # governs on entry, displaced by exit
    monkeypatch.setattr(_util, "_governs", lambda fd, lock_path: next(answers))
    with pytest.raises(_util.LockDisplacedError):
        refused_call(path)


def test_a_refusal_records_the_abandonment_it_noticed(tmp_path):
    """Otherwise every refusal re-notices it and slides its window forward,
    and a model that is only ever refused remembers it indefinitely."""
    path = tmp_path / "claims.json"
    clock = Clock(_T0)
    claims.claim("model", "a", "p", ttl_seconds=10 * _WINDOW, path=path, now_fn=clock)
    _abandon(path, clock)       # forced past the claim, then abandoned
    noticed_at = clock.now
    for _ in range(2):
        refused = claims.begin_operation("model", "unload", path=path, now_fn=clock)
        assert refused["reason"] == "model_claimed"
        assert _retry_memory_on_disk(path) == {"model:latest": {
            "count": 1, "expires_at": _util.iso(noticed_at + timedelta(seconds=_WINDOW))}}
        clock.tick(3600)


def test_bare_counts_from_earlier_builds_are_honoured_and_given_a_lifetime(tmp_path):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": [], "operations": [],
                                "operation_retry_counts": {"model:latest": 2}}),
                    encoding="utf-8")
    clock = Clock(_T0)
    claims.list_coordination(path=path, now_fn=clock)
    assert _retry_memory_on_disk(path) == {"model:latest": {
        "count": 2, "expires_at": _util.iso(_T0 + timedelta(seconds=_WINDOW))}}
    assert _next_retry_count(path, clock) == 2


@pytest.mark.parametrize("entry", [
    "two", True, -1, None,
    {"count": -1, "expires_at": "2026-07-14T18:00:00Z"},
    {"count": True, "expires_at": "2026-07-14T18:00:00Z"},
    {"count": 2, "expires_at": "not a time"},
    {"count": 2, "expires_at": None},
    {"count": 2, "expires_at": 1789000000},
    {"count": 2},
])
def test_an_unreadable_retry_entry_is_dropped_rather_than_guessed(tmp_path, entry):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": [], "operations": [],
                                "operation_retry_counts": {"model:latest": entry}}),
                    encoding="utf-8")
    assert _next_retry_count(path, Clock(_T0)) == 0
    assert _retry_memory_on_disk(path) == {}


def test_a_non_string_expiry_reads_as_lapsed_instead_of_breaking_the_ledger(tmp_path):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"claims": [{"claim_id": "c", "model": "model:latest",
                                            "expires_at": None}],
                                "operations": [{**_FOREIGN_OPERATION, "expires_at": None}]}),
                    encoding="utf-8")
    assert claims.list_coordination(path=path, now_fn=lambda: _T0) == {
        "claims": [], "operations": []}


# ── protocol marker ──────────────────────────────────────────────────────────

def test_every_write_records_the_protocol_it_was_made_under(tmp_path):
    path = tmp_path / "claims.json"
    claims.claim("model", "a", "p", path=path, now_fn=lambda: _T0)
    assert on_disk(path)["protocol"] == claims._PROTOCOL


def test_upgrading_marks_an_unmarked_ledger_without_losing_protection(tmp_path):
    """Ledgers written before the marker existed carry none; the first write
    by a marking client must keep every promise already in them."""
    path = tmp_path / "claims.json"
    claims.claim("held", "a", "p", path=path, now_fn=lambda: _T0)
    claims.reserve(4, "a", "p", path=path, now_fn=lambda: _T0)
    pending = claims.begin_operation("busy", "unload", force=True,
                                     path=path, now_fn=lambda: _T0)
    claims.finish_operation(pending["operation_id"], uncertain=True,
                            path=path, now_fn=lambda: _T0)
    unmarked = on_disk(path)
    del unmarked["protocol"]
    unmarked["operation_retry_counts"] = {
        "elsewhere:latest": {"count": 2, "expires_at": "2026-07-14T18:00:00Z"}}
    unmarked["field_from_a_later_build"] = {"kept": True}
    path.write_text(json.dumps(unmarked), encoding="utf-8")

    added = claims.claim("other", "b", "p", path=path, now_fn=lambda: _T0)

    ledger = on_disk(path)
    assert ledger.pop("protocol") == 1
    ledger["claims"] = [r for r in ledger["claims"] if r["claim_id"] != added["claim_id"]]
    assert ledger == unmarked


_NEWER = claims._PROTOCOL + 1


@pytest.mark.parametrize("ledger", [
    {"protocol": _NEWER, "claims": [], "operations": []},
    # A newer protocol may reshape the ledger; it is still diagnosed as newer.
    {"protocol": _NEWER, "records": {}},
])
def test_a_newer_protocol_is_refused_by_every_reader_and_writer(tmp_path, ledger):
    """Its records may carry obligations this version cannot see, so neither
    reporting nor changing them is safe — and the file is left exactly as found."""
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    before = path.read_bytes()
    for call in (
        lambda: claims.claim("model", "a", "p", path=path, now_fn=lambda: _T0),
        lambda: claims.reserve(4, "a", "p", path=path, now_fn=lambda: _T0),
        lambda: claims.renew("claim", path=path, now_fn=lambda: _T0),
        lambda: claims.release("claim", path=path, now_fn=lambda: _T0),
        lambda: claims.begin_operation("model", "unload", path=path, now_fn=lambda: _T0),
        lambda: claims.finish_operation("operation", path=path, now_fn=lambda: _T0),
        lambda: claims.list_coordination(path=path, now_fn=lambda: _T0),
        lambda: claims.list_claims(path=path, now_fn=lambda: _T0),
    ):
        with pytest.raises(ValueError, match=f"protocol {_NEWER}"):
            call()
    assert path.read_bytes() == before


@pytest.mark.parametrize("marker", [0, -1, True, 1.0, "1", None])
def test_an_unreadable_protocol_marker_is_refused(tmp_path, marker):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps({"protocol": marker, "claims": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid protocol"):
        claims.list_claims(path=path, now_fn=lambda: _T0)


def test_a_displaced_ledger_lock_does_not_strand_the_operation_owner(tmp_path, monkeypatch):
    """Displacement is only discovered on the ledger lock's exit, after the
    owner lock is taken. The caller never learns an operation_id to finish
    with, so the owner must be released then, not left blocking the model."""
    path = tmp_path / "claims.json"
    answers = iter([True, False])           # governs on entry, displaced by exit
    monkeypatch.setattr(_util, "_governs", lambda fd, lock_path: next(answers))
    owners_before = dict(claims._OPERATION_LOCKS)
    with pytest.raises(_util.LockDisplacedError):
        claims.begin_operation("model", "unload", force=True, path=path, now_fn=lambda: _T0)
    assert claims._OPERATION_LOCKS == owners_before
    fd = _util.try_lock(claims._operation_lock_path(path, "model:latest"))
    assert fd is not None
    _util.unlock(fd)


# ── concurrent writers ───────────────────────────────────────────────────────

_WRITER = (
    "import sys, time\nfrom pathlib import Path\nfrom vram_mcp import claims\n"
    "path, owner, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])\n"
    "(path.parent / f'{owner}.ready').touch()\n"
    "deadline = time.monotonic() + 30\n"
    "while not (path.parent / 'go').exists():\n"
    "    if time.monotonic() > deadline:\n"
    "        sys.exit('never released')\n"
    "    time.sleep(0.001)\n"
    "for i in range(count):\n"
    "    claims.claim(f'model-{i}', owner, 'concurrency', path=path)\n"
)


def _await(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "writers never became ready"
        time.sleep(0.01)


def test_concurrent_writers_lose_no_update(tmp_path):
    """Each claim is a read-modify-write of the whole file; without exclusion
    two writers that read the same version silently drop one another's record."""
    path = tmp_path / "claims.json"
    owners, per_writer = [f"w{n}" for n in range(4)], 25
    procs = []
    try:
        for owner in owners:
            with open(tmp_path / f"{owner}.err", "w") as err:
                procs.append(subprocess.Popen(
                    [sys.executable, "-c", _WRITER, str(path), owner, str(per_writer)],
                    stderr=err))
        # Release every writer at once: interpreter start-up would otherwise
        # stagger them enough that they barely overlap.
        _await(lambda: all((tmp_path / f"{o}.ready").exists() for o in owners))
        (tmp_path / "go").touch()
        for owner, proc in zip(owners, procs):
            assert proc.wait(timeout=60) == 0, (tmp_path / f"{owner}.err").read_text()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    recorded = on_disk(path)["claims"]
    assert len({r["claim_id"] for r in recorded}) == len(recorded) == len(owners) * per_writer
    assert {(r["owner"], r["model"]) for r in recorded} == {
        (owner, f"model-{i}:latest") for owner in owners for i in range(per_writer)}


def test_a_lock_error_other_than_contention_closes_the_file(tmp_path, monkeypatch):
    opened, closed = [], []
    real_close = _util.os.close

    def failing(fd):
        opened.append(fd)
        raise OSError("no locks available")

    monkeypatch.setattr(_util, "_try_lock", failing)
    monkeypatch.setattr(_util.os, "close", lambda fd: closed.append(fd) or real_close(fd))
    with pytest.raises(OSError, match="no locks available"):
        _util.try_lock(tmp_path / "claims.json.lock")
    assert opened and opened == closed
