"""Tests for vram_mcp.audit — event log + diff detector, real tmp_path files."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from _fakes import Clock, on_disk
from vram_mcp import audit
from vram_mcp._util import iso

_T0 = datetime(2026, 7, 16, 18, 0, 0, tzinfo=timezone.utc)


def test_log_action_writes_typed_event(tmp_path):
    p = tmp_path / "events.jsonl"
    audit.log_action(action="unload", target="qwen3:8b", kind="ollama",
                     actor="retro-repo", force=True, outcome="ok",
                     detail="unloaded", now_fn=Clock(_T0), path=p)
    events = audit.read_events(path=p)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "action" and e["action"] == "unload"
    assert e["target"] == "qwen3:8b" and e["actor"] == "retro-repo"
    assert e["outcome"] == "succeeded"  # legacy input is normalized on write
    assert e["force"] is True and e["ts"] == "2026-07-16T18:00:00Z"


def test_read_events_newest_first_and_limit(tmp_path):
    p = tmp_path / "events.jsonl"
    clk = Clock(_T0)
    for name in ["a", "b", "c"]:
        audit.log_action(action="warm", target=name, kind="ollama",
                         now_fn=clk, path=p)
        clk.tick(1)
    got = audit.read_events(limit=2, path=p)
    assert [e["target"] for e in got] == ["c:latest", "b:latest"]
    # Oldest-first keeps the SAME newest rows, just in time order.
    got = audit.read_events(limit=2, oldest_first=True, path=p)
    assert [e["target"] for e in got] == ["b:latest", "c:latest"]
    got = audit.read_events(limit=None, oldest_first=True, path=p)
    assert [e["target"] for e in got] == ["a:latest", "b:latest", "c:latest"]
    assert len(audit.read_events(limit=None, path=p)) == 3


def test_read_events_decodes_only_as_far_back_as_the_limit_needs(tmp_path, monkeypatch):
    p = tmp_path / "events.jsonl"
    p.write_text("".join(json.dumps({"type": "action", "target": f"m{i}"}) + "\n"
                         for i in range(100)), encoding="utf-8")
    decoded = []
    real_loads = json.loads
    monkeypatch.setattr(json, "loads", lambda s: decoded.append(s) or real_loads(s))
    assert [e["target"] for e in audit.read_events(limit=2, path=p)] == ["m99", "m98"]
    assert len(decoded) == 2


def test_read_events_filter_by_model_and_type(tmp_path):
    p = tmp_path / "events.jsonl"
    clk = Clock(_T0)
    audit.log_action(action="unload", target="qwen3:8b", kind="ollama", now_fn=clk, path=p)
    audit.log_action(action="warm", target="llama3.2", kind="ollama", now_fn=clk, path=p)
    assert [e["target"] for e in audit.read_events(model="qwen3:8b", path=p)] == ["qwen3:8b"]
    assert [e["action"] for e in audit.read_events(type="action", path=p)]  # all are actions


def test_read_events_model_filter_matches_legacy_bare_ollama_name(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text(
        '{"ts":"2026-07-16T18:00:00Z","type":"action","kind":"ollama",'
        '"target":"llama3.2","action":"unload","outcome":"ok"}\n',
        encoding="utf-8",
    )
    got = audit.read_events(model="llama3.2:latest", path=p)
    assert [event["target"] for event in got] == ["llama3.2"]


def test_read_events_since_floor(tmp_path):
    p = tmp_path / "events.jsonl"
    clk = Clock(_T0)
    audit.log_action(action="warm", target="old", kind="ollama", now_fn=clk, path=p)
    clk.tick(120)
    audit.log_action(action="warm", target="new", kind="ollama", now_fn=clk, path=p)
    got = audit.read_events(since="2026-07-16T18:01:00Z", path=p)
    assert [e["target"] for e in got] == ["new:latest"]


def test_log_action_respects_cap(tmp_path):
    p = tmp_path / "events.jsonl"
    clk = Clock(_T0)
    for i in range(8):
        audit.log_action(action="warm", target=str(i), kind="ollama",
                         now_fn=clk, path=p, cap=5)
    targets = [e["target"] for e in audit.read_events(limit=99, path=p)]
    assert targets == ["7:latest", "6:latest", "5:latest", "4:latest", "3:latest"]


def _holder(key, target, kind, size_mb=None):
    return {"key": key, "target": target, "kind": kind, "size_mb": size_mb}


OLLAMA = "http://ollama"     # the scope of an Ollama reading and of actions on it


def _detector(tmp_path):
    """detect_and_log bound to temp last_seen/events files and a clock."""
    clk = Clock(_T0)
    log = tmp_path / "events.jsonl"

    def detect(holders, *, scope=OLLAMA, observed_at=None):
        return audit.detect_and_log(
            holders, scope=scope, observed_at=iso(observed_at or clk()),
            last_seen_path=tmp_path / "last_seen.json", log_path=log, now_fn=clk)
    return detect, log, clk


def test_holders_are_all_models_plus_big_processes():
    [model] = audit.model_holders([{"name": "qwen3:8b", "size_vram_mb": 5000}])
    assert model == _holder("ollama:qwen3:8b", "qwen3:8b", "ollama", 5000)
    procs = [{"pid": 100, "size_mb": 14492, "name": "python.exe", "cmdline": "python train.py", "kind": "compute"},
             {"pid": 200, "size_mb": 40, "name": "chrome.exe", "cmdline": "chrome", "kind": "graphics"}]
    # 14.5 GB is meaningful; 40 MB is noise.
    assert [h["key"] for h in audit.process_holders(procs, threshold_mb=512)] == ["process:100"]


@pytest.mark.parametrize("name, label", [("python.exe", "python.exe (pid 100)"),
                                         (None, "pid 100")])
def test_process_holder_label_never_carries_the_command_line(name, label):
    """The label is persisted and returned by history(); arguments can be secrets."""
    procs = [{"pid": 100, "size_mb": 14492, "name": name,
              "cmdline": "python serve.py --api-key=SECRET", "kind": "compute"}]
    [holder] = audit.process_holders(procs, threshold_mb=512)
    assert holder["target"] == label


def test_detect_first_run_sets_baseline_no_events(tmp_path):
    detect, log, clk = _detector(tmp_path)
    holders = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    emitted = detect(holders)
    assert emitted == []                       # no false "everything disappeared"
    assert audit.read_events(path=log) == []


def test_detect_disappearance_of_process_is_unattributed(tmp_path):
    detect, log, clk = _detector(tmp_path)
    p = [_holder("process:100", "python.exe train_lora_kg.py", "process", 14492)]
    detect(p)   # baseline
    clk.tick(30)
    emitted = detect([])  # gone
    assert len(emitted) == 1
    e = emitted[0]
    assert e["type"] == "disappeared" and e["kind"] == "process"
    assert e["cause"] == "unattributed" and e["size_mb"] == 14492
    assert "python.exe train_lora_kg.py" in e["target"]


def test_detect_ollama_disappearance_attributed_to_recent_unload(tmp_path):
    detect, log, clk = _detector(tmp_path)
    m = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(m)   # baseline
    clk.tick(2)
    audit.log_action(action="unload", target="qwen3:8b", kind="ollama",
                     actor="retro-repo", scope=OLLAMA, now_fn=clk, path=log)   # our action
    clk.tick(1)
    emitted = detect([])
    assert emitted[0]["cause"] == "self_action" and emitted[0]["actor"] == "retro-repo"


def test_detect_ollama_disappearance_without_action_is_external(tmp_path):
    detect, log, clk = _detector(tmp_path)
    m = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(m)
    clk.tick(30)
    emitted = detect([])
    assert emitted[0]["cause"] == "external"


def test_detect_appearance_logged(tmp_path):
    detect, log, clk = _detector(tmp_path)
    detect([])  # empty baseline
    m = [_holder("ollama:llama3.2", "llama3.2", "ollama")]
    emitted = detect(m)
    assert emitted[0]["type"] == "appeared" and emitted[0]["target"] == "llama3.2:latest"


def test_detect_corrupt_baseline_treated_as_first_run_no_storm(tmp_path):
    ls = tmp_path / "last_seen.json"
    detect, log, clk = _detector(tmp_path)
    ls.write_text("garbage {", encoding="utf-8")
    p = [_holder("process:100", "python train.py", "process", 14492)]
    emitted = detect(p)
    assert emitted == []                       # corrupt baseline -> fresh first run, no storm
    assert audit.read_events(path=log) == []
    clk.tick(30)
    gone = detect([])
    assert len(gone) == 1
    assert gone[0]["type"] == "disappeared" and gone[0]["cause"] == "unattributed"


def test_an_empty_baseline_is_not_a_first_reading(tmp_path):
    ls = tmp_path / "last_seen.json"
    detect, log, clk = _detector(tmp_path)
    ls.write_text(json.dumps({"holders": {}, "scopes": {OLLAMA: {"holders": {}}}}),
                  encoding="utf-8")
    m = [_holder("ollama:llama3.2", "llama3.2", "ollama")]
    emitted = detect(m)
    assert len(emitted) == 1
    assert emitted[0]["type"] == "appeared" and emitted[0]["target"] == "llama3.2:latest"


def test_detect_second_session_does_not_double_log(tmp_path):
    detect, log, clk = _detector(tmp_path)
    m = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(m)
    clk.tick(30)
    detect([])  # session A logs it
    again = detect([])  # session B
    assert again == []  # already gone from last_seen -> nothing to re-log


def test_unsuccessful_actions_never_claim_a_disappearance(tmp_path):
    for outcome in ("refused", "failed", "unknown"):
        case = tmp_path / outcome
        detect, log, clk = _detector(case)
        holder = [_holder("ollama:llama3.2", "llama3.2", "ollama")]
        detect(holder)
        clk.tick(2)
        audit.log_action(action="unload", target="llama3.2", kind="ollama",
                         outcome=outcome, scope=OLLAMA, now_fn=clk, path=log)
        clk.tick(1)
        [event] = detect([])
        assert event["cause"] == "external"


def test_stale_source_timestamp_cannot_regress_baseline(tmp_path):
    detect, log, clk = _detector(tmp_path)
    new = [_holder("ollama:new", "new", "ollama")]
    detect([_holder("ollama:old", "old", "ollama")])
    clk.tick(20)
    detect(new)
    assert detect([], observed_at=_T0 + timedelta(seconds=10)) == []
    clk.tick(10)
    assert detect(new) == []


def test_a_baseline_time_without_a_zone_is_utc(tmp_path):
    detect, log, clk = _detector(tmp_path)
    detect([_holder("ollama:m", "m", "ollama")])
    path = tmp_path / "last_seen.json"
    path.write_text(path.read_text(encoding="utf-8").replace("+00:00", "").replace(
        "Z\"", "\""), encoding="utf-8")
    before = on_disk(path)
    assert detect([], observed_at=_T0 - timedelta(seconds=10)) == []
    assert on_disk(path) == before


def test_a_baseline_an_earlier_version_wrote_is_still_compared(tmp_path):
    """It kept a time per holder kind and a list of the kinds it had read."""
    detect, log, clk = _detector(tmp_path)
    (tmp_path / "last_seen.json").write_text(json.dumps({"holders": {}, "scopes": {OLLAMA: {
        "holders": {"ollama:old:latest": _holder("ollama:old:latest", "old:latest", "ollama")},
        "observed_at": {"ollama": "2026-07-16T17:59:00.000000Z"},
        "initialized_kinds": ["ollama"]}}}), encoding="utf-8")
    events = detect([_holder("ollama:new", "new", "ollama")])
    assert [(e["type"], e["target"]) for e in events] == [
        ("disappeared", "old:latest"), ("appeared", "new:latest")]


def test_an_earlier_version_finds_its_kinds_time_in_the_baseline(tmp_path):
    """Without it, one that stalled after its reading would log the newer
    baseline's models as gone."""
    detect, log, clk = _detector(tmp_path)
    detect([_holder("ollama:m", "m", "ollama")])
    times = on_disk(tmp_path / "last_seen.json")["scopes"][OLLAMA]["observed_at"]
    assert times == dict.fromkeys(("ollama", "process"), "2026-07-16T18:00:00.000000Z")


@pytest.mark.parametrize("kind", ["ollama", "process"])
def test_a_reading_older_than_an_earlier_versions_baseline_is_ignored(tmp_path, kind):
    detect, log, clk = _detector(tmp_path)
    detect([_holder("ollama:m", "m", "ollama")], observed_at=clk() - timedelta(seconds=60))
    state = on_disk(tmp_path / "last_seen.json")
    state["scopes"][OLLAMA]["observed_at"][kind] = iso(clk(), "microseconds")
    (tmp_path / "last_seen.json").write_text(json.dumps(state), encoding="utf-8")
    assert detect([], observed_at=clk() - timedelta(seconds=1)) == []
    assert [e["type"] for e in detect([])] == ["disappeared"]


def test_scoped_baselines_do_not_cross_contaminate(tmp_path):
    detect, log, clk = _detector(tmp_path)
    holder = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(holder, scope="ollama:a")
    detect([], scope="ollama:b")
    clk.tick(20)
    [gone] = detect([], scope="ollama:a")
    assert gone["scope"] == "ollama:a"
    assert detect([], scope="ollama:b") == []


def test_action_from_another_scope_cannot_claim_disappearance(tmp_path):
    detect, log, clk = _detector(tmp_path)
    holder = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(holder, scope="http://ollama-a")
    clk.tick(2)
    audit.log_action(action="unload", target="qwen3:8b", kind="ollama",
                     outcome="succeeded", scope="http://ollama-b",
                     now_fn=clk, path=log)
    clk.tick(1)
    [event] = detect([], scope="http://ollama-a")
    assert event["cause"] == "external"


def test_legacy_ok_action_attributes_canonical_bare_name(tmp_path):
    detect, log, clk = _detector(tmp_path)
    holder = [_holder("ollama:llama3.2", "llama3.2", "ollama")]
    detect(holder)
    clk.tick(2)
    log.write_text(
        '{"ts":"2026-07-16T18:00:02Z","type":"action","kind":"ollama","scope":"http://ollama",'
        '"target":"llama3.2","action":"unload","actor":"legacy","outcome":"ok"}\n',
        encoding="utf-8",
    )
    clk.tick(1)
    [event] = detect([])
    assert event["target"] == "llama3.2:latest"
    assert event["cause"] == "self_action" and event["actor"] == "legacy"


def test_future_successful_action_is_not_used_for_attribution(tmp_path):
    detect, log, clk = _detector(tmp_path)
    holder = [_holder("ollama:qwen3:8b", "qwen3:8b", "ollama")]
    detect(holder)
    future = _T0 + timedelta(seconds=30)
    audit.log_action(action="unload", target="qwen3:8b", kind="ollama",
                     outcome="succeeded", scope=OLLAMA, now_fn=lambda: future, path=log)
    clk.tick(1)
    [event] = detect([])
    assert event["cause"] == "external"


def _sample(free_mb=1000, state="ok"):
    return {"scope": "gpu:0", "free_mb": free_mb, "used_mb": 23000, "total_mb": 24576,
            "non_local_mb": 0, "state": state, "loaded_count": 1}


def test_first_sample_is_always_written(tmp_path):
    log, state = tmp_path / "e.jsonl", tmp_path / "s.json"
    now = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
    assert audit.maybe_log_sample(
        _sample(), state_path=state, log_path=log, now_fn=lambda: now) is True
    rows = audit.read_events(type="sample", path=log)
    assert len(rows) == 1
    assert rows[0]["free_mb"] == 1000


def test_sample_throttled_within_interval(tmp_path):
    log, state = tmp_path / "e.jsonl", tmp_path / "s.json"
    t0 = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
    audit.maybe_log_sample(_sample(), state_path=state, log_path=log,
                           now_fn=lambda: t0, interval_seconds=60)
    t1 = t0 + timedelta(seconds=30)
    assert audit.maybe_log_sample(
        _sample(), state_path=state, log_path=log,
        now_fn=lambda: t1, interval_seconds=60) is False
    assert len(audit.read_events(type="sample", path=log)) == 1


def test_sample_written_after_interval(tmp_path):
    log, state = tmp_path / "e.jsonl", tmp_path / "s.json"
    t0 = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
    audit.maybe_log_sample(_sample(), state_path=state, log_path=log,
                           now_fn=lambda: t0, interval_seconds=60)
    t1 = t0 + timedelta(seconds=61)
    assert audit.maybe_log_sample(
        _sample(free_mb=200), state_path=state, log_path=log,
        now_fn=lambda: t1, interval_seconds=60) is True
    assert len(audit.read_events(type="sample", path=log)) == 2


def test_sample_throttle_and_history_are_scoped(tmp_path):
    log, state = tmp_path / "e.jsonl", tmp_path / "s.json"
    now = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
    for scope, written in (("gpu:0", True), ("gpu:1", True), ("gpu:0", False)):
        assert audit.maybe_log_sample(
            {**_sample(), "scope": scope}, state_path=state, log_path=log,
            now_fn=lambda: now) is written
    assert len(audit.read_events(type="sample", scope="gpu:0", path=log)) == 1
    assert len(audit.read_events(type="sample", scope="gpu:1", path=log)) == 1


def test_corrupt_state_file_treated_as_never_sampled(tmp_path):
    log, state = tmp_path / "e.jsonl", tmp_path / "s.json"
    state.write_text("{not json", encoding="utf-8")
    now = datetime(2026, 7, 19, 12, 0, 0, tzinfo=timezone.utc)
    assert audit.maybe_log_sample(
        _sample(), state_path=state, log_path=log, now_fn=lambda: now) is True


def _boom(*_a, **_k):
    raise OSError("disk on fire")


# The throttle's state and the event are separately locked writes, and either can
# fail. Both must degrade to "no sample": the audit may never break a tool call.
@pytest.mark.parametrize("write", ["save_json_atomic", "append_jsonl_capped"])
def test_maybe_log_sample_never_raises_on_a_failed_write(tmp_path, monkeypatch, write):
    monkeypatch.setattr(audit, write, _boom)
    assert audit.maybe_log_sample(
        _sample(), state_path=tmp_path / "s.json",
        log_path=tmp_path / "e.jsonl") is False


def test_maybe_log_sample_never_raises_on_a_non_mapping_sample(tmp_path):
    assert audit.maybe_log_sample(
        None, state_path=tmp_path / "s.json",
        log_path=tmp_path / "e.jsonl") is False


def test_maybe_log_sample_survives_a_directory_where_the_state_file_belongs(tmp_path):
    # Windows os.replace happily renames a directory when the destination is
    # free, so load_json quarantines it aside and the write actually succeeds.
    # The contract under test is only that we return a bool instead of raising.
    state = tmp_path / "s.json"
    state.mkdir()
    result = audit.maybe_log_sample(
        _sample(), state_path=state, log_path=tmp_path / "e.jsonl")
    assert isinstance(result, bool)


@pytest.mark.parametrize("line", ["5", "null", '"text"', "[1]"])
def test_a_damaged_log_line_is_skipped_by_every_filter(tmp_path, line):
    log = tmp_path / "e.jsonl"
    audit.log_action(action="unload", target="m", kind="ollama", path=log)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    for filters in ({}, {"type": "action"}, {"model": "m"}, {"since": "2020"}):
        assert [e["action"] for e in audit.read_events(path=log, **filters)] == ["unload"]


def test_a_row_without_a_usable_time_is_not_within_any_window(tmp_path):
    log = tmp_path / "e.jsonl"
    log.write_text('{"ts": null}\n{"ts": 5}\n{}\n', encoding="utf-8")
    assert audit.read_events(path=log, since="2020") == []
    assert len(audit.read_events(path=log)) == 3


def test_a_damaged_log_line_does_not_stop_disappearances_being_noticed(tmp_path):
    log, seen = tmp_path / "e.jsonl", tmp_path / "s.json"
    log.write_text("5\n", encoding="utf-8")
    model = {"key": "ollama:m", "target": "m", "kind": "ollama", "size_mb": 5}
    for holders in ([model], []):
        emitted = audit.detect_and_log(
            holders, scope="s", observed_at="2026-07-16T18:00:00+00:00",
            last_seen_path=seen, log_path=log)
    assert [e["type"] for e in emitted] == ["disappeared"]


def test_summarize_samples_reports_falling_trend():
    rows = [{"free_mb": v, "state": "ok"} for v in (9000, 8000, 3000, 1000)]
    s = audit.summarize_samples(rows)
    assert s["direction"] == "falling"
    assert s["min_free_mb"] == 1000
    assert s["max_free_mb"] == 9000
    assert s["latest_free_mb"] == 1000
    assert s["count"] == 4


def test_summarize_samples_counts_spilling():
    rows = [{"free_mb": 100, "state": "thrashing"},
            {"free_mb": 100, "state": "ok"},
            {"free_mb": 100, "state": "thrashing"}]
    assert audit.summarize_samples(rows)["thrashing_samples"] == 2


def test_summarize_samples_latest_is_none_when_newest_row_has_no_value():
    """"now N MB" must describe the NEWEST row, not the newest row that
    happened to carry a number — otherwise the summary reports a stale value
    as the current one."""
    rows = [{"free_mb": 9000, "state": "ok"},
            {"free_mb": 1000, "state": "ok"},
            {"free_mb": None, "state": "ok"}]     # newest row, unmeasured
    s = audit.summarize_samples(rows)
    assert s["latest_free_mb"] is None
    assert s["min_free_mb"] == 1000              # min/max still use real values
    assert s["max_free_mb"] == 9000
    assert s["count"] == 3


def test_summarize_samples_handles_empty_and_none():
    assert audit.summarize_samples([])["count"] == 0
    assert audit.summarize_samples([{"free_mb": None}])["direction"] == "unknown"
