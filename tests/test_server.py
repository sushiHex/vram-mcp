"""Tests for the thin wiring in vram_mcp.server.

The server module is the only one that imports ``mcp``; a missing or broken SDK
fails these tests rather than skipping them. Every audit call here is monkeypatched: these tests must never touch
the real ``~/.cache/vram-mcp`` files.
"""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from _fakes import (
    LLAMA_INFO, FakeResidencyBackend, FakeResponse, forbid_collectors, gpu_fn, paging_fn, procs_fn,
)
from vram_mcp import core, server
from vram_mcp.observations import Observation, gpu_scope

# Captured before any fixture replaces it, for tests that need the real one.
_REAL_COMBINED_STATUS = core.combined_status


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    monkeypatch.setattr(server._audit, "log_action", lambda **kwargs: None)
    forbid_collectors(monkeypatch)


@pytest.fixture
def audit_spy(monkeypatch):
    """Record what _run_detection asks the audit to do, writing nothing."""
    calls = {"detect": [], "sample": []}

    def fake_detect(holders, **kwargs):
        calls["detect"].append(holders)
        return []

    def fake_sample(sample, **kwargs):
        calls["sample"].append(sample)
        return True

    monkeypatch.setattr(server._audit, "detect_and_log", fake_detect)
    monkeypatch.setattr(server._audit, "maybe_log_sample", fake_sample)
    return calls


def _status(free_mb=None, loaded=(), **pressure):
    """A real combined status, with ``pressure`` fields overridden."""
    gpus = [] if free_mb is None else [
        {"uuid": "GPU-1", "total_mb": 24576, "used_mb": 24576 - free_mb, "free_mb": free_mb}]
    status = _REAL_COMBINED_STATUS(gpu_fn(gpus), FakeResidencyBackend(loaded))
    status["pressure"].update(pressure)
    return status


def test_the_server_announces_its_own_version():
    """Left alone, the server reports the MCP SDK's version as its own."""
    import vram_mcp
    options = server.mcp._mcp_server.create_initialization_options()
    assert (options.server_name, options.server_version) == ("vram-mcp", vram_mcp.__version__)


def test_a_snapshot_reads_each_runner_once(monkeypatch):
    asked = []
    monkeypatch.setattr(server, "runner_pid_map", lambda: {"a:latest": (7,), "b:latest": (7, 3), "c:latest": (3,)})
    monkeypatch.setattr(server._nvml, "nvml_busy_map",
                        lambda pids, index: asked.append(pids) or {3: False, 7: True})
    snap = server._snapshot()
    assert asked == [[3, 7]]
    assert [snap.busy_for(name) for name in ("a:latest", "b:latest", "c:latest")] == [True, True, False]


def test_run_detection_skips_sample_when_gpu_data_absent(audit_spy):
    """list_loaded() deliberately skips the nvidia-smi spawn, so its status has
    no GPU rows. Recording {free_mb: None, used_mb: 0, total_mb: 0} would write
    a fiction AND burn the shared throttle slot, dropping the next REAL sample.
    Detection still has to run — only the sample is skipped."""
    server._run_detection(_status(loaded=[{"name": "m"}]))
    assert audit_spy["sample"] == []      # no fake zeros, no throttle slot burned
    assert len(audit_spy["detect"]) == 1  # holder diff still ran


@pytest.mark.parametrize("missing", [None, "compute_processes", "graphics_processes"])
def test_run_detection_compares_processes_only_when_both_lists_were_read(audit_spy, missing):
    """Holders from an unread list would be recorded as gone."""
    status = _status()
    status["other_processes"] = []
    status["observations"]["processes"] = {
        "scope": gpu_scope(0), "observed_at": "2026-01-01T00:00:00+00:00",
        "coverage": {"compute_processes": True, "graphics_processes": True} | (
            {missing: False} if missing else {})}
    server._run_detection(status)
    assert len(audit_spy["detect"]) == (1 if missing else 2)  # the models, then the processes


def test_run_detection_samples_when_gpu_data_present(audit_spy):
    server._run_detection(_status(free_mb=500))
    assert len(audit_spy["sample"]) == 1
    assert audit_spy["sample"][0]["total_mb"] == 24576


def test_run_detection_samples_the_unexplained_spill_not_the_raw_non_local(audit_spy):
    """A deliberately CPU-offloaded model shows up as its runner's Non Local
    Usage. Recording that as spill would make trend() report the GPU 'spilling
    to system RAM' for the whole life of a normal 32B load."""
    server._run_detection(_status(free_mb=559, non_local_mb=3950, explained_offload_mb=3906,
                                  unexplained_spill_mb=44, state="degraded"))
    sample = audit_spy["sample"][0]
    assert sample["spill_mb"] == 44
    # the conflated figure must not be persisted under its old name
    assert "non_local_mb" not in sample


def _quiet_paging():
    """A paging monitor whose window is quiet (non-sustained)."""
    return SimpleNamespace(observe=paging_fn())


def _capture_combined_status(monkeypatch):
    seen = {}

    def fake_combined_status(gpu_fn, ollama, **kwargs):
        seen.update(kwargs)
        return {"gpus": [], "loaded": [], "free_mb": None, "pressure": {}}

    monkeypatch.setattr(core, "combined_status", fake_combined_status)
    return seen


def test_full_status_reads_paging_from_the_monitor(monkeypatch):
    """Without paging_fn the verdict could never be `ok` or `thrashing`."""
    seen = _capture_combined_status(monkeypatch)
    paging = _quiet_paging()
    monkeypatch.setattr(server, "_paging", paging)
    server._full_status()
    assert seen["paging_fn"] == paging.observe


def test_full_status_has_no_paging_reader_where_there_is_no_monitor(monkeypatch):
    """The monitor exists on Windows only; elsewhere paging stays uncovered."""
    seen = _capture_combined_status(monkeypatch)
    monkeypatch.setattr(server, "_paging", None)
    server._full_status()
    assert seen["paging_fn"] is None


def test_the_monitor_exists_on_windows_only():
    import sys
    assert (server._paging is not None) == (sys.platform == "win32")


def test_reserve_tool_surfaces_a_rejected_gb_as_a_structured_error(tmp_path):
    """A bad argument must degrade like every other ledger failure — an
    {ok: False, summary} payload, never a raw traceback through MCP.

    This call reaches the REAL ``_claims.reserve``, and it writes nothing today
    only because validation happens to run before the lock is taken. The
    autouse fixture redirects the ledger path, so a future reshuffle of that
    ordering cannot start editing the user's live claims.json."""
    result = server._reserve_impl(-8.0, "sneaky", "cancel yours", 60, None)
    assert result["ok"] is False
    assert "gb" in result["summary"]
    assert not (tmp_path / "claims.json").exists()


def test_trend_empty_window_names_missing_gpu_readings_as_a_cause(monkeypatch):
    """Sampling is skipped whenever a status call has no GPU rows — the case for
    anyone without a working nvidia-smi. Blaming only the throttle and
    VRAM_MCP_AUDIT=0 sends that user chasing two causes that aren't theirs."""
    monkeypatch.setattr(server._audit, "read_events", lambda **kwargs: [])
    text = server._trend_impl(1.0)["summary"]
    assert "nvidia-smi" in text
    assert "VRAM_MCP_AUDIT=0" in text


def _idle_status_sources(monkeypatch):
    monkeypatch.setattr(server, "_gpu_reading", gpu_fn([
        {"index": 0, "total_mb": 24576, "used_mb": 4000, "free_mb": 20576}]))
    monkeypatch.setattr(server, "_procinfo_table", procs_fn([]))
    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend())
    monkeypatch.setattr(server, "_run_detection", lambda status: None)


def test_status_summary_says_why_pressure_is_unknown(monkeypatch):
    """`summary` is the line an agent reads before the payload. "pressure:
    unknown." alone gives it nothing to act on, and which evidence was missing
    is the entire content of that verdict — so the detail belongs inline."""
    _idle_status_sources(monkeypatch)
    monkeypatch.setattr(server, "_paging", None)

    status = server._vram_status_impl()
    assert status["pressure"]["state"] == "unknown"
    assert "pressure: unknown." in status["summary"]
    assert "Driver paging is unavailable" in status["summary"]


def test_status_summary_stays_terse_when_pressure_is_ok(monkeypatch):
    """"No VRAM pressure detected." adds nothing to "pressure: ok"."""
    _idle_status_sources(monkeypatch)
    monkeypatch.setattr(server, "_paging", _quiet_paging())

    status = server._vram_status_impl()
    assert status["pressure"]["state"] == "ok"
    assert status["summary"].endswith("pressure: ok.")


def test_status_summary_names_runtimes_outside_the_configured_ollama(monkeypatch):
    """The 2026-10-27 case: another Ollama's runner held 18.7 GB under a claim,
    `loaded` was empty, and an agent proposed killing it."""
    _idle_status_sources(monkeypatch)
    monkeypatch.setattr(server, "_gpu_reading", gpu_fn([
        {"index": 0, "total_mb": 24576, "used_mb": 21374, "free_mb": 2953}]))
    monkeypatch.setattr(server, "_procinfo_table", procs_fn([
        {"pid": 86776, "size_mb": None, "name": "llama-server.exe", "kind": "compute"}]))
    monkeypatch.setattr(server, "_paging", _quiet_paging())

    status = server._vram_status_impl()
    assert status["unmonitored_runtimes"] == [{"pid": 86776, "name": "llama-server.exe"}]
    assert "llama-server.exe (pid 86776)" in status["summary"]
    assert "list_claims" in status["summary"]


@pytest.mark.parametrize("impl", ["_vram_status_impl", "_list_loaded_impl"])
def test_summary_names_an_unreadable_ledger_with_nothing_loaded(monkeypatch, impl):
    """Without this, an agent cannot tell "no claims" from "claims unreadable"
    until it calls something that refuses."""
    _idle_status_sources(monkeypatch)
    server._claims._DEFAULT_PATH.write_text(
        json.dumps({"protocol": server._claims._PROTOCOL + 1, "claims": []}),
        encoding="utf-8")
    status = getattr(server, impl)()
    assert status["observations"]["coordination"]["status"] == "unavailable"
    assert "Coordination unavailable: claim ledger" in status["summary"]
    assert f"protocol {server._claims._PROTOCOL + 1}" in status["summary"]
    assert ".." not in status["summary"]


# ---- vram_status cmdline_chars ---------------------------------------------

def _stub_full_status(monkeypatch, rows, detection_seen=None):
    """Make _full_status return a fixed payload; record what detection sees."""
    status = {**_status(), "other_processes": rows, "unmonitored_runtimes": []}
    status["observations"]["coordination"] = Observation(True, "claims").metadata()
    monkeypatch.setattr(server, "_full_status", lambda: status)
    monkeypatch.setattr(
        server, "_run_detection",
        lambda s: detection_seen is not None and detection_seen.append(
            [dict(r) for r in s["other_processes"]]))
    return status


def test_cmdline_default_cap_cuts_long_lines_and_keeps_short_and_null(monkeypatch):
    n = server._CMDLINE_CHARS
    rows = [{"pid": 1, "cmdline": "a" * (n + 1)},
            {"pid": 2, "cmdline": "b" * n},
            {"pid": 3, "cmdline": "short"},
            {"pid": 4, "cmdline": None}]
    _stub_full_status(monkeypatch, rows)
    out = server._vram_status_impl()["other_processes"]
    assert out[0]["cmdline"] == "a" * n + "…"
    assert out[1]["cmdline"] == "b" * n
    assert out[2]["cmdline"] == "short"
    assert out[3]["cmdline"] is None


def test_cmdline_chars_none_returns_lines_whole(monkeypatch):
    long = "x" * 1000
    _stub_full_status(monkeypatch, [{"pid": 1, "cmdline": long}])
    out = server._vram_status_impl(cmdline_chars=None)["other_processes"]
    assert out[0]["cmdline"] == long


def test_cmdline_chars_zero_removes_the_key_rather_than_nulling_it(monkeypatch):
    """`cmdline: null` already means "could not be read"."""
    _stub_full_status(monkeypatch, [{"pid": 1, "cmdline": "abc"},
                                    {"pid": 2, "cmdline": None}])
    out = server._vram_status_impl(cmdline_chars=0)["other_processes"]
    assert all("cmdline" not in row for row in out)
    assert [row["pid"] for row in out] == [1, 2]


def test_cmdline_cap_does_not_mutate_the_source_rows(monkeypatch):
    rows = [{"pid": 1, "cmdline": "y" * 50}]
    _stub_full_status(monkeypatch, rows)
    server._vram_status_impl(cmdline_chars=5)
    server._vram_status_impl(cmdline_chars=0)
    assert rows == [{"pid": 1, "cmdline": "y" * 50}]


@pytest.mark.parametrize("chars", [160, 0, None])
def test_unavailable_process_reading_stays_none_not_empty(monkeypatch, chars):
    _stub_full_status(monkeypatch, None)
    assert server._vram_status_impl(cmdline_chars=chars)["other_processes"] is None


def test_detection_sees_whole_command_lines_before_capping(monkeypatch):
    seen = []
    _stub_full_status(monkeypatch, [{"pid": 1, "cmdline": "z" * 500}], seen)
    out = server._vram_status_impl(cmdline_chars=10)
    assert seen == [[{"pid": 1, "cmdline": "z" * 500}]]
    assert out["other_processes"][0]["cmdline"] == "z" * 10 + "…"


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, 160.0, "160"])
def test_sdk_rejects_cmdline_chars_it_would_otherwise_coerce(bad):
    """Lax validation turns true into 1 and "160" into 160 before the tool runs."""
    metadata = server.mcp._tool_manager.get_tool("vram_status").fn_metadata
    with pytest.raises(ValidationError):
        metadata.arg_model.model_validate({"cmdline_chars": bad})


@pytest.mark.parametrize("good", [0, 160, None])
def test_sdk_accepts_cmdline_chars(good):
    metadata = server.mcp._tool_manager.get_tool("vram_status").fn_metadata
    args = metadata.arg_model.model_validate({"cmdline_chars": good})
    assert args.model_dump_one_level() == {"cmdline_chars": good}


# ---- warm() admission ------------------------------------------------------

def _device(monkeypatch, free_mb=None, loaded=(), gpu_error=None):
    """What warm() reads of the device and its residency."""
    gpu = {"status": "available"} if gpu_error is None else {
        "status": "unavailable", "error": gpu_error}
    monkeypatch.setattr(core, "combined_status", lambda *a, **k: {
        "loaded": loaded, "free_mb": free_mb, "observations": {"gpu": gpu}})


def _sizes(monkeypatch, sizes):
    monkeypatch.setattr(server._ollama, "observe_tags", lambda: Observation(sizes, "sizes"))


@pytest.fixture
def warm_env(monkeypatch):
    """A GPU with 20 GB free and one 8 GB reservation held by another session."""
    _device(monkeypatch, 20000)
    server._claims.reserve(8, "trainer", "sd")
    monkeypatch.setattr(server._ollama, "change_residency", lambda model, keep_alive, **kwargs: {
        "ok": True, "outcome": "succeeded", "detail": "Residency verified"})
    return monkeypatch


def _record_residency(monkeypatch):
    calls = []

    def change_residency(model, keep_alive, **kwargs):
        calls.append({"model": model, "keep_alive": keep_alive, **kwargs})
        return {"ok": True, "outcome": "succeeded", "detail": "Residency verified"}

    monkeypatch.setattr(server._ollama, "change_residency", change_residency)
    return calls


def test_warm_with_unverifiable_size_is_refused_while_a_reservation_needs_headroom(warm_env):
    """A size missing from /api/tags is unknown, not small. A 20 GB model must
    not sail through an 8 GB reservation on a size nobody read."""
    calls = _record_residency(warm_env)
    _sizes(warm_env, {})
    result = server._warm_impl("qwen3:32b", "5m", "tester", False)
    assert result["outcome"] == "refused"
    assert result["reason"] == "size_unknown"
    assert "8192 MB" in result["summary"] and "force=True" in result["summary"]
    assert calls == []


def test_warm_with_unknown_free_memory_is_refused_without_a_request(warm_env):
    """#46: nvidia-smi returned no GPU, so the fit was never checked, yet the
    load was sent. The refusal carries the observation error behind it."""
    calls = _record_residency(warm_env)
    _device(warm_env, gpu_error="nvidia-smi found no GPU")
    warm_env.setattr(server, "_active_claims", lambda: [])
    _sizes(warm_env, {"phi4-mini:latest": 2500})
    result = server._warm_impl("phi4-mini", "5m", "tester", False)
    _validate_tool_output("warm", result)
    assert result["outcome"] == "refused"
    assert result["reason"] == "free_unknown"
    assert "nvidia-smi found no GPU" in result["detail"]
    assert "force=True" in result["detail"]
    assert calls == []


def _show(info):
    return lambda model: Observation(info, "ollama:/api/show")


def test_warm_counts_the_requested_context_in_admission(warm_env):
    """#44: a 4 GB model fits the 11.8 GB headroom left by an 8 GB
    reservation, but not with the 8 GB KV cache a 64K context adds."""
    calls = _record_residency(warm_env)
    _sizes(warm_env, {"m:latest": 4000})
    warm_env.setattr(server._ollama, "observe_show", _show(LLAMA_INFO), raising=False)

    small = server._warm_impl("m", "5m", "tester", False)
    assert small["reason"] == "fits" and small["kv_cache_mb"] is None
    assert calls[-1]["num_ctx"] is None

    long = server._warm_impl("m", "5m", "tester", False, num_ctx=65536)
    _validate_tool_output("warm", long)
    assert long["outcome"] == "refused"
    assert long["reason"] == "insufficient_headroom"
    assert long["kv_cache_mb"] == 8192
    assert long["model_size_mb"] == 4000 + 8192
    assert long["num_ctx"] == 65536
    assert len(calls) == 1


def test_warm_forwards_num_ctx_and_reports_the_estimate_as_unverified(warm_env):
    calls = _record_residency(warm_env)
    warm_env.setattr(server, "_active_claims", lambda: [])
    _sizes(warm_env, {"m:latest": 4000})
    warm_env.setattr(server._ollama, "observe_show", _show(LLAMA_INFO), raising=False)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=8192)
    assert result["ok"] is True
    assert calls[0]["num_ctx"] == 8192
    assert result["kv_cache_mb"] == 1024
    assert result["additional_mb"] == 4000 + 1024
    assert "f16" in result["detail"] and "not verified" in result["detail"]


def test_warm_with_num_ctx_and_no_metadata_says_so_instead_of_guessing(warm_env):
    calls = _record_residency(warm_env)
    _sizes(warm_env, {"m:latest": 4000})
    warm_env.setattr(server._ollama, "observe_show", lambda model: Observation(
        None, "ollama:/api/show", error="Ollama unavailable or invalid response"), raising=False)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=65536)
    assert result["outcome"] == "refused"
    assert result["reason"] == "size_unknown"
    assert result["kv_cache_mb"] is None
    assert result["model_size_mb"] is None
    assert "KV cache" in result["detail"] and "Ollama unavailable" in result["detail"]
    assert result["observations"]["architecture"]["status"] == "unavailable"
    assert calls == []


@pytest.mark.parametrize("context_length", [4096, None])
def test_warm_resident_at_another_context_is_a_new_load(warm_env, context_length):
    """Ollama reloads a model whose num_ctx changes, so its residency at
    another (or an unreported) context is no evidence of zero cost."""
    _record_residency(warm_env)
    row = {"name": "m:latest", "size_vram_mb": 4000}
    if context_length is not None:
        row["context_length"] = context_length
    _device(warm_env, 20000, [row])
    _sizes(warm_env, {"m:latest": 4000})
    warm_env.setattr(server._ollama, "observe_show", _show(LLAMA_INFO), raising=False)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=65536)
    assert result["reason"] == "insufficient_headroom"


def test_warm_resident_at_the_requested_context_needs_no_capacity(warm_env):
    _record_residency(warm_env)
    _device(warm_env, 100, [{"name": "m:latest", "size_vram_mb": 12000, "context_length": 65536}])
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=65536)
    assert result["ok"] is True
    assert result["reason"] == "already_resident"


@pytest.mark.parametrize("field, bad", [
    *(("num_ctx", v) for v in (0, -1, True, 1.5, "4096", server._MAX_NUM_CTX + 1)),
    *(("timeout_seconds", v) for v in (0, -1, True, "300", float("nan"), float("inf"),
                                       server._MAX_LOAD_TIMEOUT + 1)),
    *(("num_parallel", v) for v in (0, -1, True, 1.5, "2", server._MAX_NUM_PARALLEL + 1)),
    ("strict_fit", "banana"), ("strict_fit", None),
])
def test_sdk_rejects_an_invalid_warm_argument(field, bad):
    metadata = server.mcp._tool_manager.get_tool("warm").fn_metadata
    with pytest.raises(ValidationError):
        metadata.arg_model.model_validate({"model": "m", field: bad})


def test_warm_timeout_reaches_the_request_and_its_lease(warm_env):
    calls = _record_residency(warm_env)
    leases = []
    begin = server._claims.begin_operation

    def spy(*args, **kwargs):
        leases.append(kwargs["request_timeout"])
        return begin(*args, **kwargs)

    warm_env.setattr(server._claims, "begin_operation", spy)
    server._warm_impl("m", "5m", "tester", True, timeout_seconds=600)
    server._warm_impl("m", "5m", "tester", True)
    assert [call["timeout"] for call in calls] == leases == [600, server._LOAD_TIMEOUT]


def test_a_warm_timeout_is_not_masked_by_the_admission_reason(warm_env):
    """The admission verdict ("fits") used to overwrite the result's reason, so
    a slow load read as a fit and its operation recorded no cause."""
    _sizes(warm_env, {"m:latest": 1000})
    warm_env.setattr(server._ollama, "change_residency", lambda model, keep_alive, **kwargs: {
        "ok": False, "outcome": "unknown", "reason": "load_timeout", "resident": None,
        "detail": "Ollama did not answer within 110 s"})
    result = server._warm_impl("m", "5m", "tester", False)
    _validate_tool_output("warm", result)
    assert result["outcome"] == "unknown"
    assert result["reason"] == "load_timeout"
    assert result["size_verified"] is True
    # Allocation is unknown, so the lease is retained, not released: the
    # same model cannot be mutated again until the pending window ends.
    assert result["pending_until"] is not None
    operation = server._claims.list_coordination()["operations"][0]
    assert operation["reason"] == "load_timeout"
    assert operation["lifecycle"] == "unknown"
    again = server._warm_impl("m", "5m", "tester", True)
    assert again["outcome"] == "refused" and again["reason"] == "operation_pending"


@pytest.fixture
def strict_env(warm_env):
    """10 GB free, nothing reserved, a 4 GB model whose 64K cache is 8 GB."""
    _device(warm_env, 10000)
    warm_env.setattr(server, "_active_claims", lambda: [])
    _sizes(warm_env, {"m:latest": 4000})
    warm_env.setattr(server._ollama, "observe_show", _show(LLAMA_INFO), raising=False)
    warm_env.setattr(server, "_FIT_MARGIN_MB", 1024)
    return warm_env


def test_strict_fit_checks_the_device_even_with_nothing_reserved(strict_env):
    calls = _record_residency(strict_env)
    loose = server._warm_impl("m", "5m", "tester", False, num_ctx=65536)
    strict = server._warm_impl("m", "5m", "tester", False, num_ctx=65536, strict_fit=True)
    _validate_tool_output("warm", strict)
    assert loose["ok"] is True and loose["reason"] == "no_reservations"
    assert strict["outcome"] == "refused"
    assert strict["reason"] == "insufficient_headroom"
    assert strict["strict_fit"] is True
    assert strict["fit_margin_mb"] == 1024
    assert strict["headroom_mb"] == 10000 - 1024
    assert "force=True" not in strict["detail"]
    assert len(calls) == 1


def test_strict_fit_admits_a_load_that_fits_with_its_margin(strict_env):
    calls = _record_residency(strict_env)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=8192, strict_fit=True)
    assert result["ok"] is True
    assert result["reason"] == "fits" and result["size_verified"] is True
    assert result["model_size_mb"] == 4000 + 1024
    assert calls[0]["num_ctx"] == 8192


@pytest.mark.parametrize("loaded", [[], [{"name": "m:latest", "size_vram_mb": 4000}],
                                    [{"name": "m:latest", "context_length": 4096}]])
def test_strict_fit_needs_num_ctx_even_for_a_resident_model(strict_env, loaded):
    """A refresh without num_ctx asks for the server's default context, which
    can reload a resident model; residency is no exemption."""
    calls = _record_residency(strict_env)
    _device(strict_env, 10000, loaded)
    result = server._warm_impl("m", "5m", "tester", False, strict_fit=True)
    _validate_tool_output("warm", result)
    assert result["outcome"] == "refused"
    assert result["reason"] == "num_ctx_required"
    assert "num_ctx" in result["detail"] and "force=True" not in result["detail"]
    assert calls == []


class _OllamaHTTP:
    """A stand-in HTTP session, so the real OllamaClient parses every reply."""

    def __init__(self, routes):
        self.routes = routes

    def get(self, url, timeout=None):
        return FakeResponse(json_data=self.routes[url.rsplit("/api", 1)[1]])

    def post(self, url, json=None, timeout=None):
        return self.get(url)


@pytest.mark.parametrize("ps_context, requested, reason", [
    (65536, 65536, "already_resident"),
    (4096, 65536, "insufficient_headroom"),
    # A malformed context is unknown, so the model is a new load and the
    # capacity check runs: True == 1 and 65536.0 == 65536 must not match.
    (True, 1, "insufficient_headroom"),
    (65536.0, 65536, "insufficient_headroom"),
    (0, 65536, "insufficient_headroom"),
    (-1, 65536, "insufficient_headroom"),
    ("65536", 65536, "insufficient_headroom"),
])
def test_the_resident_context_reaches_warm_admission_from_ollama(
        warm_env, monkeypatch, ps_context, requested, reason):
    """End to end through the real observe_loaded, combined_status and warm:
    /api/ps context_length decides whether a resident model needs a new load.
    8 GB is reserved and 12000 MB free, so 3808 MB of headroom cannot hold the
    4000 MB model plus any cache; only a genuine context match is admitted."""
    _record_residency(warm_env)
    monkeypatch.setattr(core, "combined_status", _REAL_COMBINED_STATUS)
    monkeypatch.setattr(server, "_gpu_reading", lambda: Observation([{"free_mb": 12000}], "gpu"))
    monkeypatch.setattr(server._ollama, "session", _OllamaHTTP({
        "/ps": {"models": [{"name": "m:latest", "size": 4000 * 1024 ** 2,
                            "size_vram": 4000 * 1024 ** 2, "expires_at": None,
                            "context_length": ps_context}]},
        "/tags": {"models": [{"name": "m:latest", "size": 4000 * 1024 ** 2}]},
        "/show": {"model_info": LLAMA_INFO},
    }))
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=requested)
    assert result["reason"] == reason


def test_strict_fit_refuses_unknown_free_memory_without_offering_force(strict_env):
    calls = _record_residency(strict_env)
    _device(strict_env, gpu_error="nvidia-smi found no GPU")
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=8192, strict_fit=True)
    assert result["reason"] == "free_unknown"
    assert "nvidia-smi found no GPU" in result["detail"]
    assert "force=True" not in result["detail"]
    assert calls == []


def test_strict_fit_cannot_be_forced(strict_env):
    calls = _record_residency(strict_env)
    result = server._warm_impl("m", "5m", "tester", True, num_ctx=8192, strict_fit=True)
    _validate_tool_output("warm", result)
    assert result["outcome"] == "refused"
    assert result["reason"] == "strict_fit_forced"
    assert calls == []


def test_num_parallel_multiplies_the_kv_estimate_and_is_reported(strict_env):
    _record_residency(strict_env)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=8192, num_parallel=4)
    assert result["kv_cache_mb"] == 4 * 1024
    assert result["num_parallel"] == 4
    assert "4 slot" in result["detail"]


def test_num_parallel_defaults_to_one_slot(strict_env):
    _record_residency(strict_env)
    result = server._warm_impl("m", "5m", "tester", False, num_ctx=8192)
    assert result["kv_cache_mb"] == 1024
    assert result["num_parallel"] == 1


def test_the_fit_margin_setting_defaults_to_the_tight_threshold(monkeypatch):
    monkeypatch.delenv("VRAM_MCP_FIT_MARGIN_MB", raising=False)
    assert server._fit_margin_setting() == core.TIGHT_MB
    monkeypatch.setenv("VRAM_MCP_FIT_MARGIN_MB", "0")
    assert server._fit_margin_setting() == 0
    monkeypatch.setenv("VRAM_MCP_FIT_MARGIN_MB", "-1")
    with pytest.raises(ValueError, match="VRAM_MCP_FIT_MARGIN_MB"):
        server._fit_margin_setting()


def test_overriding_unknown_free_memory_is_explicit_and_audited(warm_env):
    """force=True is the only way past free_unknown, and the audit says so."""
    audit = []
    warm_env.setattr(server._audit, "log_action", lambda **kwargs: audit.append(kwargs))
    calls = _record_residency(warm_env)
    _device(warm_env)
    _sizes(warm_env, {"m:latest": 1000})
    refused = server._warm_impl("m", "5m", "tester", False)
    forced = server._warm_impl("m", "5m", "tester", True)
    assert refused["reason"] == "free_unknown" and calls[0]["model"] == "m:latest"
    assert len(calls) == 1 and forced["ok"] is True
    assert [(e["outcome"], e["force"]) for e in audit] == [("refused", False), ("succeeded", True)]
    assert "free_unknown" in audit[0]["detail"] or "Free VRAM is unknown" in audit[0]["detail"]


@pytest.mark.parametrize("value", ["0", "-5", "nan", "abc", str(10 ** 6)])
def test_an_invalid_load_timeout_setting_is_rejected(monkeypatch, value):
    monkeypatch.setenv("VRAM_MCP_LOAD_TIMEOUT", value)
    with pytest.raises(ValueError, match="VRAM_MCP_LOAD_TIMEOUT"):
        server._load_timeout_setting()


def test_the_load_timeout_setting_defaults_to_110_seconds(monkeypatch):
    monkeypatch.delenv("VRAM_MCP_LOAD_TIMEOUT", raising=False)
    assert server._load_timeout_setting() == 110
    monkeypatch.setenv("VRAM_MCP_LOAD_TIMEOUT", "300")
    assert server._load_timeout_setting() == 300


def test_warm_allowed_with_a_verified_size_is_distinguishable(warm_env):
    _sizes(warm_env, {"qwen3:32b": 1900})
    result = server._warm_impl("qwen3:32b", "5m", "tester", False)
    assert result["ok"] is True
    assert result["reason"] == "fits"
    assert result["size_verified"] is True
    assert "could not be verified" not in result["summary"]


def test_warm_forced_reports_no_admission_verdict(warm_env):
    """force=True skips the check entirely; claiming a size was verified (or
    wasn't) would describe a check that never ran."""
    _sizes(warm_env, {})
    result = server._warm_impl("qwen3:32b", "5m", "tester", True)
    assert result["ok"] is True
    assert result["size_verified"] is None
    assert result["reason"] is None


def _validate_tool_output(name, result):
    tool = server.mcp._tool_manager.get_tool(name)
    assert tool is not None
    metadata = tool.fn_metadata
    assert metadata.output_schema is not None
    assert metadata.output_model is not None
    return metadata.output_model.model_validate(result)


def test_coordination_tools_publish_and_validate_stable_outputs(monkeypatch):
    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend())
    success = server._unload_impl("success", True, "tester")
    _validate_tool_output("unload", success)
    assert success["outcome"] == "succeeded"

    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend(outcome="failed"))
    failed = server._unload_impl("failed", True, "tester")
    _validate_tool_output("unload", failed)
    assert failed["outcome"] == "failed"

    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend(outcome="unknown"))
    unknown = server._unload_impl("uncertain", True, "tester")
    _validate_tool_output("unload", unknown)
    assert unknown["outcome"] == "unknown"
    assert unknown["pending_until"] is not None

    refused = server._unload_impl("uncertain", True, "tester")
    _validate_tool_output("unload", refused)
    assert refused["outcome"] == "refused"
    assert refused["reason"] == "operation_pending"
    server._claims.finish_operation(unknown["operation_id"])

    claim_result = server._claim_impl("claimed", "owner", "purpose", 60)
    _validate_tool_output("claim", claim_result)
    reserve_result = server._reserve_impl(1, "owner", "purpose", 60, None)
    _validate_tool_output("reserve", reserve_result)
    renew_result = server._renew_impl(claim_result["claim_id"], 60)
    _validate_tool_output("renew", renew_result)
    release_result = server._release_impl(claim_result["claim_id"])
    _validate_tool_output("release", release_result)
    expired_renew_result = server._renew_impl("missing", 60)
    _validate_tool_output("renew", expired_renew_result)
    assert expired_renew_result["ok"] is False
    assert expired_renew_result["expires_at"] is None

    list_result = server._list_claims_impl(None)
    _validate_tool_output("list_claims", list_result)
    assert list_result["operations"] == []

    monkeypatch.setattr(server, "_gpu_reading", gpu_fn([{"free_mb": 4096}]))
    ensure_result = server._ensure_free_impl(1, False, "tester")
    _validate_tool_output("ensure_free", ensure_result)


def test_coordination_refusal_fields_survive_structured_output(monkeypatch):
    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend())
    server._claims.begin_operation("other", "warm", True)
    result = server._warm_impl("target", "5m", "tester", True)
    _validate_tool_output("warm", result)
    assert result["outcome"] == "refused"
    assert result["reason"] == "capacity_pending"
    assert result["scope"] == f"gpu:index={server._GPU_INDEX}"


def test_malformed_claim_stays_visible_in_structured_protection_refusal():
    path = server._claims._DEFAULT_PATH
    path.write_text(json.dumps({"claims": [{
        "claim_id": "claim", "model": "model:latest", "owner": "owner",
        "purpose": "purpose", "claimed_at": "2099-07-13T18:00:00Z",
        "renewed_at": "2099-07-13T18:00:00Z", "ttl_seconds": 3600.0,
        "expires_at": "2099-07-13T19:00:00Z",
    }]}), encoding="utf-8")
    result = server._unload_impl("model", False, "tester")
    _validate_tool_output("unload", result)
    assert result["outcome"] == "refused"
    assert result["reason"] == "model_claimed"
    assert result["claims"][0]["claim_id"] == "claim"
    assert result["claims"][0]["ttl_seconds"] is None


def test_can_warm_free_mb_survives_structured_output(warm_env):
    _device(warm_env, 9000)
    _sizes(warm_env, {"target:latest": 9000})
    result = server._warm_impl("target", "5m", "tester", False)
    _validate_tool_output("warm", result)
    assert result["reason"] == "insufficient_headroom"
    assert result["free_mb"] == 9000
    assert [(r["owner"], r["gb"]) for r in result["reservations"]] == [("trainer", 8.0)]


def test_cleanup_warning_and_model_survive_structured_output(monkeypatch):
    monkeypatch.setattr(server, "_ollama", FakeResidencyBackend())
    def fail_cleanup(*args, **kwargs):
        raise OSError("cleanup unavailable")
    monkeypatch.setattr(server._claims, "finish_operation", fail_cleanup)
    result = server._unload_impl("warning", True, "tester")
    _validate_tool_output("unload", result)
    assert result["model"] == "warning:latest"
    assert "cleanup unavailable" in result["coordination_warning"]


@pytest.mark.parametrize("name, arguments", [
    ("list_claims", {}), ("release", {"claim_id": "none"}), ("history", {}),
    ("warm", {"model": "m", "keep_alive": "0"}), ("reserve", {"gb": -1, "owner": "o", "purpose": "p"})])
def test_a_reply_skips_only_the_sdks_second_schema_check(monkeypatch, name, arguments):
    """It checked the constant schema itself on every call, for up to 80 ms."""
    import asyncio
    import jsonschema
    from mcp import types
    from mcp.server.fastmcp import FastMCP

    tool = next(t for t in asyncio.run(server.mcp.list_tools()) if t.name == name)
    plain = asyncio.run(FastMCP.call_tool(server.mcp, name, arguments))
    content, structured = plain if isinstance(plain, tuple) else (plain, None)
    if tool.outputSchema is not None:
        jsonschema.validate(structured, tool.outputSchema)

    def again(*args, **kwargs):
        raise AssertionError("the result was validated twice")
    monkeypatch.setattr(jsonschema, "validate", again)
    reply = asyncio.run(server.mcp._mcp_server.request_handlers[types.CallToolRequest](
        types.CallToolRequest(method="tools/call", params=types.CallToolRequestParams(
            name=name, arguments=arguments)))).root
    assert (reply.content, reply.structuredContent, reply.isError) == (
        list(content), structured, False)


def test_history_finds_a_process_by_the_label_its_events_carry():
    """The label was read as a model name, and gained a ":latest"."""
    label = "python.exe (pid 4242)"
    for holders in ([{"key": "process:4242", "target": label, "kind": "process", "size_mb": 900}], []):
        server._audit.detect_and_log(holders, scope="gpu:index=0",
                                     observed_at="2026-01-01T00:00:00Z")
    assert [e["target"] for e in server._history_impl(label, None, 50, None)["events"]] == [label]
    assert server._history_impl("other", None, 50, None)["events"] == []
    assert server._history_impl(" ", None, 50, None)["outcome"] == "refused"


def test_history_still_finds_a_model_by_any_spelling_of_its_name():
    server._audit.detect_and_log([], scope="s", observed_at="2026-01-01T00:00:00Z")
    server._audit.detect_and_log(
        server._audit.model_holders([{"name": "llama3:latest", "size_vram_mb": 5}]),
        scope="s", observed_at="2026-01-01T00:00:01Z")
    assert len(server._history_impl("LLAMA3", None, 50, None)["events"]) == 1


def test_action_audit_uses_reason_when_detail_is_empty(monkeypatch):
    calls = []
    monkeypatch.setattr(server._audit, "log_action", lambda **kwargs: calls.append(kwargs))
    server._action_result(
        "unload", "model:latest", "tester", False,
        {"ok": False, "outcome": "refused", "reason": "operation_pending", "detail": None},
    )
    assert calls[0]["detail"] == "operation_pending"


def test_warm_resident_refresh_requires_no_additional_capacity(warm_env):
    _device(warm_env, 2048, [{"name": "llama3:latest", "size_vram_mb": 8192}])
    warm_env.setattr(server, "_active_claims", lambda: [{"kind": "reservation", "gb": 1}])
    result = server._warm_impl("llama3", "5m", "tester", False)
    assert result["ok"] is True
    assert result["model"] == "llama3:latest"
    assert result["additional_mb"] == 0
    assert result["reason"] == "already_resident"


def test_warm_unknown_ledger_does_not_become_zero_reservations(warm_env):
    warm_env.setattr(server, "_active_claims", lambda: None)
    result = server._warm_impl("llama3", "5m", "tester", False)
    assert result["outcome"] == "refused"
    assert result["reason"] == "observation_unavailable"


@pytest.mark.parametrize("keep_alive", [
    "0", "0s", "", "nonsense", "0m0s", "-5m", "5", "5m ", "1h-30m", None, 300,
    "0.1ns", "0.0000000001s", "0.4ns0.4ns", "0.00100000000000us",   # zero, as Go reads them
    "999us"])
def test_warm_cannot_bypass_unload_protection_with_zero_duration(keep_alive):
    result = server._warm_impl("llama3", keep_alive, "tester", True)
    assert result["outcome"] == "refused"


@pytest.mark.parametrize("hours", [-1, 0, float("inf"), float("nan")])
def test_invalid_trend_window_is_structured_error(hours):
    assert server._trend_impl(hours)["outcome"] == "refused"


def _oldest_first(rows):
    """A read_events stand-in that insists on the whole window, oldest-first."""
    def read_events(**kwargs):
        assert kwargs["oldest_first"] is True and kwargs["limit"] is None
        return rows
    return read_events


def test_trend_caps_returned_samples(monkeypatch):
    """trend() output lands in an agent's context window; 10k raw rows would
    flood it. The summary still covers every row."""
    rows = [{"ts": f"2026-07-19T00:00:{i % 60:02d}Z", "type": "sample",
             "free_mb": 1000 + i, "state": "ok"} for i in range(500)]
    monkeypatch.setattr(server._audit, "read_events", _oldest_first(rows))
    result = server._trend_impl(1.0)
    assert result["count"] == 500                 # summary saw everything
    assert len(result["samples"]) == server._TREND_SAMPLE_CAP
    assert result["samples_truncated"] is True
    assert result["samples"][-1]["free_mb"] == 1499   # the newest rows kept
    assert str(server._TREND_SAMPLE_CAP) in result["summary"]


def test_trend_does_not_flag_truncation_when_everything_fits(monkeypatch):
    rows = [{"ts": "2026-07-19T00:00:00Z", "type": "sample",
             "free_mb": 1000, "state": "ok"}]
    monkeypatch.setattr(server._audit, "read_events", lambda **kwargs: rows)
    result = server._trend_impl(1.0)
    assert result["samples_truncated"] is False
    assert len(result["samples"]) == 1


def test_trend_summary_says_unknown_when_the_newest_sample_has_no_value(monkeypatch):
    rows = [{"ts": "2026-07-19T00:00:00Z", "type": "sample", "free_mb": 900,
             "state": "ok"},
            {"ts": "2026-07-19T00:00:01Z", "type": "sample", "free_mb": None,
             "state": "ok"}]
    monkeypatch.setattr(server._audit, "read_events", _oldest_first(rows))
    result = server._trend_impl(1.0)
    assert result["latest_free_mb"] is None
    assert "now unknown" in result["summary"]


def test_a_stalled_driver_refuses_an_unload_and_frees_its_slot(monkeypatch):
    """``busy=None`` protects nothing, so no answer must not read as it."""
    def stalled(pids, index):
        raise server._nvml.Stalled("GPU reading did not finish within 5 s")

    backend = FakeResidencyBackend()
    monkeypatch.setattr(server, "_ollama", backend)
    monkeypatch.setattr(server, "runner_pid_map", lambda: {"m:latest": (5,)})
    monkeypatch.setattr(server._nvml, "nvml_busy_map", stalled)
    refused = server._unload_impl("m", False, "me")
    _validate_tool_output("unload", refused)
    assert refused["outcome"] == "refused" and refused["detail"] == (
        "Cannot tell whether the model is busy: GPU reading did not finish within 5 s; "
        "force=True overrides protection")
    assert backend.calls == [] and server._claims.list_coordination()["operations"] == []
    assert server._unload_impl("m", True, "me")["ok"] and len(backend.calls) == 1


def test_a_ledger_errors_text_is_returned_but_never_audited(monkeypatch):
    """It can name a file under the user's profile, and the audit is kept (#50)."""
    path = r"C:\Users\someone\claims.json.lock"
    events = []
    monkeypatch.setattr(server, "_AUDIT_ON", True)
    monkeypatch.setattr(server._audit, "log_action", lambda **event: events.append(event))

    def unreadable():
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(server, "_snapshot", unreadable)
    result = server._unload_impl("m", False, "me")
    assert result["reason"] == "coordination_error" and "someone" in result["detail"]
    assert events[0]["detail"] == "coordination_error"
    assert "someone" not in repr(events)


def test_an_unreachable_target_is_refused_in_structured_output(monkeypatch):
    monkeypatch.setattr(server, "_gpu_reading", gpu_fn([{"free_mb": 4096, "total_mb": 24576}]))
    result = server._ensure_free_impl(48, False, "me")
    _validate_tool_output("ensure_free", result)
    assert result["outcome"] == "refused" and result["reason"] == "exceeds_capacity"
    assert "no models evicted" in result["summary"]


@pytest.mark.parametrize("keep_alive", ["-1", "5m", "1h30m", "0.5h", "0h1s", "1ms", "0.001s"])
def test_every_duration_that_keeps_a_model_loaded_is_accepted(keep_alive):
    assert server._valid_keep_alive(keep_alive)


def test_unloading_one_tag_respects_a_claim_on_another_of_the_same_runner(monkeypatch):
    backend = FakeResidencyBackend()
    monkeypatch.setattr(server, "_ollama", backend)
    monkeypatch.setattr(server, "runner_pid_map", lambda: {"m:latest": (5,), "copy:latest": (5,)})
    monkeypatch.setattr(server._nvml, "nvml_busy_map", lambda pids, index: {5: None})
    held = server._claim_impl("copy", "another session", "work", 600)
    refused = server._unload_impl("m", False, "me")
    assert refused["outcome"] == "refused" and backend.calls == []
    assert [c["claim_id"] for c in refused["claims"]] == [held["claim_id"]]
