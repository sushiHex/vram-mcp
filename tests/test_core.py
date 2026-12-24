"""Tests for vram_mcp.core — pure orchestration with injected fakes."""

import pytest

from _fakes import FakeResidencyBackend, gpu_fn, procs_fn
from vram_mcp import core, wddm
from vram_mcp.observations import Observation, gpu_scope


_MB = 1024 * 1024

# What a collector that reads driver paging reports: a quiet window, and one
# where the System process kept an engine busy in most seconds.
QUIET_PAGING = {"sustained": False, "active_seconds": 0, "seconds": 10,
                "peak_percent": 0.4}
SUSTAINED_PAGING = {"sustained": True, "active_seconds": 8, "seconds": 10,
                    "peak_percent": 41.5}


def paging_fn(*percents):
    """A paging collector whose window holds ``percents`` (quiet by default)."""
    window = wddm.Paging(tuple((1.0, p) for p in (percents or (0.0,) * 10)))
    return lambda: Observation(window, "wddm:pdh", scope=gpu_scope(0))


def paging_gap(error):
    """A paging collector that could not read the driver."""
    return lambda: Observation.unavailable("wddm:pdh", error, scope=gpu_scope(0))


def gb_bytes(gb):
    return int(gb * 1024 * _MB)


class FakeOllama:
    """Fake OllamaClient: canned residency + records unload() calls."""

    def __init__(self, models=None):
        self._models = models or []
        self.unloaded = []

    def observe_loaded(self):
        return Observation(list(self._models), "ollama:/api/ps")

    def unload(self, model):
        self.unloaded.append(model)
        return True

    def evict(self, model):
        """An ``ensure_free`` evict_fn: unload, and report it as server does."""
        ok = self.unload(model)
        return {"model": model, "ok": ok, "outcome": "succeeded" if ok else "failed"}


def gpu_fn_sequence(free_values):
    """gpu_status_fn yielding a new free value on each successive call."""
    calls = {"i": 0}

    def _fn():
        i = min(calls["i"], len(free_values) - 1)
        calls["i"] += 1
        val = free_values[i]
        if val is None:
            return Observation.unavailable("gpu", "No GPU reading", scope=gpu_scope(0))
        return gpu_fn([{"index": 0, "name": "GPU", "total_mb": 24000,
                        "used_mb": 24000 - val, "free_mb": val}])()
    return _fn


def gpu_fn_const(free_mb):
    """gpu_status_fn returning a single GPU with fixed free VRAM."""
    return gpu_fn_sequence([free_mb])


# ---- combined_status --------------------------------------------------------

def test_a_reading_that_lists_no_gpu_covers_no_capacity():
    status = core.combined_status(lambda: Observation([], "nvml"), FakeOllama([]))
    assert status["observations"]["gpu"]["status"] == "available"
    assert status["free_mb"] is None
    assert status["pressure"]["coverage"]["capacity"] is False


def test_combined_status():
    models = [
        {"name": "big", "size": gb_bytes(8), "size_vram": gb_bytes(8),
         "expires_at": "2026-07-11T10:00:00Z"},
    ]
    status = core.combined_status(gpu_fn_const(6000), FakeOllama(models))
    assert status["free_mb"] == 6000
    assert len(status["gpus"]) == 1
    assert status["loaded"] == [
        {"name": "big", "size_vram_mb": 8192, "total_size_mb": 8192,
         "offloaded_to_cpu": False, "expires_at": "2026-07-11T10:00:00Z",
         "context_length": None},
    ]


def test_combined_status_keeps_each_models_context_length():
    """warm compares it with a requested num_ctx; dropping it here made every
    resident model look like it was loaded at an unknown context."""
    models = [{"name": "m", "size": gb_bytes(8), "size_vram": gb_bytes(8),
               "expires_at": None, "context_length": 65536}]
    status = core.combined_status(gpu_fn_const(6000), FakeOllama(models))
    assert status["loaded"][0]["context_length"] == 65536


@pytest.mark.parametrize("raw", [True, False, 4096.0, 0, -1, "4096", None])
def test_a_context_length_that_is_not_a_positive_int_is_unknown(raw):
    """True == 1 and 4096.0 == 4096 in Python, so an unvalidated value could
    match a requested num_ctx it never described."""
    models = [{"name": "m", "size": gb_bytes(8), "size_vram": gb_bytes(8),
               "expires_at": None, "context_length": raw}]
    status = core.combined_status(gpu_fn_const(6000), FakeOllama(models))
    assert status["loaded"][0]["context_length"] is None


def test_combined_status_no_gpu():
    status = core.combined_status(gpu_fn_const(None), FakeOllama([]))
    assert status["gpus"] == []
    assert status["free_mb"] is None
    assert status["loaded"] == []


def test_failed_model_read_is_unknown_not_empty_or_healthy():
    status = core.combined_status(gpu_fn_const(6000), FakeResidencyBackend(loaded_known=False))
    assert status["loaded"] is None
    assert status["pressure"]["state"] == "unknown"
    assert status["observations"]["ollama"]["status"] == "unavailable"


def test_unrelated_gpu_does_not_hide_selected_device_pressure():
    reading = Observation([{"index": 0, "free_mb": 128}, {"index": 1, "free_mb": 24000}],
                          "gpu", scope=gpu_scope(0))
    status = core.combined_status(lambda: reading, FakeOllama())
    assert status["free_mb"] == 128
    assert status["pressure"]["state"] == "tight"


def test_other_device_process_reading_cannot_invent_local_spill():
    gpu = Observation([{"index": 0, "free_mb": 2048}], "gpu", scope=gpu_scope(0))
    processes = Observation([{"pid": 10, "non_local_mb": 8000}], "nvml", scope=gpu_scope(1))
    status = core.combined_status(lambda: gpu, FakeOllama(), procinfo_fn=lambda: processes)
    assert status["other_processes"] is None
    assert status["pressure"]["non_local_mb"] is None
    assert status["pressure"]["unexplained_spill_mb"] is None
    assert status["pressure"]["state"] != "thrashing"


def test_missing_model_memory_is_not_reported_as_zero():
    status = core.combined_status(gpu_fn_const(6000), FakeOllama([{"name": "m"}]))
    assert status["loaded"][0]["size_vram_mb"] is None
    assert status["loaded"][0]["offloaded_to_cpu"] is None


# ---- offload detection -------------------------------------------------------

def test_loaded_models_detects_cpu_offload():
    models = [
        {"name": "partial", "size": gb_bytes(10), "size_vram": gb_bytes(6),
         "expires_at": None},
    ]
    status = core.combined_status(gpu_fn_const(4000), FakeOllama(models))
    entry = status["loaded"][0]
    assert entry["total_size_mb"] == 10240
    assert entry["size_vram_mb"] == 6144
    assert entry["offloaded_to_cpu"] is True


# ---- Snapshot ------------------------------------------------------------------

def _snap(all_claims=None, pid_map=None, busy_map=None, **fields):
    """``pid_map`` may give one runner's PID bare, as most models have one."""
    pids = {name: (pid,) if isinstance(pid, int) else pid
            for name, pid in (pid_map or {}).items()}
    return core.Snapshot(all_claims or [], pids, busy_map or {}, **fields)


@pytest.mark.parametrize("readings, busy", [
    ((False, True), True), ((None, True), True), ((False, None), None),
    ((False, False), False), ((), None)])
def test_a_model_is_busy_if_any_runner_that_may_serve_it_is(readings, busy):
    """Two servers running one model: which of them is ours cannot be told."""
    snap = _snap(pid_map={"m": tuple(range(len(readings)))}, busy_map=dict(enumerate(readings)))
    assert snap.busy_for("m") is busy
    assert core.is_protected("m", snap)[0] is (busy is True)


def test_a_claim_on_any_tag_protects_the_runner_its_aliases_share():
    """Ollama evicts by the model file, so unloading one tag unloads them all."""
    held = {"kind": "model", "model": "Copy", "owner": "x"}
    snap = _snap([held], {"m:latest": 5, "copy:latest": 5, "other:latest": 6})
    assert core.is_protected("m:latest", snap)[0] is True
    assert snap.claims_for("m:latest") == snap.claims_for("copy:latest") == [held]
    assert core.is_protected("other:latest", snap)[0] is False
    assert core.is_protected("m:latest", _snap([held]))[0] is False    # no runner matched


def test_a_driver_that_did_not_answer_protects_only_models_with_a_runner():
    snap = _snap(pid_map={"m": 5}, busy_error="the driver stalled")
    protected, detail = core.is_protected("m", snap)
    assert protected and detail["busy"] is None
    assert detail["detail"] == "Cannot tell whether the model is busy: the driver stalled"
    assert core.is_protected("other", snap)[0] is False


# ---- attach_coordination ---------------------------------------------------------

def test_attach_coordination_adds_claims_and_busy():
    loaded = [{"name": "m1"}, {"name": "m2"}]
    snap = _snap(all_claims=[{"model": "m1", "owner": "x"}],
                 pid_map={"m1": 123}, busy_map={123: True})
    result = core.attach_coordination(loaded, snap)
    assert result[0]["claims"] == [{"model": "m1", "owner": "x"}]
    assert result[0]["busy"] is True
    assert result[1]["claims"] == []
    assert result[1]["busy"] is None   # no pid -> undetermined, never guessed


# ---- pressure ---------------------------------------------------------------

GPUS_OK = [{"index": 0, "total_mb": 24576, "used_mb": 4000, "free_mb": 20576}]
GPUS_TIGHT = [{"index": 0, "total_mb": 24576, "used_mb": 24400, "free_mb": 176}]


def _pressure(gpus, loaded, procs, **fields):
    """``pressure`` where the device total is exactly what the rows report."""
    return core.pressure(gpus, loaded, procs,
                         non_local_total_mb=sum(p["non_local_mb"] for p in procs), **fields)


def test_pressure_ok():
    p = core.pressure(GPUS_OK, [], [])
    assert p["state"] == "ok"
    assert p["paging"] is None
    assert p["non_local_mb"] is None      # no total was measured


def test_pressure_tight_when_free_low():
    assert core.pressure(GPUS_TIGHT, [], [])["state"] == "tight"


def test_pressure_degraded_on_cpu_offload():
    loaded = [{"name": "qwen3:32b", "offloaded_to_cpu": True}]
    p = core.pressure(GPUS_OK, loaded, [])
    assert p["state"] == "degraded"
    assert p["offloaded_models"] == ["qwen3:32b"]


def test_pressure_thrashing_beats_degraded():
    loaded = [{"name": "qwen3:32b", "offloaded_to_cpu": True}]
    p = core.pressure(GPUS_OK, loaded, [], paging=SUSTAINED_PAGING)
    assert p["state"] == "thrashing"
    assert p["paging"] == SUSTAINED_PAGING
    assert "8 of the last 10 seconds" in p["detail"]
    assert "41.5%" in p["detail"]


def test_pressure_thrashing_beats_tight():
    p = core.pressure(GPUS_TIGHT, [], [], paging=SUSTAINED_PAGING)
    assert p["state"] == "thrashing"


def test_pressure_quiet_paging_does_not_hide_other_states():
    assert core.pressure(GPUS_TIGHT, [], [], paging=QUIET_PAGING)["state"] == "tight"
    loaded = [{"name": "qwen3:32b", "offloaded_to_cpu": True}]
    assert core.pressure(GPUS_OK, loaded, [], paging=QUIET_PAGING)["state"] == "degraded"
    p = core.pressure(GPUS_OK, [], [], paging=QUIET_PAGING)
    assert p["state"] == "ok"
    assert p["paging"] == QUIET_PAGING


def test_pressure_sustained_paging_is_thrashing_with_or_without_non_local_memory():
    """The verdict follows the driver's measured paging, not the non-local
    figure: none of it, or 4 GiB of it, changes nothing."""
    bare = core.pressure(GPUS_OK, [], [], paging=SUSTAINED_PAGING)
    heavy = _pressure(GPUS_OK, [], [{"pid": 1, "non_local_mb": 4096}],
                      paging=SUSTAINED_PAGING)
    assert bare["state"] == heavy["state"] == "thrashing"


def test_pressure_sustained_paging_is_thrashing_when_free_vram_is_unreadable():
    p = core.pressure([{"index": 0, "free_mb": None}], [], [], paging=SUSTAINED_PAGING)
    assert p["free_mb"] is None
    assert p["state"] == "thrashing"


# The live shape this machine runs: a 32B model deliberately part-offloaded on
# a 24 GB card. On Windows/WDDM the runner's CPU-side layers are reported as
# that PROCESS's "Non Local Usage", so its non-local MB is explained memory,
# not driver paging.
RUNNER_PID = 41508
QWEN_TOTAL_MB = 27802
QWEN_VRAM_MB = 22281
QWEN_OFFLOAD_MB = QWEN_TOTAL_MB - QWEN_VRAM_MB   # 5521


def _offloaded_model(name="qwen3:32b"):
    return {"name": name, "total_size_mb": QWEN_TOTAL_MB,
            "size_vram_mb": QWEN_VRAM_MB, "offloaded_to_cpu": True}


def test_pressure_runner_non_local_within_its_offload_is_not_paging():
    """The steady state of a 32B on a 24 GB card: the runner's non-local MB is
    the deliberate CPU offload seen from the driver's side. Calling that
    'the driver is paging' is a false statement of fact."""
    procs = [{"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 3906}]
    p = _pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                  runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB})
    assert p["state"] == "degraded"
    assert p["paging"] is None
    assert p["explained_offload_mb"] == 3906
    assert p["unexplained_spill_mb"] == 0
    assert p["non_local_mb"] == 3906          # the total is still reported
    assert "not paging" in p["detail"]


def test_pressure_runner_non_local_beyond_its_offload_is_reported_not_graded():
    """Non-local memory is a quantity, not a symptom: a runner holding more than
    its offload explains is reported as unexplained, but only measured paging
    reads as thrashing."""
    procs = [{"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 9000}]
    p = _pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                  runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB})
    assert p["state"] == "degraded"
    assert p["explained_offload_mb"] == QWEN_OFFLOAD_MB
    assert p["unexplained_spill_mb"] == 9000 - QWEN_OFFLOAD_MB
    paged = _pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                      runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB},
                      paging=SUSTAINED_PAGING)
    assert paged["state"] == "thrashing"


def test_pressure_non_runner_non_local_is_unexplained_not_thrashing():
    """Nothing explains another process's non-local memory, so it is reported
    as unexplained; without measured paging it does not make a verdict."""
    procs = [{"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 3906},
             {"pid": 3220, "size_mb": 4000, "non_local_mb": 4096}]
    p = _pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                  runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB})
    assert p["state"] == "degraded"
    assert p["unexplained_spill_mb"] == 4096
    assert p["explained_offload_mb"] == 3906
    assert p["non_local_mb"] == 3906 + 4096


def test_pressure_sums_runner_excess_and_other_processes():
    procs = [{"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 9000},
             {"pid": 3220, "size_mb": 4000, "non_local_mb": 4096}]
    p = _pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                  runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB})
    assert p["state"] == "degraded"
    assert p["unexplained_spill_mb"] == (9000 - QWEN_OFFLOAD_MB) + 4096
    assert p["explained_offload_mb"] == QWEN_OFFLOAD_MB


def test_pressure_unknown_runner_pids_attribute_nothing():
    """Without a runner map (no snapshot) every row is 'other' — the honest
    fallback: we cannot prove anything explains the non-local memory."""
    procs = [{"pid": RUNNER_PID, "non_local_mb": 3906}]
    p = _pressure(GPUS_TIGHT, [_offloaded_model()], procs)
    assert p["unexplained_spill_mb"] == 3906
    assert p["explained_offload_mb"] == 0
    assert p["state"] == "degraded"


# A full GPU that is not overcommitted already holds more desktop non-local
# memory than it has free VRAM, so neither the amount nor its ratio to free VRAM
# says anything about paging.
GPUS_ROOMY = [{"index": 0, "total_mb": 24576, "used_mb": 21894, "free_mb": 2682}]


def test_pressure_small_non_local_with_room_is_ok():
    """The live false alarm: 386 MB non-local spread across ordinary desktop
    apps while 2682 MB is free."""
    procs = [{"pid": 32220, "non_local_mb": 244},   # UnrealEditor
             {"pid": 19808, "non_local_mb": 82},    # a CUDA python job
             {"pid": 26344, "non_local_mb": 30},
             {"pid": 27004, "non_local_mb": 12},
             {"pid": 29572, "non_local_mb": 10},
             {"pid": 1500, "non_local_mb": 8}]
    p = _pressure(GPUS_ROOMY, [], procs)
    assert p["unexplained_spill_mb"] == 386   # still reported, just not graded
    assert p["state"] == "ok"


def test_pressure_large_non_local_without_paging_is_not_thrashing():
    """More non-local memory than free VRAM used to read as paging. A full,
    healthy desktop GPU does exactly that, so it is only `tight` (free < 1024)."""
    p = _pressure(GPUS_TIGHT, [], [{"pid": 1, "non_local_mb": 3949}])
    assert p["unexplained_spill_mb"] == 3949
    assert p["state"] == "tight"
    quiet = _pressure(GPUS_TIGHT, [], [{"pid": 1, "non_local_mb": 3949}],
                      paging=QUIET_PAGING)
    assert quiet["state"] == "tight"


def test_pressure_large_non_local_with_free_vram_unreadable_is_unknown_not_thrashing():
    p = _pressure([{"index": 0, "free_mb": None}], [],
              [{"pid": 1, "non_local_mb": 4096}])
    assert p["free_mb"] is None
    assert p["state"] == "unknown"


def test_runner_offloads_maps_pid_to_deliberate_offload():
    loaded = [_offloaded_model(), {"name": "small", "total_size_mb": 4096,
                                   "size_vram_mb": 4096, "offloaded_to_cpu": False}]
    snap = _snap(pid_map={"qwen3:32b": RUNNER_PID, "small": 777})
    assert core.runner_offloads(loaded, snap) == {RUNNER_PID: QWEN_OFFLOAD_MB,
                                                  777: 0}


def test_runner_offloads_skips_uncorrelated_models():
    """A model whose runner PID could not be resolved entitles nobody."""
    assert core.runner_offloads([_offloaded_model()], _snap(pid_map={})) == {}


@pytest.mark.parametrize("sizes", [
    {"size": gb_bytes(6)}, {"size_vram": gb_bytes(6)}, {"size": gb_bytes(6), "size_vram": -_MB},
    {"size": gb_bytes(6), "size_vram": gb_bytes(7)}])
def test_a_model_with_missing_or_impossible_sizes_explains_no_offload(sizes):
    """A missing ``size_vram`` used to count the whole model as explained."""
    loaded = core._loaded_models([{"name": "m", **sizes}])
    assert core.runner_offloads(loaded, _snap(pid_map={"m": 5})) == {5: 0}


@pytest.mark.parametrize("size, vram, offloaded", [
    (8 * _MB, 8 * _MB, False), (8 * _MB + 1, 8 * _MB, True),
    (8 * _MB, None, None), (0, 0, None), (_MB, 2 * _MB, None)])
def test_offloaded_to_cpu_follows_the_rule_warm_reports(size, vram, offloaded):
    """``partial_fit`` and ``offloaded_to_cpu`` describe one model alike."""
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama([{"name": "m", "size": size, "size_vram": vram}]))
    assert status["loaded"][0]["offloaded_to_cpu"] is offloaded


def test_combined_status_live_offload_shape_is_degraded_not_thrashing():
    """End-to-end wiring of the shipped defect: full process table + resolved
    runner PID + a deliberately offloaded model must read 'degraded'."""
    models = [{"name": "qwen3:32b", "size": 29153380267,
               "size_vram": 23363762257, "expires_at": None}]
    status = core.combined_status(
        gpu_fn([{"index": 0, "total_mb": 24576, "used_mb": 24017, "free_mb": 559}]),
        FakeOllama(models),
        snapshot_fn=lambda correlate: _snap(pid_map={"qwen3:32b": RUNNER_PID}),
        procinfo_fn=procs_fn([
            {"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 3906},
            {"pid": 9968, "size_mb": 671, "non_local_mb": 3},
        ]),
    )
    p = status["pressure"]
    assert p["state"] == "degraded"
    assert p["paging"] is None
    assert p["unexplained_spill_mb"] == 3
    assert p["explained_offload_mb"] == 3906


def test_pressure_reports_small_non_local_without_grading_it():
    procs = [{"pid": 1, "non_local_mb": 10}, {"pid": 2, "non_local_mb": 20}]
    p = _pressure(GPUS_OK, [], procs)
    assert p["non_local_mb"] == 30
    assert p["state"] == "ok"


def test_pressure_tolerates_none_values():
    procs = [{"pid": 1, "non_local_mb": None}, {"pid": 2}]
    p = core.pressure([{"index": 0, "free_mb": None}], [{"name": None}], procs,
                      non_local_total_mb=0)
    assert p["non_local_mb"] == 0
    assert p["free_mb"] is None
    assert p["state"] == "unknown"


def test_combined_status_includes_pressure():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=procs_fn([]),
        paging_fn=paging_fn(),
    )
    assert status["pressure"]["state"] == "ok"


# ---- `ok` is earned, not defaulted to ---------------------------------------
#
# `ok` asserts that nothing is wrong, so it needs the Ollama residency and the
# driver's paging to have been read. Where no collector reads paging (anywhere
# but Windows/WDDM) or it is not yet readable, a healthy verdict would be an
# assertion about something never measured. Non-local memory is not required:
# it is reported, never graded.

def _blind_to_non_local(rows=()):
    """A process reading from a platform that cannot see non-local memory."""
    return lambda: Observation(list(rows), "procs",
                               coverage={"non_local_memory": False})


def test_ok_is_withheld_when_paging_could_not_be_ruled_out():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=procs_fn([]),
    )
    pressure = status["pressure"]
    assert pressure["state"] == "unknown"
    assert pressure["detail"] == (
        "Driver paging is unavailable, so it cannot be ruled out "
        "(no collector reads driver paging on this platform).")
    assert pressure["coverage"]["paging"] is False
    assert pressure["paging"] is None
    assert "paging" not in status["observations"]


def test_ok_withheld_detail_carries_the_paging_reading_error():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=procs_fn([]),
        paging_fn=paging_gap("paging history is still being collected (2 of 5 s)"),
    )
    assert status["pressure"]["state"] == "unknown"
    assert status["pressure"]["detail"] == (
        "Driver paging is unavailable, so it cannot be ruled out "
        "(paging history is still being collected (2 of 5 s)).")
    assert status["pressure"]["coverage"]["paging"] is False
    assert status["observations"]["paging"]["status"] == "unavailable"


def test_a_negative_non_local_reading_explains_nothing():
    pressure = core.pressure(
        GPUS_OK, [], [{"pid": 7, "size_mb": None, "non_local_mb": -1, "kind": "compute"}],
        runner_offloads={7: 100}, non_local_total_mb=5)
    assert (pressure["explained_offload_mb"], pressure["unexplained_spill_mb"]) == (0, 5)


def test_missing_residency_is_reported_before_missing_paging_coverage():
    """Both requirements unmet: the reason names the nearer one rather than
    whichever branch happens to run first."""
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeResidencyBackend(loaded_known=False), procinfo_fn=procs_fn([]),
    )
    assert status["pressure"]["state"] == "unknown"
    assert status["pressure"]["detail"] == "Ollama residency is unavailable."


def test_missing_paging_coverage_does_not_suppress_tight():
    """`tight` rests on a capacity reading it did observe. Downgrading it would
    discard a fact, not withhold a guess."""
    status = core.combined_status(
        gpu_fn(GPUS_TIGHT), FakeOllama([]), procinfo_fn=procs_fn([]),
    )
    assert status["pressure"]["state"] == "tight"


def test_missing_paging_coverage_does_not_suppress_degraded():
    models = [{"name": "m1", "size": gb_bytes(20), "size_vram": gb_bytes(16),
               "expires_at": None}]
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama(models),
        snapshot_fn=lambda correlate: _snap(pid_map={"m1": 555}),
        procinfo_fn=_blind_to_non_local([{"pid": 555, "size_mb": 16384}]),
    )
    assert status["pressure"]["state"] == "degraded"
    assert status["pressure"]["offloaded_models"] == ["m1"]


def _placed(pid_map, *, vram=16, procs=None, snapshot_fn=None):
    """The verdict on one 20 GB model, on a GPU with nothing else wrong."""
    return core.combined_status(
        gpu_fn(GPUS_OK),
        FakeOllama([{"name": "m", "size": gb_bytes(20),
                     "size_vram": None if vram is None else gb_bytes(vram)}]),
        snapshot_fn=snapshot_fn or (lambda correlate: _snap(pid_map=pid_map)),
        procinfo_fn=procs or procs_fn([{"pid": 5}]), paging_fn=paging_fn(),
    )["pressure"]


def _unreadable_ledger(correlate):
    raise ValueError("claim ledger is corrupt")


@pytest.mark.parametrize("case", [
    {"pid_map": {}},                                                    # runner not matched
    {"pid_map": {}, "snapshot_fn": _unreadable_ledger},
    {"pid_map": {"m": 5}, "procs": lambda: Observation.unavailable("procs", "unreadable")},
    {"pid_map": {"m": 9}, "procs": lambda: Observation(                 # half a process table
        [{"pid": 5}], "procs", scope=gpu_scope(0),
        coverage={"compute_processes": False, "graphics_processes": True})},
    {"pid_map": {"m": 9}, "procs": lambda: Observation(                 # or one that does not say
        [{"pid": 5}], "procs", scope=gpu_scope(0))},
    {"pid_map": {"m": (5, 9)}}, {"pid_map": {"m": (9, 5)}},             # one of two is here
    {"pid_map": {"m": 5}, "vram": None},                                # here, sizes unreported
])
def test_ok_is_not_earned_with_a_model_that_may_be_offloaded_from_this_gpu(case):
    verdict = _placed(**case)
    assert verdict["state"] == "unknown"
    assert verdict["detail"] == (
        "Cannot tell whether part of these models was moved off this GPU: m.")


@pytest.mark.parametrize("case", [
    {"pid_map": {"m": 9}},                   # its runner is on another GPU
    {"pid_map": {}, "vram": 20},             # wholly in VRAM, wherever it is
])
def test_ok_survives_a_model_that_is_elsewhere_or_whole(case):
    assert _placed(**case)["state"] == "ok"


@pytest.mark.parametrize("pids", [(5, 6), (6, 5)])
def test_runners_that_are_all_on_this_gpu_place_their_model_here(pids):
    assert _placed({"m": pids}, procs=procs_fn([{"pid": 5}, {"pid": 6}]))["state"] == "degraded"


def test_a_stalled_driver_leaves_the_claims_readable():
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama([{"name": "m", "size_vram": gb_bytes(4)}]),
        snapshot_fn=lambda correlate: _snap([{"model": "m", "owner": "x"}], {"m": 5},
                                            busy_error="the driver stalled"))
    assert status["loaded"][0]["claims"] == [{"model": "m", "owner": "x"}]
    assert status["loaded"][0]["busy"] is None
    coordination = status["observations"]["coordination"]
    assert coordination["status"] == "available"
    assert coordination["gaps"] == {"busy": "the driver stalled"}


def test_ok_survives_when_every_requirement_is_covered():
    """The downgrade must not fire on a platform that CAN see paging and
    reports none — that is a measurement, not an absence."""
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]),
        procinfo_fn=procs_fn([{"pid": 999, "size_mb": 100, "non_local_mb": 0}]),
        paging_fn=paging_fn(),
    )
    assert status["pressure"]["state"] == "ok"
    assert status["pressure"]["coverage"]["paging"] is True
    assert status["pressure"]["paging"]["sustained"] is False
    assert status["observations"]["paging"]["status"] == "available"


def test_ok_does_not_need_non_local_coverage_when_paging_is_read():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=_blind_to_non_local(),
        paging_fn=paging_fn(),
    )
    pressure = status["pressure"]
    assert pressure["state"] == "ok"
    assert pressure["coverage"]["non_local_memory"] is False
    # The figures stay null rather than reading as a measured zero.
    assert pressure["unexplained_spill_mb"] is None
    assert pressure["non_local_mb"] is None


def test_ok_with_full_coverage_and_integer_non_local_readings():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 100, "size_mb": None, "non_local_mb": 40, "kind": "compute"},
             {"pid": 900, "size_mb": None, "non_local_mb": 0, "kind": "wddm"}]),
        paging_fn=paging_fn(),
    )
    assert status["pressure"]["state"] == "ok"


def test_sustained_paging_reads_thrashing_through_combined_status():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=procs_fn([]),
        paging_fn=paging_fn(*[20.0] * 8, 0.0, 0.0),
    )
    pressure = status["pressure"]
    assert pressure["state"] == "thrashing"
    assert pressure["paging"] == {"sustained": True, "active_seconds": 8,
                                  "seconds": 10, "peak_percent": 20.0}
    assert pressure["coverage"]["paging"] is True


def test_sustained_paging_is_thrashing_even_without_other_coverage():
    """`thrashing` rests on the paging it measured; missing residency does not
    downgrade it."""
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeResidencyBackend(loaded_known=False),
        procinfo_fn=_blind_to_non_local(),
        paging_fn=paging_fn(*[20.0] * 10),
    )
    assert status["pressure"]["state"] == "thrashing"


def test_unexplained_wddm_row_exceeding_free_vram_is_not_thrashing():
    """The false positive this verdict used to give: a full GPU already holds
    more non-local memory than it has free, with no paging."""
    status = core.combined_status(
        gpu_fn(GPUS_TIGHT), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 900, "size_mb": None, "non_local_mb": 2048, "kind": "wddm"}]),
        paging_fn=paging_fn(),
    )
    pressure = status["pressure"]
    assert pressure["state"] == "tight"
    assert pressure["unexplained_spill_mb"] == 2048


def test_wddm_row_below_free_vram_is_ok_without_paging():
    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 900, "size_mb": None, "non_local_mb": 2048, "kind": "wddm"}]),
        paging_fn=paging_fn(),
    )
    assert status["pressure"]["state"] == "ok"


# ---- a measured adapter total: rows only attribute it ------------------------

def test_memory_no_row_accounts_for_is_unexplained_but_not_thrashing():
    status = core.combined_status(
        gpu_fn_const(1000), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 900, "size_mb": None, "non_local_mb": 10, "kind": "wddm"}],
            2048),
        paging_fn=paging_fn(),
    )
    p = status["pressure"]
    assert p["unexplained_spill_mb"] == 2048      # the total, not the 10 MB rows
    assert p["non_local_mb"] == 2048
    assert p["state"] == "tight"                  # free < 1024, no paging


def test_hidden_memory_with_room_to_spare_is_ok_and_covered():
    status = core.combined_status(
        gpu_fn_const(20000), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 900, "size_mb": None, "non_local_mb": 10, "kind": "wddm"}],
            2048),
        paging_fn=paging_fn(),
    )
    p = status["pressure"]
    assert p["state"] == "ok"
    assert p["unexplained_spill_mb"] == 2048       # reported, just not graded
    assert p["coverage"]["non_local_memory"] is True


def test_row_without_reading_is_covered_when_the_adapter_total_is_known():
    status = core.combined_status(
        gpu_fn_const(20000), FakeOllama([]),
        procinfo_fn=procs_fn(
            [{"pid": 900, "size_mb": None, "non_local_mb": None, "kind": "wddm"}],
            0),
        paging_fn=paging_fn(),
    )
    assert status["pressure"]["coverage"]["non_local_memory"] is True
    assert status["pressure"]["state"] == "ok"


def test_runner_offload_is_still_explained_under_a_total():
    models = [{"name": "m", "size": 13000 * _MB, "size_vram": 10000 * _MB}]
    status = core.combined_status(
        gpu_fn_const(500), FakeOllama(models),
        snapshot_fn=lambda correlate: _snap(pid_map={"m": 999}),
        procinfo_fn=procs_fn(
            [{"pid": 999, "size_mb": 10000, "non_local_mb": 3000,
              "kind": "compute"}], 3010),
        paging_fn=paging_fn(),
    )
    p = status["pressure"]
    assert p["explained_offload_mb"] == 3000
    assert p["unexplained_spill_mb"] == 10
    assert p["non_local_mb"] == 3010
    assert p["state"] == "degraded"


def test_pressure_total_below_explained_never_goes_negative():
    """Rows that double-count (or a stale total) must not yield negative spill."""
    procs = [{"pid": RUNNER_PID, "size_mb": 22371, "non_local_mb": 3906}]
    p = core.pressure(GPUS_TIGHT, [_offloaded_model()], procs,
                      runner_offloads={RUNNER_PID: QWEN_OFFLOAD_MB},
                      non_local_total_mb=1000)
    assert p["explained_offload_mb"] == 1000      # clamped to the measurement
    assert p["unexplained_spill_mb"] == 0
    assert p["non_local_mb"] == 1000


def test_double_counted_rows_cannot_push_unexplained_above_the_total():
    """Two processes each report one shared 2 GiB allocation, and a third
    process another 2 GiB, while the adapter measures 3 GiB. The rows add up to
    6 GiB, but what is unexplained cannot exceed the 3 GiB the adapter holds."""
    procs = [{"pid": 1, "non_local_mb": 2048}, {"pid": 2, "non_local_mb": 2048},
             {"pid": 3, "non_local_mb": 2048}]
    p = core.pressure([{"free_mb": 512}], [], procs,
                      runner_offloads={1: 1024}, non_local_total_mb=3072)
    assert p["non_local_mb"] == 3072
    assert p["unexplained_spill_mb"] <= p["non_local_mb"]
    assert p["explained_offload_mb"] == 1024
    assert p["unexplained_spill_mb"] == 3072 - 1024
    assert p["explained_offload_mb"] + p["unexplained_spill_mb"] == 3072


def test_explained_and_unexplained_always_add_up_to_a_measured_total():
    procs = [{"pid": 1, "non_local_mb": 2048}, {"pid": 2, "non_local_mb": 2048},
             {"pid": 3, "non_local_mb": 1024}]
    for total in (0, 500, 3072, 5120, 9000):
        p = core.pressure([{"free_mb": 512}], [], procs,
                          runner_offloads={1: 2048, 2: 2048}, non_local_total_mb=total)
        assert p["non_local_mb"] == total
        assert 0 <= p["unexplained_spill_mb"] <= total
        assert p["explained_offload_mb"] + p["unexplained_spill_mb"] == total


# ---- combined_status full wiring -------------------------------------------------

def test_combined_status_full_wiring():
    models = [{"name": "m1", "size": gb_bytes(4), "size_vram": gb_bytes(4),
              "expires_at": None}]
    snap = _snap(all_claims=[{"model": "m1", "owner": "x"}],
                 pid_map={"m1": 555}, busy_map={555: True})
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama(models),
        snapshot_fn=lambda correlate: snap,
        procinfo_fn=procs_fn([
            {"pid": 555, "size_mb": 4096, "kind": "compute"},
            {"pid": 999, "size_mb": 100, "kind": "graphics"},
        ]),
    )
    entry = status["loaded"][0]
    assert entry["claims"] == [{"model": "m1", "owner": "x"}]
    assert entry["busy"] is True
    # pid 555 IS the "m1" runner -> excluded from other_processes; pid 999 stays.
    assert status["other_processes"] == [{"pid": 999, "size_mb": 100, "kind": "graphics"}]


def test_combined_status_other_processes_from_procinfo():
    models = [{"name": "m1", "size": gb_bytes(4), "size_vram": gb_bytes(4), "expires_at": None}]
    snap = _snap(pid_map={"m1": 555})
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama(models),
        snapshot_fn=lambda correlate: snap,
        procinfo_fn=procs_fn([
            {"pid": 555, "size_mb": 4096, "name": "llama-server.exe", "cmdline": "...", "kind": "compute"},
            {"pid": 999, "size_mb": 14492, "name": "python.exe", "cmdline": "python train.py", "kind": "compute"},
        ]),
    )
    # pid 555 is the m1 runner -> excluded; 999 stays, WITH its size + name.
    assert status["other_processes"] == [
        {"pid": 999, "size_mb": 14492, "name": "python.exe",
         "cmdline": "python train.py", "kind": "compute"},
    ]


def test_combined_status_flags_runners_the_configured_ollama_does_not_serve():
    """A runner that no loaded model correlates to belongs to another server
    (or failed correlation): its VRAM is in use but nothing in `loaded` says so."""
    models = [{"name": "m1", "size": gb_bytes(4), "size_vram": gb_bytes(4), "expires_at": None}]
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama(models),
        snapshot_fn=lambda correlate: _snap(pid_map={"m1": 555}),
        procinfo_fn=procs_fn([
            {"pid": 555, "size_mb": None, "name": "llama-server.exe", "kind": "compute"},
            {"pid": 777, "size_mb": None, "name": "LLAMA-SERVER.EXE", "kind": "compute"},
            {"pid": 778, "size_mb": None, "name": "ollama_llama_server", "kind": "compute"},
            {"pid": 999, "size_mb": None, "name": "python.exe", "kind": "compute"},
            {"pid": 1000, "size_mb": None, "name": None, "kind": "wddm"},
        ]),
    )
    assert status["unmonitored_runtimes"] == [
        {"pid": 777, "name": "LLAMA-SERVER.EXE"}, {"pid": 778, "name": "ollama_llama_server"}]


def test_combined_status_leaves_unmonitored_runtimes_unknown_without_a_process_table():
    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama([]),
        procinfo_fn=lambda: Observation.unavailable("procs", "unavailable"))
    assert status["unmonitored_runtimes"] is None


def test_pressure_sees_ollama_runner_spill():
    """The runner is filtered out of other_processes but MUST still count
    toward the non-local figures: it is the biggest holder.

    The model here is DELIBERATELY OFFLOADED (4 GB of a 20 GB model on the CPU)
    and its runner holds 8 GB non-local — double what that placement explains."""
    calls = []

    def source():
        calls.append(1)
        return procs_fn([{"pid": 999, "size_mb": 20000, "non_local_mb": 8192},
                         {"pid": 111, "size_mb": 100, "non_local_mb": 0}])()

    status = core.combined_status(
        gpu_fn([{"index": 0, "total_mb": 24576, "used_mb": 24000, "free_mb": 576}]),
        FakeOllama([{"name": "m", "size": gb_bytes(20), "size_vram": gb_bytes(16)}]),
        snapshot_fn=lambda correlate: _snap(pid_map={"m": 999}),
        procinfo_fn=source,
    )
    p = status["pressure"]
    assert p["non_local_mb"] == 8192
    assert p["explained_offload_mb"] == 4096      # the deliberate placement
    assert p["unexplained_spill_mb"] == 4096      # the excess, reported
    assert p["state"] == "degraded"               # the model is part-offloaded
    # the runner is still excluded from the "other processes" view
    assert [p["pid"] for p in status["other_processes"]] == [111]
    # and the expensive source was sampled exactly once
    assert len(calls) == 1


def test_combined_status_reads_paging_once_and_forwards_its_summary():
    calls = []

    def reading():
        calls.append(1)
        return paging_fn(*[10.0] * 10)()

    status = core.combined_status(
        gpu_fn(GPUS_OK), FakeOllama([]), procinfo_fn=procs_fn([]), paging_fn=reading,
    )
    assert len(calls) == 1
    assert status["pressure"]["paging"] == {
        "sustained": True, "active_seconds": 10, "seconds": 10, "peak_percent": 10.0}
    assert status["observations"]["paging"]["source"] == "wddm:pdh"


def test_combined_status_has_no_spill_threshold_parameter():
    """The non-local threshold was retired with the verdict it gated."""
    assert not hasattr(core, "SPILL_THRESHOLD_MB")
    with pytest.raises(TypeError):
        core.combined_status(gpu_fn(GPUS_OK), FakeOllama([]), spill_threshold_mb=128)


def test_combined_status_reads_only_the_ledger_when_nothing_is_loaded():
    """Reservations exist without any loaded model, so the ledger is read on
    every call; the runner listing and NVML session it would correlate are not."""
    calls = []

    def snapshot(correlate):
        calls.append(correlate)
        return _snap()

    status = core.combined_status(gpu_fn_const(8000), FakeOllama([]), snapshot_fn=snapshot)
    assert calls == [False]
    assert status["loaded"] == []
    coordination = status["observations"]["coordination"]
    assert (coordination["status"], coordination["source"]) == ("available", "claims")


def test_combined_status_reports_an_unreadable_ledger_with_nothing_loaded():
    """An unreadable ledger must never look like an empty one."""
    def unreadable(correlate):
        raise ValueError("claim ledger uses coordination protocol 2")

    status = core.combined_status(gpu_fn_const(8000), FakeOllama([]), snapshot_fn=unreadable)
    coordination = status["observations"]["coordination"]
    assert coordination["status"] == "unavailable"
    assert coordination["error"] == "claim ledger uses coordination protocol 2"


def test_combined_status_correlates_when_models_are_loaded():
    calls = []

    def snapshot(correlate):
        calls.append(correlate)
        return _snap(pid_map={"m": 999})

    status = core.combined_status(
        gpu_fn_const(8000), FakeOllama([{"name": "m", "size_vram": gb_bytes(4)}]),
        snapshot_fn=snapshot)
    assert calls == [True]
    assert status["observations"]["coordination"]["source"] == "claims+nvml"


# ---- ensure_free ------------------------------------------------------------

def test_ensure_free_already_free_short_circuits():
    ollama = FakeOllama([
        {"name": "m", "size_vram": gb_bytes(4), "expires_at": None},
    ])
    result = core.ensure_free(
        4, gpu_fn_const(8192), ollama, sleep=lambda *_: None, evict_fn=ollama.evict
    )
    assert result["ok"] is True
    assert result["already_free"] is True
    assert result["unloaded"] == []
    assert ollama.unloaded == []  # nothing evicted


def test_ensure_free_unloads_largest_first_and_stops():
    models = [
        {"name": "small", "size_vram": gb_bytes(2), "expires_at": None},
        {"name": "huge", "size_vram": gb_bytes(10), "expires_at": None},
        {"name": "medium", "size_vram": gb_bytes(5), "expires_at": None},
    ]
    ollama = FakeOllama(models)
    # free: 1000 (initial check) -> 11000 after first unload meets 8GB target.
    gpu_fn = gpu_fn_sequence([1000, 11000])
    result = core.ensure_free(8, gpu_fn, ollama, sleep=lambda *_: None, evict_fn=ollama.evict)

    assert result["ok"] is True
    assert result["already_free"] is False
    # Largest-first: "huge" unloaded first; target met -> stop before others.
    assert ollama.unloaded == ["huge"]
    assert result["unloaded"] == ["huge"]
    assert result["free_mb"] == 11000
    assert result["target_mb"] == 8 * 1024


def test_ensure_free_unloads_multiple_until_target():
    models = [
        {"name": "a", "size_vram": gb_bytes(4), "expires_at": None},
        {"name": "b", "size_vram": gb_bytes(6), "expires_at": None},
    ]
    ollama = FakeOllama(models)
    # 1000 initial, 5000 after first unload (still < 8GB), 9000 after second.
    gpu_fn = gpu_fn_sequence([1000, 5000, 9000])
    result = core.ensure_free(8, gpu_fn, ollama, sleep=lambda *_: None, evict_fn=ollama.evict)
    assert result["ok"] is True
    assert ollama.unloaded == ["b", "a"]  # largest first
    assert result["free_mb"] == 9000


def test_ensure_free_cannot_reach_target():
    models = [
        {"name": "a", "size_vram": gb_bytes(2), "expires_at": None},
    ]
    ollama = FakeOllama(models)
    gpu_fn = gpu_fn_sequence([1000, 3000])  # never reaches 8GB
    result = core.ensure_free(8, gpu_fn, ollama, sleep=lambda *_: None, evict_fn=ollama.evict)
    assert result["ok"] is False
    assert ollama.unloaded == ["a"]
    assert result["free_mb"] == 3000


def test_ensure_free_evicts_nothing_for_a_target_beyond_the_gpu():
    """It used to evict every unprotected model first, and only then fail."""
    ollama = FakeOllama([{"name": "a", "size_vram": gb_bytes(4)}])
    result = core.ensure_free(24, gpu_fn_const(1000), ollama, evict_fn=ollama.evict)   # of 24000 MB
    assert (result["ok"], result["outcome"], result["reason"]) == (
        False, "refused", "exceeds_capacity")
    assert result["free_mb"] == 1000 and result["unloaded"] == [] and ollama.unloaded == []
    assert result["detail"] == (
        "The target, 24576 MB, exceeds the GPU's 24000 MB; no models evicted")


def test_ensure_free_stops_once_memory_is_freed_by_someone_else():
    """A refusal used to go straight on to the next model, on an old reading."""
    ollama = FakeOllama([{"name": "a", "size_vram": gb_bytes(9)},
                         {"name": "b", "size_vram": gb_bytes(4)}])
    free = iter([1000, 9000])
    result = core.ensure_free(
        8, lambda: gpu_fn([{"free_mb": next(free), "total_mb": 24000}])(), ollama,
        evict_fn=lambda name: {"ok": False, "outcome": "refused", "model": name})
    assert result["ok"] and result["unloaded"] == []
    assert [d["name"] for d in result["declined"]] == ["a"]


def test_ensure_free_rounds_its_target_up():
    """1000.4 MB is not free when 1000 MB is."""
    ollama = FakeOllama([])
    result = core.ensure_free(1000.4 / 1024, gpu_fn_const(1000), ollama, evict_fn=ollama.evict)
    assert result["ok"] is False and result["target_mb"] == 1001


def test_ensure_free_unknown_vram_is_not_ok():
    ollama = FakeOllama([
        {"name": "a", "size_vram": gb_bytes(2), "expires_at": None},
    ])
    result = core.ensure_free(
        8, gpu_fn_const(None), ollama, sleep=lambda *_: None, evict_fn=ollama.evict
    )
    assert result["ok"] is False
    assert result["free_mb"] is None


def test_ensure_free_settle_calls_sleep():
    calls = []
    models = [{"name": "a", "size_vram": gb_bytes(10), "expires_at": None}]
    ollama = FakeOllama(models)
    gpu_fn = gpu_fn_sequence([1000, 11000])
    core.ensure_free(
        8, gpu_fn, ollama, settle=0.5, sleep=lambda s: calls.append(s), evict_fn=ollama.evict
    )
    assert calls == [0.5]


# ---- is_protected -----------------------------------------------------------

def test_is_protected_true_when_active_claim_exists():
    snap = _snap(all_claims=[{"model": "m", "owner": "x"}])
    protected, detail = core.is_protected("m", snap)
    assert protected is True
    assert detail["claims"] == [{"model": "m", "owner": "x"}]


def test_is_protected_true_when_busy():
    snap = _snap(pid_map={"m": 123}, busy_map={123: True})
    protected, detail = core.is_protected("m", snap)
    assert protected is True
    assert detail["busy"] is True


def test_is_protected_false_when_unclaimed_and_idle():
    snap = _snap(pid_map={"m": 123}, busy_map={123: False})
    protected, _ = core.is_protected("m", snap)
    assert protected is False


def test_is_protected_false_when_no_pid_and_no_claim():
    snap = _snap(busy_map={123: True})   # a busy pid exists, but not for "m"
    protected, detail = core.is_protected("m", snap)
    assert protected is False
    assert detail["busy"] is None


# ---- reserved_mb -------------------------------------------------------------

def test_reserved_mb_sums_active_reservations():
    recs = [{"kind": "reservation", "gb": 8.0},
            {"kind": "reservation", "gb": 2.5},
            {"kind": "model", "model": "llama3"}]
    assert core.reserved_mb(recs) == int(round(10.5 * 1024))


def test_reserved_mb_skips_malformed():
    recs = [{"kind": "reservation", "gb": "eight"},
            {"kind": "reservation"},
            "not-a-dict",
            {"kind": "reservation", "gb": 1.0}]
    assert core.reserved_mb(recs) == 1024


def test_the_smallest_reservation_still_takes_headroom():
    """Rounded to 0 MB, it read as nothing reserved."""
    assert core.reserved_mb([{"kind": "reservation", "gb": 0.0001}]) == 1


def test_reserved_mb_empty():
    assert core.reserved_mb([]) == 0


@pytest.mark.parametrize("gb", [10 ** 400, 10 ** 308])
def test_ensure_free_refuses_a_target_beyond_any_float(gb):
    """The second is a finite float in GB and overflows only in MB."""
    with pytest.raises(ValueError, match="^gb "):
        core.ensure_free(gb, None, None, evict_fn=None)


def test_reserved_mb_ignores_non_positive_gb():
    """A hand-edited (or hostile) ledger must not let one record cancel
    another's reservation — the total is only ever a floor, never negative."""
    recs = [{"kind": "reservation", "gb": 8.0},
            {"kind": "reservation", "gb": -8.0},
            {"kind": "reservation", "gb": 0}]
    assert core.reserved_mb(recs) == 8192


# ---- can_warm ----------------------------------------------------------------

def test_can_warm_allows_when_it_fits():
    ok, detail = core.can_warm(free_mb=20000, reserved_mb=8192,
                               model_size_mb=4096)
    assert ok is True
    assert detail["headroom_mb"] == 20000 - 8192


def test_can_warm_refuses_when_reservations_consume_headroom():
    ok, detail = core.can_warm(free_mb=10000, reserved_mb=8192,
                               model_size_mb=20480)
    assert ok is False
    assert detail["reason"] == "insufficient_headroom"
    assert detail["model_size_mb"] == 20480


def test_can_warm_refuses_when_headroom_exhausted_and_size_unknown():
    ok, detail = core.can_warm(free_mb=4000, reserved_mb=8192,
                               model_size_mb=None)
    assert ok is False
    assert detail["reason"] == "no_headroom"


def test_can_warm_refuses_unknown_size_while_reservations_need_headroom():
    # With a reservation to protect, an unverifiable size cannot be shown to
    # leave it room; admitting would be a guess in the caller's favour.
    ok, detail = core.can_warm(free_mb=20000, reserved_mb=1024,
                               model_size_mb=None)
    assert ok is False
    assert detail["reason"] == "size_unknown"


def test_can_warm_reason_fits_only_when_size_was_checked():
    _, detail = core.can_warm(free_mb=20000, reserved_mb=8192,
                              model_size_mb=4096)
    assert detail["reason"] == "fits"


@pytest.mark.parametrize("reserved", [0, 8192])
def test_can_warm_refuses_when_free_unknown(reserved):
    # VRAM unreadable -> no fit was verified, so the load is not admitted.
    # force=True is the explicit override, at the tool.
    ok, detail = core.can_warm(free_mb=None, reserved_mb=reserved,
                               model_size_mb=4096)
    assert ok is False
    assert detail["reason"] == "free_unknown"
    assert detail["headroom_mb"] is None


def test_can_warm_resident_refresh_needs_no_capacity_reading():
    ok, detail = core.can_warm(free_mb=None, reserved_mb=8192,
                               model_size_mb=None, resident=True)
    assert ok is True
    assert detail["reason"] == "already_resident"


def test_can_warm_allows_when_nothing_reserved():
    ok, _ = core.can_warm(free_mb=100, reserved_mb=0, model_size_mb=99999)
    assert ok is True


# ---- kv_cache_mb -------------------------------------------------------------

_LLAMA_INFO = {
    "general.architecture": "llama",
    "llama.block_count": 32,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "llama.attention.key_length": 128,
    "llama.attention.value_length": 128,
    "llama.embedding_length": 4096,
}


def test_kv_cache_mb_sizes_an_f16_cache_from_architecture_metadata():
    # 65536 tokens x 32 layers x 8 KV heads x (128 + 128) dims x 2 bytes = 8 GiB
    mb, gap = core.kv_cache_mb(_LLAMA_INFO, 65536)
    assert (mb, gap) == (8192, None)


def test_kv_cache_mb_derives_head_dims_from_the_embedding_when_absent():
    info = {k: v for k, v in _LLAMA_INFO.items() if not k.endswith(("key_length", "value_length"))}
    assert core.kv_cache_mb(info, 65536) == (8192, None)


def test_kv_cache_mb_sums_per_layer_head_counts():
    # Hybrid models list KV heads per layer; a zero is a layer with no cache.
    info = {**_LLAMA_INFO, "llama.attention.head_count_kv": [8, 0] * 16}
    assert core.kv_cache_mb(info, 65536) == (4096, None)


def test_kv_cache_mb_multiplies_by_the_servers_parallel_slots():
    # Ollama allocates num_ctx x OLLAMA_NUM_PARALLEL tokens of cache.
    assert core.kv_cache_mb(_LLAMA_INFO, 65536, parallel=4) == (32768, None)


# ---- can_warm strict ---------------------------------------------------------

def test_strict_can_warm_checks_device_fit_with_nothing_reserved():
    # 10000 free - 0 reserved - 1024 margin = 8976 MB of room.
    ok, detail = core.can_warm(free_mb=10000, reserved_mb=0, model_size_mb=9000,
                               strict=True, margin_mb=1024)
    assert ok is False
    assert detail["reason"] == "insufficient_headroom"
    assert detail["headroom_mb"] == 8976
    ok, detail = core.can_warm(free_mb=10000, reserved_mb=0, model_size_mb=8976,
                               strict=True, margin_mb=1024)
    assert ok is True and detail["reason"] == "fits"


def test_strict_can_warm_subtracts_reservations_and_the_margin():
    ok, detail = core.can_warm(free_mb=20000, reserved_mb=8192, model_size_mb=11000,
                               strict=True, margin_mb=1024)
    assert ok is False and detail["headroom_mb"] == 20000 - 8192 - 1024


def test_non_strict_can_warm_is_unchanged_with_nothing_reserved():
    ok, detail = core.can_warm(free_mb=10000, reserved_mb=0, model_size_mb=9000,
                               margin_mb=1024)
    assert ok is True and detail["reason"] == "no_reservations"


@pytest.mark.parametrize("free, size, reason", [
    (None, 1000, "free_unknown"),
    (20000, None, "size_unknown"),
])
def test_strict_can_warm_refuses_what_it_cannot_read(free, size, reason):
    ok, detail = core.can_warm(free_mb=free, reserved_mb=0, model_size_mb=size,
                               strict=True, margin_mb=1024)
    assert ok is False and detail["reason"] == reason


def test_kv_cache_mb_rounds_up_rather_than_under_reporting():
    mb, _ = core.kv_cache_mb(_LLAMA_INFO, 1)
    assert mb == 1


@pytest.mark.parametrize("info", [
    None, {}, {"general.architecture": "llama"},
    {**_LLAMA_INFO, "llama.block_count": "32"},
    {**_LLAMA_INFO, "llama.attention.head_count_kv": True},
    {**_LLAMA_INFO, "llama.attention.head_count_kv": [8, None]},
    # A per-layer list must cover every layer, or the rest go uncounted.
    {**_LLAMA_INFO, "llama.attention.head_count_kv": [8] * 8},
    {k: v for k, v in {**_LLAMA_INFO, "llama.attention.head_count_kv": [8] * 32}.items()
     if k != "llama.block_count"},
    # The head-dimension fallback must divide exactly.
    {**{k: v for k, v in _LLAMA_INFO.items() if not k.endswith(("key_length", "value_length"))},
     "llama.attention.head_count": 3},
    {**{k: v for k, v in _LLAMA_INFO.items() if not k.endswith("value_length")},
     "llama.attention.head_count": 5000},
    {k: v for k, v in _LLAMA_INFO.items()
     if k not in ("llama.attention.key_length", "llama.embedding_length")},
])
def test_kv_cache_mb_reports_missing_metadata_instead_of_guessing(info):
    mb, gap = core.kv_cache_mb(info, 65536)
    assert mb is None
    assert gap


def test_kv_cache_mb_refuses_a_size_no_model_can_have():
    """Formatting one failed only after the load was sent, which then read as refused."""
    mb, gap = core.kv_cache_mb({**_LLAMA_INFO, "llama.attention.key_length": 10 ** 4299}, 65536)
    assert mb is None and gap == "llama metadata describes an impossibly large cache"


def test_a_reservation_naming_no_model_protects_none():
    snap = core.Snapshot(
        all_claims=[{"kind": "reservation", "model": None, "gb": 8.0}],
        pid_map={}, busy_map={},
    )
    protected, detail = core.is_protected("llama3", snap)
    assert protected is False
    assert detail["claims"] == []


# ---- ensure_free refusals -----------------------------------------------------

def test_ensure_free_records_a_refused_eviction_as_declined_and_moves_on():
    models = [
        {"name": "protected", "size_vram": gb_bytes(10), "expires_at": None},
        {"name": "free-game", "size_vram": gb_bytes(6), "expires_at": None},
    ]
    ollama = FakeOllama(models)

    def evict(name):
        if name == "protected":
            return {"model": name, "ok": False, "outcome": "refused", "reason": "model_claimed"}
        return ollama.evict(name)

    result = core.ensure_free(6, gpu_fn_sequence([1000, 1000, 7000]), ollama,
                              sleep=lambda *_: None, evict_fn=evict)
    assert ollama.unloaded == ["free-game"]  # "protected" refused despite being largest
    assert result["ok"] is True
    assert [d["name"] for d in result["declined"]] == ["protected"]


def test_ensure_free_evicts_nothing_when_no_models_are_loaded():
    def evict(name):
        raise AssertionError("nothing is loaded, so nothing may be evicted")

    result = core.ensure_free(8, gpu_fn_const(1000), FakeOllama([]),
                              sleep=lambda *_: None, evict_fn=evict)
    assert result["ok"] is False
    assert result["unloaded"] == []


def test_ensure_free_no_settle_sleep_when_unload_fails():
    """The settle sleep exists to let the driver release memory after an
    eviction — a FAILED unload released nothing, so sleeping is pure waste."""
    class RefusingOllama(FakeOllama):
        def unload(self, model):
            self.unloaded.append(model)
            return False

    models = [{"name": "a", "size_vram": gb_bytes(4), "expires_at": None}]
    ollama = RefusingOllama(models)
    gpu_fn = gpu_fn_sequence([1000, 1000])
    sleeps = []
    core.ensure_free(8, gpu_fn, ollama, settle=0.5,
                     sleep=lambda s: sleeps.append(s), evict_fn=ollama.evict)
    assert ollama.unloaded == ["a"]   # attempt made
    assert sleeps == []               # but no pointless settle wait


# ---- advise -----------------------------------------------------------------

def test_advise_recommends_max_loaded_when_many_and_low_free():
    models = [
        {"name": "a", "size_vram": gb_bytes(4), "expires_at": None},
        {"name": "b", "size_vram": gb_bytes(4), "expires_at": None},
    ]
    result = core.advise(gpu_fn_const(500), FakeOllama(models))
    joined = " ".join(result["suggestions"])
    assert "OLLAMA_MAX_LOADED_MODELS=1" in joined


@pytest.mark.parametrize("expires_at", [
    "2319-04-04T09:12:45.1234567-07:00",     # keep_alive=-1: 292 years ahead
    "0001-01-01T00:00:00Z"])
def test_advise_recommends_keep_alive_when_pinned_forever(expires_at):
    models = [
        {"name": "pinned", "size_vram": gb_bytes(4), "expires_at": expires_at},
    ]
    result = core.advise(gpu_fn_const(20000), FakeOllama(models))
    joined = " ".join(result["suggestions"])
    assert "OLLAMA_KEEP_ALIVE" in joined
    assert "pinned" in joined


def test_advise_quiet_when_healthy():
    models = [
        {"name": "a", "size_vram": gb_bytes(4),
         "expires_at": "2026-07-11T10:00:00Z"},
    ]
    result = core.advise(gpu_fn_const(20000), FakeOllama(models))
    assert result["suggestions"] == []


def test_advise_no_max_loaded_when_free_is_high():
    models = [
        {"name": "a", "size_vram": gb_bytes(4),
         "expires_at": "2026-07-11T10:00:00Z"},
        {"name": "b", "size_vram": gb_bytes(4),
         "expires_at": "2026-07-11T10:00:00Z"},
    ]
    # Two models but plenty free -> no OLLAMA_MAX_LOADED_MODELS suggestion.
    result = core.advise(gpu_fn_const(20000), FakeOllama(models))
    joined = " ".join(result["suggestions"])
    assert "OLLAMA_MAX_LOADED_MODELS" not in joined
