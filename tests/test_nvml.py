"""Tests for vram_mcp.nvml — pure, no real GPU/driver needed."""

import sys
import threading
import time

import pytest

from vram_mcp import nvml as nvml_mod


class FakeNVMLError(Exception):
    pass


class _Proc:
    def __init__(self, pid, used_gpu_memory):
        self.pid = pid
        self.usedGpuMemory = used_gpu_memory


class _UtilSample:
    def __init__(self, pid, sm_util, timestamp=None):
        self.pid = pid
        self.smUtil = sm_util
        self.timeStamp = timestamp if timestamp is not None else int(time.time() * 1_000_000)


class FakeNvml:
    """Stand-in for pynvml: canned responses, or raise NVMLError on demand."""
    NVMLError = FakeNVMLError

    def __init__(self, *, fail_init=False, fail_handle=False,
                 compute_procs=None, graphics_procs=None,
                 util_samples=None, fail_compute=False,
                 fail_graphics=False, fail_utilization=False):
        self.fail_init = fail_init
        self.fail_handle = fail_handle
        self._compute = compute_procs or []
        self._graphics = graphics_procs or []
        self._util = util_samples or []
        self.fail_compute = fail_compute
        self.fail_graphics = fail_graphics
        self.fail_utilization = fail_utilization
        self.shutdown_called = False
        self.utilization_calls = 0
        self.utilization_timestamp = None

    def nvmlInit(self):
        if self.fail_init:
            raise FakeNVMLError("no driver")

    def nvmlShutdown(self):
        self.shutdown_called = True

    def nvmlDeviceGetHandleByIndex(self, index):
        if self.fail_handle:
            raise FakeNVMLError("no such device")
        return f"handle-{index}"

    def nvmlDeviceGetPciInfo(self, handle):
        class _Pci:
            busId = self.bus_id
        return _Pci()

    bus_id = "00000000:2D:00.0"

    def nvmlDeviceGetComputeRunningProcesses_v3(self, handle):
        if self.fail_compute:
            raise FakeNVMLError("not supported")
        return self._compute

    def nvmlDeviceGetGraphicsRunningProcesses_v3(self, handle):
        if self.fail_graphics:
            raise FakeNVMLError("not supported")
        return self._graphics

    def nvmlDeviceGetProcessUtilization(self, handle, timestamp):
        self.utilization_calls += 1
        self.utilization_timestamp = timestamp
        if self.fail_utilization:
            raise FakeNVMLError("not supported")
        return self._util


class LegacyNvml:
    """Simulates the old `pynvml` PyPI package: init/handle work, but modern
    symbols (nvmlMemory_v2, *RunningProcesses_v3, ...) raise AttributeError."""

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetHandleByIndex(self, index):
        return f"handle-{index}"

    def __getattr__(self, name):
        raise AttributeError(name)


class ExplodingNvml:
    """Fails the test if ANY attribute is touched — proves NVML wasn't contacted."""

    def __getattribute__(self, name):
        raise AssertionError(f"NVML was touched: {name}")


def test_observe_processes_merges_compute_and_graphics_dedup():
    # PID 200: compute entry has size None (WDDM), graphics entry has a real
    # size — the merge keeps kind "compute" but takes the first non-None size.
    fake = FakeNvml(
        compute_procs=[_Proc(100, 500 * 1024**2), _Proc(200, None)],
        graphics_procs=[_Proc(200, 300 * 1024**2), _Proc(300, 50 * 1024**2)],
    )
    assert nvml_mod.observe_processes(nvml=fake).data == [
        {"pid": 100, "size_mb": 500, "kind": "compute"},
        {"pid": 200, "size_mb": 300, "kind": "compute"},
        {"pid": 300, "size_mb": 50, "kind": "graphics"},
    ]


def test_observe_processes_keeps_the_last_entry_of_a_pid_listed_twice():
    fake = FakeNvml(compute_procs=[_Proc(3, 10 * 1024**2), _Proc(3, 700 * 1024**2)])
    assert nvml_mod.observe_processes(nvml=fake).data == [
        {"pid": 3, "size_mb": 700, "kind": "compute"}]


def test_observe_processes_reports_partial_query_coverage():
    fake = FakeNvml(fail_compute=True, graphics_procs=[_Proc(300, 50 * 1024**2)])
    result = nvml_mod.observe_processes(nvml=fake)
    assert result.known is True
    assert result.data == [{"pid": 300, "size_mb": 50, "kind": "graphics"}]
    assert result.coverage == {
        "compute_processes": False,
        "graphics_processes": True,
    }


def test_observe_processes_distinguishes_unavailable_from_empty():
    unavailable = nvml_mod.observe_processes(nvml=FakeNvml(fail_init=True))
    empty = nvml_mod.observe_processes(nvml=FakeNvml())
    assert unavailable.known is False
    assert unavailable.data is None
    assert empty.known is True
    assert empty.data == []
    assert empty.scope == "gpu:index=0"
    assert empty.coverage == {
        "compute_processes": True,
        "graphics_processes": True,
    }


def test_observe_processes_uses_selected_device_index():
    fake = FakeNvml()
    result = nvml_mod.observe_processes(1, nvml=fake)
    assert result.known is True
    assert result.scope == "gpu:index=1"


def test_nvml_busy_map_mixed_verdicts_in_one_fetch():
    fake = FakeNvml(util_samples=[
        _UtilSample(222, 0),   # zero sample first...
        _UtilSample(111, 0),   # idle pid: sample exists, all zero
        _UtilSample(222, 40),  # ...but a later positive sample makes 222 busy
    ])
    result = nvml_mod.nvml_busy_map([111, 222, 999], nvml=fake)
    assert result == {111: False, 222: True, 999: None}
    assert fake.utilization_calls == 1
    assert fake.shutdown_called is True


def test_nvml_busy_map_ignores_stale_samples():
    now = 1_000.0
    fake = FakeNvml(util_samples=[
        _UtilSample(111, 80, int((now - 30) * 1_000_000)),
        _UtilSample(222, 0, int((now - 1) * 1_000_000)),
    ])
    result = nvml_mod.nvml_busy_map(
        [111, 222], nvml=fake, now_fn=lambda: now, recent_seconds=5,
    )
    assert result == {111: None, 222: False}
    assert fake.utilization_timestamp == int((now - 5) * 1_000_000)


def test_nvml_busy_map_ignores_sample_without_timestamp():
    undated = type("UndatedSample", (), {"pid": 111, "smUtil": 80})()
    fake = FakeNvml(util_samples=[undated])
    assert nvml_mod.nvml_busy_map([111], nvml=fake) == {111: None}


def test_nvml_busy_map_empty_pids_never_touches_nvml():
    assert nvml_mod.nvml_busy_map([], nvml=ExplodingNvml()) == {}


def test_nvml_busy_map_all_none_when_unavailable():
    fake = FakeNvml(fail_init=True)
    assert nvml_mod.nvml_busy_map([111, 222], nvml=fake) == {111: None, 222: None}


def test_nvml_busy_map_all_none_when_nvml_import_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)    # importing it raises ImportError
    assert nvml_mod.nvml_busy_map([111, 222]) == {111: None, 222: None}


def test_legacy_nvml_attribute_errors_degrade_to_defaults():
    # Old `pynvml` PyPI package lacks nvmlMemory_v2 / *_v3 symbols: every
    # public function must swallow the AttributeError and return its default.
    assert nvml_mod.observe_processes(nvml=LegacyNvml()).known is False
    assert nvml_mod.nvml_busy_map([111, 222], nvml=LegacyNvml()) == {111: None, 222: None}


def test_process_observation_names_its_device_in_either_binding_form():
    fake = FakeNvml()
    assert nvml_mod.observe_processes(0, nvml=fake).device == "00000000:2D:00.0"
    fake.bus_id = b"00000000:41:00.0"   # older bindings return bytes
    assert nvml_mod.observe_processes(0, nvml=fake).device == "00000000:41:00.0"


def test_pci_bus_id_reads_the_address_without_listing_processes():
    fake = FakeNvml()
    fake.bus_id = b"00000000:41:00.0"
    fake.nvmlDeviceGetComputeRunningProcesses_v3 = None  # touched -> TypeError
    assert nvml_mod.pci_bus_id(0, nvml=fake) == "00000000:41:00.0"
    assert nvml_mod.pci_bus_id(0, nvml=FakeNvml(fail_init=True)) is None


def test_an_unreadable_bus_id_leaves_the_process_reading_intact():
    fake = FakeNvml(compute_procs=[_Proc(7, None)])
    fake.nvmlDeviceGetPciInfo = lambda handle: (_ for _ in ()).throw(FakeNVMLError("no"))

    observation = nvml_mod.observe_processes(0, nvml=fake)

    assert observation.known
    assert observation.device is None
    assert observation.data == [{"pid": 7, "size_mb": None, "kind": "compute"}]


# ---- a driver that does not answer ------------------------------------------

@pytest.fixture
def stuck(monkeypatch):
    """A driver whose first call does not return until the test ends."""
    release = threading.Event()

    class Stuck:
        def nvmlInit(self):
            release.wait(5)
            raise OSError("released")

    monkeypatch.setattr(nvml_mod, "NVML_TIMEOUT_SECONDS", 0.05)
    yield Stuck()
    release.set()


def test_a_stalled_process_read_is_unavailable_and_blocks_only_its_own_kind(stuck):
    for error in ("GPU reading did not finish within 0.05 s",
                  "an earlier GPU reading has not returned"):
        reading = nvml_mod.observe_processes(0, nvml=stuck)
        assert not reading.known and reading.error == error
        assert reading.coverage == {"compute_processes": False, "graphics_processes": False}
    assert nvml_mod.bounded("busy", lambda: "answered", 5) == "answered"


def test_a_stalled_busy_read_raises_instead_of_reading_as_unknown(stuck):
    with pytest.raises(nvml_mod.Stalled):
        nvml_mod.nvml_busy_map([5], nvml=stuck)


@pytest.mark.parametrize("method", ["nvmlInit", "nvmlDeviceGetProcessUtilization"])
def test_a_timeout_nvml_reports_itself_is_a_stall_too(monkeypatch, method):
    class NVMLError_Timeout(Exception):
        pass

    def timed_out(*args):
        raise NVMLError_Timeout()

    fake = FakeNvml()
    monkeypatch.setattr(fake, method, timed_out)
    with pytest.raises(nvml_mod.Stalled, match="NVML reported a driver timeout"):
        nvml_mod.nvml_busy_map([5], nvml=fake)


def test_a_waiting_read_starts_only_after_the_one_before_it(monkeypatch):
    """An eviction must not act on a sample taken before it asked."""
    order, entered, release, answers = [], threading.Event(), threading.Event(), []

    def first():
        order.append("first")
        entered.set()
        release.wait(5)
        return "old"

    waiting, join = threading.Semaphore(0), threading.Thread.join

    def joining(self, timeout=None):
        waiting.release()
        join(self, timeout)

    monkeypatch.setattr(nvml_mod._Read, "join", joining)
    early = threading.Thread(target=lambda: nvml_mod.bounded("busy", first, 5))
    late = threading.Thread(target=lambda: answers.append(
        nvml_mod.bounded("busy", lambda: order.append("second") or "new", 5)))
    early.start()
    assert entered.wait(2)
    late.start()
    assert waiting.acquire(timeout=5) and waiting.acquire(timeout=5)    # both callers wait
    release.set()
    early.join(5)
    late.join(5)
    assert order == ["first", "second"] and answers == ["new"]


@pytest.mark.parametrize("failure", [RuntimeError("can't start new thread"), MemoryError()])
def test_a_worker_that_cannot_start_is_a_stall_and_blocks_no_later_read(monkeypatch, failure):
    """The driver was never asked, so nothing says a runner is idle."""
    def no_thread(self):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(nvml_mod._Read, "start", no_thread)
        with pytest.raises(nvml_mod.Stalled, match="no thread could be started"):
            nvml_mod.nvml_busy_map([5], nvml=FakeNvml())
        assert nvml_mod.observe_processes(nvml=FakeNvml()).error == (
            "no thread could be started for a GPU reading")
    assert nvml_mod.nvml_busy_map([5], nvml=FakeNvml()) == {5: None}
    assert nvml_mod.observe_processes(nvml=FakeNvml()).known


def test_nvml_errors_are_named_never_quoted():
    """A dependency's message can carry a path (#50)."""
    class Leaky(FakeNvml):
        def nvmlInit(self):
            raise OSError(r"C:\Users\someone\secret\nvml.dll: cannot load")

    assert nvml_mod.observe_processes(nvml=Leaky()).error == "NVML: OSError"
    both = nvml_mod.observe_processes(nvml=FakeNvml(fail_compute=True, fail_graphics=True))
    assert both.error == ("NVML process queries failed "
                          "(compute: FakeNVMLError; graphics: FakeNVMLError)")
