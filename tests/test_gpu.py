"""Tests for vram_mcp.gpu — pure, no mcp / real GPU needed."""

import subprocess
import threading

import pytest

from vram_mcp import gpu


FAKE_CSV = (
    "0, GPU-4090, NVIDIA GeForce RTX 4090, 24564, 24000, 564\n"
    "1, GPU-3060, NVIDIA GeForce RTX 3060, 12288, 2048, 10240\n"
)


def test_gpu_status_parses_csv():
    gpus = gpu.gpu_status(runner=lambda cmd, timeout=5: FAKE_CSV)
    assert gpus == [
        {
            "index": 0,
            "uuid": "GPU-4090",
            "name": "NVIDIA GeForce RTX 4090",
            "total_mb": 24564,
            "used_mb": 24000,
            "free_mb": 564,
        },
    ]


def test_gpu_status_selects_requested_device_only():
    assert gpu.gpu_status(
        runner=lambda cmd, timeout=5: FAKE_CSV, device_index=1,
    ) == [{
        "index": 1, "uuid": "GPU-3060", "name": "NVIDIA GeForce RTX 3060",
        "total_mb": 12288, "used_mb": 2048, "free_mb": 10240,
    }]


def test_device_one_free_memory_cannot_hide_device_zero_pressure():
    observation = gpu.observe_gpu(0, runner=lambda cmd, timeout=5: FAKE_CSV)
    assert observation.known is True
    assert observation.scope == "gpu:index=0"
    assert observation.data[0]["free_mb"] == 564


def test_gpu_status_skips_blank_lines():
    csv = "\n0, GPU-id, GPU0, 100, 40, 60\n\n"
    gpus = gpu.gpu_status(runner=lambda cmd, timeout=5: csv)
    assert len(gpus) == 1
    assert gpus[0]["free_mb"] == 60


def test_gpu_status_file_not_found_returns_empty():
    def boom(cmd, timeout=5):
        raise FileNotFoundError("nvidia-smi not found")

    assert gpu.gpu_status(runner=boom) == []


def test_gpu_status_timeout_returns_empty():
    def boom(cmd, timeout=5):
        raise subprocess.TimeoutExpired(cmd, timeout)

    assert gpu.gpu_status(runner=boom) == []


def test_gpu_status_nonzero_exit_returns_empty():
    def boom(cmd, timeout=5):
        raise subprocess.CalledProcessError(1, cmd)

    assert gpu.gpu_status(runner=boom) == []


def test_gpu_status_parse_error_returns_empty():
    # Non-integer memory field -> unparseable -> [].
    csv = "0, GPU-id, GPU0, N/A, N/A, N/A\n"
    assert gpu.gpu_status(runner=lambda cmd, timeout=5: csv) == []


def test_gpu_status_wrong_column_count_returns_empty():
    csv = "0, GPU0, 100, 40\n"  # only 4 columns
    assert gpu.gpu_status(runner=lambda cmd, timeout=5: csv) == []


def test_observe_gpu_distinguishes_failed_from_successful_empty():
    def missing(cmd, timeout=5):
        raise FileNotFoundError

    failed = gpu.observe_gpu(runner=missing)
    empty = gpu.observe_gpu(runner=lambda cmd, timeout=5: "")
    assert failed.known is False
    assert failed.data is None
    assert failed.metadata()["status"] == "unavailable"
    assert empty.known is True
    assert empty.data == []


def test_observe_gpu_reports_missing_selected_index():
    result = gpu.observe_gpu(2, runner=lambda cmd, timeout=5: FAKE_CSV)
    assert result.known is False
    assert "index 2" in result.error


def _no_nvml(index, nvml=None):
    raise OSError(r"C:\Users\someone\secret\nvml.dll: cannot load")


@pytest.fixture(autouse=True)
def _no_read_in_flight(monkeypatch):
    monkeypatch.setattr(gpu, "_current", None)


def test_gpu_status_default_runner_no_nvidia_smi(monkeypatch):
    # Force NVML and the real _run to look missing.
    def boom(cmd, timeout=5):
        raise FileNotFoundError

    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", boom)
    assert gpu.gpu_status() == []


class _FakeNvml:
    """pynvml's surface as observe_gpu uses it: one 24 GiB GPU."""

    nvmlMemory_v2 = object()

    def __init__(self, count=1, used=9866 * 1024 * 1024, free=14459 * 1024 * 1024):
        self.count = count
        self.used, self.free = used, free
        self.shutdowns = 0

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        self.shutdowns += 1

    def nvmlDeviceGetCount(self):
        return self.count

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle, version):
        assert version is self.nvmlMemory_v2

        class Memory:
            total, used, free = 24576 * 1024 * 1024, self.used, self.free
        return Memory

    def nvmlDeviceGetName(self, handle):
        return b"NVIDIA GeForce RTX 3090"

    def nvmlDeviceGetUUID(self, handle):
        return "GPU-3090"


def test_observe_gpu_reads_nvml_in_process():
    fake = _FakeNvml()
    observation = gpu.observe_gpu(0, nvml=fake)
    assert observation.known and observation.source == "nvml"
    assert observation.data == [{
        "index": 0, "uuid": "GPU-3090", "name": "NVIDIA GeForce RTX 3090",
        "total_mb": 24576, "used_mb": 9866, "free_mb": 14459,
    }]
    assert fake.shutdowns == 1


def test_nvml_partial_mib_round_toward_less_headroom():
    mib = 1024 * 1024
    fake = _FakeNvml(used=9852 * mib + mib // 3, free=14473 * mib + 2 * mib // 3)
    row = gpu.observe_gpu(0, nvml=fake).data[0]
    assert (row["used_mb"], row["free_mb"]) == (9853, 14473)


def test_observe_gpu_reports_an_index_nvml_lacks():
    observation = gpu.observe_gpu(1, nvml=_FakeNvml(count=1))
    assert observation.data is None
    assert observation.error == "GPU index 1 was not reported"


def test_observe_gpu_reads_no_gpus_as_a_known_empty_list():
    observation = gpu.observe_gpu(0, nvml=_FakeNvml(count=0))
    assert observation.known and observation.data == []


def test_observe_gpu_falls_back_to_nvidia_smi_without_nvml(monkeypatch):
    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", lambda cmd, timeout=5: FAKE_CSV)
    observation = gpu.observe_gpu(0)
    assert observation.known and observation.source == "nvidia-smi"
    assert observation.data[0]["uuid"] == "GPU-4090"


def test_a_legacy_pynvml_without_v2_memory_falls_back_to_nvidia_smi(monkeypatch):
    class Legacy(_FakeNvml):
        def __getattribute__(self, name):
            if name == "nvmlMemory_v2":
                raise AttributeError(name)
            return super().__getattribute__(name)

    monkeypatch.setattr(gpu, "_run", lambda cmd, timeout=5: FAKE_CSV)
    observation = gpu.observe_gpu(0, nvml=Legacy())
    assert observation.known and observation.source == "nvidia-smi"


def test_observe_gpu_names_both_failures_without_their_paths(monkeypatch):
    def missing(cmd, timeout=5):
        raise FileNotFoundError

    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", missing)
    observation = gpu.observe_gpu(0)
    assert observation.data is None and observation.source == "nvml+nvidia-smi"
    assert observation.error == "NVML: OSError; nvidia-smi not found"


def test_a_dependency_lookup_error_is_named_not_quoted(monkeypatch):
    class Broken(_FakeNvml):
        def nvmlInit(self):
            raise KeyError("C:/private/model")

    monkeypatch.setattr(gpu, "_run", lambda cmd, timeout=5: "")
    observation = gpu.observe_gpu(0, nvml=Broken())
    assert observation.source == "nvidia-smi" and observation.data == []
    monkeypatch.setattr(gpu, "_run", _raise(FileNotFoundError))
    assert gpu.observe_gpu(0, nvml=Broken()).error == "NVML: KeyError; nvidia-smi not found"


def _raise(exc_type):
    def run(cmd, timeout=5):
        raise exc_type
    return run


def test_a_driver_timeout_from_nvml_is_not_retried_through_nvidia_smi(monkeypatch):
    class NVMLError_Timeout(Exception):
        pass

    class Wedged(_FakeNvml):
        def nvmlDeviceGetMemoryInfo(self, handle, version):
            raise NVMLError_Timeout()

    monkeypatch.setattr(gpu, "_run", _raise(AssertionError))
    observation = gpu.observe_gpu(0, nvml=Wedged())
    assert observation.data is None
    assert observation.error == "NVML reported a driver timeout"


def _stuck_reader(monkeypatch):
    release = threading.Event()
    calls = []

    def stuck(index, nvml=None):
        calls.append(index)
        release.wait(5)
        return {"index": index}

    def smi(cmd, timeout=5):
        raise AssertionError("a stalled driver must not be retried through nvidia-smi")

    monkeypatch.setattr(gpu, "_nvml_row", stuck)
    monkeypatch.setattr(gpu, "_run", smi)
    return release, calls


def test_a_stalled_nvml_read_times_out_and_later_reads_fail_fast(monkeypatch):
    release, calls = _stuck_reader(monkeypatch)
    first = gpu.observe_gpu(0, timeout=0.05)
    assert first.data is None and first.error == "GPU reading did not finish within 0.05 s"
    second = gpu.observe_gpu(0, timeout=0.05)
    assert second.error == "an earlier GPU reading has not returned"
    assert calls == [0]  # no second thread was stranded

    release.set()
    assert gpu._current.done.wait(1)
    assert gpu.observe_gpu(0, timeout=1).known


def test_concurrent_reads_share_one_worker_even_when_it_stalls(monkeypatch):
    release, calls = _stuck_reader(monkeypatch)
    results = []
    callers = [threading.Thread(target=lambda: results.append(gpu.observe_gpu(0, timeout=0.2)))
               for _ in range(4)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(2)
    assert calls == [0]
    assert len(results) == 4 and all(r.data is None for r in results)
    assert gpu.observe_gpu(0, timeout=0.05).error == "an earlier GPU reading has not returned"
    assert calls == [0]
    release.set()


def test_nvidia_smi_gets_only_what_remains_of_the_deadline(monkeypatch):
    import time

    class Slow(_FakeNvml):
        def nvmlInit(self):
            time.sleep(0.15)
            raise OSError("gone")

    monkeypatch.setattr(gpu, "_run", _raise(AssertionError))
    late = gpu.observe_gpu(0, nvml=Slow(), timeout=0.1)
    assert late.error == "GPU reading did not finish within 0.1 s"
    assert gpu._current.done.wait(1)
    assert gpu._current.observation.error == "NVML: OSError; no time left for nvidia-smi"


def test_callers_sharing_a_reading_get_their_own_rows():
    fake = _FakeNvml()
    first = gpu.observe_gpu(0, nvml=fake)
    first.data[0]["free_mb"] = 0
    assert gpu._current.observation.data[0]["free_mb"] == 14459


def test_a_joining_caller_waits_only_until_the_shared_deadline(monkeypatch):
    import time

    release, _ = _stuck_reader(monkeypatch)
    first = threading.Thread(target=lambda: gpu.observe_gpu(0, timeout=0.3))
    first.start()
    time.sleep(0.2)
    started = time.monotonic()
    joined = gpu.observe_gpu(0, timeout=5)
    assert joined.data is None and time.monotonic() - started < 0.5
    first.join(2)
    release.set()


def test_max_free_mb():
    assert gpu.max_free_mb([{"free_mb": 100}]) == 100


def test_max_free_mb_rejects_cross_device_maximum():
    import pytest

    with pytest.raises(ValueError, match="selected GPU"):
        gpu.max_free_mb([{"free_mb": 100}, {"free_mb": 500}])


def test_max_free_mb_empty_is_none():
    assert gpu.max_free_mb([]) is None
