"""Tests for vram_mcp.gpu — pure, no mcp / real GPU needed."""

import subprocess
import threading
import time

import pytest

from vram_mcp import gpu, nvml


FAKE_CSV = (
    "0, GPU-4090, NVIDIA GeForce RTX 4090, 24564, 24000, 564\n"
    "1, GPU-3060, NVIDIA GeForce RTX 3060, 12288, 2048, 10240\n"
)


def _smi(text):
    return lambda cmd, timeout=5: text


def _raise(exc):
    def run(cmd, timeout=5):
        raise exc
    return run


def test_observe_gpu_parses_csv():
    assert gpu._observe_smi(0, _smi(FAKE_CSV)).data == [
        {
            "index": 0,
            "uuid": "GPU-4090",
            "name": "NVIDIA GeForce RTX 4090",
            "total_mb": 24564,
            "used_mb": 24000,
            "free_mb": 564,
        },
    ]


def test_observe_gpu_selects_requested_device_only():
    assert gpu._observe_smi(1, _smi(FAKE_CSV)).data == [{
        "index": 1, "uuid": "GPU-3060", "name": "NVIDIA GeForce RTX 3060",
        "total_mb": 12288, "used_mb": 2048, "free_mb": 10240,
    }]


def test_device_one_free_memory_cannot_hide_device_zero_pressure():
    observation = gpu._observe_smi(0, _smi(FAKE_CSV))
    assert observation.known is True
    assert observation.scope == "gpu:index=0"
    assert observation.data[0]["free_mb"] == 564


def test_observe_gpu_skips_blank_lines():
    data = gpu._observe_smi(0, _smi("\n0, GPU-id, GPU0, 100, 40, 60\n\n")).data
    assert [row["free_mb"] for row in data] == [60]


@pytest.mark.parametrize("error", [
    FileNotFoundError("nvidia-smi not found"),
    subprocess.TimeoutExpired("nvidia-smi", 5),
    subprocess.CalledProcessError(1, "nvidia-smi"),
])
def test_observe_gpu_reports_a_failed_nvidia_smi_as_unknown(error):
    observation = gpu._observe_smi(0, _raise(error))
    assert observation.known is False and observation.data is None


@pytest.mark.parametrize("csv", [
    "0, GPU-id, GPU0, N/A, N/A, N/A\n",  # non-integer memory fields
    "0, GPU0, 100, 40\n",                # only 4 columns
])
def test_observe_gpu_reports_an_unparsable_row_as_unknown(csv):
    observation = gpu._observe_smi(0, _smi(csv))
    assert observation.known is False and observation.data is None


def test_observe_gpu_distinguishes_failed_from_successful_empty():
    failed = gpu._observe_smi(0, _raise(FileNotFoundError))
    empty = gpu._observe_smi(0, _smi(""))
    assert failed.known is False
    assert failed.data is None
    assert failed.metadata()["status"] == "unavailable"
    assert empty.known is True
    assert empty.data == []


def test_observe_gpu_reports_missing_selected_index():
    result = gpu._observe_smi(2, _smi(FAKE_CSV))
    assert result.known is False
    assert "index 2" in result.error


def _no_nvml(index, nvml=None):
    raise OSError(r"C:\Users\someone\secret\nvml.dll: cannot load")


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
    monkeypatch.setattr(gpu, "_run", _smi(FAKE_CSV))
    observation = gpu.observe_gpu(0)
    assert observation.known and observation.source == "nvidia-smi"
    assert observation.data[0]["uuid"] == "GPU-4090"


def test_a_legacy_pynvml_without_v2_memory_falls_back_to_nvidia_smi(monkeypatch):
    class Legacy(_FakeNvml):
        def __getattribute__(self, name):
            if name == "nvmlMemory_v2":
                raise AttributeError(name)
            return super().__getattribute__(name)

    monkeypatch.setattr(gpu, "_run", _smi(FAKE_CSV))
    observation = gpu.observe_gpu(0, nvml=Legacy())
    assert observation.known and observation.source == "nvidia-smi"


def test_observe_gpu_names_both_failures_without_their_paths(monkeypatch):
    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", _raise(FileNotFoundError))
    observation = gpu.observe_gpu(0)
    assert observation.data is None and observation.source == "nvml+nvidia-smi"
    assert observation.error == "NVML: OSError; nvidia-smi not found"


def test_a_dependency_lookup_error_is_named_not_quoted(monkeypatch):
    class Broken(_FakeNvml):
        def nvmlInit(self):
            raise KeyError("C:/private/model")

    monkeypatch.setattr(gpu, "_run", _smi(""))
    observation = gpu.observe_gpu(0, nvml=Broken())
    assert observation.source == "nvidia-smi" and observation.data == []
    monkeypatch.setattr(gpu, "_run", _raise(FileNotFoundError))
    assert gpu.observe_gpu(0, nvml=Broken()).error == "NVML: KeyError; nvidia-smi not found"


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
        release.wait(30)
        return {"index": index}

    monkeypatch.setattr(gpu, "_nvml_row", stuck)
    monkeypatch.setattr(gpu, "_run", _raise(
        AssertionError("a stalled driver must not be retried through nvidia-smi")))
    return release, calls


def _finish(read):
    """Wait for an abandoned read to end, and return what it found."""
    read.join(5)
    assert not read.is_alive()
    return read.result


def test_a_stalled_nvml_read_times_out_and_later_reads_fail_fast(monkeypatch):
    release, calls = _stuck_reader(monkeypatch)
    first = gpu.observe_gpu(0, timeout=0.05)
    assert first.data is None and first.error == "GPU reading did not finish within 0.05 s"
    second = gpu.observe_gpu(0, timeout=0.05)
    assert second.error == "an earlier GPU reading has not returned"

    release.set()
    _finish(nvml._reads["gpu"])
    assert calls == [0]  # no second thread was stranded
    assert gpu.observe_gpu(0, timeout=1).known


def test_concurrent_reads_strand_one_worker_when_the_driver_stalls(monkeypatch):
    release, calls = _stuck_reader(monkeypatch)
    results = []
    callers = [threading.Thread(target=lambda: results.append(gpu.observe_gpu(0, timeout=0.2)))
               for _ in range(4)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(5)
    assert len(results) == 4 and all(r.data is None for r in results)
    release.set()
    _finish(nvml._reads["gpu"])
    assert calls == [0]


def test_nvidia_smi_gets_only_what_remains_of_the_deadline(monkeypatch):
    release = threading.Event()

    class Slow(_FakeNvml):
        def nvmlInit(self):
            release.wait(5)
            raise OSError("gone")

    monkeypatch.setattr(gpu, "_run", _raise(AssertionError))
    late = gpu.observe_gpu(0, nvml=Slow(), timeout=0.1)
    time.sleep(0.1)     # a wait can end a tick before its deadline on a coarse clock
    release.set()
    assert late.error == "GPU reading did not finish within 0.1 s"
    assert _finish(nvml._reads["gpu"]).error == "NVML: OSError; no time left for nvidia-smi"


def test_a_waiting_caller_gives_up_when_the_read_ahead_of_it_is_overdue(monkeypatch):
    release, calls = _stuck_reader(monkeypatch)
    first = threading.Thread(target=lambda: gpu.observe_gpu(0, timeout=0.3))
    first.start()
    for _ in range(5000):
        if "gpu" in nvml._reads:
            break
        time.sleep(0.001)
    started = time.monotonic()
    waited = gpu.observe_gpu(0, timeout=60)
    assert waited.error == "an earlier GPU reading has not returned"
    assert time.monotonic() - started < 20      # its own deadline is a minute off
    first.join(5)
    release.set()
    _finish(nvml._reads["gpu"])
    assert calls == [0]


def test_a_defect_in_collection_is_reported_without_its_message(monkeypatch):
    def broken(index, library, deadline):
        raise RuntimeError("C:/private/path")

    monkeypatch.setattr(gpu, "_collect", broken)
    assert gpu.observe_gpu(0).error == "GPU reading failed: RuntimeError"
