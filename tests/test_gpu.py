"""Tests for vram_mcp.gpu — pure, no mcp / real GPU needed."""

import subprocess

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
    raise gpu._NvmlUnavailable("NVML Shared Library Not Found")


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

    def __init__(self, count=1):
        self.count = count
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
        mib = 1024 * 1024

        class Memory:
            total, used, free = 24576 * mib, 9866 * mib, 14459 * mib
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


def test_observe_gpu_reports_an_index_nvml_lacks():
    observation = gpu.observe_gpu(1, nvml=_FakeNvml(count=1))
    assert observation.data is None
    assert observation.error == "GPU index 1 was not reported"


def test_observe_gpu_falls_back_to_nvidia_smi_without_nvml(monkeypatch):
    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", lambda cmd, timeout=5: FAKE_CSV)
    observation = gpu.observe_gpu(0)
    assert observation.known and observation.source == "nvidia-smi"
    assert observation.data[0]["uuid"] == "GPU-4090"


def test_observe_gpu_names_both_failures(monkeypatch):
    def missing(cmd, timeout=5):
        raise FileNotFoundError

    monkeypatch.setattr(gpu, "_nvml_row", _no_nvml)
    monkeypatch.setattr(gpu, "_run", missing)
    observation = gpu.observe_gpu(0)
    assert observation.data is None and observation.source == "nvml+nvidia-smi"
    assert observation.error == (
        "NVML: NVML Shared Library Not Found; nvidia-smi not found")


def test_a_stalled_nvml_read_times_out_and_later_reads_fail_fast(monkeypatch):
    import threading

    monkeypatch.setattr(gpu, "_stalled", None)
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
    first = gpu.observe_gpu(0, timeout=0.05)
    assert first.data is None and first.error == "NVML did not answer within 0.05 s"
    second = gpu.observe_gpu(0, timeout=0.05)
    assert second.error == "an earlier NVML read has not returned"
    assert calls == [0]  # no second thread was stranded

    release.set()
    gpu._stalled.join(1)
    assert gpu.observe_gpu(0, timeout=1).known


def test_max_free_mb():
    assert gpu.max_free_mb([{"free_mb": 100}]) == 100


def test_max_free_mb_rejects_cross_device_maximum():
    import pytest

    with pytest.raises(ValueError, match="selected GPU"):
        gpu.max_free_mb([{"free_mb": 100}, {"free_mb": 500}])


def test_max_free_mb_empty_is_none():
    assert gpu.max_free_mb([]) is None
