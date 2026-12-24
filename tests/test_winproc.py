"""Tests for vram_mcp.winproc — only what holds without Windows."""
import ctypes

import pytest

from vram_mcp import winproc


@pytest.fixture
def no_windows(monkeypatch):
    """Simulate a platform without ``ctypes.WinDLL`` and no bound libraries."""
    def missing(*args, **kwargs):
        raise AttributeError("module 'ctypes' has no attribute 'WinDLL'")

    monkeypatch.setattr(ctypes, "WinDLL", missing, raising=False)
    winproc.library.cache_clear()
    winproc._bind.cache_clear()


class FakeKernel32:
    """Mimics the kernel32 calls winproc makes, writing through ``byref`` args."""

    def __init__(self, pids=(), enum_ok=True, open_ok=True):
        self.pids = pids
        self.enum_ok = enum_ok
        self.open_ok = open_ok
        self.closed = []

    def K32EnumProcesses(self, pids, size, used):
        for i, pid in enumerate(self.pids):
            pids[i] = pid
        used._obj.value = 4 * len(self.pids)
        return self.enum_ok

    def OpenProcess(self, access, inherit, pid):
        return 0x99 if self.open_ok else None

    def CloseHandle(self, handle):
        self.closed.append(handle)


class FakeNtdll:
    """Mimics the two queries: a PID's image path (``images``, where a missing
    PID fails) and a process's command line (``text``)."""

    def __init__(self, text="a b", images=None, status=0, length=None, offset=None):
        self.data = text.encode("utf-16-le")
        self.images = images or {}
        self.asked = []
        self.status = status
        self.length = len(self.data) if length is None else length
        self.offset = ctypes.sizeof(winproc._UnicodeString) if offset is None else offset

    def NtQuerySystemInformation(self, info_class, ref, size, returned):
        assert info_class == 88
        query = ref._obj
        self.asked.append(query.ProcessId)
        if query.ProcessId not in self.images:
            return 0xC000000B
        path = self.images[query.ProcessId].encode("utf-16-le")
        ctypes.memmove(query.ImageName.Buffer, path, len(path))
        query.ImageName.Length = len(path)
        return 0

    def NtQueryInformationProcess(self, handle, info_class, buffer, size, returned):
        assert info_class == 60
        if self.status:
            return self.status
        start = ctypes.addressof(buffer) + self.offset
        if self.offset + len(self.data) <= len(buffer):
            ctypes.memmove(start, self.data, len(self.data))
        header = winproc._UnicodeString.from_buffer(buffer)
        header.Length = self.length
        header.MaximumLength = self.length
        header.Buffer = start
        return 0


@pytest.fixture
def bind(monkeypatch):
    def install(kernel32=None, ntdll=None, last_error=0):
        kernel32 = kernel32 or FakeKernel32()
        ntdll = ntdll or FakeNtdll()
        monkeypatch.setattr(winproc, "_bind", lambda: (kernel32, ntdll))
        monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
        return kernel32, ntdll
    return install


_IMAGES = {4: "", 88: r"\Device\HarddiskVolume3\Ollama\ollama.exe", 200: "", 300: "vmmemWSL"}


def test_process_names_by_pid(bind):
    """PID 4 is System; another process without an image name, like 200 (Secure
    System), stays unnamed, and 9 cannot be read."""
    bind(FakeKernel32([4, 9, 88, 200, 300]), FakeNtdll(images=_IMAGES))
    assert winproc.process_names() == {4: "System", 88: "ollama.exe", 300: "vmmemWSL"}


def test_process_names_asks_only_for_wanted_running_pids(bind):
    """Windows names an exited PID too, so 300, no longer listed, is not asked for."""
    _, ntdll = bind(FakeKernel32([4, 88]), FakeNtdll(images=_IMAGES))
    assert winproc.process_names({88, 300}) == {88: "ollama.exe"}
    assert ntdll.asked == [88]


def test_process_names_raises_when_enumeration_fails(bind):
    bind(FakeKernel32([4], enum_ok=False), last_error=5)
    with pytest.raises(OSError, match="error 5"):
        winproc.process_names()


def test_process_names_raises_when_the_list_may_be_cut_short(bind, monkeypatch):
    monkeypatch.setattr(winproc, "_MAX_PIDS", 2)
    bind(FakeKernel32([4, 88]), FakeNtdll(images=_IMAGES))
    with pytest.raises(OSError, match="incomplete"):
        winproc.process_names()


def test_command_line_decodes_text_and_closes_process(bind):
    kernel32, _ = bind(ntdll=FakeNtdll("ollama.exe runner --port 5"))
    assert winproc.command_line(88) == "ollama.exe runner --port 5"
    assert kernel32.closed == [0x99]


def test_command_line_reads_the_longest_string_in_one_call(bind):
    longest = "x" * (winproc._MAX_STRING_BYTES // 2)
    bind(ntdll=FakeNtdll(longest))
    assert winproc.command_line(88) == longest


def test_command_line_none_when_open_fails(bind):
    kernel32, _ = bind(FakeKernel32(open_ok=False))
    assert winproc.command_line(4) is None
    assert kernel32.closed == []


def test_command_line_none_when_status_is_failure(bind):
    kernel32, _ = bind(ntdll=FakeNtdll(status=0xC0000022))
    assert winproc.command_line(4) is None
    assert kernel32.closed == [0x99]


@pytest.mark.parametrize("overrides", [
    {"length": 5},                      # odd Length
    {"length": 0xFFFE, "offset": 20},   # runs past the buffer
    {"offset": 0},                      # Buffer inside the header
    {"offset": 0x20000},                # Buffer past the buffer
])
def test_command_line_none_when_unicode_string_is_malformed(bind, overrides):
    bind(ntdll=FakeNtdll("abcdef", **overrides))
    assert winproc.command_line(88) is None


def test_process_names_raises_oserror_without_windows_apis(no_windows):
    with pytest.raises(OSError):
        winproc.process_names()


def test_command_line_raises_oserror_without_windows_apis(no_windows):
    with pytest.raises(OSError):
        winproc.command_line(1234)
