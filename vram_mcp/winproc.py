"""Windows process names and command lines, read directly through ctypes.

A ``Get-CimInstance Win32_Process`` query cost 1.6-3 s per status call, most of
it PowerShell starting (#31), and a Toolhelp snapshot costs ~40 ms because it
collects every process on the host. Naming one PID takes microseconds and needs
no access to the process; each command line is one ``NtQueryInformationProcess``
call.

A command line needs ``PROCESS_QUERY_LIMITED_INFORMATION``, so a non-elevated
server reads its own user's processes, Ollama's runners among them. Where
Windows denies even that, such as for ``dwm.exe``, the process keeps its name
and the command line is None. On the validated machine (RTX 3090 host,
non-elevated) CIM named every GPU process this named, and the only one without
a command line, ``dwm.exe``, had none from CIM either.

Windows is reached on first use, so this module imports everywhere.
"""

from __future__ import annotations

import ctypes
import functools
from typing import Optional

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_COMMAND_LINE_INFORMATION = 60   # PROCESSINFOCLASS, Windows 8.1+
_SYSTEM_PROCESS_ID_INFORMATION = 88      # SYSTEM_INFORMATION_CLASS, as psutil uses it
_SYSTEM_PID = 4
_MAX_STRING_BYTES = 0xFFFE               # a UNICODE_STRING's Length is 16 bits, and even
_MAX_PIDS = 0x10000


class _UnicodeString(ctypes.Structure):     # UNICODE_STRING
    _fields_ = [("Length", ctypes.c_uint16), ("MaximumLength", ctypes.c_uint16),
                ("Buffer", ctypes.c_void_p)]


class _ProcessImage(ctypes.Structure):      # SYSTEM_PROCESS_ID_INFORMATION
    _fields_ = [("ProcessId", ctypes.c_void_p), ("ImageName", _UnicodeString)]


@functools.cache
def library(name: str, **options):
    """One handle per DLL for the process. Each ``WinDLL`` builds its own
    function-pointer class and cyclic cache, so loading per call, as the
    once-a-second paging sampler would, leaves garbage every second.
    A failed load raises OSError and is not cached."""
    try:
        return ctypes.WinDLL(name, **options)
    except (AttributeError, OSError) as exc:   # AttributeError: not Windows
        raise OSError(f"{name} is unavailable: {exc}") from exc


@functools.cache
def _bind():
    """The two libraries, typed once; OSError where they are absent."""
    kernel32 = library("kernel32", use_last_error=True)
    ntdll = library("ntdll")
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.K32EnumProcesses.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    ntdll.NtQueryInformationProcess.restype = ctypes.c_uint32
    ntdll.NtQueryInformationProcess.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    ntdll.NtQuerySystemInformation.restype = ctypes.c_uint32
    ntdll.NtQuerySystemInformation.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    return kernel32, ntdll


def process_names(wanted=None) -> dict[int, str]:
    """Running processes' image names, such as ``"ollama.exe"``, by PID: only
    those in ``wanted``, if given. One that Windows leaves unnamed is absent."""
    kernel32, ntdll = _bind()
    pids, used = (ctypes.c_uint32 * _MAX_PIDS)(), ctypes.c_uint32(0)
    if not kernel32.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(used)):
        raise OSError(f"EnumProcesses failed: error {ctypes.get_last_error()}")
    if used.value == ctypes.sizeof(pids):
        raise OSError("EnumProcesses filled its buffer, so its list may be incomplete")
    buffer = ctypes.create_string_buffer(_MAX_STRING_BYTES)
    names = {}
    # Windows still names a PID that has exited, so only running ones are asked for.
    for pid in pids[:used.value // ctypes.sizeof(ctypes.c_uint32)]:
        if wanted is not None and pid not in wanted:
            continue
        query = _ProcessImage(
            pid, _UnicodeString(0, _MAX_STRING_BYTES, ctypes.addressof(buffer)))
        if ntdll.NtQuerySystemInformation(
                _SYSTEM_PROCESS_ID_INFORMATION, ctypes.byref(query), ctypes.sizeof(query), None):
            continue
        path = ctypes.string_at(buffer, query.ImageName.Length).decode("utf-16-le", "replace")
        name = path.rpartition("\\")[2] or ("System" if pid == _SYSTEM_PID else None)
        if name:
            names[pid] = name
    return names


def command_line(pid: int) -> Optional[str]:
    """``pid``'s command line; None if it exited or Windows denies access."""
    kernel32, ntdll = _bind()
    process = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not process:
        return None
    try:
        # Room for the longest string there is, so one call always suffices.
        buffer = ctypes.create_string_buffer(ctypes.sizeof(_UnicodeString) + _MAX_STRING_BYTES)
        if ntdll.NtQueryInformationProcess(
                process, _PROCESS_COMMAND_LINE_INFORMATION, buffer, len(buffer),
                ctypes.byref(ctypes.c_uint32(0))):
            return None
        text = _UnicodeString.from_buffer(buffer)
        base = ctypes.addressof(buffer)
        header = ctypes.sizeof(text)
        start = text.Buffer or 0
        if (not text.Length or text.Length % 2 or header + text.Length > len(buffer)
                or not base + header <= start <= base + len(buffer) - text.Length):
            return None
        # UTF-16 by definition, whatever width wchar_t has where tests run.
        return ctypes.string_at(start, text.Length).decode("utf-16-le", "replace")
    finally:
        kernel32.CloseHandle(process)
