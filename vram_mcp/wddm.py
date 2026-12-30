"""The selected GPU's non-local memory and paging on Windows, from WDDM's own
accounting.

NVML reports no per-process memory under WDDM. The GPU performance counters
do, per process AND per adapter: each ``\\GPU Process Memory(*)\\Non Local
Usage`` instance is named ``pid_<pid>_luid_0x<high>_0x<low>_phys_<n>``. The
NVML device is matched to its WDDM adapter by PCI address, which
``D3DKMTQueryAdapterInfo`` reports for every adapter, so only the selected
GPU's instances are counted. The measurement is the adapter's own ``\\GPU
Adapter Memory(*)\\Shared Usage``; per-process readings only attribute it, so
memory that no visible process accounts for still counts, and an adapter whose
counter cannot be read is unavailable rather than idle.

Non-local memory is a quantity, not a symptom: a desktop holds hundreds of MB
of it, and memory evicted to the backing store is not in it at all. Paging is
read separately, as the engine time WDDM's memory manager spends on the
adapter (:class:`PagingMonitor`).

Costs measured on an RTX 3090 (#22) set the shape. Listing adapters takes
~0.03 ms, so the LUID is resolved on every read: it changed across a driver
update. Opening the PDH query takes ~0.5 s, so one query is kept per server and
each read costs ~0.2 ms. The PCI address arrives with NVML's process reading,
so both always describe the same device.

Per-process *Dedicated* Usage is deliberately not read: it reports hundreds of
gigabytes for some processes on a 24 GB card, with valid counter status. NVML
owns dedicated memory.

Windows is reached through ctypes, loaded on first use, so this module imports
everywhere. Tests inject the adapter list and the counter samples.
"""

from __future__ import annotations

import ctypes
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional

from . import nvml as _nvml
from ._util import bytes_to_mb
from .observations import Observation, gpu_scope
from .winproc import library

Address = tuple[int, int, int]   # PCI bus, device, function
Sample = tuple[str, int, int]    # PDH instance name, counter status, value

_PROCESSES = r"\GPU Process Memory(*)\Non Local Usage"
_ADAPTERS = r"\GPU Adapter Memory(*)\Shared Usage"
# Cumulative, in 100 ns ticks. Only the System process's engines: a desktop
# has ~1,200 instances against its ~46, and every server reads them once a
# second. PDH re-expands a partial wildcard on each collection, as it does "*".
_SYSTEM_PID = 4
_ENGINES = rf"\GPU Engine(pid_{_SYSTEM_PID}_*)\Running Time"
_BUS_ID = re.compile(r"([0-9a-f]{1,8}):([0-9a-f]{1,2}):([0-9a-f]{1,2})\.([0-7])", re.I)
# The hex in instance names is uppercase; match it either way.
_LUID = r"luid_0x(?P<high>[0-9a-f]{1,8})_0x(?P<low>[0-9a-f]{1,8})_phys_(?P<phys>\d+)"
_PROCESS_INSTANCE = re.compile(rf"pid_(?P<pid>\d+)_{_LUID}", re.I)
_ADAPTER_INSTANCE = re.compile(_LUID, re.I)
_ENGINE_INSTANCE = re.compile(rf"pid_(?P<pid>\d+)_{_LUID}_eng_\d+_engtype_.*", re.I)
_VALID_DATA = (0, 1)  # PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA
_TICKS_PER_SECOND = 10_000_000

_LINKED_ADAPTER = ("the GPU belongs to a linked adapter, whose physical GPUs "
                   "these counters cannot tell apart")

PAGING_PERCENT = 5.0          # of one engine, over an interval
PAGING_WINDOW_SECONDS = 10.0  # how far back a read looks
PAGING_SECONDS = 5.0          # active seconds that make paging sustained; also
                              # the history a window needs before it is judged


def parse_bus_id(bus_id: str) -> tuple[int, Address]:
    """``"00000000:2D:00.0"`` -> ``(domain, (bus, device, function))``."""
    match = _BUS_ID.fullmatch(bus_id.strip())
    if match is None:
        raise ValueError(f"unrecognized PCI bus ID {bus_id!r}")
    domain, bus, device, function = (int(group, 16) for group in match.groups())
    return domain, (bus, device, function)


def adapter_luid(domain: int, address: Address,
                 adapters: list[tuple[int, Optional[Address]]]) -> int:
    """The LUID of the one WDDM adapter at ``address``; LookupError says why not."""
    if domain != 0:
        raise LookupError(f"the GPU is in PCI domain {domain:#x}, and WDDM adapter "
                          "addresses carry no domain to match it in")
    matches = [luid for luid, located in adapters if located == address]
    if len(matches) != 1:
        bus, device, function = address
        where = f"PCI {bus:02X}:{device:02X}.{function}"
        raise LookupError(f"no WDDM adapter is at {where}" if not matches
                          else f"{len(matches)} WDDM adapters report {where}")
    return matches[0]


def _luid_at(bus_id: Optional[str], adapters_fn: Callable[[], list]) -> int:
    """The LUID of the WDDM adapter at NVML's PCI address ``bus_id``."""
    if bus_id is None:
        raise LookupError("NVML did not report the GPU's PCI address")
    return adapter_luid(*parse_bus_id(bus_id), adapters_fn())


def _instances(pattern: re.Pattern, samples: list[Sample], luid: int):
    """``(match, status, value)`` for each instance on adapter ``luid``."""
    for name, status, value in samples:
        match = pattern.fullmatch(name)
        if match is not None and (int(match["high"], 16) << 32
                                  | int(match["low"], 16)) == luid:
            yield match, status, value


@dataclass(frozen=True)
class NonLocal:
    """The adapter's non-local memory, and the share each process accounts for.

    ``total_mb`` is the measurement; ``by_pid`` only attributes it (None where a
    process's reading was invalid). Memory no process accounts for, such as
    the kernel's or that of a process this reader cannot see, is in the total.
    """
    total_mb: int
    by_pid: dict[int, Optional[int]]


def non_local(counters: dict[str, list[Sample]], luid: int) -> NonLocal:
    """Adapter ``luid``'s non-local memory; LookupError when it cannot be read."""
    adapter = list(_instances(_ADAPTER_INSTANCE, counters[_ADAPTERS], luid))
    if any(int(match["phys"]) != 0 for match, _, _ in adapter):
        raise LookupError(_LINKED_ADAPTER)
    total = [value for _, status, value in adapter if status in _VALID_DATA]
    if not total:
        raise LookupError("WDDM reports no readable memory counters for the "
                          "selected adapter")
    return NonLocal(
        bytes_to_mb(total[0]),
        {int(match["pid"]): bytes_to_mb(value) if status in _VALID_DATA else None
         for match, status, value in _instances(
             _PROCESS_INSTANCE, counters[_PROCESSES], luid)})


@dataclass(frozen=True)
class Paging:
    """How busy the System process kept the adapter's engines over the window.

    WDDM's video memory manager pages allocations in and out as the System
    process (PID 4). Measured on an RTX 3090 (#34), overcommitted VRAM kept it
    at 5-54% of an engine in nearly every second, while loading a model or
    filling VRAM without overcommitting it made a burst of two to four
    seconds, and generation stayed under 4%. Paging is therefore *sustained*
    when the engines were at :data:`PAGING_PERCENT` or more for
    :data:`PAGING_SECONDS` of the last :data:`PAGING_WINDOW_SECONDS`. This is
    a measured correlation, not a WDDM contract: the paging engine is chosen
    by the driver, and page-table updates and fills run there too.
    """
    intervals: tuple[tuple[float, float], ...]   # (seconds, percent), oldest first

    @property
    def seconds(self) -> float:
        return sum(seconds for seconds, _ in self.intervals)

    @property
    def active_seconds(self) -> float:
        return sum(seconds for seconds, percent in self.intervals
                   if percent >= PAGING_PERCENT)

    @property
    def sustained(self) -> bool:
        return self.active_seconds >= PAGING_SECONDS

    def summary(self) -> dict:
        return {"sustained": self.sustained,
                "active_seconds": round(self.active_seconds, 1),
                "seconds": round(self.seconds, 1),
                "peak_percent": round(max((p for _, p in self.intervals), default=0.0), 1)}


class PagingMonitor:
    """Samples the System process's engine time on the selected adapter, once
    a second, in a daemon thread. One per server.

    A status call cannot measure activity by itself: paging comes in bursts,
    and a window as long as the gap between calls averages it away. A read
    judges the intervals in the last :data:`PAGING_WINDOW_SECONDS` before it,
    by the clock, so evidence ages out even if sampling stops; it waits until
    they cover :data:`PAGING_SECONDS`, which happens after startup and after
    a gap. A gap is any reading that failed, or an interval longer than three:
    a sleeping machine, or a stalled collector, must not join two windows.

    The counters cover every adapter, and a reading keeps them all. Only NVML
    knows which one is the GPU, and loading it costs an idle server about 20 MB,
    so that waits for a call, which brings the address with its process reading.
    """

    source = "wddm:pdh"

    def __init__(self, index: int, *,
                 adapters_fn: Optional[Callable[[], list]] = None,
                 counters: Optional["CounterReader"] = None,
                 clock: Callable[[], float] = time.monotonic,
                 interval: float = 1.0) -> None:
        self.index = index
        self._adapters_fn = adapters_fn or wddm_adapters
        self._counters = counters or CounterReader((_ENGINES,))
        self._clock = clock
        self._interval = interval
        self._changed = threading.Condition()
        # When each reading was taken, and its counters or why it failed.
        self._readings: deque[tuple[float, dict[str, list[Sample]] | str]] = deque()
        self._bus_id: Optional[str] = None
        self._started_at = clock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        with self._changed:
            if self._thread is None:
                self._started_at = self._clock()
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name="vram-mcp-paging")
                self._thread.start()

    def _run(self) -> None:
        while True:
            self.sample()
            time.sleep(self._interval)

    def sample(self) -> None:
        """Take one reading of every adapter's engines."""
        try:
            reading = self._counters.read()
        except Exception as exc:    # anything else would end the thread unseen
            reading = str(exc) or type(exc).__name__
        now = self._clock()
        with self._changed:
            self._readings.append((now, reading))
            # The first interval in the window starts at a reading before it.
            while len(self._readings) > 1 and self._readings[1][0] <= now - PAGING_WINDOW_SECONDS:
                self._readings.popleft()
            self._changed.notify_all()

    def _overdue(self) -> bool:
        """Whether the next reading should have come: three intervals after the
        last one, with longer for the first."""
        last = self._readings[-1][0] if self._readings else self._started_at + PAGING_SECONDS
        return self._clock() - last > 3 * self._interval

    def _window(self, luid: int) -> tuple[Paging, Optional[str]]:
        """Adapter ``luid``'s intervals in the window ending now, clipped to it,
        and why its latest reading failed, if it did."""
        start = self._clock() - PAGING_WINDOW_SECONDS
        intervals: list[tuple[float, float]] = []
        previous = error = None
        for at, reading in self._readings:
            ticks = error = None
            if isinstance(reading, str):
                error = reading
            else:
                try:
                    ticks = system_engine_ticks(reading, luid)
                except Exception as exc:    # one bad reading is a gap, not a failed call
                    error = str(exc) or type(exc).__name__
            if ticks is None or previous is None or at - previous[0] > 3 * self._interval:
                intervals.clear()       # a gap must not join two windows
            elif at > start:
                then, before = previous
                # Engines that appear, vanish, or restart count from now on.
                busy = sum(value - before[key] for key, value in ticks.items()
                           if before.get(key, value + 1) <= value)
                intervals.append((at - max(then, start),
                                  100 * busy / _TICKS_PER_SECOND / (at - then)))
            previous = None if ticks is None else (at, ticks)
        return Paging(tuple(intervals)), error

    def observe(self, bus_id: Optional[str]) -> Observation[Paging]:
        """The recent window on the adapter at ``bus_id``, NVML's PCI address for
        the GPU. A sampler that is filling its window is waited for, briefly; one
        whose next reading is overdue is not."""
        scope = gpu_scope(self.index)
        deadline = time.monotonic() + PAGING_SECONDS + 3 * self._interval
        # The GPU stays at its address, so one NVML gave earlier still serves
        # while the driver is too busy to repeat it.
        address = self._bus_id = bus_id or self._bus_id
        try:
            luid = _nvml.bounded("adapter", lambda: _luid_at(address, self._adapters_fn))
        except Exception as exc:
            return Observation.unavailable(self.source, str(exc) or type(exc).__name__,
                                           scope=scope)
        with self._changed:
            window, error = self._window(luid)
            while (self._thread is not None and error is None and window.seconds < PAGING_SECONDS
                   and not self._overdue() and time.monotonic() < deadline):
                self._changed.wait(self._interval)
                window, error = self._window(luid)
            if not self._readings:
                error = "the paging sampler is not running"
            elif error is not None:
                pass
            elif self._overdue():
                error = "the paging sampler stopped"
            elif window.seconds < PAGING_SECONDS:
                error = (f"paging history is still being collected "
                         f"({window.seconds:.0f} of {PAGING_SECONDS:.0f} s)")
            else:
                return Observation(window, self.source, scope=scope)
        return Observation.unavailable(self.source, error, scope=scope)


def system_engine_ticks(counters: dict[str, list[Sample]], luid: int) -> dict[str, int]:
    """The System process's cumulative engine time on ``luid``, per engine,
    in 100 ns ticks. LookupError when any of them is unreadable: an idle engine
    read beside an unreadable busy one would pass for a quiet adapter."""
    system = [(match, status, value)
              for match, status, value in _instances(_ENGINE_INSTANCE, counters[_ENGINES], luid)
              if int(match["pid"]) == _SYSTEM_PID]
    if any(int(match["phys"]) != 0 for match, _, _ in system):
        raise LookupError(_LINKED_ADAPTER)
    if not system:
        raise LookupError("WDDM reports no engine counters for the selected adapter")
    if any(status not in _VALID_DATA for _, status, _ in system):
        raise LookupError("an engine counter on the selected adapter is unreadable")
    return {match.group(0): value for match, _, value in system}


class NonLocalMemory:
    """The selected GPU's non-local memory. One per server."""

    source = "wddm:pdh"

    def __init__(self, index: int, *,
                 adapters_fn: Optional[Callable[[], list]] = None,
                 counters: Optional["CounterReader"] = None) -> None:
        self.index = index
        self._adapters_fn = adapters_fn or wddm_adapters
        self._counters = counters or CounterReader((_PROCESSES, _ADAPTERS))

    def observe(self, bus_id: Optional[str]) -> Observation[NonLocal]:
        """Read the adapter at ``bus_id``: NVML's PCI address for the GPU, from
        the same reading as its processes, so both describe one device."""
        scope = gpu_scope(self.index)

        def read() -> NonLocal:
            luid = _luid_at(bus_id, self._adapters_fn)
            return non_local(self._counters.read(), luid)

        try:
            usage = _nvml.bounded("non-local", read)
        except (LookupError, OSError, ValueError) as exc:   # a stall is an OSError
            return Observation.unavailable(self.source, str(exc), scope=scope)
        return Observation(usage, self.source, scope=scope)


# ── Windows bindings ─────────────────────────────────────────────────────────
# Fixed-width types rather than ctypes.wintypes, so the module imports anywhere.

class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _AdapterInfo(ctypes.Structure):       # D3DKMT_ADAPTERINFO
    _fields_ = [("hAdapter", ctypes.c_uint32), ("AdapterLuid", _Luid),
                ("NumOfSources", ctypes.c_uint32),
                ("bPrecisePresentRegionsPreferred", ctypes.c_int32)]


class _EnumAdapters2(ctypes.Structure):     # D3DKMT_ENUMADAPTERS2
    _fields_ = [("NumAdapters", ctypes.c_uint32),
                ("pAdapters", ctypes.POINTER(_AdapterInfo))]


class _QueryAdapterInfo(ctypes.Structure):  # D3DKMT_QUERYADAPTERINFO
    _fields_ = [("hAdapter", ctypes.c_uint32), ("Type", ctypes.c_int32),
                ("pPrivateDriverData", ctypes.c_void_p),
                ("PrivateDriverDataSize", ctypes.c_uint32)]


class _AdapterAddress(ctypes.Structure):    # D3DKMT_ADAPTERADDRESS
    _fields_ = [("BusNumber", ctypes.c_uint32), ("DeviceNumber", ctypes.c_uint32),
                ("FunctionNumber", ctypes.c_uint32)]


class _CloseAdapter(ctypes.Structure):      # D3DKMT_CLOSEADAPTER
    _fields_ = [("hAdapter", ctypes.c_uint32)]


class _CounterValue(ctypes.Structure):      # PDH_FMT_COUNTERVALUE, read as LARGE
    _fields_ = [("CStatus", ctypes.c_uint32), ("largeValue", ctypes.c_int64)]


class _FormattedItem(ctypes.Structure):     # PDH_FMT_COUNTERVALUE_ITEM_W
    # Nested, as declared: flattened, 32-bit Python would misplace the value.
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _CounterValue)]


_KMTQAITYPE_ADAPTERADDRESS = 6
_KMTQAITYPE_WDDM_2_7_CAPS = 70
_HW_SCH_ENABLED = 0x2          # D3DKMT_WDDM_2_7_CAPS.HwSchEnabled, bit 1
_NO_PCI_ADDRESS = 0xFFFFFFFF   # the Microsoft Basic Render Driver, for one
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_PDH_NO_DATA = 0x800007D5


def _check(status: int, call: str) -> None:
    if status:
        raise OSError(f"{call} failed with status 0x{status & 0xFFFFFFFF:08X}")


@contextmanager
def _open_adapters():
    """``(query, [(luid, handle), ...])`` for every WDDM adapter, open for the
    block. ``query(handle, type, value)`` fills ``value``; False if it failed."""
    gdi32 = library("gdi32")
    count = _EnumAdapters2(0, None)
    _check(gdi32.D3DKMTEnumAdapters2(ctypes.byref(count)), "D3DKMTEnumAdapters2")
    infos = (_AdapterInfo * count.NumAdapters)()
    request = _EnumAdapters2(count.NumAdapters, infos)
    _check(gdi32.D3DKMTEnumAdapters2(ctypes.byref(request)), "D3DKMTEnumAdapters2")
    infos = infos[:request.NumAdapters]

    def query(handle: int, kind: int, value) -> bool:
        info_query = _QueryAdapterInfo(handle, kind,
                                       ctypes.cast(ctypes.byref(value), ctypes.c_void_p),
                                       ctypes.sizeof(value))
        return gdi32.D3DKMTQueryAdapterInfo(ctypes.byref(info_query)) == 0

    try:
        yield query, [((info.AdapterLuid.HighPart & 0xFFFFFFFF) << 32
                       | info.AdapterLuid.LowPart, info.hAdapter) for info in infos]
    finally:
        # The enumeration opened every handle; each must be closed.
        for info in infos:
            gdi32.D3DKMTCloseAdapter(ctypes.byref(_CloseAdapter(info.hAdapter)))


def wddm_adapters() -> list[tuple[int, Optional[Address]]]:
    """Every WDDM adapter's LUID and PCI address; None where it has no address."""
    adapters = []
    with _open_adapters() as (query, handles):
        for luid, handle in handles:
            address = _AdapterAddress()
            located = (query(handle, _KMTQAITYPE_ADAPTERADDRESS, address)
                       and address.BusNumber != _NO_PCI_ADDRESS)
            adapters.append((luid, (address.BusNumber, address.DeviceNumber,
                                    address.FunctionNumber) if located else None))
    return adapters


def hardware_scheduling(bus_id: str) -> bool:
    """Whether hardware-accelerated GPU scheduling is on for the GPU at
    ``bus_id``. Paging was measured with it on (#34), so acceptance reports
    record it. OSError or LookupError when it cannot be told."""
    luid = _luid_at(bus_id, wddm_adapters)
    with _open_adapters() as (query, handles):
        for found, handle in handles:
            if found == luid:
                caps = ctypes.c_uint32()
                if not query(handle, _KMTQAITYPE_WDDM_2_7_CAPS, caps):
                    raise OSError("D3DKMTQueryAdapterInfo(WDDM_2_7_CAPS) failed")
                return bool(caps.value & _HW_SCH_ENABLED)
    raise LookupError("the GPU's WDDM adapter disappeared")


class CounterReader:
    """One PDH query on wildcard counter paths, opened on first read and kept.

    Instances that appear after the query opens are still reported, and the
    query may be read from any thread (both verified, #22). Reads are
    serialized, because a collection and the array reads after it must pair.
    PDH reports missing privileges as no data, so an empty result is only as
    good as the caller's proof that the counters were visible.
    """

    def __init__(self, paths: tuple[str, ...]) -> None:
        self._paths = paths
        self._lock = threading.Lock()
        self._pdh = None
        self._query = ctypes.c_void_p()
        self._counters: dict[str, ctypes.c_void_p] = {}

    def read(self) -> dict[str, list[Sample]]:
        with self._lock:
            if self._pdh is None:
                self._open()
            try:
                return self._collect()
            except OSError:
                self._close()   # the next read starts afresh
                raise

    def _open(self) -> None:
        pdh = library("pdh")
        for function in ("PdhOpenQueryW", "PdhAddEnglishCounterW",
                         "PdhCollectQueryData", "PdhGetFormattedCounterArrayW",
                         "PdhCloseQuery"):
            getattr(pdh, function).restype = ctypes.c_uint32
        _check(pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)), "PdhOpenQueryW")
        self._pdh = pdh
        for path in self._paths:
            counter = ctypes.c_void_p()
            status = pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(counter))
            if status:
                self._close()
                _check(status, f"PdhAddEnglishCounterW({path})")
            self._counters[path] = counter

    def _close(self) -> None:
        self._pdh.PdhCloseQuery(self._query)
        self._pdh = None
        self._counters = {}

    def _collect(self) -> dict[str, list[Sample]]:
        status = self._pdh.PdhCollectQueryData(self._query)
        if status == _PDH_NO_DATA:
            return {path: [] for path in self._paths}
        _check(status, "PdhCollectQueryData")
        return {path: self._array(counter) for path, counter in self._counters.items()}

    def _array(self, counter: ctypes.c_void_p) -> list[Sample]:
        pdh = self._pdh
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        if status in (0, _PDH_NO_DATA):
            return []
        if status != _PDH_MORE_DATA:
            _check(status, "PdhGetFormattedCounterArrayW")
        buffer = (ctypes.c_byte * size.value)()
        _check(pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer),
            "PdhGetFormattedCounterArrayW")
        # Not ctypes.cast: its result and the buffer form a reference cycle,
        # so every read's buffer waited for a full collection, and a server
        # sampling once a second grew past 1 GB in a day.
        items = (_FormattedItem * count.value).from_buffer(buffer)
        return [(item.szName, item.FmtValue.CStatus, item.FmtValue.largeValue)
                for item in items]
