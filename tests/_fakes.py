"""Test doubles shared by more than one test module."""

import json
from datetime import datetime, timedelta

import requests

from vram_mcp import claims, wddm, winproc
from vram_mcp.observations import Observation, gpu_scope

LLAMA_INFO = {
    "general.architecture": "llama",
    "llama.block_count": 32,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "llama.attention.key_length": 128,
    "llama.attention.value_length": 128,
    "llama.embedding_length": 4096,
}


class Clock:
    """A controllable now_fn: starts at ``start``, advances via ``tick(seconds)``."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def forbidden(*_args, **_kwargs):
    raise AssertionError("tests must inject every external reader and backend")


def forbid_collectors(monkeypatch):
    """Make every real GPU, process and network reader behind the server fail."""
    from vram_mcp import server     # here, as only server tests need the MCP SDK
    monkeypatch.setattr(server, "_gpu_reading", forbidden)
    monkeypatch.setattr(server, "_procinfo_table", forbidden)
    monkeypatch.setattr(server, "runner_pid_map", forbidden)
    monkeypatch.setattr(server._nvml, "nvml_busy_map", forbidden)
    monkeypatch.setattr(requests.Session, "request", forbidden)


def on_disk(path):
    """A JSON file exactly as written, bypassing the module's own reader."""
    return json.loads(path.read_text(encoding="utf-8"))


def kill_owner(operation_id):
    """Simulate an operation owner dying unfinished: its OS lock goes, its
    ledger record stays. Unknown ids are ignored."""
    claims._release_owner(operation_id)


def gpu_fn(rows):
    """gpu_status_fn reporting ``rows`` for the selected GPU."""
    return lambda: Observation(rows, "gpu", scope=gpu_scope(0))


def procs_fn(rows, total_mb=None):
    """procinfo_fn reporting ``rows``. Their non-local total defaults to the
    sum of the rows; the platform reads non-local memory either way."""
    if total_mb is None:
        total_mb = sum(p.get("non_local_mb") or 0 for p in rows)
    return lambda: Observation(list(rows), "procs", scope=gpu_scope(0),
                               coverage={"compute_processes": True, "graphics_processes": True,
                                         "non_local_memory": True},
                               totals={"non_local_mb": total_mb})


def paging_fn(*percents):
    """A paging collector whose window holds ``percents`` (quiet by default)."""
    window = wddm.Paging(tuple((1.0, p) for p in (percents or (0.0,) * 10)))
    return lambda device=None: Observation(window, "wddm:pdh", scope=gpu_scope(0))


class FakeResponse:
    """A ``requests`` response: a status code and a JSON body."""

    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}

    def raise_for_status(self):
        if not 200 <= self.status_code < 300:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return self._json


def fake_winproc(monkeypatch, names, cmdlines=None):
    """Stand in for the ctypes process readers; a missing cmdline is a denied
    process. Returns the PIDs whose command line was read, in order."""
    cmdlines = cmdlines or {}
    calls = []

    def command_line(pid):
        calls.append(pid)
        return cmdlines.get(pid)

    monkeypatch.setattr(winproc, "process_names", lambda wanted=None: dict(names))
    monkeypatch.setattr(winproc, "command_line", command_line)
    return calls


class FakeResidencyBackend:
    """An Ollama stand-in for the residency tools.

    ``rows`` is what ``/api/ps`` lists; ``loaded_known=False`` makes that
    reading unavailable. ``outcome`` is what every residency change reports,
    or ``change(model, keep_alive, resident)`` returns the whole result. With
    ``sizes`` given, ``observe_tags`` reports those model sizes in MB. Every
    change is recorded in ``calls``.
    """

    base_url = "http://ollama.test:11434"

    def __init__(self, rows=(), *, loaded_known=True, outcome="succeeded",
                 change=None, sizes=None):
        self.rows = list(rows)
        self.loaded_known = loaded_known
        self.outcome = outcome
        self.calls = []
        self._change = change
        if sizes is not None:
            self.observe_tags = lambda: Observation(dict(sizes), "sizes")

    def observe_loaded(self):
        if not self.loaded_known:
            return Observation.unavailable(
                "ollama:/api/ps", "transport down", scope=self.base_url)
        return Observation(list(self.rows), "ollama:/api/ps", scope=self.base_url)

    def change_residency(self, model, keep_alive, *, resident, **_request):
        self.calls.append((model, keep_alive, resident))
        if self._change is not None:
            return self._change(model, keep_alive, resident)
        succeeded = self.outcome == "succeeded"
        return {"ok": succeeded, "outcome": self.outcome, "model": model,
                "resident": resident if succeeded else None,
                "detail": f"fake residency {self.outcome}"}
