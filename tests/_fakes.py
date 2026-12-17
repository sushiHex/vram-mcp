"""Test doubles shared by more than one test module."""

import requests

from vram_mcp import winproc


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

    monkeypatch.setattr(winproc, "process_names", lambda: dict(names))
    monkeypatch.setattr(winproc, "command_line", command_line)
    return calls
