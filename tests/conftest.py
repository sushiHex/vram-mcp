"""Isolation and teardown every test module shares."""
import os
import tempfile

import pytest

# Before the package is imported: it resolves its state folder once, and a test
# that forgets to inject a path must not reach the live ledger or audit log.
_state = tempfile.TemporaryDirectory(prefix="vram-mcp-tests-", ignore_cleanup_errors=True)
os.environ["VRAM_MCP_STATE_DIR"] = _state.name

from _fakes import kill_owner
from vram_mcp import claims, nvml


@pytest.fixture(autouse=True)
def isolated_ledger(monkeypatch, tmp_path):
    """Each test's own empty ledger."""
    monkeypatch.setattr(claims, "_DEFAULT_PATH", tmp_path / "default-claims.json")


@pytest.fixture(autouse=True)
def owner_locks():
    """Drop the owner locks a test's unfinished operations still hold, as its
    process exiting would."""
    yield
    for operation_id in list(claims._OPERATION_LOCKS):
        kill_owner(operation_id)


@pytest.fixture(autouse=True)
def no_read_in_flight(monkeypatch):
    """A driver read one test left stalled must not refuse the next test's."""
    monkeypatch.setattr(nvml, "_reads", {})
