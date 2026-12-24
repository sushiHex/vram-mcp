"""Teardown every test module shares."""
import pytest

from _fakes import kill_owner
from vram_mcp import claims


@pytest.fixture(autouse=True)
def owner_locks():
    """Drop the owner locks a test's unfinished operations still hold, as its
    process exiting would."""
    yield
    for operation_id in list(claims._OPERATION_LOCKS):
        kill_owner(operation_id)
