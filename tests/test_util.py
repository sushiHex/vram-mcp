"""Tests for vram_mcp._util shared file/lock/json helpers."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from vram_mcp import _util


def test_iso_roundtrip():
    dt = datetime(2026, 7, 16, 18, 0, 0, tzinfo=timezone.utc)
    assert _util.iso(dt) == "2026-07-16T18:00:00Z"
    assert _util.parse_iso("2026-07-16T18:00:00Z") == dt


def test_state_dir_defaults_to_the_shared_user_cache():
    assert _util.resolve_state_dir({}) == _util.Path.home() / ".cache" / "vram-mcp"
    assert _util.resolve_state_dir({"VRAM_MCP_STATE_DIR": ""}) == (
        _util.Path.home() / ".cache" / "vram-mcp")


def test_state_dir_can_be_redirected_to_isolate_a_coordination_domain(tmp_path):
    assert _util.resolve_state_dir({"VRAM_MCP_STATE_DIR": str(tmp_path)}) == tmp_path.resolve()


def test_a_relative_state_dir_is_fixed_at_startup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    resolved = _util.resolve_state_dir({"VRAM_MCP_STATE_DIR": "state"})
    assert resolved.is_absolute() and resolved == (tmp_path / "state").resolve()


@pytest.mark.parametrize("value", [None, 1789000000, ["2026-07-16"], {}])
def test_parse_iso_rejects_a_non_string_as_unparsable(value):
    """A hand-edited ledger can hold any JSON value. Callers handle ValueError;
    an AttributeError from str.replace once escaped all of them."""
    with pytest.raises(ValueError):
        _util.parse_iso(value)


def test_save_and_load_json(tmp_path):
    p = tmp_path / "d.json"
    _util.save_json_atomic(p, {"k": [1, 2]})
    assert _util.load_json(p, lambda: {"k": []}, lambda d: isinstance(d, dict)) == {"k": [1, 2]}


def test_load_json_missing_returns_default(tmp_path):
    assert _util.load_json(tmp_path / "nope.json", lambda: {"k": []}, lambda d: True) == {"k": []}


def test_load_json_corrupt_quarantines_and_defaults(tmp_path):
    p = tmp_path / "d.json"
    p.write_text("not json {")
    assert _util.load_json(p, lambda: {"k": []}, lambda d: isinstance(d, dict)) == {"k": []}
    assert (tmp_path / "d.json.corrupt").exists()


def test_load_json_wrong_shape_quarantines(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps([1, 2, 3]))
    assert _util.load_json(p, lambda: {"k": []}, lambda d: isinstance(d, dict) and "k" in d) == {"k": []}
    assert (tmp_path / "d.json.corrupt").exists()


def test_a_failed_prune_keeps_the_appended_record(tmp_path, monkeypatch):
    """It escaped, and the caller dropped the rest of its events."""
    log = tmp_path / "e.jsonl"
    for n in range(10):
        _util.append_jsonl_capped(log, {"n": n}, cap=10)

    def full(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(type(log), "write_text", full)
    _util.append_jsonl_capped(log, {"n": 10}, cap=10)
    assert [row["n"] for row in _util.iter_jsonl_newest_first(log)] == list(range(10, -1, -1))


def test_save_json_retries_replace_on_permission_error(tmp_path, monkeypatch):
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(_util.os, "replace", flaky)
    _util.save_json_atomic(tmp_path / "d.json", {"ok": True})
    assert calls["n"] == 4


def _holder_script(path, mode):
    # A holder keeps the lock until the test closes its stdin.
    body = "    os._exit(0)" if mode == "crash" else "    sys.stdin.read()"
    return (
        "import os, sys\nfrom pathlib import Path\nfrom vram_mcp._util import locked\n"
        "p = Path(sys.argv[1])\nwith locked(p):\n"
        "    os.utime(p.with_suffix(p.suffix + '.lock'), (1, 1))\n"
        "    print('locked', flush=True)\n" + body + "\n"
    )


def test_locked_live_aged_holder_remains_exclusive(tmp_path):
    p = tmp_path / "d.json"
    proc = subprocess.Popen([sys.executable, "-c", _holder_script(p, "hold"), str(p)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "locked"
        with pytest.raises(TimeoutError):
            with _util.locked(p, timeout=0.1, poll=0.01):
                pass
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
    assert p.with_suffix(p.suffix + ".lock").exists()


def test_locked_is_released_when_holder_crashes(tmp_path):
    p = tmp_path / "d.json"
    proc = subprocess.Popen([sys.executable, "-c", _holder_script(p, "crash"), str(p)],
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "locked"
    assert proc.wait(timeout=5) == 0
    with _util.locked(p, timeout=0.5):
        pass


def test_a_contender_waits_for_the_lock_and_never_writes_to_it(tmp_path):
    """Windows enforces a held byte-range lock against writes from any other
    handle, so a contender that pads the file fails with PermissionError
    instead of waiting. An empty file locks perfectly well; leave it empty."""
    p = tmp_path / "d.json"
    with _util.locked(p):
        assert p.with_suffix(p.suffix + ".lock").stat().st_size == 0
        with pytest.raises(TimeoutError):
            with _util.locked(p, timeout=0.1, poll=0.01):
                pass


# ---- a lock must still govern the path it was taken on ----------------------
#
# A pre-0.3 client treats the lock file's EXISTENCE as ownership and unlinks any
# lock file it judges stale (30s), and it never takes an advisory lock at all.
# On POSIX that unlink succeeds against a file we hold locked, leaving our lock
# valid on an unreachable inode while it creates a fresh file under the same
# name — two processes, each certain it owns the ledger.


def _legacy_displacer_script(path):
    """A pre-0.3-shaped acquire: unlink the 'stale' lock, then create our own."""
    return (
        "import os, sys\n"
        "from pathlib import Path\n"
        "lock = Path(sys.argv[1]).with_suffix(Path(sys.argv[1]).suffix + '.lock')\n"
        "os.remove(lock)\n"
        "fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)\n"
        "print('displaced', flush=True)\n"
        "os.close(fd)\n"
    )


def test_governs_accepts_the_file_it_locked(tmp_path):
    lock = tmp_path / "d.json.lock"
    fd = os.open(str(lock), os.O_CREAT | os.O_RDWR)
    try:
        assert _util._governs(fd, lock) is True
    finally:
        os.close(fd)


def test_governs_rejects_a_replacement_at_the_same_path(tmp_path, monkeypatch):
    """Identity, not existence: a different file under the same name is not ours."""
    lock = tmp_path / "d.json.lock"
    other = tmp_path / "other"
    other.write_text("x", encoding="utf-8")
    real_stat = os.stat
    replacement = real_stat(other)
    fd = os.open(str(lock), os.O_CREAT | os.O_RDWR)
    try:
        monkeypatch.setattr(_util.os, "stat", lambda p, *a, **k: replacement)
        assert _util._governs(fd, lock) is False
    finally:
        os.close(fd)


def test_governs_rejects_a_vanished_path(tmp_path):
    """An unlinked lock file still locks fine; there is just nothing at the name."""
    lock = tmp_path / "d.json.lock"
    fd = os.open(str(lock), os.O_CREAT | os.O_RDWR)
    try:
        assert _util._governs(fd, tmp_path / "gone.lock") is False
    finally:
        os.close(fd)


def test_locked_refuses_to_enter_an_already_displaced_path(tmp_path, monkeypatch):
    """Displaced before we started: this section never had exclusion at all."""
    p = tmp_path / "d.json"
    monkeypatch.setattr(_util, "_governs", lambda fd, lock_path: False)
    with pytest.raises(_util.LockDisplacedError) as excinfo:
        with _util.locked(p):
            raise AssertionError("must not enter the critical section")
    assert "before this operation began" in str(excinfo.value)


def test_locked_reports_displacement_that_happened_while_it_worked(tmp_path, monkeypatch):
    """The ordinary shape of the failure, and the reason the second check
    exists: the body completed, but a foreign writer was provably active while
    it ran, so its result cannot be reported as confirmed."""
    p = tmp_path / "d.json"
    answers = iter([True, False])           # governs on entry, displaced by exit
    monkeypatch.setattr(_util, "_governs", lambda fd, lock_path: next(answers))
    entered = []
    with pytest.raises(_util.LockDisplacedError) as excinfo:
        with _util.locked(p):
            entered.append(True)
    assert entered == [True]                # the body DID run
    assert "may have raced a concurrent writer" in str(excinfo.value)


def test_a_failing_body_keeps_its_own_exception(tmp_path, monkeypatch):
    """The exit check must not mask a more specific fault from the body."""
    p = tmp_path / "d.json"
    monkeypatch.setattr(_util, "_governs", lambda fd, lock_path: True)
    with pytest.raises(ZeroDivisionError):
        with _util.locked(p):
            1 / 0


def test_lock_displaced_is_an_oserror_so_callers_still_degrade():
    """Ledger callers catch OSError; a new bare exception type would escape as a
    traceback through MCP instead of a structured refusal."""
    assert issubclass(_util.LockDisplacedError, OSError)


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows blocks unlinking a file that is held open, "
                           "so the displacement this guards against is POSIX-only")
def test_locked_detects_a_real_legacy_style_unlink(tmp_path):
    """The live failure, reproduced with a real second process: POSIX permits the
    unlink, so without the check both clients would enter."""
    p = tmp_path / "d.json"
    lock = p.with_suffix(p.suffix + ".lock")
    with pytest.raises(_util.LockDisplacedError) as excinfo:
        with _util.locked(p):
            # A real second process does what a pre-0.3 client does to a lock
            # file it judges stale. POSIX permits it against a file we hold.
            proc = subprocess.Popen(
                [sys.executable, "-c", _legacy_displacer_script(p), str(p)],
                stdout=subprocess.PIPE, text=True)
            assert proc.stdout.readline().strip() == "displaced"
            assert proc.wait(timeout=5) == 0
    assert "may have raced a concurrent writer" in str(excinfo.value)
    assert lock.exists()      # the displacer's file now, not ours


def test_append_jsonl_capped_prunes_to_last_n(tmp_path):
    p = tmp_path / "e.jsonl"
    for i in range(10):
        _util.append_jsonl_capped(p, {"i": i}, cap=5)
    assert [r["i"] for r in _util.iter_jsonl_newest_first(p)] == [9, 8, 7, 6, 5]


def test_append_jsonl_capped_prunes_a_tenth_below_the_cap(tmp_path):
    # Held at exactly the cap, every append would rewrite the whole log.
    p = tmp_path / "e.jsonl"
    for i in range(21):
        _util.append_jsonl_capped(p, {"i": i}, cap=20)
    assert [r["i"] for r in _util.iter_jsonl_newest_first(p)] == list(range(20, 2, -1))
    for i in range(21, 23):
        _util.append_jsonl_capped(p, {"i": i}, cap=20)
    assert len(p.read_text().splitlines()) == 20


def test_append_jsonl_capped_prune_drops_unparsable_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"i":0}\nGARBAGE\n{"i":1}\n')
    _util.append_jsonl_capped(p, {"i": 2}, cap=3)
    assert p.read_text().splitlines() == ['{"i": 0}', '{"i": 1}', '{"i": 2}']


def test_append_jsonl_capped_leaves_a_file_under_the_cap_untouched(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"i":0}\n')
    _util.append_jsonl_capped(p, {"i": 1}, cap=5)
    assert p.read_text() == '{"i":0}\n{"i": 1}\n'


def test_bytes_to_mb_reports_unreadable_sizes_as_none():
    assert _util.bytes_to_mb("garbage") is None
    assert _util.bytes_to_mb(None) is None
    assert _util.bytes_to_mb(300 * 1024**2) == 300


def test_iter_jsonl_newest_first_skips_bad_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"a":1}\nGARBAGE\n{"a":2}\n')
    assert list(_util.iter_jsonl_newest_first(p)) == [{"a": 2}, {"a": 1}]
