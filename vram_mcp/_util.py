"""Small shared helpers with no dependencies on any sibling module."""

from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

BYTES_PER_MB = 1024 * 1024


def resolve_state_dir(environ) -> Path:
    """Where coordinating clients share their ledger and audit state.

    Every client that should coordinate must resolve the same directory; a
    separate one is a separate coordination domain, which is exactly what an
    isolated test run wants.
    """
    configured = environ.get("VRAM_MCP_STATE_DIR")
    # Resolved once, at startup: a relative path must not drift with a later
    # change of working directory and quietly split one domain into two.
    return (Path(configured).expanduser().resolve() if configured
            else Path.home() / ".cache" / "vram-mcp")


STATE_DIR = resolve_state_dir(os.environ)


def nvml_text(value):
    """An NVML string field; older bindings return ``bytes``."""
    return value.decode() if isinstance(value, bytes) else value


def bytes_to_mb(value, *, round_up: bool = False) -> Optional[int]:
    """Best-effort bytes → whole MB; ``None`` on missing/garbage input, which
    callers report as "unreported" rather than as zero. ``round_up`` counts a
    partial MB as a whole one, for amounts that must not be understated."""
    try:
        return -(-int(value) // BYTES_PER_MB) if round_up else int(value) // BYTES_PER_MB
    except (TypeError, ValueError, OverflowError):
        return None


def run_checked(cmd: list[str], timeout: float) -> str:
    """Run ``cmd`` and return stdout. Raises on a missing binary, a timeout or
    a non-zero exit."""
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=True).stdout


def run_capture(cmd: list[str], timeout: float) -> Optional[str]:
    """:func:`run_checked`, or ``None`` on ANY failure. For callers whose
    contract is best-effort telemetry — never raises."""
    try:
        return run_checked(cmd, timeout)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError):
        # FileNotFoundError is an OSError subclass — one tuple covers both.
        return None


_REPLACE_ATTEMPTS = 10
_REPLACE_RETRY_SLEEP = 0.02


def iso(dt: datetime, timespec: str = "seconds") -> str:
    return dt.isoformat(timespec=timespec).replace("+00:00", "Z")


def parse_iso(text: str) -> datetime:
    # A hand-edited file can hold any JSON here; a non-string is as unparsable
    # as a malformed string, and callers already handle that as ValueError.
    if not isinstance(text, str):
        raise ValueError(f"not an ISO timestamp: {text!r}")
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class LockDisplacedError(OSError):
    """The lock was acquired, but no longer governs the path it was taken on.

    Raised when the lock file is deleted or replaced while this process holds
    its advisory lock — something no vram-mcp client of this generation does.
    It therefore means a foreign writer is present, most likely a pre-0.3
    client, whose lock protocol treats the FILE'S EXISTENCE as ownership and
    unlinks any lock file it judges stale.

    An ``OSError`` on purpose: the ledger's callers already degrade on those, so
    an affected tool reports a structured failure rather than a traceback, and
    the specific type stays available to anyone who wants to say more.
    """


_DISPLACED = (
    "lock {lock} was removed or replaced {when}. Another client is breaking "
    "locks — a pre-0.3 vram-mcp treats the lock file's existence as ownership "
    "and unlinks any it judges stale. Stop it before continuing; sharing one "
    "ledger across generations is unsupported."
)


def _governs(fd: int, lock_path: Path) -> bool:
    """Is the descriptor's file still the file that ``lock_path`` names?

    Holding an advisory lock on an unlinked file is not an error and not
    detectable from the descriptor: the lock stays valid on an inode nobody can
    reach any more, while a second process creates a fresh file at the same
    name and locks that instead. Comparing identities is what turns that
    silence into a fact.
    """
    held = os.fstat(fd)
    try:
        named = os.stat(lock_path)
    except OSError:
        return False
    return (held.st_ino, held.st_dev) == (named.st_ino, named.st_dev)


def ensure_dir(directory: Path) -> None:
    """Create ``directory`` if missing. Checks first: on Windows ``mkdir`` of
    an existing directory costs ~0.6 ms, ~50x an ``is_dir``, and every ledger
    and audit write passes through here."""
    if not directory.is_dir():
        directory.mkdir(parents=True, exist_ok=True)


@contextmanager
def locked(path: Path, timeout: float = 5.0, poll: float = 0.05):
    """Serialize access through an OS-backed sibling lock file.

    The file is deliberately persistent.  Its *advisory lock*, rather than
    its age or existence, represents ownership; the OS releases it when a
    crashed holder exits.  This avoids both stale-file split brain on POSIX and
    sharing violations from deleting an open lock on Windows.

    Identity is checked on both sides of the critical section, and neither check
    is prevention. Mutual exclusion against a client that ignores advisory locks
    cannot be reconstructed from this side; mixing generations on one ledger is
    unsupported (see docs/coordination.md). What the checks buy is that such a
    client cannot pass unnoticed:

    * before the body — the path was already displaced, so this section never
      had exclusion to begin with and must not run;
    * after it — displacement happened *while we worked*, which is the ordinary
      shape of the failure. The work may have raced a concurrent writer, so the
      caller is told its result is unconfirmed rather than being handed a
      success it cannot rely on.

    The second check is why this is worth having. Nothing in this generation
    removes a lock file, so in a single-generation deployment neither check can
    fire; when one does, a foreign writer is a fact rather than an inference.
    """
    lock_path = path.with_suffix(path.suffix + ".lock")
    ensure_dir(path.parent)
    deadline = time.monotonic() + timeout
    while (fd := try_lock(lock_path)) is None:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"could not acquire lock {lock_path}")
        time.sleep(poll)
    try:
        if not _governs(fd, lock_path):
            raise LockDisplacedError(_DISPLACED.format(
                lock=lock_path, when="before this operation began"))
        yield
        # Deliberately not in `finally`: a body that raised has its own story to
        # tell, and masking it with this one would lose the more specific fault.
        if not _governs(fd, lock_path):
            raise LockDisplacedError(_DISPLACED.format(
                lock=lock_path, when="while this operation was running, so it "
                                     "may have raced a concurrent writer"))
    finally:
        unlock(fd)


def try_lock(lock_path: Path) -> Optional[int]:
    """Take ``lock_path``'s exclusive lock without waiting: a descriptor to
    pass to :func:`unlock`, or ``None`` while another holder has it."""
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    try:
        _try_lock(fd)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, BlockingIOError):
            return None
        raise
    return fd


def unlock(fd: int) -> None:
    """Release a lock :func:`try_lock` took. Closing the file releases it even
    when unlocking fails, so that failure is not one."""
    try:
        _unlock(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _try_lock(fd: int) -> None:
    """Take a non-blocking exclusive advisory lock, or raise BlockingIOError."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError from exc
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def _quarantine(path: Path) -> None:
    try:
        os.replace(path, path.with_suffix(path.suffix + ".corrupt"))
    except OSError:
        pass


def load_json(path: Path, default_factory, is_valid):
    """Load JSON; on missing/unparsable/invalid-shape return ``default_factory()``.
    A file that EXISTS but is corrupt/wrong-shape is quarantined to ``.corrupt``
    first, so the next write can't silently destroy it."""
    if not path.exists():
        return default_factory()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if is_valid(doc):
            return doc
    except (OSError, ValueError):
        pass
    _quarantine(path)
    return default_factory()


def _write_atomic(path: Path, text: str) -> None:
    """Replace ``path``'s contents in one step, riding out brief Windows sharing
    violations; the final failure removes the temporary file and re-raises."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            time.sleep(_REPLACE_RETRY_SLEEP)


def save_json_atomic(path: Path, data) -> None:
    ensure_dir(path.parent)
    _write_atomic(path, json.dumps(data, indent=2))


def _parse_lines(lines) -> Iterator:
    """Each line's JSON value, lazily; blank and unparsable lines are skipped."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except ValueError:
            continue


def iter_jsonl_newest_first(path: Path) -> Iterator:
    """A JSONL file's values from the last line back, parsed only as far as the
    caller reads: a caller that wants the newest few rows of a capped log
    skips decoding the thousands behind them, which is most of the cost."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    return _parse_lines(reversed(lines))


def append_jsonl_capped(path: Path, record: dict, cap: int) -> None:
    """Append one JSON line; if the file then exceeds ``cap`` lines, rewrite it
    to the newest ``cap - cap // 10``. Bounded growth, no daemon.

    Pruning below the cap leaves room for the next appends: a log held at
    exactly ``cap`` would be parsed and rewritten whole on every append."""
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    try:
        data = path.read_bytes()
    except OSError:
        return
    # Counting newlines keeps the common append from parsing the whole log;
    # only a prune, which drops unparsable lines as it goes, parses it.
    if data.count(b"\n") <= cap:
        return
    kept = list(_parse_lines(data.decode("utf-8", errors="replace").splitlines()))[-(cap - cap // 10):]
    try:
        _write_atomic(path, "".join(json.dumps(r) + "\n" for r in kept))
    except OSError:
        pass  # best-effort prune; a failed prune never breaks logging
