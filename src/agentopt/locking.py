"""Cross-platform advisory lock that keeps two processes from driving the same session at once."""

from __future__ import annotations

import os
from pathlib import Path
from typing import IO, Any

from agentopt.config import prepare_session_dir

LOCK_RELPATH = Path(".state") / "session.lock"


class SessionBusyError(RuntimeError):
    """Raised when another process (or harness) already holds the lock for a session directory."""


class SessionLock:
    """Advisory exclusive lock on ``<session_dir>/.state/session.lock``.

    Uses ``fcntl.flock(LOCK_EX | LOCK_NB)`` on POSIX and ``msvcrt.locking(LK_NBLCK)`` on Windows.
    Both are non-blocking: a held lock raises SessionBusyError immediately instead of waiting.
    The OS drops the lock automatically if the holding process dies.
    """

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)
        self.path = self.session_dir / LOCK_RELPATH
        self._fh: IO[bytes] | None = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def acquire(self) -> "SessionLock":
        if self._fh is not None:
            return self
        prepare_session_dir(self.session_dir)
        fh = open(self.path, "a+b")
        try:
            _lock(fh)
        except OSError as exc:
            fh.close()
            raise SessionBusyError(
                f"Session {self.session_dir} is in use by another agentopt process "
                f"(lock: {self.path}). Use a different session or wait for it to finish."
            ) from exc
        self._fh = fh
        return self

    def release(self) -> None:
        fh = self._fh
        if fh is None:
            return
        self._fh = None
        try:
            _unlock(fh)
        except OSError:
            # Closing the file below also relinquishes the OS lock.
            pass
        finally:
            fh.close()

    def __enter__(self) -> "SessionLock":
        return self.acquire()

    def __exit__(self, *_: Any) -> None:
        self.release()


def _lock(fh: IO[bytes]) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(fh: IO[bytes]) -> None:
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
