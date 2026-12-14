"""One process per library: an exclusive lock on `<library>/vidnotes.lock`, held until exit."""

from __future__ import annotations

import os
import sys
from pathlib import Path

HELD_MESSAGE = "VidNotes is already open on this library."


class LibraryLocked(RuntimeError):
    def __init__(self) -> None:
        super().__init__(HELD_MESSAGE)


class LibraryLock:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self._file = open(root / "vidnotes.lock", "a+b")  # noqa: SIM115 - held for the process's life
        try:
            if sys.platform == "win32":
                import msvcrt

                self._file.seek(0, os.SEEK_SET)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._file.close()
            raise LibraryLocked() from exc

    def release(self) -> None:
        self._file.close()
