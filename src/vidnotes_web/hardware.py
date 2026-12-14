"""What this machine is. One function, so tests can pretend to be either kind."""

from __future__ import annotations

import platform
import sys


def apple_silicon() -> bool:
    """An Apple-silicon Mac: Whisper and the summary model run on its GPU through MLX."""
    return sys.platform == "darwin" and platform.machine() == "arm64"
