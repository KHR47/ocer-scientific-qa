"""Where outputs go. Everything is written under OCER_DIR."""

import os
from pathlib import Path


def ocer_dir() -> Path:
    """Return the output root: $OCER_DIR, or ./outputs when it is unset or empty."""
    return Path(os.environ.get("OCER_DIR") or "outputs").expanduser()
