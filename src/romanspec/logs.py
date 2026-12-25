"""Logging of the command-line tools: INFO on screen, DEBUG in a file."""
from __future__ import annotations

import logging
import platform
import subprocess
import sys
from pathlib import Path


def setup(logfile: Path, verbose: bool = False, quiet: bool = False) -> None:
    """Configure logging once; the file starts with the code version, the command and the host."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    screen = logging.StreamHandler(sys.stderr)
    screen.setLevel(logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO)
    screen.setFormatter(logging.Formatter("%(message)s"))
    file = logging.FileHandler(logfile)
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(screen)
    root.addHandler(file)
    logging.captureWarnings(True)
    for noisy in ("asdf", "matplotlib", "numba", "stdatamodels", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    here = Path(__file__).parent
    git = subprocess.run(["git", "-C", str(here), "describe", "--always", "--dirty=+"], capture_output=True, text=True, check=False)
    logging.getLogger(__name__).debug("version %s, host %s, command: %s", git.stdout.strip() or "unknown",
                                      platform.node(), " ".join(sys.argv))
