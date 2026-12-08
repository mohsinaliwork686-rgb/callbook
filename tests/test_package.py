from __future__ import annotations

import subprocess
import sys

import callbook


def test_version_matches_the_command() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "callbook", "--version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == f"callbook {callbook.__version__}"
