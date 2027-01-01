"""The requirements files match uv.lock.

Run `uv run poe requirements` after a change of the dependencies.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "requirements.txt": ["--no-default-groups"],
    "requirements-dev.txt": [],
    "requirements-person.txt": ["--no-default-groups", "--extra", "person"],
}


def _pins(text):
    """Return the pinned packages without comments."""
    return [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
@pytest.mark.parametrize("name", FILES)
def test_requirements_file_matches_the_lock(name):
    # The export is identical when the native build group is disabled
    out = subprocess.run(
        ["uv", "export", "--frozen", "--format", "requirements-txt", "--no-hashes", *FILES[name]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "UV_NO_GROUP": ""},
    ).stdout
    assert _pins((ROOT / name).read_text()) == _pins(out), (
        f"{name} is stale: run `uv run poe requirements`"
    )
