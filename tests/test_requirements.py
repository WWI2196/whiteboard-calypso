"""requirements*.txt (for pip users) match uv.lock. After changing dependencies: `uv run poe requirements`."""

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
    return [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
@pytest.mark.parametrize("name", FILES)
def test_requirements_file_matches_the_lock(name):
    out = subprocess.run(["uv", "export", "--frozen", "--format", "requirements-txt", "--no-hashes", *FILES[name]],
                         cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "UV_NO_GROUP": ""}).stdout  # The export is identical when the native build group is disabled
    assert _pins((ROOT / name).read_text()) == _pins(out), f"{name} is stale: run `uv run poe requirements`"
