"""Reading the settings from the `.env` file, so they do not have to be exported by hand."""

import os
from collections.abc import MutableMapping
from pathlib import Path


def load_dotenv(path: Path = Path(".env"), environ: MutableMapping[str, str] = os.environ) -> None:
    """Puts the `NAME=value` lines of a file into the environment.

    A name that is already in the environment keeps its value, so a variable set in the shell wins
    over the file. Blank lines and lines that start with # are skipped; quotes around a value are
    removed. A missing file is not an error.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        environ.setdefault(name.strip(), value.strip().strip("\"'"))
