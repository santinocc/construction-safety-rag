"""A trace of an evaluation run: one line of JSON for each question, added as it is answered.

With the trace, a bad answer can be explained afterwards: which chunks were sent, what the model
said, how many tokens it cost. It is a plain file, with no service and no account.
"""

import json
from collections.abc import Mapping
from pathlib import Path


class TraceWriter:
    """Adds one JSON object per line to a file, creating the file and its folder when needed."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
