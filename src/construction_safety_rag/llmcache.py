"""A cache of the model's answers on disk, so that asking the same thing again costs no tokens.

The free tier allows a few hundred thousand tokens a day, and an evaluation asks dozens of
questions: with the cache, a run that stops half way (a limit, an error) continues where it was,
and a run that changes nothing costs nothing.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from construction_safety_rag.llm import LLM


def cache_key(model: str, system: str, user: str, schema: Mapping[str, Any]) -> str:
    """What a model's answer depends on, as a name: the model, both messages and the schema.

    The question and the chunks sent are inside `user`, and the instructions inside `system`, so
    a change to any of them gives another key and the old answer is not used.
    """
    parts = {"model": model, "system": system, "user": user, "schema": dict(schema)}
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path: Path) -> str | None:
    """The saved answer, or None if there is none or the file cannot be trusted."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    response = data.get("response") if isinstance(data, dict) else None
    return response if isinstance(response, str) else None


def _write(path: Path, response: str) -> None:
    """Saves the answer so that a crash in the middle never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"response": response}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class CachedLLM:
    """An LLM that answers from the cache when it can and asks `inner` when it cannot.

    An answer is saved only after the model gave it: an error is never cached.
    """

    def __init__(self, inner: LLM, directory: Path, model: str) -> None:
        self.inner = inner
        self.directory = directory
        self.model = model
        self.calls = 0  # how many times it was asked
        self.hits = 0  # how many of those the cache answered
        self.last_hit = False
        self.last_tokens = 0  # tokens the last call used: 0 when the cache answered

    def complete(self, system: str, user: str, schema: Mapping[str, Any]) -> str:
        self.calls += 1
        path = self.directory / f"{cache_key(self.model, system, user, schema)}.json"
        saved = _read(path)
        if saved is not None:
            self.hits += 1
            self.last_hit = True
            self.last_tokens = 0
            return saved
        response = self.inner.complete(system, user, schema)
        self.last_hit = False
        self.last_tokens = int(getattr(self.inner, "last_tokens", 0))
        _write(path, response)
        return response
