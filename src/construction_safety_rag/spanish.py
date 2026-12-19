"""Questions in Spanish about the US rules: translated for the search, answered in Spanish.

The search and the "not covered" checks were built and measured on English (BM25 on English
words, an English reranker, a gate tuned on English scores). A Spanish question shares no words
with the English text, so the BM25 gate stops all of them. So a Spanish question is first
translated into English by a smaller model, and the English translation is what the gate and the
search see; the answer model then reads the original Spanish question with the English excerpts
and answers in Spanish. The cost is one more model call for each question, on the smaller model's
own free allowance.
"""

import json
from pathlib import Path
from typing import Any

from construction_safety_rag.answer import PROMPT_TEMPLATE
from construction_safety_rag.llm import LLM, LLMError

TRANSLATE_MODEL = "openai/gpt-oss-20b"  # a translation is easy; it has its own daily allowance
LANGUAGES = ("en", "es")
SPANISH_QUESTIONS = Path("eval/questions_es.toml")

TRANSLATE_PROMPT = """\
You translate questions about US construction safety rules (OSHA) from Spanish into English, \
for a search over the English text of the rules. Translate the meaning faithfully, with the \
words the rules are likely to use; keep every number and unit as written. Do not answer the \
question and do not add anything. Put the translation in "english"."""

TRANSLATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"english": {"type": "string"}},
    "required": ["english"],
    "additionalProperties": False,
}

SPANISH_STYLE = (
    'Write "answer" in Spanish, in a few sentences, although the excerpts are in English. Say '
    "what the rule requires, with its numbers, and keep the units of the rule (feet and inches, "
    "in Spanish pies and pulgadas)."
)
SPANISH_PROMPT = PROMPT_TEMPLATE.format(style=SPANISH_STYLE)
NOT_COVERED_ES = (
    "El texto que tengo (OSHA 29 CFR parte 1926, subpartes L, M, P y X) no parece cubrir esta "
    "pregunta."
)


class BadTranslation(LLMError):
    """The translation model did not give the JSON we asked for."""


class Translator:
    """Translates a question into English with a model, and remembers what the last call cost."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.tokens = 0  # tokens of the last translation: 0 when it came from a cache

    def __call__(self, question: str) -> str:
        raw = self.llm.complete(TRANSLATE_PROMPT, question, TRANSLATION_SCHEMA)
        self.tokens = int(getattr(self.llm, "last_tokens", 0))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as error:
            raise BadTranslation("the translation is not JSON") from error
        english = data.get("english") if isinstance(data, dict) else None
        if not isinstance(english, str) or not english.strip():
            raise BadTranslation("the translation has no English text")
        return english.strip()
