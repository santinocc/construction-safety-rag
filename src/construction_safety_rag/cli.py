"""The command line: `csrag`. The commands arrive stage by stage."""

import argparse
import importlib
import json
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from construction_safety_rag import __version__, db, ecfr
from construction_safety_rag.agent import MAX_STEPS, run_agent
from construction_safety_rag.agentcases import check_cases, load_cases
from construction_safety_rag.agentcompare import (
    ask_plain,
    format_side_by_side,
    format_turn_by_turn,
)
from construction_safety_rag.agenteval import DEFAULT_MEMORY, evaluate_agent
from construction_safety_rag.agenteval import run_from_record as agent_run_from_record
from construction_safety_rag.agentreport import format_agent_summary, format_turns
from construction_safety_rag.agenttools import ToolBox
from construction_safety_rag.answer import (
    DEFAULT_LEVEL,
    LEVELS,
    TOP_K,
    Answer,
    BadAnswer,
    Retriever,
    answer_question,
    hit_gate,
)
from construction_safety_rag.answerreport import (
    format_answer_summary,
    format_answers,
    format_comparison,
)
from construction_safety_rag.bm25 import Index
from construction_safety_rag.chunks import build_chunks, passage_text
from construction_safety_rag.config import load_dotenv
from construction_safety_rag.elaws import SOURCE as ELAWS_SOURCE
from construction_safety_rag.elaws import fetch as fetch_elaws
from construction_safety_rag.elaws import make_client as elaws_client
from construction_safety_rag.embeddings import (
    DEFAULT_TABLE,
    Embedder,
    EmbeddingError,
    ModelSpec,
    embedder_from_env,
    spec_from_env,
)
from construction_safety_rag.evalanswers import (
    TOKENS_PER_CALL,
    AnswerRun,
    evaluate_answers,
    run_from_record,
)
from construction_safety_rag.evalretrieval import (
    DEPTH,
    MODES,
    best_scores,
    format_gate,
    format_ranks,
    format_summary,
    make_retrievers,
    rank_questions,
)
from construction_safety_rag.evalset import (
    SPLITS,
    EvalSetError,
    Question,
    check_questions,
    known_sections,
    load_questions,
)
from construction_safety_rag.jurisdictions import JURISDICTIONS, US, Jurisdiction
from construction_safety_rag.llm import LLM, GroqClient, LLMError, groq_from_env
from construction_safety_rag.llmcache import CachedChat, CachedLLM
from construction_safety_rag.memory import remember
from construction_safety_rag.parser import load_sections
from construction_safety_rag.rerank import Reranker, rerank_search, reranker_from_env
from construction_safety_rag.retrieval import hybrid_search, vector_search
from construction_safety_rag.spanish import (
    LANGUAGES,
    NOT_COVERED_ES,
    SPANISH_PROMPT,
    SPANISH_QUESTIONS,
    TRANSLATE_MODEL,
    Translator,
)
from construction_safety_rag.trace import TraceWriter

RETRIEVAL_MODES = MODES
FRAMEWORKS = ("langchain", "llamaindex")
DEFAULT_MAX_TOKENS = 150_000  # of the 200,000 a day that the free tier gives for one model
DEFAULT_PAUSE = 30.0  # about 4,000 tokens a question, and 8,000 tokens a minute are allowed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="csrag",
        description="Answers construction safety questions from the OSHA rules, with citations. "
        "Educational only: not legal or safety advice.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    fetch = commands.add_parser(
        "fetch",
        help="download the rules: the eCFR (saved in data/ecfr), or with --jurisdiction jp "
        "e-Gov (saved in data/elaws)",
    )
    add_jurisdiction(fetch)
    fetch.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    fetch.add_argument("--directory", type=Path, help="where to save it")

    sections = commands.add_parser("sections", help="list the sections, or print one of them")
    sections.add_argument("section", nargs="?", help="a section to print, such as 1926.501")
    add_jurisdiction(sections)
    sections.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    sections.add_argument("--directory", type=Path, help="where the text was saved")

    index = commands.add_parser(
        "index", help="embed the chunks and store them in the database (start it first)"
    )
    add_jurisdiction(index)
    index.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    index.add_argument("--directory", type=Path, help="where the text was saved")

    check = commands.add_parser("eval-check", help="check the file of evaluation questions")
    add_jurisdiction(check)
    check.add_argument(
        "--file", type=Path, help="the questions (TOML) (default: the jurisdiction's)"
    )
    check.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    check.add_argument("--directory", type=Path, help="where the text was saved")

    measure = commands.add_parser(
        "eval-retrieval",
        help="measure where the right section ranks for each way of searching (no model, free)",
    )
    add_jurisdiction(measure)
    measure.add_argument(
        "--file", type=Path, help="the questions (TOML) (default: the jurisdiction's)"
    )
    measure.add_argument(
        "--split",
        choices=SPLITS,
        default="dev",
        help="which questions: dev (default). test is read once, at the end: it needs --final",
    )
    measure.add_argument(
        "--final", action="store_true", help="confirm that it is time to read the test questions"
    )
    measure.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        help="the ways of searching (default: all that work for the jurisdiction; vector, hybrid "
        "and rerank need the database)",
    )
    measure.add_argument(
        "--depth", type=int, default=DEPTH, help="how many chunks each search returns"
    )
    measure.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    measure.add_argument("--directory", type=Path, help="where the text was saved")

    answers = commands.add_parser(
        "eval-answers",
        help="ask the model the evaluation questions and report (uses the free tier of Groq)",
    )
    add_jurisdiction(answers)
    add_language(answers)
    answers.add_argument(
        "--file", type=Path, help="the questions (TOML) (default: the jurisdiction's)"
    )
    answers.add_argument(
        "--split",
        choices=SPLITS,
        default="dev",
        help="which questions: dev (default). test is read once, at the end: it needs --final",
    )
    answers.add_argument(
        "--final", action="store_true", help="confirm that it is time to read the test questions"
    )
    answers.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="hybrid",
        help="how to find the sections (default: %(default)s; vector and hybrid need the database)",
    )
    answers.add_argument(
        "--level",
        choices=tuple(LEVELS),
        default=DEFAULT_LEVEL,
        help="how the answer is written: plain (simpler words) or standard (default: %(default)s)",
    )
    answers.add_argument(
        "--model", help="the Groq model (default: GROQ_MODEL from the environment, or gpt-oss-120b)"
    )
    answers.add_argument(
        "--limit", type=int, help="ask only the first N questions of the split (a small trial)"
    )
    answers.add_argument(
        "--only", nargs="+", metavar="ID", help="ask only the questions with these ids"
    )
    answers.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="the most tokens to spend: the run stops before passing it (default: %(default)s)",
    )
    answers.add_argument(
        "--pause",
        type=float,
        default=DEFAULT_PAUSE,
        help="seconds to wait after each call to the model, for the free limit per minute "
        "(default: %(default)s)",
    )
    answers.add_argument(
        "--cache", type=Path, default=Path(".eval-cache"), help="where the answers are kept"
    )
    answers.add_argument(
        "--runs", type=Path, default=Path("eval/runs"), help="where the trace of the run is written"
    )
    answers.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    answers.add_argument("--directory", type=Path, help="where the text was saved")

    report = commands.add_parser(
        "eval-report", help="print the report of a run again, from its trace (no model, free)"
    )
    report.add_argument("trace", type=Path, help="the .jsonl file a run of eval-answers wrote")
    report.add_argument(
        "--file", type=Path, default=Path("eval/questions.toml"), help="the questions (TOML)"
    )
    report.add_argument(
        "--against",
        type=Path,
        help="another trace: also say on how many questions both runs made the same decision "
        "(answered or refused)",
    )

    agent_report = commands.add_parser(
        "eval-agent-report",
        help="print the report of an agent run again, from its trace (no model, free)",
    )
    agent_report.add_argument("trace", type=Path, help="the .jsonl file a run of eval-agent wrote")
    agent_report.add_argument(
        "--file", type=Path, default=Path("eval/agent_cases.toml"), help="the cases (TOML)"
    )

    compare = commands.add_parser(
        "compare-index",
        help="load the chunks into a framework's own tables (Stage 4: needs the frameworks group)",
    )
    compare.add_argument("--framework", choices=FRAMEWORKS, required=True)
    compare.add_argument(
        "--collection",
        default=None,
        help="the name of the collection, or of the table for llamaindex (default: osha_1926)",
    )
    compare.add_argument(
        "--date", default=ecfr.ECFR_DATE, help="the date of the text (default: %(default)s)"
    )
    compare.add_argument(
        "--directory", type=Path, default=Path("data/ecfr"), help="where the text was saved"
    )

    ask = commands.add_parser("ask", help="ask a question and get an answer with citations")
    ask.add_argument("question", help="the question, in quotes")
    ask.add_argument("--top-k", type=int, default=TOP_K, help="how many sections to send")
    ask.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="hybrid",
        help="how to find the sections: by words (bm25), by meaning (vector) or both "
        "(hybrid). The last two need the database and `csrag index` (default: %(default)s)",
    )
    ask.add_argument(
        "--level",
        choices=tuple(LEVELS),
        default=DEFAULT_LEVEL,
        help="how the answer is written: plain (simpler words) or standard (default: %(default)s)",
    )
    add_jurisdiction(ask)
    add_language(ask)
    ask.add_argument("--date", help="the date of the text (default: the jurisdiction's)")
    ask.add_argument("--directory", type=Path, help="where the text was saved")
    agent = commands.add_parser(
        "agent",
        help="ask with the agent: it searches the rules with tools, and remembers the last turns",
    )
    agent.add_argument(
        "question", nargs="?", help="one question; without it, type questions until an empty line"
    )
    agent.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="rerank",
        help="how the search tool finds the sections (default: %(default)s)",
    )
    agent.add_argument(
        "--model", help="the Groq model (default: GROQ_MODEL from the environment, or gpt-oss-120b)"
    )
    agent.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help="most model calls for one question (default: %(default)s)",
    )
    agent.add_argument(
        "--memory",
        type=int,
        default=4,
        help="how many earlier questions are remembered; 0 for none (default: %(default)s)",
    )
    agent.add_argument(
        "--verbose", action="store_true", help="say how many model calls and which tools were used"
    )
    agent.add_argument(
        "--cache", type=Path, default=Path(".eval-cache"), help="where the replies are kept"
    )
    agent.add_argument(
        "--date", default=ecfr.ECFR_DATE, help="the date of the text (default: %(default)s)"
    )
    agent.add_argument(
        "--directory", type=Path, default=Path("data/ecfr"), help="where the text was saved"
    )
    serve = commands.add_parser(
        "serve",
        help="run the web API that the chat in construction-safety-web calls (needs the database)",
    )
    serve.add_argument(
        "--host", default="127.0.0.1", help="the address to listen on (default: %(default)s)"
    )
    serve.add_argument(
        "--port", type=int, default=8000, help="the port to listen on (default: %(default)s)"
    )
    agent_eval = commands.add_parser(
        "eval-agent",
        help="run the agent cases and report how it behaved (uses the free tier of Groq)",
    )
    agent_eval.add_argument(
        "--file", type=Path, default=Path("eval/agent_cases.toml"), help="the cases (TOML)"
    )
    agent_eval.add_argument(
        "--split",
        choices=SPLITS,
        default="dev",
        help="which cases: dev (default). test is read once, at the end: it needs --final",
    )
    agent_eval.add_argument(
        "--final", action="store_true", help="confirm that it is time to read the test cases"
    )
    agent_eval.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="rerank",
        help="how the search tool finds the sections (default: %(default)s)",
    )
    agent_eval.add_argument(
        "--model", help="the Groq model (default: GROQ_MODEL from the environment, or gpt-oss-120b)"
    )
    agent_eval.add_argument(
        "--only", nargs="+", metavar="ID", help="run only the cases with these ids"
    )
    agent_eval.add_argument(
        "--max-tokens",
        type=int,
        default=150_000,
        help="the most tokens to spend: the run stops before passing it (default: %(default)s)",
    )
    agent_eval.add_argument(
        "--pause",
        type=float,
        default=30.0,
        help="seconds to wait after each call to the model (default: %(default)s)",
    )
    agent_eval.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help="most model calls for one question (default: %(default)s)",
    )
    agent_eval.add_argument(
        "--memory",
        type=int,
        default=DEFAULT_MEMORY,
        help="how many earlier turns are remembered; 0 for none (default: %(default)s)",
    )
    agent_eval.add_argument(
        "--compare",
        action="store_true",
        help="also ask the same turns with the plain pipeline (one search, one answer) and compare",
    )
    agent_eval.add_argument(
        "--cache", type=Path, default=Path(".eval-cache"), help="where the replies are kept"
    )
    agent_eval.add_argument(
        "--runs", type=Path, default=Path("eval/runs"), help="where the trace of the run is written"
    )
    agent_eval.add_argument(
        "--date", default=ecfr.ECFR_DATE, help="the date of the text (default: %(default)s)"
    )
    agent_eval.add_argument(
        "--directory", type=Path, default=Path("data/ecfr"), help="where the text was saved"
    )
    return parser


def add_jurisdiction(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--jurisdiction",
        choices=sorted(JURISDICTIONS),
        default=US.name,
        help="us: OSHA 29 CFR 1926 (English); jp: 労働安全衛生規則 (Japanese) "
        "(default: %(default)s)",
    )


def add_language(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--language",
        choices=LANGUAGES,
        default="en",
        help="the language of the questions and answers for the US rules: es translates the "
        f"question into English for the search (with {TRANSLATE_MODEL}) and answers in Spanish "
        "(default: %(default)s)",
    )


def language_problem(language: str, jurisdiction: Jurisdiction, level: str) -> str | None:
    """Why the language cannot be used with these options, or None."""
    if language == "en":
        return None
    if jurisdiction.code != US.code:
        return "--language es is for the US rules: the Japanese rules are asked in Japanese"
    if level != DEFAULT_LEVEL:
        return "--level is for the English answers only"
    return None


def make_translator() -> Translator:
    """The model that translates Spanish questions into English (its own free allowance)."""
    return Translator(make_groq(TRANSLATE_MODEL))


def run_fetch(date: str | None, directory: Path | None, jurisdiction: Jurisdiction = US) -> int:
    if jurisdiction.code == US.code:
        with ecfr.make_client() as client:
            for path in ecfr.fetch_all(client, directory or US.directory, date or US.date):
                print(f"saved {path}")
        return 0
    with elaws_client() as client:
        path = fetch_elaws(client, directory or jurisdiction.directory, date or jurisdiction.date)
    print(f"saved {path}")
    print(f"source: {ELAWS_SOURCE}")
    return 0


def run_sections(
    section: str | None,
    date: str | None,
    directory: Path | None,
    jurisdiction: Jurisdiction = US,
) -> int:
    sections = jurisdiction.sections(directory, date)
    if section is None:
        for found in sections:
            print(f"{found.id}  {found.heading}  ({len(found.paragraphs)} paragraphs)")
        return 0
    for found in sections:
        if found.id == section:
            for paragraph in found.paragraphs:
                print(f"{paragraph.path}  {paragraph.text}")
            return 0
    print(f"no section {section!r}: run `csrag sections` to see the list", file=sys.stderr)
    return 1


def run_eval_check(
    file: Path | None,
    date: str | None,
    directory: Path | None,
    jurisdiction: Jurisdiction = US,
) -> int:
    try:
        questions = load_questions(file or jurisdiction.questions)
    except EvalSetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    problems = check_questions(questions, known_sections(jurisdiction.sections(directory, date)))
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    if problems:
        return 1
    dev = sum(question.split == "dev" for question in questions)
    answerable = sum(question.kind == "answerable" for question in questions)
    ambiguous = sum(question.kind == "ambiguous" for question in questions)
    print(
        f"{len(questions)} questions are fine: dev {dev}, test {len(questions) - dev}; "
        f"answerable {answerable}, ambiguous {ambiguous}, "
        f"not covered {len(questions) - answerable - ambiguous}"
    )
    return 0


def run_eval_retrieval(
    file: Path | None,
    split: str,
    final: bool,
    modes: Sequence[str] | None,
    depth: int,
    date: str | None,
    directory: Path | None,
    jurisdiction: Jurisdiction = US,
) -> int:
    if split == "test" and not final:
        print(
            "error: the test questions are read once, at the end of the evaluation: "
            "add --final when it is time",
            file=sys.stderr,
        )
        return 1
    modes = list(modes or jurisdiction.modes)
    unusable = [mode for mode in modes if mode not in jurisdiction.modes]
    if unusable:
        print(
            f"error: {', '.join(unusable)} does not work for {jurisdiction.name}: "
            f"use {', '.join(jurisdiction.modes)}",
            file=sys.stderr,
        )
        return 1
    try:
        questions = [
            question
            for question in load_questions(file or jurisdiction.questions)
            if question.split == split
        ]
        connection = embedder = None
        table = DEFAULT_TABLE
        if any(mode != "bm25" for mode in modes):
            connection = make_connection()
            table = make_spec().table
            # the chunks that have vectors
            chunks = db.load_chunks(connection, jurisdiction=jurisdiction.code, table=table)
            if not chunks:
                raise db.DatabaseError(
                    f"the database has no {jurisdiction.code} chunks: run `uv run csrag index"
                    + (
                        ""
                        if jurisdiction.code == US.code
                        else f" --jurisdiction {jurisdiction.name}"
                    )
                    + "` first"
                )
            embedder = make_embedder()
        else:
            chunks = jurisdiction.chunks(directory, date)
        index = jurisdiction.index(chunks)
        reranker = make_reranker() if "rerank" in modes else None
        retrievers = make_retrievers(
            modes, index, connection, embedder, table, reranker, jurisdiction.code
        )
        ranks = {mode: rank_questions(questions, retrievers[mode], depth) for mode in modes}
    except (EvalSetError, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    answerable = [question for question in questions if question.kind == "answerable"]
    ambiguous = [question for question in questions if question.kind == "ambiguous"]
    not_covered = [question for question in questions if question.kind == "not_covered"]
    print(
        f"retrieval on the {split} questions: {len(answerable)} answerable, "
        f"{len(ambiguous)} ambiguous, {len(not_covered)} not covered; "
        f"each search returns {depth} chunks\n"
    )
    print(format_ranks(questions, ranks, depth))
    print()
    print(format_summary(ranks, depth))
    print()
    covered = answerable + ambiguous
    print(
        format_gate(
            best_scores(covered, index), best_scores(not_covered, index), jurisdiction.min_score
        )
    )
    return 0


def make_groq(model: str | None) -> GroqClient:
    """Groq, set up from the environment and the .env file; `model` replaces GROQ_MODEL."""
    load_dotenv()
    environ = dict(os.environ)
    if model:
        environ["GROQ_MODEL"] = model
    return groq_from_env(environ)


def run_eval_answers(
    file: Path | None,
    split: str,
    final: bool,
    retrieval: str,
    model: str | None,
    limit: int | None,
    only: Sequence[str] | None,
    max_tokens: int,
    pause: float,
    cache: Path,
    runs: Path,
    date: str | None,
    directory: Path | None,
    level: str = DEFAULT_LEVEL,
    jurisdiction: Jurisdiction = US,
    language: str = "en",
) -> int:
    if jurisdiction.system is not None and level != DEFAULT_LEVEL:
        print(f"error: --level is for the US rules only, not {jurisdiction.name}", file=sys.stderr)
        return 1
    problem = language_problem(language, jurisdiction, level)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    spanish = language == "es"
    if split == "test" and not final:
        print(
            "error: the test questions are read once, at the end of the evaluation: "
            "add --final when it is time",
            file=sys.stderr,
        )
        return 1
    if max_tokens < TOKENS_PER_CALL:
        print(f"error: --max-tokens must be at least {TOKENS_PER_CALL}", file=sys.stderr)
        return 1
    try:
        questions = [
            question
            for question in load_questions(
                file or (SPANISH_QUESTIONS if spanish else jurisdiction.questions)
            )
            if question.split == split
        ]
        if only:
            unknown = [name for name in only if name not in {q.id for q in questions}]
            if unknown:
                raise EvalSetError(f"no {split} question with the id {', '.join(unknown)}")
            questions = [question for question in questions if question.id in only]
        questions = questions[:limit] if limit is not None else questions
        groq = make_groq(model)
        translator = make_translator() if spanish else None
        index, retrieve = prepare_retrieval(retrieval, date, directory, jurisdiction)
    except (EvalSetError, LLMError, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    llm = CachedLLM(groq, cache, groq.model)
    if translator is not None:  # the translations are kept in the cache too
        translator = Translator(CachedLLM(translator.llm, cache, TRANSLATE_MODEL))
    name = groq.model.replace("/", "-")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    place = "" if jurisdiction.code == US.code else f"{jurisdiction.name}-"
    place += "es-" if spanish else ""
    trace_path = runs / f"{stamp}-{place}{split}-{retrieval}-{level}-{name}.jsonl"
    print(
        f"asking {len(questions)} {split} questions of {groq.model} "
        f"({retrieval} retrieval, {level} level); "
        f"at most {max_tokens} tokens, {pause:.0f} s between calls\n"
    )
    evaluation = evaluate_answers(
        questions,
        index,
        llm,
        retrieve,
        retrieval=retrieval,
        max_tokens=max_tokens,
        trace=TraceWriter(trace_path),
        pause=pause,
        level=level,
        system=SPANISH_PROMPT if spanish else jurisdiction.system,
        not_covered=NOT_COVERED_ES if spanish else jurisdiction.not_covered,
        min_score=jurisdiction.min_score,
        translate=translator,
    )
    print(format_answers(evaluation.runs))
    print()
    print(format_answer_summary(evaluation.runs))
    print(f"\ntrace: {trace_path}")
    if evaluation.error:
        print(f"error: the model stopped the run: {evaluation.error}", file=sys.stderr)
        return 1
    if evaluation.stopped_early:
        asked = len(evaluation.runs)
        print(
            f"stopped before the token budget was passed, after {asked} of "
            f"{len(questions)} questions: run it again to continue from the cache"
        )
    return 0


def read_trace(trace: Path, questions: Mapping[str, Question]) -> list[AnswerRun]:
    """The runs written in a trace, rebuilt with the current questions."""
    lines = trace.read_text(encoding="utf-8").splitlines()
    return [run_from_record(json.loads(line), questions) for line in lines if line.strip()]


def run_eval_report(trace: Path, file: Path, against: Path | None = None) -> int:
    try:
        questions = {question.id: question for question in load_questions(file)}
        runs = read_trace(trace, questions)
        reference = read_trace(against, questions) if against else None
    except (EvalSetError, OSError, ValueError, KeyError) as error:
        print(f"error: cannot report on {trace}: {error!r}", file=sys.stderr)
        return 1
    print(format_answers(runs))
    print()
    print(format_answer_summary(runs))
    if against and reference is not None:
        print()
        print(format_comparison(runs, reference, against.name))
    return 0


def run_eval_agent_report(trace: Path, file: Path) -> int:
    """Prints the report of an agent run again from its trace, with the cases as they are now."""
    try:
        cases = {case.id: case for case in load_cases(file)}
        lines = trace.read_text(encoding="utf-8").splitlines()
        runs = [agent_run_from_record(json.loads(line), cases) for line in lines if line.strip()]
    except (EvalSetError, OSError, ValueError, KeyError, IndexError) as error:
        print(f"error: cannot report on {trace}: {error!r}", file=sys.stderr)
        return 1
    print(format_turns(runs))
    print()
    print(format_agent_summary(runs))
    return 0


def make_embedder() -> Embedder:
    """The model that turns text into vectors, set up from the environment and the .env file."""
    load_dotenv()
    return embedder_from_env()


def make_reranker() -> Reranker:
    """The model that re-orders the candidates, set up from the environment and the .env file."""
    load_dotenv()
    return reranker_from_env()


def make_spec() -> ModelSpec:
    """What the database needs to know about the embedding model that is in use."""
    load_dotenv()
    return spec_from_env()


def make_connection() -> db.Connection:
    """A connection to the database named in DATABASE_URL (in the environment or the .env file)."""
    load_dotenv()
    return db.connect(db.database_url())


def run_index(date: str | None, directory: Path | None, jurisdiction: Jurisdiction = US) -> int:
    try:
        chunks = jurisdiction.chunks(directory, date)
        connection = make_connection()  # first, so that a database that is down fails fast
        spec = make_spec()
        embedder = make_embedder()
        print(
            f"embedding {len(chunks)} chunks with {spec.name} "
            "(the first run loads the model: about 20 seconds)"
        )
        vectors = embedder.embed_passages([passage_text(chunk) for chunk in chunks])
        db.create_schema(connection, spec.table, spec.dimensions)
        db.replace_chunks(
            connection,
            chunks,
            vectors,
            jurisdiction=jurisdiction.code,
            table=spec.table,
            dimensions=spec.dimensions,
        )
    except (db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"stored {len(chunks)} {jurisdiction.code} chunks in the table {spec.table!r}")
    return 0


def run_compare_index(framework: str, collection: str | None, date: str, directory: Path) -> int:
    try:
        # Imported here: the frameworks are an optional group, and the rest must work without it.
        side = importlib.import_module(f"construction_safety_rag.compare.{framework}_side")
    except ImportError as error:
        print(
            "error: the frameworks are not installed: run `uv sync --group frameworks`",
            file=sys.stderr,
        )
        print(f"({error})", file=sys.stderr)
        return 1
    name = collection or side.DEFAULT_NAME
    try:
        chunks = build_chunks(load_sections(directory, date))
        load_dotenv()
        print(f"embedding {len(chunks)} chunks (the first run loads the model: about 20 seconds)")
        side.load_into(make_embedder(), db.database_url(), name, chunks)
    except (db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"stored {len(chunks)} chunks in {framework}'s collection {name!r}")
    return 0


def make_llm() -> LLM:
    """The model to ask: Groq, set up from the environment and the .env file."""
    load_dotenv()
    return groq_from_env()


def prepare_retrieval(
    retrieval: str, date: str | None, directory: Path | None, jurisdiction: Jurisdiction = US
) -> tuple[Index, Retriever | None]:
    """The index of chunks and the function that finds them, for one way of searching.

    `bm25` needs only the saved text. The other ways read the chunks of the jurisdiction from the
    database, the same ones that have vectors, so that both searches speak about the same chunks.
    The reranker reads English only, so `rerank` is for the US rules.
    """
    if retrieval == "bm25":
        return jurisdiction.index(jurisdiction.chunks(directory, date)), None
    if retrieval == "rerank" and jurisdiction.code != US.code:
        raise db.DatabaseError("the reranker reads English only: use bm25, vector or hybrid")
    connection = make_connection()
    table = make_spec().table
    chunks = db.load_chunks(connection, jurisdiction=jurisdiction.code, table=table)
    if not chunks:
        raise db.DatabaseError(
            f"the database has no {jurisdiction.code} chunks: run `uv run csrag index"
            + ("" if jurisdiction.code == US.code else f" --jurisdiction {jurisdiction.name}")
            + "` first"
        )
    index = jurisdiction.index(chunks)
    embedder = make_embedder()
    if retrieval == "vector":
        return index, lambda question, top_k: vector_search(
            question, connection, embedder, top_k, table, jurisdiction.code
        )
    if retrieval == "rerank":
        reranker = make_reranker()
        return index, lambda question, top_k: rerank_search(
            question, index, connection, embedder, reranker, top_k, table=table
        )
    return index, lambda question, top_k: hybrid_search(
        question, index, connection, embedder, top_k, table=table, jurisdiction=jurisdiction.code
    )


def run_ask(
    question: str,
    top_k: int,
    date: str | None,
    directory: Path | None,
    retrieval: str = "hybrid",
    level: str = DEFAULT_LEVEL,
    jurisdiction: Jurisdiction = US,
    language: str = "en",
) -> int:
    if jurisdiction.system is not None and level != DEFAULT_LEVEL:
        print(f"error: --level is for the US rules only, not {jurisdiction.name}", file=sys.stderr)
        return 1
    problem = language_problem(language, jurisdiction, level)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    spanish = language == "es"
    try:
        llm = make_llm()
        index, retrieve = prepare_retrieval(retrieval, date, directory, jurisdiction)
        searched = make_translator()(question) if spanish else None
        answer = answer_question(
            question,
            index,
            llm,
            top_k,
            jurisdiction.min_score,
            retrieve=retrieve,
            level=level,
            min_hit_score=hit_gate(retrieval),
            system=SPANISH_PROMPT if spanish else jurisdiction.system,
            not_covered=NOT_COVERED_ES if spanish else jurisdiction.not_covered,
            search_question=searched,
        )
    except (LLMError, BadAnswer, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    show_answer(answer)
    return 2 if answer.problems else 0


def run_eval_agent(
    file: Path,
    split: str,
    final: bool,
    retrieval: str,
    model: str | None,
    only: Sequence[str] | None,
    max_tokens: int,
    pause: float,
    max_steps: int,
    memory: int,
    compare: bool,
    cache: Path,
    runs: Path,
    date: str,
    directory: Path,
) -> int:
    """Runs the agent cases of a split, prints a line for each turn and the summary."""
    if split == "test" and not final:
        print(
            "error: the test cases are read once, at the end of the evaluation: "
            "add --final when it is time",
            file=sys.stderr,
        )
        return 1
    if max_tokens < TOKENS_PER_CALL:
        print(f"error: --max-tokens must be at least {TOKENS_PER_CALL}", file=sys.stderr)
        return 1
    try:
        every_case = load_cases(file)
        problems = check_cases(every_case, known_sections(load_sections(directory, date)))
        for problem in problems:
            print(f"problem: {problem}", file=sys.stderr)
        if problems:
            return 1
        cases = [case for case in every_case if case.split == split]
        if only:
            unknown = [name for name in only if name not in {case.id for case in cases}]
            if unknown:
                raise EvalSetError(f"no {split} case with the id {', '.join(unknown)}")
            cases = [case for case in cases if case.id in only]
        groq = make_groq(model)
        index, retrieve = prepare_retrieval(retrieval, date, directory)
    except (EvalSetError, LLMError, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    chat = CachedChat(groq, cache, groq.model, pause=pause)
    name = groq.model.replace("/", "-")
    trace_path = runs / f"{time.strftime('%Y%m%d-%H%M%S')}-agent-{split}-{retrieval}-{name}.jsonl"
    turns = sum(len(case.turns) for case in cases)
    print(
        f"running {len(cases)} {split} cases ({turns} turns) of {groq.model} "
        f"({retrieval} retrieval); at most {max_tokens} tokens, {pause:.0f} s between calls\n"
    )
    evaluation = evaluate_agent(
        cases,
        chat,
        index,
        retrieve,
        retrieval=retrieval,
        max_tokens=max_tokens,
        trace=TraceWriter(trace_path),
        max_steps=max_steps,
        memory=memory,
    )
    print(format_turns(evaluation.runs))
    print()
    print(format_agent_summary(evaluation.runs))
    if compare and evaluation.runs and not evaluation.error:
        print()
        try:
            plain = ask_plain(
                evaluation.runs,
                split,
                index,
                CachedLLM(groq, cache, groq.model),
                retrieve,
                retrieval,
                pause,
            )
        except LLMError as error:
            print(f"error: the plain pipeline stopped: {error}", file=sys.stderr)
            return 1
        print(format_turn_by_turn(evaluation.runs, plain))
        print()
        print(format_side_by_side(evaluation.runs, plain))
    print(f"\ntrace: {trace_path}")
    if evaluation.error:
        print(f"error: the model stopped the run: {evaluation.error}", file=sys.stderr)
        return 1
    if evaluation.stopped_early:
        print(
            f"stopped before the token budget was passed, after {len(evaluation.runs)} of "
            f"{turns} turns: run it again to continue from the cache",
            file=sys.stderr,
        )
        return 1
    return 0


def show_answer(answer: Answer) -> None:
    """Prints an answer the way `ask` does: the text, the sources, the notice and the warnings."""
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations:
            print(f"  {citation}")
    if answer.answered:
        print("\nEducational only: not legal or safety advice.")
    for problem in answer.problems:
        print(f"warning: {problem}", file=sys.stderr)


def typed_questions() -> Iterator[str]:
    """The questions the user types, one at a time, until an empty line, "exit" or the end."""
    while True:
        try:
            text = input("question> ").strip()
        except EOFError:
            return
        if not text or text.lower() == "exit":
            return
        yield text


def run_agent_chat(
    question: str | None,
    retrieval: str,
    model: str | None,
    max_steps: int,
    memory: int,
    verbose: bool,
    cache: Path,
    date: str,
    directory: Path,
) -> int:
    """Answers with the agent: the question given, or the ones typed, with a short memory."""
    try:
        groq = make_groq(model)
        chat = CachedChat(groq, cache, groq.model)
        index, retrieve = prepare_retrieval(retrieval, date, directory)
    except (LLMError, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    history: list[dict[str, str]] = []
    problems = False
    for text in iter([question]) if question else typed_questions():
        try:
            result = run_agent(text, chat, ToolBox(index, retrieve), history, max_steps)
        except LLMError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if result.asked:
            print(f"? {result.answer.text}")
        else:
            show_answer(result.answer)
        if verbose:
            used = ", ".join(result.tools) or "no tools"
            print(f"[{result.steps} model calls: {used}]", file=sys.stderr)
        problems = problems or bool(result.answer.problems)
        history = remember(history, text, result.answer, memory)
        print()
    return 2 if problems else 0


def run_serve(host: str, port: int) -> int:
    """Runs the web API (see api.py). The models load first, so the first request is not slow."""
    import uvicorn

    from construction_safety_rag.api import build_assistant, create_app

    try:
        assistant = build_assistant()
    except (LLMError, db.DatabaseError, EmbeddingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    uvicorn.run(create_app(assistant), host=host, port=port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command line and returns the exit code (0 means it went well)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return run_fetch(args.date, args.directory, JURISDICTIONS[args.jurisdiction])
    if args.command == "sections":
        return run_sections(
            args.section, args.date, args.directory, JURISDICTIONS[args.jurisdiction]
        )
    if args.command == "index":
        return run_index(args.date, args.directory, JURISDICTIONS[args.jurisdiction])
    if args.command == "eval-check":
        return run_eval_check(
            args.file, args.date, args.directory, JURISDICTIONS[args.jurisdiction]
        )
    if args.command == "eval-retrieval":
        return run_eval_retrieval(
            args.file,
            args.split,
            args.final,
            args.modes,
            args.depth,
            args.date,
            args.directory,
            JURISDICTIONS[args.jurisdiction],
        )
    if args.command == "eval-answers":
        return run_eval_answers(
            args.file,
            args.split,
            args.final,
            args.retrieval,
            args.model,
            args.limit,
            args.only,
            args.max_tokens,
            args.pause,
            args.cache,
            args.runs,
            args.date,
            args.directory,
            args.level,
            JURISDICTIONS[args.jurisdiction],
            args.language,
        )
    if args.command == "eval-report":
        return run_eval_report(args.trace, args.file, args.against)
    if args.command == "eval-agent-report":
        return run_eval_agent_report(args.trace, args.file)
    if args.command == "compare-index":
        return run_compare_index(args.framework, args.collection, args.date, args.directory)
    if args.command == "ask":
        return run_ask(
            args.question,
            args.top_k,
            args.date,
            args.directory,
            args.retrieval,
            args.level,
            JURISDICTIONS[args.jurisdiction],
            args.language,
        )
    if args.command == "serve":
        return run_serve(args.host, args.port)
    if args.command == "agent":
        return run_agent_chat(
            args.question,
            args.retrieval,
            args.model,
            args.max_steps,
            args.memory,
            args.verbose,
            args.cache,
            args.date,
            args.directory,
        )
    if args.command == "eval-agent":
        return run_eval_agent(
            args.file,
            args.split,
            args.final,
            args.retrieval,
            args.model,
            args.only,
            args.max_tokens,
            args.pause,
            args.max_steps,
            args.memory,
            args.compare,
            args.cache,
            args.runs,
            args.date,
            args.directory,
        )
    parser.print_help()
    return 0
