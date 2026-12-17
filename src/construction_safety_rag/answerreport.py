"""The report of an answer evaluation: a line for each question, then a summary with intervals."""

from collections.abc import Sequence

from construction_safety_rag.answermetrics import (
    decisions_that_differ,
    expected_cited,
    facts_found,
    first_verdict,
    refusal_correct,
)
from construction_safety_rag.evalanswers import AnswerRun
from construction_safety_rag.evalretrieval import format_count
from construction_safety_rag.evalset import COVERED


def _how(run: AnswerRun) -> str:
    """Where the answer came from: the model, the cache, or the gate (no model was asked)."""
    if not run.called_model:
        return "gate"
    return "cache" if run.cached else "model"


def _verdict_right(run: AnswerRun) -> bool:
    """Whether the answer starts with the yes or no that the question asks for."""
    return first_verdict(run.answer.text) == run.question.verdict


def format_answers(runs: Sequence[AnswerRun]) -> str:
    """One line for each question: the outcome, the facts and citations found, and the cost."""
    width = max((len(run.question.id) for run in runs), default=0)
    lines = []
    for run in runs:
        question = run.question
        outcome = "answered" if run.answer.answered else "refused"
        if question.kind in COVERED:
            facts = facts_found(run.answer.text, question.key_facts)
            cited = expected_cited(run.answer.citations, question.expected_sections)
            detail = (
                f"facts {facts}/{len(question.key_facts)}  "
                f"cited {cited}/{len(question.expected_sections)}"
            )
        else:
            detail = "-"
        right = "ok" if refusal_correct(question.kind, run.answer.answered) else "WRONG"
        verdict = ""
        if question.verdict:
            verdict = f"  verdict {'ok' if _verdict_right(run) else 'WRONG'}"
        problems = f"  problems {len(run.answer.problems)}" if run.answer.problems else ""
        lines.append(
            f"{question.id:<{width}}  {question.kind:<10}  {outcome:<8} {right:<5}  {detail:<22}"
            f"  {_how(run):<5} {run.tokens:>5} tok{verdict}{problems}"
        )
    return "\n".join(lines)


def _rate(label: str, successes: int, total: int) -> str:
    if total == 0:
        return f"  {label}: no such questions"
    return f"  {label}: {format_count(successes, total)}"


def format_answer_summary(runs: Sequence[AnswerRun]) -> str:
    """The numbers of the run, as counts with their 95% intervals.

    A question the run did not reach is not counted. A refusal of a question that should be
    answered counts as no key facts and no citations found.
    """
    covered = [run for run in runs if run.question.kind in COVERED]
    uncovered = [run for run in runs if run.question.kind not in COVERED]
    answered = [run for run in runs if run.answer.answered]
    all_facts = sum(
        facts_found(run.answer.text, run.question.key_facts) == len(run.question.key_facts)
        for run in covered
    )
    one_fact = sum(facts_found(run.answer.text, run.question.key_facts) for run in covered)
    facts_total = sum(len(run.question.key_facts) for run in covered)
    all_cited = sum(
        expected_cited(run.answer.citations, run.question.expected_sections)
        == len(run.question.expected_sections)
        for run in covered
    )
    checked = [run for run in covered if run.question.verdict]
    verdict_ok = sum(_verdict_right(run) for run in checked)
    lines = [
        f"answers to {len(runs)} questions ({len(covered)} covered, {len(uncovered)} not covered)",
        _rate(
            "answered when it should",
            sum(refusal_correct(run.question.kind, run.answer.answered) for run in covered),
            len(covered),
        ),
        _rate(
            "refused when it should",
            sum(refusal_correct(run.question.kind, run.answer.answered) for run in uncovered),
            len(uncovered),
        ),
        _rate("every key fact found", all_facts, len(covered)),
        f"  key facts found one by one: {one_fact}/{facts_total}",
        _rate("every expected section cited", all_cited, len(covered)),
        *([_rate("starts with the right yes or no", verdict_ok, len(checked))] if checked else []),
        _rate(
            "answers without problems",
            sum(not run.answer.problems for run in answered),
            len(answered),
        ),
    ]
    model = [run for run in runs if run.called_model and not run.cached]
    lines.append(
        f"  model calls {len(model)}, from the cache {sum(run.cached for run in runs)}, "
        f"stopped by the gate {sum(not run.called_model for run in runs)}; "
        f"{sum(run.tokens for run in runs)} tokens, {sum(run.seconds for run in runs):.0f} s"
    )
    return "\n".join(lines)


def format_comparison(runs: Sequence[AnswerRun], reference: Sequence[AnswerRun], name: str) -> str:
    """How many questions got the same decision (answered or refused) as in a reference run.

    A style that only changes how an answer is written must not change what is answered, so the
    questions that differ are listed. Only the questions both runs asked are compared.
    """
    answered = {run.question.id: run.answer.answered for run in runs}
    before = {run.question.id: run.answer.answered for run in reference}
    shared = sum(1 for question_id in answered if question_id in before)
    differ = decisions_that_differ(answered, before)
    line = f"same decision as {name}: {shared - len(differ)}/{shared}"
    if differ:
        line += "; different: " + ", ".join(differ)
    return line
