"""The report of an agent evaluation: a line for each turn, then a summary with intervals."""

from collections.abc import Sequence

from construction_safety_rag.agenteval import TurnRun, behaviour_of
from construction_safety_rag.answermetrics import expected_cited, facts_found
from construction_safety_rag.evalretrieval import format_count
from construction_safety_rag.evalset import COVERED


def format_turns(runs: Sequence[TurnRun]) -> str:
    """One line for each turn: the case, the outcome, the tools, the facts and citations found
    and the cost, then one line under it for each behaviour problem.
    """
    width = max((len(f"{run.case}#{run.number}") for run in runs), default=0)
    lines = []
    for run in runs:
        turn, answer = run.turn, run.result.answer
        if turn.kind in COVERED:
            facts = facts_found(answer.text, turn.key_facts)
            cited = expected_cited(answer.citations, turn.expected_sections)
            detail = (
                f"facts {facts}/{len(turn.key_facts)}  cited {cited}/{len(turn.expected_sections)}"
            )
        else:
            detail = "-"
        name = f"{run.case}#{run.number}"
        lines.append(
            f"{name:<{width}}  {turn.kind:<10}  {'answered' if answer.answered else 'refused':<8}"
            f"  {detail:<22}  steps {run.result.steps}  {run.tokens:>5} tok"
        )
        lines += [f"    - {problem}" for problem in behaviour_of(run)]
    return "\n".join(lines)


def format_agent_summary(runs: Sequence[TurnRun]) -> str:
    """The numbers of the run: counts with their 95% intervals, then the cost.

    The facts and the sections are counted over the turns the text covers only.
    """
    covered = [run for run in runs if run.turn.kind in COVERED]
    cases = len({run.case for run in runs})
    all_facts = sum(
        facts_found(run.result.answer.text, run.turn.key_facts) == len(run.turn.key_facts)
        for run in covered
    )
    all_cited = sum(
        expected_cited(run.result.answer.citations, run.turn.expected_sections)
        == len(run.turn.expected_sections)
        for run in covered
    )
    steps = sum(run.result.steps for run in runs)
    mean_steps = steps / len(runs) if runs else 0.0
    return "\n".join(
        [
            f"agent run: {len(runs)} turns in {cases} cases",
            f"  turns without behaviour problems: "
            f"{format_count(sum(not behaviour_of(run) for run in runs), len(runs))}",
            f"  every key fact found (covered turns): {format_count(all_facts, len(covered))}",
            f"  every expected section cited (covered turns): "
            f"{format_count(all_cited, len(covered))}",
            f"  steps: {mean_steps:.1f} on average",
            f"  model calls {sum(run.model_calls for run in runs)}, "
            f"from the cache {sum(run.cached_calls for run in runs)}; "
            f"{sum(run.tokens for run in runs)} tokens, {sum(run.seconds for run in runs):.0f} s",
        ]
    )
