"""The report of an agent evaluation: a line for each turn, then a summary with intervals."""

from collections.abc import Sequence

from construction_safety_rag.agenteval import TurnRun, behaviour_of
from construction_safety_rag.agentmetrics import outcome
from construction_safety_rag.agenttools import CHECKLIST_TOOL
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
        if turn.kind in COVERED and not run.result.asked:
            facts = facts_found(answer.text, turn.key_facts)
            cited = expected_cited(answer.citations, turn.expected_sections)
            detail = (
                f"facts {facts}/{len(turn.key_facts)}  cited {cited}/{len(turn.expected_sections)}"
            )
        else:
            detail = "-"
        name = f"{run.case}#{run.number}"
        lines.append(
            f"{name:<{width}}  {turn.kind:<10}  {outcome(run.result):<8}"
            f"  {detail:<22}  steps {run.result.steps}  {run.tokens:>5} tok"
        )
        lines += [f"    - {problem}" for problem in behaviour_of(run)]
    return "\n".join(lines)


def format_ask_lines(runs: Sequence[TurnRun]) -> list[str]:
    """The lines of the summary about asking the user, as counts with their 95% intervals.

    - "asked when it had to": over the turns that must be asked, those where the agent asked;
      the line is left out when no turn must be asked;
    - "asked when it should not": over all the other turns, those where the agent asked;
    - "asked on turns the text does not cover": over the not_covered turns, those where the agent
      asked (it is part of the line above, and the one to watch: asking must not replace refusing).
    """
    must = [run for run in runs if run.turn.ask]
    others = [run for run in runs if not run.turn.ask]
    uncovered = [run for run in others if run.turn.kind not in COVERED]
    lines = []
    if must:
        lines.append(
            f"  asked when it had to: "
            f"{format_count(sum(run.result.asked for run in must), len(must))}"
        )
    lines.append(
        f"  asked when it should not: "
        f"{format_count(sum(run.result.asked for run in others), len(others))}"
    )
    lines.append(
        f"  asked on turns the text does not cover: "
        f"{format_count(sum(run.result.asked for run in uncovered), len(uncovered))}"
    )
    return lines


def format_checklist_lines(runs: Sequence[TurnRun]) -> list[str]:
    """The lines of the summary about checklists, as counts with their 95% intervals.

    - "built a checklist when asked": over the turns that list "build_checklist" in `must_use`,
      those where the agent built one (it has `items`); left out when no turn lists it;
    - "built a checklist when not asked": over all the other turns, those where it built one;
    - "checklist items with a problem": over all the items of all the runs, those with a problem
      (a turn that built a checklist has at most one problem for each item, so the problems of its
      answer are the items with a problem); left out when there are no items.
    """
    wanted = [run for run in runs if CHECKLIST_TOOL in run.turn.must_use]
    others = [run for run in runs if CHECKLIST_TOOL not in run.turn.must_use]
    items = sum(len(run.result.items) for run in runs)
    problems = sum(len(run.result.answer.problems) for run in runs if run.result.items)
    lines = []
    if wanted:
        built = sum(bool(run.result.items) for run in wanted)
        lines.append(f"  built a checklist when asked: {format_count(built, len(wanted))}")
    built = sum(bool(run.result.items) for run in others)
    lines.append(f"  built a checklist when not asked: {format_count(built, len(others))}")
    if items:
        lines.append(f"  checklist items with a problem: {format_count(problems, items)}")
    return lines


def format_agent_summary(runs: Sequence[TurnRun]) -> str:
    """The numbers of the run: counts with their 95% intervals, then the cost.

    The facts and the sections are counted over the turns the text covers only, without the turns
    where the agent had to ask (their answer comes in the turn after).
    """
    covered = [run for run in runs if run.turn.kind in COVERED and not run.turn.ask]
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
            *format_ask_lines(runs),
            *format_checklist_lines(runs),
            f"  every key fact found (covered turns): {format_count(all_facts, len(covered))}",
            f"  every expected section cited (covered turns): "
            f"{format_count(all_cited, len(covered))}",
            f"  steps: {mean_steps:.1f} on average",
            f"  model calls {sum(run.model_calls for run in runs)}, "
            f"from the cache {sum(run.cached_calls for run in runs)}; "
            f"{sum(run.tokens for run in runs)} tokens, {sum(run.seconds for run in runs):.0f} s",
        ]
    )
