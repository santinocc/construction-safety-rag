"""Measuring a search: where the right section ranks, and how far a count can be trusted."""

import math
from collections.abc import Sequence

from construction_safety_rag.evalset import matches


def first_rank(expected: Sequence[str], paths: Sequence[str]) -> int | None:
    """The place, counting from 1, of the first path that answers for an expected section.

    A path answers for a section when `matches` says so (the section itself, or one of its
    parts). `paths` are in the order the search gave them, best first. Returns None when no path
    matches, which includes an empty `expected` or an empty `paths`.
    """
    for position, path in enumerate(paths, start=1):
        if any(matches(section, path) for section in expected):
            return position
    return None


def hits_at(ranks: Sequence[int | None], k: int) -> int:
    """How many of the ranks are in the first `k` places. A rank of None never counts."""
    return sum(rank is not None and rank <= k for rank in ranks)


def mrr(ranks: Sequence[int | None]) -> float:
    """The mean reciprocal rank: the average of 1/rank over all the questions.

    A question whose rank is None counts as 0, but it still counts in the average. No ranks
    give 0.0.
    """
    if not ranks:
        return 0.0
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval for `successes` out of `total`: low and high, between 0 and 1.

    z = 1.96 gives the usual 95% interval. With total 0 nothing is known: (0.0, 1.0).
    """
    if total == 0:
        return (0.0, 1.0)
    share = successes / total
    denominator = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    half = spread / denominator
    low = 0.0 if successes == 0 else centre - half
    high = 1.0 if successes == total else centre + half
    return (low, high)
