"""Comparing vectors: how close in meaning are two texts that were turned into numbers."""

import math
from collections.abc import Sequence


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """The cosine similarity of two vectors.

    It is 1 for the same direction, 0 for unrelated vectors and -1 for opposite ones. It is the dot
    product divided by the two lengths, so it ignores how long the vectors are.
    A vector of length 0 (all zeros, or empty) has no direction: the result is 0.0.
    Raises ValueError if the vectors do not have the same number of values.
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot / (length_a * length_b)
