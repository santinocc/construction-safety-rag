import math

import pytest

from construction_safety_rag.embeddings import Embedder
from construction_safety_rag.vectors import cosine


def test_the_same_vector_has_similarity_one() -> None:
    assert math.isclose(cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)


def test_opposite_vectors_have_similarity_minus_one() -> None:
    assert math.isclose(cosine([1.0, 2.0], [-1.0, -2.0]), -1.0)


def test_vectors_at_a_right_angle_have_similarity_zero() -> None:
    assert cosine([1.0, 0.0], [0.0, 5.0]) == 0.0


def test_the_length_of_the_vectors_does_not_matter() -> None:
    assert math.isclose(cosine([1.0, 2.0], [10.0, 20.0]), 1.0)
    assert math.isclose(cosine([3.0, 4.0], [0.3, 0.4]), 1.0)


def test_a_known_value() -> None:
    assert math.isclose(cosine([1.0, 0.0], [1.0, 1.0]), 1 / math.sqrt(2))


def test_the_order_of_the_vectors_does_not_matter() -> None:
    a, b = [1.0, 2.0, 3.0], [3.0, 1.0, 0.5]

    assert math.isclose(cosine(a, b), cosine(b, a))


def test_a_vector_of_zeros_has_similarity_zero_on_either_side() -> None:
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine([1.0, 2.0], [0.0, 0.0]) == 0.0
    assert cosine([0.0, 0.0], [0.0, 0.0]) == 0.0


def test_empty_vectors_have_similarity_zero() -> None:
    assert cosine([], []) == 0.0


def test_vectors_of_different_sizes_are_refused() -> None:
    with pytest.raises(ValueError):
        cosine([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        cosine([1.0, 2.0, 3.0], [1.0, 2.0])


def test_for_vectors_of_length_one_the_cosine_is_the_dot_product(fake_embedder: Embedder) -> None:
    a, b = fake_embedder.embed_passages(["top rail height", "top rail"])

    assert math.isclose(cosine(a, b), sum(x * y for x, y in zip(a, b, strict=True)))
