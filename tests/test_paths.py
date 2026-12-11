import pytest

from construction_safety_rag.paths import assign_paths, level_of

# level_of(label, stack, following): the stack is what is open so far, one label per level, and
# `following` is what comes after the label. Levels: 0 is (a), 1 is (1), 2 is (i), 3 is (A).


@pytest.mark.parametrize(
    ("label", "expected"),
    [("b", 0), ("c", 0), ("10", 1), ("2", 1), ("ii", 2), ("iv", 2), ("A", 3)],
)
def test_most_labels_are_clear_from_what_they_look_like(label: str, expected: int) -> None:
    assert level_of(label, ["b", "1"], []) == expected


def test_the_first_label_of_a_section_is_a_letter() -> None:
    assert level_of("a", [], []) == 0


def test_with_nothing_open_i_is_a_letter() -> None:
    assert level_of("i", [], []) == 0


@pytest.mark.parametrize("label, stack, following, expected", [
    # (v) after (iv) and (x) after (ix) go on a Roman list.
    ("v", ["c", "2", "iv"], ["3"], 2),
    ("x", ["d", "3", "ix"], ["4"], 2),
    # i after (h) is the next letter, and so are v after (u) and x after (w).
    ("i", ["h"], ["j"], 0),
    ("v", ["u"], ["w"], 0),
    ("x", ["w"], ["y"], 0),
    # i that does not come after (h) cannot be the next letter.
    ("i", ["b", "2"], ["3"], 2),
    ("i", ["c"], ["ii", "iii"], 2),
    # Only the letter before decides it: after (c), i cannot be the next letter, whatever follows.
    ("i", ["c"], [], 2),
    # The Roman list is open, so (v) goes on it even though a (w) follows and (u) is open.
    ("v", ["u", "3", "iv"], ["w"], 2),
    # Right after (h)(2), a following (ii) says this i opens a Roman list...
    ("i", ["h", "2"], ["ii", "iii", "3"], 2),
    # ...and a following (j) says it is the next letter after (h)(8), which had no list.
    ("i", ["h", "8"], ["j", "1"], 0),
    # A letter i can have numbered paragraphs below it: the list starts again at (1).
    ("i", ["h", "3"], ["1", "2", "i", "ii", "j"], 0),
    # A Roman i that is the only one under (2) is followed by (3), which goes on the list.
    ("i", ["h", "2"], ["3", "j"], 2),
    # An (i) comes back before any (j): this one cannot be the next letter.
    ("i", ["h", "2"], ["i", "ii"], 2),
    # Nothing follows: a Roman numeral goes under a numbered paragraph, a letter goes after one.
    ("i", ["h", "2"], [], 2),
    ("i", ["h"], [], 0),
])  # fmt: skip
def test_i_v_and_x_can_be_a_letter_or_a_roman_numeral(
    label: str, stack: list[str], following: list[str], expected: int
) -> None:
    assert level_of(label, stack, following) == expected


SECTION = "1926.501"


def test_each_paragraph_gets_the_path_of_its_labels() -> None:
    labels = [["a"], ["1"], ["2"], ["b"]]

    assert assign_paths(SECTION, labels) == [
        "1926.501(a)",
        "1926.501(a)(1)",
        "1926.501(a)(2)",
        "1926.501(b)",
    ]


def test_a_paragraph_with_several_labels_goes_straight_to_its_depth() -> None:
    labels = [["b", "1"], ["2"], ["c"]]

    assert assign_paths(SECTION, labels) == ["1926.501(b)(1)", "1926.501(b)(2)", "1926.501(c)"]


def test_a_paragraph_without_a_label_keeps_the_path_of_the_one_above() -> None:
    labels = [[], ["a"], [], ["1"]]

    assert assign_paths(SECTION, labels) == [
        "1926.501",
        "1926.501(a)",
        "1926.501(a)",
        "1926.501(a)(1)",
    ]


def test_going_back_up_drops_the_deeper_labels() -> None:
    labels = [["b"], ["2", "i"], ["ii"], ["3"], ["c"]]

    assert assign_paths(SECTION, labels) == [
        "1926.501(b)",
        "1926.501(b)(2)(i)",
        "1926.501(b)(2)(ii)",
        "1926.501(b)(3)",
        "1926.501(c)",
    ]


def test_letters_after_h_go_on_as_letters() -> None:
    assert assign_paths(SECTION, [["h"], ["i"], ["j"]]) == [
        "1926.501(h)",
        "1926.501(i)",
        "1926.501(j)",
    ]


def test_a_roman_list_inside_h_does_not_become_the_letter_i() -> None:
    labels = [["h"], ["1"], ["2"], ["i"], ["ii"], ["3"], ["i"], ["j"]]

    assert assign_paths(SECTION, labels) == [
        "1926.501(h)",
        "1926.501(h)(1)",
        "1926.501(h)(2)",
        "1926.501(h)(2)(i)",
        "1926.501(h)(2)(ii)",
        "1926.501(h)(3)",
        "1926.501(i)",
        "1926.501(j)",
    ]


def test_a_letter_i_with_its_own_numbers_and_roman_lists() -> None:
    # From 1926.651: (h)(3) is followed by (i) with (1) and (2), and (2) has (i) and (ii), then (j).
    labels = [["h"], ["3"], ["i", "1"], ["2"], ["i"], ["ii"], ["j"]]

    assert assign_paths("1926.651", labels) == [
        "1926.651(h)",
        "1926.651(h)(3)",
        "1926.651(i)(1)",
        "1926.651(i)(2)",
        "1926.651(i)(2)(i)",
        "1926.651(i)(2)(ii)",
        "1926.651(j)",
    ]


def test_a_level_that_is_missing_is_skipped_not_made_up() -> None:
    assert assign_paths(SECTION, [["c"], ["i"], ["ii"]]) == [
        "1926.501(c)",
        "1926.501(c)(i)",
        "1926.501(c)(ii)",
    ]


def test_capital_letters_go_under_roman_numerals() -> None:
    labels = [["a"], ["1"], ["i"], ["A"], ["B"], ["ii"]]

    assert assign_paths(SECTION, labels) == [
        "1926.501(a)",
        "1926.501(a)(1)",
        "1926.501(a)(1)(i)",
        "1926.501(a)(1)(i)(A)",
        "1926.501(a)(1)(i)(B)",
        "1926.501(a)(1)(ii)",
    ]


def test_no_paragraphs_gives_no_paths() -> None:
    assert assign_paths(SECTION, []) == []
