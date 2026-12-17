from construction_safety_rag.answer import Answer
from construction_safety_rag.memory import remember, reply_text

SAID = Answer(True, "42 inches.", ("1926.502(b)(1)",))


def turn(n: int) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"question {n}"},
        {"role": "assistant", "content": f"answer {n}"},
    ]


# reply_text


def test_a_remembered_answer_keeps_its_sources() -> None:
    assert reply_text(SAID) == "42 inches.\n(Sources: 1926.502(b)(1))"
    assert reply_text(Answer(True, "a", ("x", "y"))) == "a\n(Sources: x, y)"


def test_an_answer_without_sources_is_remembered_as_it_is() -> None:
    assert reply_text(Answer(False, "not covered", ())) == "not covered"


# remember


def test_the_question_and_its_answer_are_added_in_order() -> None:
    result = remember([], "How high?", SAID, 4)

    assert result == [
        {"role": "user", "content": "How high?"},
        {"role": "assistant", "content": "42 inches.\n(Sources: 1926.502(b)(1))"},
    ]


def test_earlier_turns_stay_before_the_new_one() -> None:
    result = remember(turn(1), "How high?", SAID, 4)

    assert result[:2] == turn(1)
    assert result[2]["content"] == "How high?"
    assert len(result) == 4


def test_only_the_last_turns_are_kept() -> None:
    history = turn(1) + turn(2) + turn(3)

    result = remember(history, "new", SAID, 2)

    assert [message["content"] for message in result][:2] == ["question 3", "answer 3"]
    assert result[2]["content"] == "new"
    assert len(result) == 4


def test_a_limit_of_one_keeps_only_the_new_turn() -> None:
    result = remember(turn(1) + turn(2), "new", SAID, 1)

    assert [message["role"] for message in result] == ["user", "assistant"]
    assert result[0]["content"] == "new"


def test_a_limit_of_zero_or_less_remembers_nothing() -> None:
    assert remember(turn(1), "new", SAID, 0) == []
    assert remember(turn(1), "new", SAID, -2) == []


def test_the_history_that_was_given_is_not_changed() -> None:
    history = turn(1)

    remember(history, "new", SAID, 4)

    assert history == turn(1)


def test_a_history_shorter_than_the_limit_is_kept_whole() -> None:
    assert len(remember(turn(1), "new", SAID, 10)) == 4
