import pytest

from construction_safety_rag.japanese import bigrams, kanji_number, normalize, tokenize


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("二", 2),
        ("十", 10),
        ("十五", 15),
        ("八十五", 85),
        ("三百二十", 320),
        ("千三百二十", 1320),
        ("五百六十三", 563),
        ("二万", 20000),
        ("一三二〇", 1320),
        ("〇", 0),
    ],
)
def test_kanji_numbers_are_read_with_units_or_digit_by_digit(text: str, value: int) -> None:
    assert kanji_number(text) == value


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("高さ二メートル以上", "高さ2メートル以上"),
        ("八十五センチメートル", "85センチメートル"),
        ("一・五メートル", "1.5メートル"),
        ("一、三二〇", "1320"),
        ("第五百六十三条第一項第二号", "第563条第1項第2号"),
        ("８５㎝", "85cm"),
        ("（作業床）", "(作業床)"),
        ("ABC", "ABC"),
    ],
)
def test_normalize_makes_numbers_digits_and_full_width_plain(text: str, normalized: str) -> None:
    assert normalize(text) == normalized


def test_a_list_with_commas_is_not_read_as_one_grouped_number() -> None:
    assert normalize("二、三人") == "2、3人"


def test_the_same_number_written_two_ways_normalizes_the_same() -> None:
    assert normalize("高さ二メートル") == normalize("高さ２メートル") == normalize("高さ2メートル")


def test_bigrams_are_the_overlapping_pairs_of_a_run() -> None:
    assert bigrams("作業床") == ["作業", "業床"]
    assert bigrams("床") == ["床"]


def test_tokens_are_bigrams_of_japanese_and_whole_numbers_and_latin_words() -> None:
    assert tokenize("足場の高さ二メートル、ＯＫ") == [
        "足場",
        "場の",
        "の高",
        "高さ",
        "2",
        "メー",
        "ート",
        "トル",
        "ok",
    ]


def test_a_question_and_the_rule_share_tokens_whichever_way_the_number_is_written() -> None:
    rule = tokenize("高さ二メートル以上の箇所")
    question = tokenize("2メートル以上の高さ")

    assert "2" in rule and "2" in question
    assert "以上" in rule and "以上" in question


def test_a_decimal_number_stays_one_token() -> None:
    assert "1.5" in tokenize("一・五メートル")


def test_an_empty_text_has_no_tokens() -> None:
    assert tokenize("、。 ") == []
