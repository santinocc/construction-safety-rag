import base64
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest

from construction_safety_rag import cli, elaws
from construction_safety_rag.chunks import chunk_key
from construction_safety_rag.elaws import law_xml, load_sections, number, parse_slice
from construction_safety_rag.models import Section

# A law cut down to what the parser looks at: 第二編, chapter 10, section 2 (足場), with a caption
# run, furigana, columns, items, sub-items, a table and a deleted article.
LAW = (Path(__file__).parent / "data" / "law_small.xml").read_text(encoding="utf-8")


def answer_json(xml: str = LAW, title: str = elaws.LAW_TITLE) -> str:
    encoded = base64.b64encode(xml.encode("utf-8")).decode("ascii")
    return json.dumps({"revision_info": {"law_title": title}, "law_full_text": encoded})


def sections() -> list[Section]:
    return parse_slice(law_xml(answer_json()))


# numbers and paths


@pytest.mark.parametrize(
    ("num", "unit", "cited"),
    [
        ("563", "条", "第563条"),
        ("575_2", "条", "第575条の2"),
        ("1_2", "号", "第1号の2"),
        ("2", "項", "第2項"),
    ],
)
def test_a_number_is_written_as_it_is_cited(num: str, unit: str, cited: str) -> None:
    assert number(num, unit) == cited


def test_only_the_articles_of_the_slice_are_read_and_deleted_ones_are_left_out() -> None:
    assert [section.id for section in sections()] == ["第563条", "第563条の2"]


def test_paragraphs_items_and_sub_items_have_the_paths_japanese_texts_cite() -> None:
    paths = [paragraph.path for paragraph in sections()[0].paragraphs]

    assert paths == [
        "第563条第1項",
        "第563条第1項第2号",
        "第563条第1項第2号イ",
        "第563条第1項第2号イ（１）",
        "第563条第1項第3号",
        "第563条第1項第3号",  # the row of its table
        "第563条第2項",
    ]


def test_an_article_with_one_paragraph_is_cited_without_paragraph_1() -> None:
    article = sections()[1]

    assert [paragraph.path for paragraph in article.paragraphs] == ["第563条の2", "第563条の2第1号"]


def test_the_text_keeps_its_labels_and_drops_the_furigana() -> None:
    first, item, sub_item = sections()[0].paragraphs[:3]

    assert first.text == "高さ二メートル以上の箇所には作業床を設ける。"
    assert item.text == "二　幅等は次による。"
    assert sub_item.text == "イ　幅は、四十センチメートル以上とすること。"
    assert sub_item.label == "イ"


def test_columns_are_joined_with_a_space_and_table_rows_with_a_bar() -> None:
    paragraphs = sections()[0].paragraphs

    assert paragraphs[4].text == "三　わく組足場 手すりわく"
    assert paragraphs[5].text == "木材 | 一、三二〇"


def test_an_article_without_a_caption_takes_the_one_before_it() -> None:
    first, second = sections()

    assert first.heading == second.heading == "作業床"
    assert first.subpart == "足場"


def test_the_chunk_key_of_a_japanese_path_is_its_paragraph() -> None:
    assert chunk_key("第563条", "第563条第1項第2号イ（１）") == "第563条第1項"
    assert chunk_key("第563条の2", "第563条の2第1号") == "第563条の2"
    assert chunk_key("第563条", "第563条第12項") == "第563条第12項"


# the saved text of 2026-12-01


def test_the_saved_law_gives_the_78_articles_of_the_four_parts() -> None:
    found = load_sections()

    assert len(found) == 78
    assert Counter(section.subpart for section in found) == {
        "明り掘削": 24,
        "墜落等": 17,
        "通路等": 19,
        "足場": 18,
    }
    assert found[0].id == "第355条"
    assert "第532条の2" in [section.id for section in found]


def test_a_known_rule_is_where_it_should_be() -> None:
    article = next(section for section in load_sections() if section.id == "第518条")

    assert article.heading == "作業床の設置等"
    assert article.paragraphs[0].path == "第518条第1項"
    assert "高さが二メートル以上の箇所" in article.paragraphs[0].text


# downloading


def fake_egov(requests: list[httpx.Request], body: str) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=body, headers={"content-type": "application/json"})

    return httpx.Client(transport=httpx.MockTransport(answer))


def test_the_law_is_asked_for_by_id_as_it_was_on_the_date() -> None:
    requests: list[httpx.Request] = []

    text = elaws.fetch_law(fake_egov(requests, answer_json()), "2026-12-01")

    assert json.loads(text)["revision_info"]["law_title"] == elaws.LAW_TITLE
    (request,) = requests
    assert request.url.path == f"/api/2/law_data/{elaws.LAW_ID}"
    assert request.url.params["asof"] == "2026-12-01"
    assert request.url.params["law_full_text_format"] == "xml"


def test_an_answer_that_is_another_law_is_refused() -> None:
    with pytest.raises(ValueError, match=elaws.LAW_TITLE):
        elaws.fetch_law(fake_egov([], answer_json(title="別の法令")))


def test_the_fetch_command_saves_the_law_and_names_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "elaws_client", lambda: fake_egov([], answer_json()))

    code = cli.main(["fetch", "--jurisdiction", "jp", "--directory", str(tmp_path)])

    saved = tmp_path / elaws.ELAWS_DATE / f"{elaws.LAW_ID}.json"
    assert code == 0
    assert saved.exists()
    out = capsys.readouterr().out
    assert f"saved {saved}" in out
    assert "e-Gov法令検索" in out


def test_the_sections_command_lists_the_japanese_articles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(["sections", "--jurisdiction", "jp"])

    out = capsys.readouterr().out
    assert code == 0
    assert out.count("\n") == 78
    assert "第518条  作業床の設置等" in out


def test_a_caption_does_not_carry_into_the_next_sub_section_which_gives_its_title() -> None:
    xml = (Path(__file__).parent / "data" / "law_subsections.xml").read_text(encoding="utf-8")

    found = parse_slice(law_xml(answer_json(xml)))

    assert [(section.id, section.heading) for section in found] == [
        ("第568条", "つり足場の点検"),
        ("第569条", "丸太足場"),
    ]


def test_article_569_of_the_saved_law_is_about_log_scaffolds() -> None:
    article = next(section for section in load_sections() if section.id == "第569条")

    assert article.heading == "丸太足場"
