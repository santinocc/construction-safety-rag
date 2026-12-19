"""Japan's 労働安全衛生規則 (安衛則): downloading it from e-Gov 法令検索 and reading our part.

e-Gov 法令検索 is the Digital Agency's database of Japanese laws. Its API (version 2) gives a law as
it was on a date, as JSON with the XML of the whole text in base64. As with the eCFR, everything
works on one fixed date, so that the evaluation has a text that does not move under it.

We use four parts of 第二編 (safety standards), the closest to the four OSHA subparts:
明り掘削 (excavation, like subpart P), 墜落等 (falls, like M), 通路等 (passages, stairs and ladders,
like X) and 足場 (scaffolds, like L).

A path is how Japanese texts cite a provision: 第563条第1項第2号イ (article 563, paragraph 1,
item 2, sub-item イ). An article with a single paragraph is cited without 第1項, as is usual.
"""

import base64
import json
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import httpx

from construction_safety_rag.models import Paragraph, Section

ELAWS_DATE = "2026-12-01"
LAW_ID = "347M50002000032"  # 労働安全衛生規則 (昭和四十七年労働省令第三十二号)
LAW_TITLE = "労働安全衛生規則"
API_URL = "https://laws.e-gov.go.jp/api/2/law_data"
USER_AGENT = "construction-safety-rag (a learning project)"
SOURCE = "e-Gov法令検索 (https://laws.e-gov.go.jp/), デジタル庁"
JURISDICTION = "JP"
# (chapter, section, the short name used as the "subpart" of its articles), all in 第二編.
SLICE = (("6", "1", "明り掘削"), ("9", "1", "墜落等"), ("10", "1", "通路等"), ("10", "2", "足場"))
SAFETY_PART = "2"  # 第二編 安全基準
# Japanese takes about 0.67 tokens of the embedding model per character. At 600 characters no chunk
# of the slice is over the model's 512 tokens (at 1200, one is: 750 tokens); 124 chunks in all.
MAX_CHARS = 600
DELETED = "削除"


def make_client() -> httpx.Client:
    """The HTTP client used for the download. A function so tests can swap it for a fake one."""
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60.0)


def law_path(directory: Path, date: str = ELAWS_DATE) -> Path:
    return directory / date / f"{LAW_ID}.json"


def fetch_law(client: httpx.Client, date: str = ELAWS_DATE) -> str:
    """Downloads the law as it was on `date`: the JSON answer of the API, as text.

    Raises ValueError when the answer is not this law, so an error page is never saved.
    """
    response = client.get(
        f"{API_URL}/{LAW_ID}", params={"asof": date, "law_full_text_format": "xml"}
    )
    response.raise_for_status()
    data = response.json()
    title = data.get("revision_info", {}).get("law_title") if isinstance(data, dict) else None
    if title != LAW_TITLE or not data.get("law_full_text"):
        raise ValueError(f"the e-Gov answer is not the text of {LAW_TITLE}")
    return response.text


def fetch(client: httpx.Client, directory: Path, date: str = ELAWS_DATE) -> Path:
    """Downloads the law and saves it as `<directory>/<date>/<law id>.json`."""
    path = law_path(directory, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(fetch_law(client, date), encoding="utf-8")
    return path


def law_xml(answer: str) -> ET.Element:
    """The root element of the law's XML, from the saved JSON answer."""
    return ET.fromstring(base64.b64decode(json.loads(answer)["law_full_text"]))


def number(num: str, unit: str) -> str:
    """A provision number as cited: ("563", "条") gives 第563条, ("575_2", "条") 第575条の2."""
    first, *branches = num.split("_")
    return f"第{first}{unit}" + "".join(f"の{branch}" for branch in branches)


def _sentence(element: ET.Element | None) -> str:
    """The text of a *Sentence element: its sentences, or its columns separated by a space."""
    if element is None:
        return ""
    columns = element.findall("Column")
    if columns:
        return " ".join(_plain(column) for column in columns)
    return "".join(_plain(sentence) for sentence in element.findall("Sentence"))


def _plain(element: ET.Element) -> str:
    """The text of an element and all it contains, without furigana; spaces at the ends removed."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.tag == "Rt":
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(element)
    return "".join(parts).strip()


def _table_rows(element: ET.Element) -> Iterator[str]:
    for row in element.iter("TableRow"):
        cells = [_plain(column) for column in row.findall("TableColumn")]
        yield " | ".join(cell for cell in cells if cell)


def _items(element: ET.Element, path: str, levels: tuple[str, ...]) -> Iterator[Paragraph]:
    """The items under a paragraph or item, each with its path, and the rows of their tables."""
    tag, *deeper = levels
    for item in element.findall(tag):
        title_xml = item.find(f"{tag}Title")
        title = _plain(title_xml) if title_xml is not None else ""
        if tag == "Item":
            item_path = path + number(item.get("Num", ""), "号")
        else:
            item_path = path + title
        body = _sentence(item.find(f"{tag}Sentence"))
        yield Paragraph(title or None, item_path, f"{title}　{body}".strip())
        for table in item.findall("TableStruct"):
            for row in _table_rows(table):
                yield Paragraph(None, item_path, row)
        if deeper:
            yield from _items(item, item_path, tuple(deeper))


def read_article(article: ET.Element, subpart: str, heading: str) -> Section | None:
    """An article as a Section of paragraphs (項, 号 and their sub-items); None when deleted."""
    article_id = number(article.get("Num", ""), "条")
    paragraphs_xml = article.findall("Paragraph")
    single = len(paragraphs_xml) == 1
    paragraphs: list[Paragraph] = []
    for paragraph in paragraphs_xml:
        num = paragraph.find("ParagraphNum")
        label = _plain(num) if num is not None else ""
        path = article_id if single else article_id + number(paragraph.get("Num", "1"), "項")
        body = _sentence(paragraph.find("ParagraphSentence"))
        paragraphs.append(Paragraph(label or None, path, f"{label}　{body}".strip()))
        for table in paragraph.findall("TableStruct"):
            paragraphs += [Paragraph(None, path, row) for row in _table_rows(table)]
        paragraphs += _items(paragraph, path, ("Item", "Subitem1", "Subitem2"))
    if not paragraphs or all(p.text.strip("　 ") == DELETED for p in paragraphs):
        return None
    return Section(article_id, heading, subpart, tuple(paragraphs))


def parse_slice(root: ET.Element) -> list[Section]:
    """The articles of the parts in SLICE, in the order of the law.

    An article without a caption takes the caption of the article before it in the same 款
    (sub-section), as Japanese laws write one caption for a run of articles; the first article of
    a 款 without a caption takes the title of the 款 (第三款　丸太足場 gives 丸太足場). Deleted
    articles are left out.
    """
    sections: list[Section] = []
    wanted = {(chapter, section): name for chapter, section, name in SLICE}
    for part in root.iter("Part"):
        if part.get("Num") != SAFETY_PART:
            continue
        for chapter in part.findall("Chapter"):
            for section in chapter.findall("Section"):
                name = wanted.get((chapter.get("Num", ""), section.get("Num", "")))
                if name is None:
                    continue
                groups = section.findall("Subsection") or [section]
                for group in groups:
                    title = group.find("SubsectionTitle")
                    heading = _plain(title).split("　", 1)[-1] if title is not None else ""
                    for article in group.iter("Article"):
                        caption = article.find("ArticleCaption")
                        if caption is not None:
                            heading = _plain(caption).strip("（）()")
                        found = read_article(article, name, heading)
                        if found is not None:
                            sections.append(found)
    return sections


def load_sections(directory: Path = Path("data/elaws"), date: str = ELAWS_DATE) -> list[Section]:
    """Reads the saved law and returns the articles of the slice."""
    return parse_slice(law_xml(law_path(directory, date).read_text(encoding="utf-8")))
