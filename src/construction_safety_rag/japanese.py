"""Japanese text for searching and matching: the same numbers written one way, and bigrams.

The rules write numbers in kanji (二メートル, 八十五センチメートル, 一、三二〇), while a question or
an answer usually writes 2メートル or 85cm. `normalize` turns both into the same text, so that a
search and a key fact match whichever way a number was written. It is only used to compare: the
text shown to the model and to the user stays as the rules write it.

Japanese has no spaces between words, so the English tokenizer would take a whole sentence as one
word. `tokenize` cuts runs of Japanese characters into overlapping pairs of characters (bigrams):
足場の作業床 gives 足場, 場の, の作, 作業, 業床. A pair is a cheap stand-in for a word that needs no
dictionary and no download; it also makes some pairs that mean nothing, which BM25's idf mostly
discounts because they are common.
"""

import re
import unicodedata

_DIGITS = {"〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}
_DIGIT_CHARS = "".join(_DIGITS)
_NUMBER_CHARS = _DIGIT_CHARS + "".join(_UNITS) + "万"
# A number written digit by digit with 、 between groups of three, as in 一、三二〇 (1320).
_GROUPED = re.compile(f"[{_DIGIT_CHARS}]{{1,3}}(?:、[{_DIGIT_CHARS}]{{3}})+")
# A run of kanji numerals, with an optional decimal part after ・, as in 一・五 (1.5).
_NUMBER = re.compile(f"[{_NUMBER_CHARS}]+(?:・[{_DIGIT_CHARS}]+)?")
# Japanese characters: kanji (with 々), hiragana, katakana (with ー).
_JAPANESE = "々぀-ゟ゠-ヿ一-鿿"
_TOKEN = re.compile(rf"\d+(?:\.\d+)?|[a-z]+|[{_JAPANESE}]+")


def kanji_number(text: str) -> int:
    """The value of a run of kanji numerals, with units (八十五) or digit by digit (一三二〇).

    "十" is 10, "三百二十" 320, "千三百二十" 1320, "二万" 20000, "一三二〇" 1320. A run without
    十, 百, 千 or 万 is read digit by digit.
    """
    if not any(char in _UNITS or char == "万" for char in text):
        return int("".join(str(_DIGITS[char]) for char in text))
    total = section = current = 0
    for char in text:
        if char in _DIGITS:
            current = _DIGITS[char]
        elif char in _UNITS:
            section += (current or 1) * _UNITS[char]
            current = 0
        else:  # 万
            total += (section + current or 1) * 10000
            section = current = 0
    return total + section + current


def _number(match: re.Match[str]) -> str:
    whole, _, fraction = match.group().partition("・")
    value = str(kanji_number(whole))
    if fraction:
        value += "." + "".join(str(_DIGITS[char]) for char in fraction)
    return value


def normalize(text: str) -> str:
    """The text with full-width letters and digits made plain (NFKC) and kanji numbers as digits.

    "高さ二メートル" gives "高さ2メートル", "一・五メートル" gives "1.5メートル", "一、三二〇"
    gives "1320", "８５㎝" gives "85cm". Words that contain a numeral change too (一側足場 becomes
    1側足場); that is harmless because both sides of a comparison are normalized the same way.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _GROUPED.sub(lambda match: match.group().replace("、", ""), text)
    return _NUMBER.sub(_number, text)


def bigrams(run: str) -> list[str]:
    """The overlapping pairs of characters of a run; a run of one character is itself."""
    if len(run) < 2:
        return [run]
    return [run[i : i + 2] for i in range(len(run) - 1)]


def tokenize(text: str) -> list[str]:
    """The search tokens of a Japanese text, after `normalize`, in order.

    Numbers (with a decimal part) and words in Latin letters stay whole and lowercase; each run of
    Japanese characters becomes its bigrams. "足場の高さ2メートル" gives 足場, 場の, の高, 高さ,
    "2", メー, ート, トル. Punctuation and spaces separate tokens and disappear.
    """
    tokens: list[str] = []
    for token in _TOKEN.findall(normalize(text).lower()):
        if token[0].isdigit() or token[0].isascii():
            tokens.append(token)
        else:
            tokens += bigrams(token)
    return tokens
