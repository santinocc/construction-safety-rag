"""Downloading the regulations from the eCFR (the electronic Code of Federal Regulations).

The eCFR is an unofficial, regularly updated copy of the official text. Its rules can be amended
at any time, so everything here works on one fixed date: the evaluation needs a text that does
not move under it.
"""

from pathlib import Path

import httpx

# The date of the text we use. Change it only on purpose, and then check the evaluation again.
ECFR_DATE = "2026-12-01"
TITLE = 29  # Labor
PART = "1926"  # Safety and Health Regulations for Construction
# M fall protection, L scaffolds, P excavations, X stairways and ladders.
SUBPARTS = ("L", "M", "P", "X")

API_URL = "https://www.ecfr.gov/api/versioner/v1/full"
USER_AGENT = "construction-safety-rag (a learning project)"


def make_client() -> httpx.Client:
    """The HTTP client used for downloads. A function so tests can swap it for a fake one."""
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0)


def title_url(date: str = ECFR_DATE) -> str:
    """The address of title 29 as it was on `date`; the part and subpart go in the query."""
    return f"{API_URL}/{date}/title-{TITLE}.xml"


def fetch_subpart(client: httpx.Client, subpart: str, date: str = ECFR_DATE) -> str:
    """Downloads the XML of one subpart of part 1926 as it was on `date`."""
    response = client.get(title_url(date), params={"part": PART, "subpart": subpart})
    response.raise_for_status()
    text = response.text
    # An error page can come back looking like XML, so check that this is what we asked for.
    if f'<DIV6 N="{subpart}" TYPE="SUBPART"' not in text:
        raise ValueError(f"the eCFR answer for subpart {subpart} is not that subpart's XML")
    return text


def subpart_path(directory: Path, subpart: str, date: str = ECFR_DATE) -> Path:
    return directory / date / f"subpart-{subpart}.xml"


def fetch_all(client: httpx.Client, directory: Path, date: str = ECFR_DATE) -> list[Path]:
    """Downloads every subpart we use and saves each as `<directory>/<date>/subpart-X.xml`."""
    saved = []
    for subpart in SUBPARTS:
        path = subpart_path(directory, subpart, date)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(fetch_subpart(client, subpart, date), encoding="utf-8")
        saved.append(path)
    return saved
