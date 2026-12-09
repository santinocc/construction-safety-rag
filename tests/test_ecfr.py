from pathlib import Path

import httpx
import pytest

from construction_safety_rag import cli, ecfr

# What the eCFR sends for a subpart, cut down to the parts these tests look at.
SUBPART_XML = '<?xml version="1.0"?>\n<DIV6 N="{s}" TYPE="SUBPART"><HEAD>Subpart {s}</HEAD></DIV6>'


def fake_ecfr(requests: list[httpx.Request]) -> httpx.Client:
    """A client that talks to a fake eCFR: it answers with the subpart that was asked for."""

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=SUBPART_XML.format(s=request.url.params["subpart"]))

    return httpx.Client(transport=httpx.MockTransport(answer))


def test_fetch_subpart_asks_for_one_subpart_on_the_fixed_date() -> None:
    requests: list[httpx.Request] = []

    text = ecfr.fetch_subpart(fake_ecfr(requests), "M")

    assert 'N="M"' in text
    (request,) = requests
    assert request.url.path == f"/api/versioner/v1/full/{ecfr.ECFR_DATE}/title-29.xml"
    assert request.url.params["part"] == "1926"
    assert request.url.params["subpart"] == "M"


def test_a_server_error_is_raised() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(503)))

    with pytest.raises(httpx.HTTPStatusError):
        ecfr.fetch_subpart(client, "M")


def test_an_answer_that_is_not_the_subpart_is_refused() -> None:
    error = "<error><message>This endpoint requires response compression.</message></error>"
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=error)))

    with pytest.raises(ValueError, match="subpart M"):
        ecfr.fetch_subpart(client, "M")


def test_fetch_all_saves_one_file_per_subpart(tmp_path: Path) -> None:
    saved = ecfr.fetch_all(fake_ecfr([]), tmp_path, date="2026-12-01")

    assert [path.name for path in saved] == [f"subpart-{s}.xml" for s in ecfr.SUBPARTS]
    assert saved[0] == tmp_path / "2026-12-01" / "subpart-L.xml"
    assert 'N="L"' in saved[0].read_text(encoding="utf-8")


def test_the_fetch_command_saves_and_reports_each_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ecfr, "make_client", lambda: fake_ecfr([]))

    code = cli.main(["fetch", "--directory", str(tmp_path)])

    assert code == 0
    out = capsys.readouterr().out
    assert out.count("saved ") == len(ecfr.SUBPARTS)
    assert (tmp_path / ecfr.ECFR_DATE / "subpart-X.xml").exists()
