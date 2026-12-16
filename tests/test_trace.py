import json
from pathlib import Path

from construction_safety_rag.trace import TraceWriter


def test_each_record_is_a_line_of_json(tmp_path: Path) -> None:
    trace = TraceWriter(tmp_path / "run.jsonl")

    trace.write({"id": "a", "tokens": 10})
    trace.write({"id": "b", "tokens": 0})

    lines = (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": "a", "tokens": 10},
        {"id": "b", "tokens": 0},
    ]


def test_records_are_added_to_what_the_file_already_has(tmp_path: Path) -> None:
    TraceWriter(tmp_path / "run.jsonl").write({"id": "a"})
    TraceWriter(tmp_path / "run.jsonl").write({"id": "b"})

    assert len((tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_the_folder_is_made_when_it_does_not_exist(tmp_path: Path) -> None:
    TraceWriter(tmp_path / "traces" / "run.jsonl").write({"id": "a"})

    assert (tmp_path / "traces" / "run.jsonl").exists()


def test_text_that_is_not_ascii_is_written_as_it_is(tmp_path: Path) -> None:
    TraceWriter(tmp_path / "run.jsonl").write({"text": "労働安全衛生規則 ¿cuántos?"})

    assert "労働安全衛生規則 ¿cuántos?" in (tmp_path / "run.jsonl").read_text(encoding="utf-8")
