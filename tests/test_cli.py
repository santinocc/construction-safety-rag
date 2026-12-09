import pytest

from construction_safety_rag import __version__
from construction_safety_rag.cli import main


def test_version_prints_the_program_name_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])

    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"csrag {__version__}"


def test_unknown_option_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--no-such-option"])

    assert stopped.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
