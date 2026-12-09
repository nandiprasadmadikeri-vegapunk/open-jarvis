"""`jarvis improve|feedback` forward their arguments, `--help` included, to core/improve.py."""
import pytest

from core import cli, improve


@pytest.mark.parametrize("argv", [["improve", "--help"], ["improve", "apply", "--help"],
                                  ["improve", "revert", "--help"], ["feedback", "--help"]])
def test_help_exits_zero(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0
    assert "usage: jarvis " + argv[0] in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["improve"], ["improve", "run"], ["improve", "list"], ["improve", "show", "abc"],
    ["improve", "apply", "abc", "--yes"], ["improve", "revert", "abc", "--yes", "--force"],
    ["improve", "--min-evidence", "3", "--since-days", "2"],
    ["improve", "run", "--min-evidence", "3", "--since-days", "2"],
    ["feedback", "good", "nice one"], ["feedback", "bad"],
])
def test_args_pass_through_unchanged(argv, monkeypatch):
    seen = []
    monkeypatch.setattr(improve, "cli", lambda cmd, rest: seen.append((cmd, rest)) or 0)
    assert cli.main(argv) == 0
    assert seen == [(argv[0], argv[1:])]


def test_unknown_option_still_rejected_elsewhere():
    with pytest.raises(SystemExit) as e:
        cli.main(["usage", "--bogus"])
    assert e.value.code == 2
