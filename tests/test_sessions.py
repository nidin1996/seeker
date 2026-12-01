"""Tests for the `python -m tracker.sessions` CLI, using a temporary store."""

import pytest

from tracker.sessions import fmt_duration, main
from tracker.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "cli.db")


def test_start_then_stop(store, capsys):
    assert main(["start", "linear", "algebra"], store=store) == 0
    assert 'Started session 1: "linear algebra"' in capsys.readouterr().out
    assert main(["stop"], store=store) == 0
    out = capsys.readouterr().out
    # session_start / session_end markers aren't counted as recorded events
    assert 'Stopped session 1: "linear algebra"' in out and "0 events" in out
    assert [e["event"] for e in store.events(1)] == ["session_start", "session_end"]


def test_second_start_is_refused_with_hint(store, capsys):
    main(["start", "a"], store=store)
    assert main(["start", "b"], store=store) == 1
    err = capsys.readouterr().err
    assert "still open" in err and "python -m tracker.sessions stop" in err


def test_stop_with_nothing_open(store, capsys):
    assert main(["stop"], store=store) == 1
    assert "no session is open" in capsys.readouterr().err


def test_start_needs_a_topic(store):
    with pytest.raises(SystemExit):
        main(["start"], store=store)


def test_fmt_duration():
    assert fmt_duration(65) == "1 min 05 s"
    assert fmt_duration(3 * 3600 + 7 * 60) == "3 h 07 min"
