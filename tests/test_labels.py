"""Tests for analytics/labels.py (hotkey labeller logic), fake timestamps only."""

from analytics.labels import HELP, LabelRecorder


def make():
    written = []
    return LabelRecorder(lambda label, a, b: written.append((label, a, b))), written


def test_toggle_keys_make_intervals():
    rec, w = make()
    assert rec.key("a", 10.0) == "absent started"
    assert rec.key("a", 42.5) == "absent ended (32.5 s)"
    assert w == [("absent", 10.0, 42.5)]


def test_blink_is_instant():
    rec, w = make()
    assert rec.key("b", 7.0) == "blink"
    assert w == [("blink", 7.0, None)]


def test_overlapping_labels_are_independent():
    rec, w = make()
    rec.key("l", 1.0)
    rec.key("d", 2.0)
    rec.key("l", 5.0)
    rec.key("d", 9.0)
    assert w == [("look_away", 1.0, 5.0), ("drowsy", 2.0, 9.0)]


def test_quit_closes_open_intervals():
    rec, w = make()
    rec.key("a", 1.0)
    rec.key("d", 3.0)
    assert rec.key("q", 8.0) == "quit"
    assert sorted(w) == [("absent", 1.0, 8.0), ("drowsy", 3.0, 8.0)]
    assert rec.open == {}


def test_unknown_keys_and_help():
    rec, w = make()
    assert rec.key("x", 1.0) is None and rec.key("\n", 1.0) is None
    assert rec.key("?", 1.0) == HELP
    assert w == []


def test_cli_needs_an_open_session(tmp_path, monkeypatch, capsys):
    import analytics.labels as labels_mod
    monkeypatch.setattr("tracker.pipeline.load_config", lambda: {"store": {"path": str(tmp_path / "l.db")}})
    assert labels_mod.main() == 1
    assert "python -m tracker.sessions start" in capsys.readouterr().err
