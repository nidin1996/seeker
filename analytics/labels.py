"""Optional hotkey labeller: mark what really happened during a real session.

    python -m analytics.labels

    a  away / back        (absent interval)
    l  look-away start/end
    d  drowsy start/end
    b  blink              (instant)
    ?  help    q  quit

Labels go to the same `labels` table as the scripted protocols (source 'hotkey') and are
attached to the open session. Nothing in Seeker depends on this tool (CLAUDE.md): it's
an extra way to collect ground truth during normal use.
"""

import sys
import termios
import time
import tty

from analytics.protocol import add_label

KEYS = {
    "a": ("absent", "interval"),
    "l": ("look_away", "interval"),
    "d": ("drowsy", "interval"),
    "b": ("blink", "instant"),
}
HELP = "a away/back   l look-away   d drowsy   b blink   ? help   q quit"


class LabelRecorder:
    """Turns key presses into labels. Keyboard-free, so it can be tested with fake times."""

    def __init__(self, write):
        self.write = write            # write(label, ts_start, ts_end_or_None)
        self.open: dict[str, float] = {}

    def key(self, k: str, ts: float) -> str | None:
        """Handle one key. Returns a message to show, 'quit' for q, None for unknown keys."""
        if k == "q":
            for label, start in list(self.open.items()):
                self.write(label, start, ts)
            self.open.clear()
            return "quit"
        if k == "?":
            return HELP
        if k not in KEYS:
            return None
        label, kind = KEYS[k]
        if kind == "instant":
            self.write(label, ts, None)
            return f"{label}"
        if label in self.open:
            start = self.open.pop(label)
            self.write(label, start, ts)
            return f"{label} ended ({ts - start:.1f} s)"
        self.open[label] = ts
        return f"{label} started"


def _read_keys():
    """Yield single key presses without waiting for Enter (works over SSH / VS Code)."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            yield sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main() -> int:
    from tracker.pipeline import load_config
    from tracker.store import Store

    store = Store(load_config().get("store", {}).get("path", "data/seeker.db"))
    session = store.open_session()
    if session is None:
        print("No session is open. Start one first: python -m tracker.sessions start <topic>",
              file=sys.stderr)
        return 1
    if not sys.stdin.isatty():
        print("labels.py needs an interactive terminal.", file=sys.stderr)
        return 1
    sid = session["id"]
    rec = LabelRecorder(lambda label, a, b: add_label(store.path, label, a, b, sid, "hotkey"))
    print(f"Labelling session {sid} ({session['topic'] or 'no topic'}).  {HELP}")
    try:
        for k in _read_keys():
            msg = rec.key(k, time.time())
            if msg == "quit":
                break
            if msg:
                print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)
    except KeyboardInterrupt:
        rec.key("q", time.time())  # close open intervals
    print("Saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
