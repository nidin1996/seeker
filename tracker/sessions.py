"""Start and stop study sessions by hand.

    python -m tracker.sessions start backpropagation
    python -m tracker.sessions stop

Sessions are manual: they start and end only with these commands. Each writes a
session_start / session_end event. Works whether or not the tracker is running: it only
writes to the SQLite store, and the tracker picks up the open session within 2 s.
"""

import argparse
import sys
from datetime import datetime

from tracker.pipeline import load_config
from tracker.store import SessionError, Store


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def fmt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def main(argv: list[str] | None = None, store: Store | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tracker.sessions",
                                     description="Start or stop a study session.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_start = sub.add_parser("start", help="start a session with a topic")
    p_start.add_argument("topic", nargs="+", help="what you're working on, e.g. backpropagation")
    sub.add_parser("stop", help="stop the open session")
    args = parser.parse_args(argv)

    store = store or Store(load_config().get("store", {}).get("path", "data/seeker.db"))
    try:
        if args.command == "start":
            s = store.start_session(" ".join(args.topic), started_by="manual")
            print(f'Started session {s["id"]}: "{s["topic"]}" at {fmt_time(s["started"])}')
        else:
            s = store.stop_session(ended_by="manual")
            name = f'"{s["topic"]}"' if s["topic"] else "(no topic)"
            # Count what the camera recorded, not the session_start/end markers.
            n = sum(1 for e in store.events(s["id"]) if e["source"] != "session")
            print(f"Stopped session {s['id']}: {name}, {fmt_duration(s['duration_s'])}, "
                  f"{n} events")
    except SessionError as e:
        print(f"Can't {args.command}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
