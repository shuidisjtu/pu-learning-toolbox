"""Display a read-only snapshot of the experiment progress example's JSONL log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

VIEWS = {
    "epoch": {"epoch_completed", "candidate_fit_finished"},
    "candidate": {"candidate_started", "candidate_fit_finished"},
    "stage": {"stage_started"},
}
TERMINAL = {"experiment_accepted", "experiment_failed"}


def read_events(path):
    # A concurrent append may leave a final, unterminated line in this snapshot.
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("event"), str):
                raise ValueError(f"line {line_number}: expected an event object")
            yield row


def display(row):
    prefix = row["method"]
    if "candidate" in row:
        prefix += f" [{row['candidate']}]"
    event = row["event"]
    detail = {
        "experiment_started": lambda: "experiment started",
        "candidate_started": lambda: "candidate started",
        "epoch_completed": lambda: f"epoch {row['epoch']} completed",
        "candidate_fit_finished": lambda: "candidate training finished",
        "stage_started": lambda: f"stage {row['stage']} started",
        "experiment_accepted": lambda: f"experiment accepted ({row['artifact']})",
        "experiment_failed": lambda: f"experiment failed ({row['error']})",
    }
    return f"{prefix}: {detail[event]()}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, help="path to events.jsonl")
    parser.add_argument("--view", choices=VIEWS, default="epoch")
    args = parser.parse_args(argv)
    events_to_show = VIEWS[args.view] | TERMINAL | {"experiment_started"}
    terminal_seen = False
    try:
        for row in read_events(args.events):
            event = row["event"]
            if event in events_to_show:
                print(display(row))
            terminal_seen |= event in TERMINAL
    except FileNotFoundError:
        print(f"No event log yet: {args.events}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"{args.events}: {exc}")
    if not terminal_seen:
        print("No final acceptance or failure event observed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
