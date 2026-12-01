"""Export independently accepted End-to-end runs as per-seed test metrics."""

import argparse
import csv
import io
from pathlib import Path

from pu_toolbox.experiment.survey_end_to_end_results import (
    ACCEPTED_NAME,
    METRICS,
    validate_delivery,
)

_FIELDS = (
    "experiment_path",
    "protocol_version",
    "protocol_sha256",
    "dataset",
    "method",
    "seed",
    "c",
    "mechanism",
    "mode",
    "selection",
    *METRICS,
)


def export_rows(roots, *, include_probes=False):
    directories = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"not an end-to-end results directory: {root}")
        directories.update(path.parent.resolve() for path in root.rglob(ACCEPTED_NAME))
    rows, seen = [], set()
    for directory in sorted(directories):
        receipt = validate_delivery(directory)
        request = receipt["request"]
        if request["mode"] == "probe" and not include_probes:
            continue
        key = tuple(request[name] for name in ("dataset", "method", "seed", "c", "mode"))
        if key in seen:
            raise ValueError(f"duplicate end-to-end run: {key}")
        seen.add(key)
        identity = {key: request[key] for key in _FIELDS if key in request}
        for selection, metrics in sorted(receipt["metrics"].items()):
            rows.append(
                identity | {"selection": selection} | {key: metrics[key] for key in METRICS}
            )
    if not rows:
        raise ValueError("no accepted end-to-end results found (use --include-probes for probes)")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new CSV file")
    parser.add_argument("--include-probes", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = export_rows(args.roots, include_probes=args.include_probes)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            stream.write(buffer.getvalue())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
