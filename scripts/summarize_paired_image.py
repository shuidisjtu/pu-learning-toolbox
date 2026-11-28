"""Summarize complete matched image studies without mixing environments or recipes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from pu_toolbox.experiment._paired_image_receipts import ARMS, METRICS, compare_pair
from pu_toolbox.experiment.survey_summary import aggregate_metric

_KEYS = ("study", "dataset", "method", "c")
_EVIDENCE = ("environment_identity", "aggregation_settings_sha256")
_SEEDS = tuple(range(5))


def _summarize(pairs):
    groups = defaultdict(dict)
    for pair in pairs:
        if pair["mode"] != "full":
            continue
        key = tuple(pair[field] for field in (*_KEYS, *_EVIDENCE))
        seed = pair["seed"]
        if seed not in _SEEDS or seed in groups[key]:
            raise ValueError(f"unexpected or duplicate seed {seed} for {key}")
        groups[key][seed] = pair
    results, incomplete = [], []
    for key, group in sorted(groups.items()):
        identity = dict(zip((*_KEYS, *_EVIDENCE), key, strict=True))
        if set(group) != set(_SEEDS):
            incomplete.append(identity | {"missing_seeds": sorted(set(_SEEDS) - set(group))})
            continue
        for protocol in group[0]["trainable_minus_frozen"]:
            for metric in METRICS:
                data = {
                    arm: [(seed, group[seed]["arms"][arm][protocol][metric]) for seed in _SEEDS]
                    for arm in ARMS
                }
                delta = [
                    (seed, group[seed]["trainable_minus_frozen"][protocol][metric])
                    for seed in _SEEDS
                ]
                row = identity | {"protocol": protocol, "metric": metric}
                if any(value is None for _, value in delta):
                    incomplete.append(
                        row
                        | {"missing_metric_seeds": [seed for seed, value in delta if value is None]}
                    )
                    continue
                values = [value for _, value in delta]
                aggregate = {
                    name: aggregate_metric(entries, metric_name=metric, expected_seeds=_SEEDS)
                    for name, entries in (data | {"trainable_minus_frozen": delta}).items()
                }
                results.append(
                    row
                    | {
                        name: {"mean": stats["mean"], "std": stats["std"]}
                        for name, stats in aggregate.items()
                    }
                    | {
                        "wins": sum(value > 0 for value in values),
                        "ties": sum(value == 0 for value in values),
                        "losses": sum(value < 0 for value in values),
                    }
                )
    return {"results": results, "incomplete": incomplete}


def _verified_pairs(roots):
    paths = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"not a pair results directory: {root}")
        paths.update(path.resolve() for path in root.rglob("pair.json"))
    if not paths:
        raise ValueError("no paired image results found")
    for path in sorted(paths):
        pair = json.loads(path.read_text(encoding="utf-8"))
        if pair["mode"] == "probe":
            continue
        expected = {key: pair[key] for key in (*_KEYS, "seed", "mode")}
        verified = compare_pair(expected, path.parent)
        if pair != verified:
            raise ValueError(f"pair receipt differs from verified arms: {path}")
        yield verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        report = _summarize(_verified_pairs(args.roots))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
