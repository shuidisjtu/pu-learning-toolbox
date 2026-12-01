"""Schedule or run independent End-to-end Survey image units."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from pu_toolbox.experiment.survey_end_to_end import (
    DATASETS,
    EXPERIMENT_PATH,
    METHODS,
    run_survey_end_to_end,
)
from pu_toolbox.experiment.survey_end_to_end_results import ACCEPTED_NAME
from pu_toolbox.experiment.survey_protocol import CURRENT_PROTOCOL_PATH, load_protocol

SUPPORT_PRODUCT = "clean-support-20261024-u5axe92t"


def _plan(args, protocol):
    methods = args.method or METHODS
    seeds = args.seed or ([0] if args.probe else protocol["seeds"])
    allowed = protocol["c_tokens"]["scar"]
    tokens = [token.strip() for token in args.c.split(",")] if args.c is not None else allowed
    if set(tokens) - set(allowed) or not set(seeds) <= set(protocol["seeds"]):
        raise ValueError("seeds and c must belong to the Survey SCAR grid")
    if any(len(items) != len(set(items)) for items in (args.dataset, methods, seeds, tokens)):
        raise ValueError("datasets, methods, seeds and c values must each be unique")
    if not args.survey_grid and any(
        len(items) != 1
        for items in (
            args.dataset,
            args.method or [],
            args.seed or [],
            tokens,
        )
    ):
        raise ValueError("single-run mode requires one --dataset, --method, --seed and --c")
    mode = "probe" if args.probe else "full"
    for index, (dataset, method, seed, c) in enumerate(
        product(args.dataset, methods, seeds, tokens)
    ):
        yield {
            "job_index": index,
            "experiment_path": EXPERIMENT_PATH,
            "protocol_version": protocol["protocol_version"],
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "c": float(c),
            "mechanism": "scar",
            "mode": mode,
            "directory": Path(mode, dataset, method, f"seed_{seed}", f"c_{c}").as_posix(),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS, required=True)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--c", help="SCAR label frequency; comma list for a grid")
    parser.add_argument("--survey-grid", action="store_true")
    parser.add_argument("--job-index", type=int, help="run one job from the same grid arguments")
    parser.add_argument("--dry-run", action="store_true", help="print the grid without training")
    parser.add_argument("--probe", action="store_true", help="tiny run; excluded from full results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split-root", type=Path, help="prepared splits of a single dataset")
    parser.add_argument(
        "--support-root", type=Path, help="audited support splits of a single dataset"
    )
    parser.add_argument("--output", type=Path, help="root for independent end-to-end deliveries")
    args = parser.parse_args(argv)
    try:
        plan = list(_plan(args, load_protocol(CURRENT_PROTOCOL_PATH)))
        if args.job_index is not None:
            if not args.survey_grid or not 0 <= args.job_index < len(plan):
                raise ValueError("--job-index must select an item from --survey-grid")
            plan = [plan[args.job_index]]
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        if args.output is None:
            raise ValueError("--output is required for fit")
        if len(args.dataset) > 1 and (args.split_root is not None or args.support_root is not None):
            raise ValueError("explicit split/support roots require a single dataset")
        if args.support_root is not None and not any(
            row["method"] == "self_pu_full_meta" for row in plan
        ):
            raise ValueError("--support-root applies only to Self-PU full-meta")
        # Preflight the requested destinations and support roots before starting any job.
        jobs = []
        for row in plan:
            dataset = row["dataset"]
            split = args.split_root or args.data_root / "splits" / dataset
            support = None
            if row["method"] == "self_pu_full_meta":
                support = args.support_root or args.data_root / SUPPORT_PRODUCT / dataset
                if not support.is_dir():
                    raise ValueError(f"Self-PU full-meta requires audited clean support: {support}")
            destination = args.output / row["directory"]
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"end-to-end output already exists: {destination}")
            jobs.append((row, split, support, destination))
        for row, split, support, destination in jobs:
            run_survey_end_to_end(
                row["dataset"],
                row["method"],
                seed=row["seed"],
                c=row["c"],
                split_root=split,
                support_root=support,
                output_dir=destination,
                device=args.device,
                probe=args.probe,
            )
            print(destination / ACCEPTED_NAME, flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
