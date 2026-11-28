"""Plan or run independent paired image experiments on prepared Survey splits."""

from __future__ import annotations

import argparse
import json
import subprocess
from itertools import product
from pathlib import Path

from pu_toolbox.experiment._paired_image_receipts import ARMS
from pu_toolbox.experiment._paired_image_recipe import METHODS
from pu_toolbox.experiment.survey_paired_image import (
    BUILTIN_DATASETS,
    BUILTIN_STUDY,
    LEGACY_STUDY,
    MNIST_STUDY,
    prepare_survey_paired_inputs,
    run_survey_paired_image,
)
from pu_toolbox.experiment.survey_protocol import load_protocol
from scripts.run_survey_experiment import _parse_c_values

ROOT = Path(__file__).resolve().parents[1]


def _source_commit(*, full):
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], text=True).strip())
    if full and dirty:
        raise ValueError("full-budget study requires committed clean source")
    return commit, dirty


def _plan(args, protocol):
    c_values = [value.value for value in _parse_c_values(args.c)]
    seeds = args.seed or ([0] if args.probe else protocol["seeds"])
    methods = args.method or METHODS
    if any(len(items) != len(set(items)) for items in (args.dataset, methods, seeds)):
        raise ValueError("datasets, methods and seeds must each be unique")
    if not set(seeds) <= set(protocol["seeds"]):
        raise ValueError("seeds must belong to the Survey split grid")
    if not args.survey_grid and any(
        len(items) != 1
        for items in (
            args.dataset,
            args.method or [],
            args.seed or [],
            c_values,
        )
    ):
        raise ValueError("single-pair mode requires one --dataset, --method, --seed and --c")
    if args.study == "legacy-c03":
        if not set(args.dataset) <= {"cifar10", "fashion_mnist"} or c_values != [0.3]:
            raise ValueError("legacy-c03 is only for CIFAR-10 / Fashion-MNIST at c=0.3")
    elif (
        args.survey_grid
        and not args.probe
        and set(c_values) != {float(token) for token in protocol["c_tokens"]["scar"]}
    ):
        raise ValueError("full Survey grid requires the locked SCAR c values 0.1,0.3,0.5")
    for dataset in args.dataset:
        study = (
            LEGACY_STUDY
            if args.study == "legacy-c03"
            else MNIST_STUDY
            if dataset == "mnist"
            else BUILTIN_STUDY
        )
        mode = "probe" if args.probe else "full"
        grid = (
            product(methods, seeds, c_values)
            if study != LEGACY_STUDY
            else ((method, seed, 0.3) for seed, method in product(seeds, methods))
        )
        for method, seed, c in grid:
            folder = Path(mode, method, f"seed_{seed}", f"c_{c}")
            if dataset != "mnist":
                folder = Path(dataset) / folder
            yield {
                "study": study,
                "dataset": dataset,
                "method": method,
                "seed": seed,
                "c": c,
                "mode": mode,
                "arms": list(ARMS),
                "directory": folder.as_posix(),
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=BUILTIN_DATASETS, required=True)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--c", required=True, help="SCAR label frequency; comma list for a grid")
    parser.add_argument("--survey-grid", action="store_true")
    parser.add_argument("--study", default="survey", choices=("survey", "legacy-c03"))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--job-index", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--split-root", type=Path, help="prepared split directory for a single dataset"
    )
    parser.add_argument(
        "--support-root", type=Path, help="audited support directory for a single dataset"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = [
            row | {"job_index": index} for index, row in enumerate(_plan(args, load_protocol()))
        ]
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
            raise ValueError("explicit split/support paths can only be used with a single dataset")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError(f"a fresh paired output root is required: {args.output}")
        commit, dirty = _source_commit(full=not args.probe)
        for row in plan:
            dataset = row["dataset"]
            legacy = row["study"] == LEGACY_STUDY
            split_root = args.split_root or args.data_root / "splits" / dataset
            if legacy and dataset == "fashion_mnist" and args.split_root is None:
                split_root = (
                    args.data_root / "review-p1_4r-received-20261015-rndXxi/splits_four" / dataset
                )
            support_root = None
            if row["method"] == "self_pu_full_meta":
                product = (
                    "clean-support-20261022-yg0avvvx"
                    if legacy
                    else "clean-support-20261024-u5axe92t"
                )
                support_root = args.support_root or args.data_root / product / dataset
                if not support_root.is_dir():
                    raise ValueError(
                        f"self_pu_full_meta requires an audited support product: {support_root}"
                    )
            inputs = prepare_survey_paired_inputs(
                dataset,
                seed=row["seed"],
                split_root=split_root,
                support_root=support_root,
                probe=args.probe,
                legacy_probe=legacy,
            )
            destination = args.output / row["directory"]

            def log_epoch(arm, epoch, destination=destination):
                with (destination / arm / "epochs.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"epoch_complete {epoch}\n")

            result = run_survey_paired_image(
                inputs,
                profile=row["method"],
                seed=row["seed"],
                c=row["c"],
                output_dir=destination,
                device=args.device,
                probe=args.probe,
                study=row["study"],
                source_commit=commit,
                dirty=dirty,
                on_epoch=log_epoch,
            )
            print(result["pair_path"])
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
