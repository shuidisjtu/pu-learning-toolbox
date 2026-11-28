"""Emit example progress events from a custom trainer and its experiment caller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pu_toolbox.estimators.risk import NonNegativePUClassifier
from pu_toolbox.experiment import (
    DatasetBundle,
    DatasetPart,
    ExperimentRunner,
    ProtocolOA,
    ProtocolPA,
    SCARGenerator,
)
from pu_toolbox.experiment.protocols import Trainer
from pu_toolbox.experiment.tracking import EpochRecord, RunTrajectory


class ProgressTrainer(Trainer):
    """Fit one nnPU candidate and publish its real epoch callbacks."""

    def __init__(self, emit):
        self.emit = emit

    def fit(self, estimator, X, y, *, training_population_prior=None, val_pu=None, os_or_ts=None):  # noqa: N803
        if os_or_ts != "ts" or training_population_prior is None:
            raise ValueError("this demo uses OS data and the TS-compatible population risk")
        candidate = f"batch_size={estimator.batch_size}"
        self.emit("candidate_started", candidate=candidate)
        self.emit("stage_started", stage="fit", candidate=candidate)
        epochs = []

        def record(epoch, _fitted):
            epochs.append(EpochRecord(epoch=int(epoch), metrics={}))
            self.emit("epoch_completed", candidate=candidate, epoch=int(epoch))

        # PA/OA handle validation outside the estimator; reporting does not select epochs.
        estimator.fit(
            X, y, risk_prior=training_population_prior, os_or_ts="ts", epoch_callback=record
        )
        self.emit("candidate_fit_finished", candidate=candidate)
        return RunTrajectory(epochs=epochs, model=estimator)


def make_bundle(seed):
    rng = np.random.default_rng(seed)
    parts = []
    for start, count in ((0, 64), (64, 32), (96, 32), (128, 32)):
        labels = rng.permutation(np.tile([0, 1], count // 2))
        features = rng.normal(size=(count, 3)) + labels[:, None]
        parts.append(
            DatasetPart(
                features,
                labels,
                "clean",
                np.arange(start, start + count),
                for_selection=start < 128,
            )
        )
    return DatasetBundle(*parts)


def accept_manifest(path, *, candidate_count, protocols):
    """Apply this example's acceptance rule to the persisted result."""
    report = json.loads(path.read_text(encoding="utf-8"))
    candidates = report["candidate_runs"]
    if (
        len(candidates) != candidate_count
        or any(run["status"] != "succeeded" for run in candidates)
        or report["failures"]
        or set(report["selection"]) != protocols
        or set(report["test_results"]) != protocols
    ):
        raise ValueError("demo requires every candidate and both PA/OA results")


def run_experiment(output):
    """Use a new directory and a single writer for one independent experiment."""
    output.mkdir(parents=True)
    events_path = output / "events.jsonl"
    manifest_path = output / "manifest.json"

    def emit(event, **fields):
        row = {"event": event, "method": "nnpu", **fields}
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    candidates = [{"batch_size": size} for size in (16, 32)]
    protocols = [ProtocolPA(), ProtocolOA()]
    emit("experiment_started")
    try:
        seed = 7
        bundle = make_bundle(seed)
        runner = ExperimentRunner(
            seed=seed,
            generator=SCARGenerator(),
            protocols=protocols,
            training_population_prior=0.5,
            validation_population_prior=0.5,
            manifest_path=str(manifest_path),
            config={
                "c": 0.5,
                "os_or_ts": "ts",
                "trainer": ProgressTrainer(emit),
                "candidates": candidates,
                "candidate_max_attempts": 1,
            },
        )
        runner.fit(
            NonNegativePUClassifier(max_epochs=2, random_state=seed, device="cpu"),
            bundle.train,
            bundle.pu_val,
            bundle.clean_val,
            bundle.test,
        )
        emit("stage_started", stage="acceptance")
        accept_manifest(
            manifest_path,
            candidate_count=len(candidates),
            protocols={protocol.name for protocol in protocols},
        )
    except Exception as exc:
        emit("experiment_failed", error=type(exc).__name__)
        raise
    emit("experiment_accepted", artifact=manifest_path.name)
    return events_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args(argv)
    print(run_experiment(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
