"""Execute and accept one joint image training run using the four-role runner."""

import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pu_toolbox.experiment._end_to_end_audit import EncoderAudit, OptimizedWeightsAudit
from pu_toolbox.experiment.checkpoints import EpochCheckpointTrainer, load_selected_checkpoint
from pu_toolbox.experiment.resources import process_lifetime_peak_rss_bytes, runtime_environment
from pu_toolbox.experiment.runner import ExperimentRunner, _auc, _binary_test_metrics
from pu_toolbox.experiment.strategies import ProtocolOA, ProtocolPA, ProtocolPACleanSupport
from pu_toolbox.experiment.support_checkpoints import SelfPUCleanSupportCheckpointTrainer
from pu_toolbox.experiment.survey_end_to_end_results import (
    ACCEPTED_NAME,
    METRICS,
    validate_delivery,
)
from pu_toolbox.experiment.survey_staged_budget import verify_trajectory
from pu_toolbox.prior._evidence import risk_pool_target
from pu_toolbox.utils.serialization import array_hash, file_hash

COMPONENT_LIMIT = 64 * 1024**2


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _assert_consumed_prior(estimator, view):
    parameter = getattr(estimator, "_runner_prior_parameter", None)
    records = [
        row for row in getattr(estimator, "_prior_consumptions_", ()) if row["partition"] == "train"
    ]
    if parameter is None:
        if records:
            raise ValueError("estimator consumed an undeclared prior in the end-to-end run")
        return
    expected = getattr(estimator, parameter)
    target = risk_pool_target(view == "ts")
    primary_uses = [row for row in records if row["source"] == f"estimator.{parameter}"]
    if (
        not primary_uses
        or any(row["target"] != target for row in primary_uses)
        or any(row["value"] != expected for row in records)
    ):
        raise ValueError(f"estimator did not consume {parameter} as requested for {target}")


def _checkpoint_peak(trajectory, component_limit):
    # All epoch files coexist before offline selection and pruning.
    sizes = [Path(cp.path).stat().st_size for cp in trajectory.checkpoints]
    if max(sizes) > component_limit:
        raise ValueError("checkpoint exceeds the per-component byte cap")
    return sum(sizes)


class AuditedCheckpointTrainer(EpochCheckpointTrainer):
    records_epoch_checkpoints = True

    def __init__(self, audit, contract, checkpoint_epochs):
        super().__init__()
        self.audit = audit
        self.contract = contract
        self._epochs = checkpoint_epochs

    def bind_checkpoint_directory(self, root):
        self.checkpoint_dir = root

    def checkpoint_epoch_bound(self):
        return self._epochs

    def _checkpoint_context(self, fitted, epoch):
        self.audit.record(epoch, fitted)
        return super()._checkpoint_context(fitted, epoch)

    def fit(self, estimator, X, y, *, val_pu=None, os_or_ts=None):  # noqa: N803
        # External PA and OA select among the recorded epochs.
        with self.observe_initialization(estimator):
            trajectory = super().fit(estimator, X, y, os_or_ts=os_or_ts)
        _assert_consumed_prior(estimator, os_or_ts)
        self.checkpoint_peak_bytes = _checkpoint_peak(trajectory, self.component_limit)
        if self.contract is not None:
            verify_trajectory(
                estimator, trajectory, self.contract, X, y, os_or_ts, architecture="cnn"
            )
        return trajectory


class AuditedSupportTrainer(SelfPUCleanSupportCheckpointTrainer):
    def validate_experiment(self, model, bundle, config, protocols):
        super().validate_experiment(model, bundle, config, protocols)
        # This pre-registered standalone recipe evaluates all completed epochs,
        # like the Survey support grid (not the exploratory meta-only path).
        self._capture_all_epochs = True
        self._audit.update(selection_scope="completed_epochs", warmup_snapshots_eligible=True)

    def _fit_checkpoint_trajectory(self, estimator, X, y, risk_prior, os_or_ts):  # noqa: N803
        trajectory = super()._fit_checkpoint_trajectory(estimator, X, y, risk_prior, os_or_ts)
        self.checkpoint_peak_bytes = _checkpoint_peak(trajectory, self.component_limit)
        return trajectory

    def _fit_support_estimator(self, estimator, X, y, *, risk_prior, epoch_callback=None):  # noqa: N803
        def record(epoch, fitted):
            self.audit.record(epoch, fitted)
            epoch_callback(epoch, fitted)

        with self.observe_initialization(estimator):
            super()._fit_support_estimator(
                estimator, X, y, risk_prior=risk_prior, epoch_callback=record
            )
        _assert_consumed_prior(estimator, "os")

    def _finish_support_fit(self, estimator, y):
        super()._finish_support_fit(estimator, y)
        estimator.training_provenance_["training_native_u_prior"] = estimator.risk_prior_


def run_joint_training(
    output,
    bundle,
    encoder,
    estimator,
    identity,
    generator,
    split_ref,
    support,
    support_options,
    staged_budget,
):
    """Train, verify and publish a single accepted end-to-end unit."""
    import torch

    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)

    def log_epoch(epoch):
        with (output / "epochs.log").open("a", encoding="utf-8") as stream:
            stream.write(f"epoch_complete {epoch}\n")

    audit = EncoderAudit(encoder, on_epoch=log_epoch)
    weights = OptimizedWeightsAudit()
    capacity = int(
        getattr(estimator, "checkpoint_epoch_count", identity["parameters"].get("max_epochs", 0))
    )
    components = len(getattr(estimator, "epoch_components", ("model",)))
    if capacity <= 0:
        raise ValueError("the end-to-end recipe must declare a checkpoint epoch bound")
    required = capacity * components * COMPONENT_LIMIT + 2 * 1024**3
    if shutil.disk_usage(output).free < required:
        raise OSError(f"insufficient checkpoint storage: need {required} bytes")
    if support is None:
        trainer = AuditedCheckpointTrainer(audit, staged_budget, capacity)
        pa = ProtocolPA()
    else:
        trainer = AuditedSupportTrainer(support, **support_options)
        trainer.audit = audit
        pa = ProtocolPACleanSupport()
    trainer.component_limit = COMPONENT_LIMIT
    trainer.observe_initialization = weights.track
    protocols = [pa, ProtocolOA()]
    view = identity["risk_view"]
    write_json(output / "request.json", identity)
    runner = ExperimentRunner(
        seed=identity["seed"],
        generator=generator,
        protocols=protocols,
        manifest_path=str(output / "manifest.json"),
        config={
            "c": identity["c"],
            "c_requested_token": str(identity["c"]),
            "candidates": identity["candidate_pool"],
            "os_or_ts": view,
            "trainer": trainer,
            "training_path": "native_cnn",
            "image_manifest": identity["encoder"],
            "split_ref": split_ref,
            "candidate_max_attempts": 1,
            "checkpoint_bytes_per_component": COMPONENT_LIMIT,
            "reclaim_unselected_checkpoints": True,
            **({"architecture": "cnn"} if identity["algorithm"] != "self_pu" else {}),
        },
    )
    cuda = identity["device"] == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    result = runner.fit(estimator, bundle.train, bundle.pu_val, bundle.clean_val, bundle.test)
    payload = result.manifest
    candidates = payload["candidate_runs"]
    if (
        payload["failures"]
        or set(result.test_metrics) != {p.name for p in protocols}
        or len(candidates) != 1
    ):
        raise ValueError("end-to-end requires one successful fit and both selection tracks")

    actual_audit = audit.result() | {"optimized_heads": weights.result()}
    checkpoints = candidates[0]["epoch_checkpoints"]
    observed = Counter(cp["epoch_position"] for cp in checkpoints)
    if (
        not observed
        or set(observed) != set(range(1, len(observed) + 1))
        or set(observed.values()) != {components}
        or len(observed) > capacity
        or (identity["method"] != "split_pu" and len(observed) != capacity)
    ):
        raise ValueError("checkpoint coverage differs from the locked run budget")
    if {r: payload["generation"][r]["label_view_sha256"] for r in ("train", "pu_val")} != identity[
        "label_hashes"
    ]:
        raise ValueError("runner PU label view differs from the end-to-end request")
    selection_priors = [
        (row["protocol"], row["target"], row["value"])
        for row in payload["research_settings"]["prior"]
        if row["consumer"] == "pa_risk" and row["partition"] == "pu_val"
    ]
    if selection_priors != [(pa.name, "population", identity["class_prior_population"])]:
        raise ValueError("PA selection used the wrong population prior")

    prediction_hashes = _replay_selected(result, bundle.test)
    for checkpoint in [*checkpoints, *(s["checkpoint"] for s in payload["selection"].values())]:
        if checkpoint["path"] is not None:
            checkpoint["path"] = (
                Path(checkpoint["path"]).resolve().relative_to(output.resolve()).as_posix()
            )
    env = runtime_environment()
    payload["resources"]["peak_checkpoint_payload_bytes"] = trainer.checkpoint_peak_bytes
    payload.update(
        execution_mode="survey_end_to_end",
        end_to_end=identity,
        encoder_audit=actual_audit,
        environment=env,
        formal_eligible=False,
        checkpoint_replay_verified=True,
        checkpoint_prediction_sha256=prediction_hashes,
        training_path="native_cnn",
    )
    write_json(output / "manifest.json", payload)
    write_json(
        output / ACCEPTED_NAME,
        {
            "schema_version": 1,
            "request": identity,
            "metrics": result.test_metrics,
            "environment": env,
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if cuda else 0,
            "peak_rss_bytes": int(process_lifetime_peak_rss_bytes() or 0),
            "peak_checkpoint_payload_bytes": trainer.checkpoint_peak_bytes,
            "manifest_sha256": file_hash(output / "manifest.json"),
            "epochs_sha256": file_hash(output / "epochs.log"),
        },
    )
    return validate_delivery(output)


def _replay_selected(result, test):
    """Replay each selected checkpoint against exactly its validation threshold."""
    prediction_hashes = {}
    for name, selection in result.manifest["selection"].items():
        selected = result.selected_models[name]
        replay = load_selected_checkpoint(selection, selected.model_)
        pred = replay.predict(test.X)
        if not np.array_equal(pred, selected.predict(test.X)):
            raise ValueError(f"{name} checkpoint replay changed binary predictions")
        prediction_hashes[name] = array_hash(pred)
        metrics = {
            "accuracy": float(np.mean(pred == test.labels)),
            "auc": _auc(replay, test)[0],
            **_binary_test_metrics(test.labels, pred),
        }
        for metric in METRICS:
            expected, actual = result.test_metrics[name][metric], metrics[metric]
            if expected is None and actual is None:
                continue
            if (
                expected is None
                or actual is None
                or not np.isclose(expected, actual, rtol=0, atol=1e-10)
            ):
                raise ValueError(f"{name} checkpoint replay differs at {metric}")
    return prediction_hashes
