"""Execute and accept one already prepared arm using the four-role runner."""

import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pu_toolbox.experiment._paired_image_audit import EncoderAudit
from pu_toolbox.experiment.checkpoints import EpochCheckpointTrainer, load_selected_checkpoint
from pu_toolbox.experiment.resources import process_lifetime_peak_rss_bytes, runtime_environment
from pu_toolbox.experiment.runner import ExperimentRunner, _binary_test_metrics
from pu_toolbox.experiment.strategies import ProtocolOA, ProtocolPA, ProtocolPACleanSupport
from pu_toolbox.experiment.support_checkpoints import SelfPUCleanSupportCheckpointTrainer
from pu_toolbox.experiment.survey_staged_budget import verify_trajectory
from pu_toolbox.prior._evidence import risk_pool_target
from pu_toolbox.utils.serialization import array_hash, file_hash, strict_canonical_hash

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
            raise ValueError("estimator consumed an undeclared prior in the paired run")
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
        raise ValueError("checkpoint exceeds paired per-component byte cap")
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


def run_arm(
    args,
    *,
    bundle,
    encoder,
    estimator,
    identity,
    generator,
    split_ref,
    prepared_support,
    support_options,
    candidate_pool,
    budget,
    component_limit,
    initialization_audit,
    dirty=False,
    started=None,
    on_epoch=None,
    custom_dataset=False,
):
    import torch

    if started is None:
        started = time.monotonic()
    identity = dict(identity)
    algorithm = "self_pu" if args.method == "self_pu_full_meta" else args.method
    population = identity["class_prior_population"]
    view = identity["risk_view"]
    params = identity["parameters"]
    audit = EncoderAudit(encoder, args.arm, on_epoch=on_epoch)
    capacity_epochs = int(getattr(estimator, "checkpoint_epoch_count", params.get("max_epochs", 0)))
    if capacity_epochs <= 0:
        raise ValueError("paired recipe did not declare an epoch bound")
    components = len(getattr(estimator, "epoch_components", ("model",)))
    required = capacity_epochs * components * component_limit + 2 * 1024**3
    if shutil.disk_usage(args.output).free < required:
        raise OSError(f"insufficient checkpoint storage: need {required} bytes")
    protocols = [ProtocolPA(), ProtocolOA()]
    if prepared_support is None:
        trainer = AuditedCheckpointTrainer(audit, budget, capacity_epochs)
    else:
        trainer = AuditedSupportTrainer(prepared_support, **support_options)
        trainer.audit = audit
        protocols = [ProtocolPACleanSupport(), ProtocolOA()]
    trainer.component_limit = component_limit
    if identity["selection_names"] != [protocol.name for protocol in protocols]:
        raise ValueError("paired selection protocols do not match the request")
    write_json(args.output / "request.json", identity | {"arm": args.arm, "dirty": dirty})
    runner = ExperimentRunner(
        seed=args.seed,
        generator=generator,
        protocols=protocols,
        manifest_path=str(args.output / "manifest.json"),
        # PA reads the population prior from split_ref; the estimator is bound to its risk pool.
        config={
            "c": identity["c"],
            "candidates": candidate_pool,
            "os_or_ts": view,
            "trainer": trainer,
            "training_path": "native_cnn",
            "image_manifest": identity["encoder"],
            "split_ref": split_ref,
            **({"paired_custom_dataset": True} if custom_dataset else {}),
            "candidate_max_attempts": 1,
            "checkpoint_bytes_per_component": component_limit,
            "reclaim_unselected_checkpoints": True,
            **({"architecture": "cnn"} if algorithm != "self_pu" else {}),
        },
    )
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trainer.observe_initialization = initialization_audit.track
    result = runner.fit(estimator, bundle.train, bundle.pu_val, bundle.clean_val, bundle.test)
    payload = result.manifest
    candidates = payload["candidate_runs"]
    expected = {p.name for p in protocols}
    if payload["failures"] or set(result.test_metrics) != expected or len(candidates) != 1:
        raise ValueError("one successful fit and both declared PA/OA tracks are required")
    actual_audit = audit.result()
    initialized_heads = initialization_audit.result()
    actual_audit["optimized_heads"] = initialized_heads
    identity["initial_optimized_weights"] = [row["initial"] for row in initialized_heads]
    checkpoints = candidates[0]["epoch_checkpoints"]
    observed_components = Counter(cp["epoch_position"] for cp in checkpoints)
    if (
        not observed_components
        or set(observed_components.values()) != {components}
        or len(observed_components) > capacity_epochs
        or (args.method != "split_pu" and len(observed_components) != capacity_epochs)
    ):
        raise ValueError("checkpoint coverage differs from the locked run budget")
    if [payload["generation"][role]["label_view_sha256"] for role in ("train", "pu_val")] != (
        identity["label_hashes"]
    ):
        raise ValueError("runner PU label view differs from the paired request")
    selection_priors = [
        (row["protocol"], row["target"], row["value"])
        for row in payload["research_settings"]["prior"]
        if row["consumer"] == "pa_risk" and row["partition"] == "pu_val"
    ]
    if selection_priors != [(protocols[0].name, "population", population)]:
        raise ValueError("PA selection used the wrong population prior")
    selected = {}
    prediction_hashes = {}
    for name, selection in payload["selection"].items():
        ck = selection["checkpoint"]
        template = result.selected_models[name].model_
        replay = load_selected_checkpoint(selection, template)
        pred = replay.predict(bundle.test.X)
        if not np.array_equal(pred, result.selected_models[name].predict(bundle.test.X)):
            raise ValueError(f"{name} checkpoint replay changed binary predictions")
        prediction_hashes[name] = array_hash(pred)
        scores = replay.decision_function(bundle.test.X)
        replay_metrics = {
            "accuracy": float(np.mean(pred == bundle.test.labels)),
            "auc": float(roc_auc_score(bundle.test.labels, scores)),
            **_binary_test_metrics(bundle.test.labels, pred),
        }
        for metric in ("accuracy", "auc", "f1", "precision", "recall"):
            expected_value = result.test_metrics[name][metric]
            actual = replay_metrics[metric]
            if not (
                (actual is None and expected_value is None)
                or (
                    actual is not None
                    and expected_value is not None
                    and np.isclose(actual, expected_value, rtol=0, atol=1e-10)
                )
            ):
                raise ValueError(f"{name} checkpoint replay differs at {metric}")
        selected[ck["path"]] = ck["sha256"]
    env = runtime_environment()
    payload["resources"]["peak_checkpoint_payload_bytes"] = trainer.checkpoint_peak_bytes
    payload.update(
        paired_study=identity,
        encoder_audit=actual_audit,
        paired_arm=args.arm,
        environment=env,
        formal_eligible=False,
        checkpoint_replay_verified=True,
        checkpoint_prediction_sha256=prediction_hashes,
        training_path="native_cnn",
    )
    write_json(args.output / "manifest.json", payload)
    write_json(
        args.output / "accepted.json",
        {
            "schema_version": 1,
            "study": identity["study"],
            "dataset": args.dataset,
            "method": args.method,
            "seed": args.seed,
            "arm": args.arm,
            "mode": identity["mode"],
            "c": identity["c"],
            "source_commit": identity["source_commit"],
            "pair_identity": strict_canonical_hash(identity),
            "metrics": result.test_metrics,
            "environment": env,
            "environment_identity": strict_canonical_hash(env),
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())
            if args.device == "cuda"
            else 0,
            "peak_rss_bytes": int(process_lifetime_peak_rss_bytes() or 0),
            "peak_checkpoint_payload_bytes": trainer.checkpoint_peak_bytes,
            "manifest_sha256": file_hash(args.output / "manifest.json"),
            "checkpoints": [{"path": p, "sha256": sha} for p, sha in selected.items()],
        },
    )
