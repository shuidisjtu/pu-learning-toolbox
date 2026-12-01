"""Accept and read a single, portable End-to-end delivery."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

from ..utils.serialization import file_hash
from ._end_to_end_recipe import DATASETS, EXPERIMENT_PATH, METHODS

ACCEPTED_NAME = "end_to_end.accepted.json"
METRICS = ("accuracy", "auc", "f1", "precision", "recall")


def _digest(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _validated_metrics(scores):
    for metric in METRICS:
        value = scores[metric]
        if (
            value is None
            and metric != "accuracy"
            and scores.get(f"{metric}_unavailable_reason")
            and isinstance(scores[f"{metric}_unavailable_reason"], str)
        ):
            continue
        if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid test metric: {metric}")


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path.name}")
    return value


def validate_delivery(directory):
    """Check only the request, model evidence and results in this run directory."""
    root = Path(directory).resolve()
    try:
        for name in (ACCEPTED_NAME, "manifest.json", "request.json", "epochs.log"):
            member = root / name
            if not member.is_file() or member.is_symlink():
                raise ValueError(f"missing local delivery file: {name}")
        receipt = _read_json(root / ACCEPTED_NAME)
        manifest_path = root / "manifest.json"
        if receipt.get("schema_version") != 1 or receipt.get("manifest_sha256") != file_hash(
            manifest_path
        ):
            raise ValueError("end-to-end completion record does not match its manifest")
        if receipt.get("epochs_sha256") != file_hash(root / "epochs.log"):
            raise ValueError("end-to-end epoch log digest mismatch")
        manifest = _read_json(manifest_path)
        request = receipt["request"]
        if (
            request != manifest.get("end_to_end")
            or request != _read_json(root / "request.json")
            or request["experiment_path"] != EXPERIMENT_PATH
            or request["mechanism"] != "scar"
            or request["mode"] not in ("full", "probe")
            or request["method"] not in METHODS
            or request["dataset"] not in DATASETS
            or not _digest(request["protocol_sha256"])
            or not _digest(request["split_sha256"])
            or manifest.get("training_path") != "native_cnn"
            or manifest.get("execution_mode") != "survey_end_to_end"
            or manifest.get("failures") != []
            or manifest.get("checkpoint_replay_verified") is not True
            or receipt["environment"] != manifest.get("environment")
        ):
            raise ValueError("not a validated end-to-end run")
        if (request["seed"], request["dataset"]) != (
            manifest["seed"],
            manifest["split_ref"]["dataset"],
        ):
            raise ValueError("end-to-end split identity differs from the request")
        if request["split_sha256"] != manifest["split_ref"]["indices_sha256"]:
            raise ValueError("end-to-end split digest differs from the request")
        if request["mode"] == "full" and request["code_identity"]["code_commit_dirty"] is not False:
            raise ValueError("full-budget run lacks clean source evidence")
        (candidate,) = manifest["candidate_runs"]
        if (candidate["status"], candidate["attempts"], candidate["seed"]) != (
            "succeeded",
            1,
            request["seed"],
        ):
            raise ValueError("end-to-end candidate does not match the request")
        audit = manifest["encoder_audit"]
        networks = audit["optimized_heads"]
        if (
            not audit["changed_networks"]
            or not isinstance(networks, list)
            or not networks
            or not all(
                row["head_updated"] is True and row["encoder_updated"] is True for row in networks
            )
        ):
            raise ValueError("missing joint encoder and head update evidence")
        pa = "PA+clean-support" if request["method"] == "self_pu_full_meta" else "PA"
        names = {pa, "OA"}
        metrics, selections, predictions = (
            receipt["metrics"],
            manifest["selection"],
            manifest["checkpoint_prediction_sha256"],
        )
        if (
            metrics != manifest.get("test_results")
            or any(set(values) != names for values in (metrics, selections, predictions))
            or not all(_digest(value) for value in predictions.values())
        ):
            raise ValueError("missing or inconsistent independent selection results")
        seen = {}
        for name in names:
            _validated_metrics(metrics[name])
            selection = selections[name]
            checkpoint = selection["checkpoint"]
            if (
                selection["candidate_index"] != candidate["candidate_index"]
                or selection["epoch"] != checkpoint["epoch_position"]
                or checkpoint not in candidate["epoch_checkpoints"]
            ):
                raise ValueError(f"{name} selection disagrees with its training trajectory")
            path = root / checkpoint["path"]
            if (
                Path(checkpoint["path"]).is_absolute()
                or not path.resolve().is_relative_to(root)
                or checkpoint.get("reclaimed") is not False
                or checkpoint.get("persistent") is not True
            ):
                raise ValueError(f"{name} selected checkpoint is not part of this delivery")
            if path not in seen:
                seen[path] = file_hash(path)
            if seen[path] != checkpoint["sha256"]:
                raise ValueError(f"{name} selected checkpoint digest mismatch")
        return receipt
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f"cannot accept end-to-end delivery {root}: {error}") from error
