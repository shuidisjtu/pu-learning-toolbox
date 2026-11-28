"""Compare validated arm receipts before publishing a completed pair."""

import json

from pu_toolbox.utils.serialization import file_hash, strict_canonical_hash

ARMS = ("frozen", "trainable")
METRICS = ("accuracy", "auc", "f1", "precision", "recall")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_pair(expected, directory):
    """Check completed arm identities before computing trainable minus frozen."""
    receipts = {}
    settings = set()
    for arm in ARMS:
        arm_dir = directory / arm
        receipt = _read_json(arm_dir / "accepted.json")
        manifest_path = arm_dir / "manifest.json"
        if file_hash(manifest_path) != receipt["manifest_sha256"]:
            raise ValueError(f"{arm} manifest digest mismatch")
        manifest = _read_json(manifest_path)
        identity = manifest["paired_study"]
        if (
            any(
                receipt.get(key) != value or identity.get(key) != value
                for key, value in expected.items()
            )
            or receipt["arm"] != arm
            or manifest["paired_arm"] != arm
            or receipt["pair_identity"] != strict_canonical_hash(identity)
            or not identity.get("initial_optimized_weights")
            or manifest["checkpoint_replay_verified"] is not True
        ):
            raise ValueError(f"{arm} receipt has the wrong run identity or lacks an audit")
        environment = receipt.get("environment")
        if (
            not isinstance(environment, dict)
            or environment != manifest.get("environment")
            or strict_canonical_hash(environment) != receipt.get("environment_identity")
        ):
            raise ValueError(f"{arm} environment identity does not match its manifest")
        if receipt["metrics"] != manifest.get("test_results"):
            raise ValueError(f"{arm} metrics do not match its accepted manifest")
        if set(manifest.get("checkpoint_prediction_sha256", {})) != set(receipt["metrics"]):
            raise ValueError(f"{arm} does not record predictions for every selection protocol")
        settings.add(identity["aggregation_settings_sha256"])
        receipts[arm] = receipt
    frozen, trainable = (receipts[arm] for arm in ARMS)
    if frozen["pair_identity"] != trainable["pair_identity"]:
        raise ValueError("arms differ in scientific identity, including initial weights")
    pa = "PA+clean-support" if expected["method"] == "self_pu_full_meta" else "PA"
    if any(set(receipt["metrics"]) != {pa, "OA"} for receipt in receipts.values()):
        raise ValueError("both arms require independent validation-selection results")
    differences = {}
    for name in (pa, "OA"):
        differences[name] = {}
        for metric in METRICS:
            left, right = (receipts[arm]["metrics"][name][metric] for arm in ARMS)
            differences[name][metric] = None if left is None or right is None else right - left
    if frozen["environment_identity"] != trainable["environment_identity"] or len(settings) != 1:
        raise ValueError("paired arms must share environment and aggregation settings")
    return {
        **expected,
        "environment_identity": frozen["environment_identity"],
        "aggregation_settings_sha256": settings.pop(),
        "pair_identity": frozen["pair_identity"],
        "arms": {arm: receipts[arm]["metrics"] for arm in ARMS},
        "trainable_minus_frozen": differences,
    }
