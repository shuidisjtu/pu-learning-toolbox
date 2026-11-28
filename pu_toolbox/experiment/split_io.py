"""Load user-prepared survey splits and resolve their identity references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pu_toolbox.core.training_views import ROLES
from pu_toolbox.experiment.bundle import (
    DatasetBundle,
    DatasetPart,
    split_indices_digest,
    validate_bundle,
)


def load_split_parts(data_dir: Path) -> tuple[DatasetPart, ...]:
    """Load the four clean partitions and validate the four-way contract."""
    base = Path(data_dir)
    missing = [name for name in ROLES if not (base / f"{name}.npz").is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing split files in {base}: {', '.join(missing)}. "
            "Provide user-prepared train/pu_val/clean_val/test partitions (protocol §2.4 (二)3)."
        )
    parts = []
    for name in ROLES:
        with np.load(base / f"{name}.npz") as archive:
            parts.append(
                DatasetPart(
                    X=archive["X"],
                    labels=archive["y"],
                    view="clean",
                    indices=archive["indices"],
                    for_selection=(name != "test"),
                )
            )
    result = tuple(parts)
    validate_bundle(DatasetBundle(*result))
    return result


def resolve_split_ref(data_dir: Path, explicit: str | None) -> dict[str, Any]:
    """Reference the split a run used (protocol §2.4 item 11).

    An explicit ``--split-ref`` wins.  Otherwise the split directory's own
    ``split_manifest.json`` — which holds the per-role sample ids and their
    digest — is referenced by path, role sizes and index digest, so a run
    manifest says which split it used without inlining thousands of ids
    beside every run.

    The frozen split key ``class_prior`` is retained because §3.1 defines pi as data-generation
    metadata that only the split artifact can record: PA's selection criterion is
    weighted by it, so without this the runner would have no prior to select
    with.  The addition is inert for split identity — nothing decides which split
    ran by reading ``split_ref``.
    """
    if explicit is not None:
        reference = json.loads(Path(explicit).read_text(encoding="utf-8"))
        is_support = reference.get("schema_version") == "independent-clean-support-v1"
        actual = split_indices_digest(
            data_dir, declared=reference.get("indices_sha256"), include_support=is_support
        )
        if not is_support:
            reference["indices_sha256"] = actual
        return reference
    manifest_path = Path(data_dir) / "split_manifest.json"
    if not manifest_path.is_file():
        return {"indices_sha256": split_indices_digest(data_dir)}
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "manifest_path": str(manifest_path.resolve()),
        "dataset": split_manifest.get("dataset"),
        "seed": split_manifest.get("seed"),
        "role_sizes": split_manifest.get("role_sizes"),
        "indices_sha256": split_indices_digest(
            data_dir, declared=split_manifest.get("indices_sha256")
        ),
        "class_prior": split_manifest.get("class_prior"),
    }
