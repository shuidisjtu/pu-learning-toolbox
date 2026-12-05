"""Train one joint ResNet-18 and PU classifier on prepared Survey inputs."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from pu_toolbox.core.training_views import ROLES
from pu_toolbox.experiment._end_to_end_recipe import (
    DATASETS,
    EXPERIMENT_PATH,
    METHODS,
    build_model,
    training_prior,
)
from pu_toolbox.experiment._end_to_end_training import run_joint_training
from pu_toolbox.experiment.batch_evidence import code_identity, dependency_lock
from pu_toolbox.experiment.bundle import DatasetBundle, role_indices_digest
from pu_toolbox.experiment.method_ledger import load_ledger
from pu_toolbox.experiment.split_io import load_split_parts, resolve_split_ref
from pu_toolbox.experiment.strategies import SCARGenerator
from pu_toolbox.experiment.support_data import load_support_dataset
from pu_toolbox.experiment.survey_execution import prepare_image_bundle, prepare_image_support
from pu_toolbox.experiment.survey_profile_identity import (
    profile_training_view_request,
    require_four_role_profile,
)
from pu_toolbox.experiment.survey_protocol import CURRENT_PROTOCOL_PATH, digest, load_protocol
from pu_toolbox.experiment.training_views import resolve_training_view
from pu_toolbox.registry import get_algorithm
from pu_toolbox.utils.serialization import file_hash


def _load_survey_split(dataset, seed, split_root, support_root, *, probe):
    folder = split_root / f"split_{seed}"
    ref = resolve_split_ref(folder, None)
    if ref.get("dataset") != dataset or ref.get("seed") != seed:
        raise ValueError("wrong source split seed or dataset")
    base = DatasetBundle(*load_split_parts(folder))
    for role in ("train", "pu_val", "clean_val", "test"):
        part = getattr(base, role)
        if len(part.labels) != len(part.X) or len(part.indices) != len(part.X):
            raise ValueError(f"invalid source {role} geometry")
        if ref["role_sizes"][role] != len(part.X):
            raise ValueError(f"invalid source {role} size receipt")
    source_paths = [folder / f"{role}.npz" for role in ("train", "pu_val", "clean_val", "test")]
    source_files = {p.name: file_hash(p) for p in (*source_paths, folder / "split_manifest.json")}
    support = product = None
    if support_root is not None:
        sdir = support_root / f"split_{seed}"
        bundle, support, product = load_support_dataset(sdir)
        if len(support.X) != 500 or product.get("dataset") != dataset:
            raise ValueError("unexpected full-meta support data or label budget")
        if product["support_adapter_options"]["preparation_seed"] != seed:
            raise ValueError("clean-support seed differs from source split seed")
        for role in ("pu_val", "clean_val", "test"):
            left, right = getattr(base, role), getattr(bundle, role)
            for name in ("indices", "labels", "X"):
                if not np.array_equal(getattr(left, name), getattr(right, name)):
                    raise ValueError(f"clean-support product used a different {role}")
        order = np.argsort(base.train.indices)
        sorted_ids = base.train.indices[order]
        for part in (bundle.train, support):
            offsets = np.searchsorted(sorted_ids, part.indices)
            if np.any(offsets >= len(order)):
                raise ValueError("support product does not use original train indices")
            positions = order[offsets]
            if not np.array_equal(base.train.indices[positions], part.indices):
                raise ValueError("support product does not use original train indices")
            if not (
                np.array_equal(base.train.labels[positions], part.labels)
                and np.array_equal(base.train.X[positions], part.X)
            ):
                raise ValueError("support product does not match original train data")
        if len(bundle.train.X) + len(support.X) != len(base.train.X):
            raise ValueError("support product does not partition the original train split")
        del base
    else:
        bundle = base
    if probe:
        # Deterministic tiny validation run from these inputs, never a grid result.
        def subset(part, limit):
            positions = np.sort(
                np.concatenate([np.flatnonzero(part.labels == value)[:limit] for value in (0, 1)])
            )
            return replace(
                part,
                X=part.X[positions],
                labels=part.labels[positions],
                indices=part.indices[positions],
            )

        bundle = DatasetBundle(
            subset(bundle.train, 40),
            subset(bundle.pu_val, 20),
            subset(bundle.clean_val, 20),
            subset(bundle.test, 20),
        )
        if product is not None:
            options = product["support_adapter_options"] | {
                "original_train_count": len(bundle.train.X) + len(support.X),
            }
            product = product | {"support_adapter_options": options}
    return bundle, ref, support, product, source_files


def run_survey_end_to_end(
    dataset,
    method,
    *,
    seed,
    c,
    split_root,
    output_dir,
    support_root=None,
    device="cuda",
    probe=False,
):
    """Execute one end-to-end unit without any fixed-feature training or result inputs."""
    import torch

    protocol = load_protocol(CURRENT_PROTOCOL_PATH)
    scar_grid = {float(token) for token in protocol["c_tokens"]["scar"]}
    if dataset not in DATASETS or method not in METHODS:
        raise ValueError("end-to-end requires a supported Survey image dataset and method")
    if type(seed) is not int or seed not in protocol["seeds"] or c not in scar_grid:
        raise ValueError("seed and c must belong to the Survey SCAR grid")
    if (support_root is not None) != (method == "self_pu_full_meta"):
        raise ValueError("an audited clean-support product is required only for Self-PU full-meta")
    require_four_role_profile(protocol, method, clean_support=support_root is not None)
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unavailable end-to-end device: {device!r}")
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"end-to-end output already exists: {output}")
    code = code_identity()
    if not probe and (not code["code_commit"] or code["code_commit_dirty"] is not False):
        raise ValueError("full-budget end-to-end execution requires a clean committed checkout")

    bundle, split_ref, support, product, files = _load_survey_split(
        dataset,
        seed,
        Path(split_root),
        None if support_root is None else Path(support_root),
        probe=probe,
    )
    population = float(split_ref["class_prior"]["population"])
    if not 0 < population < 1:
        raise ValueError("split population prior must be in (0, 1)")
    if dataset == "adni":
        split_ref.update(source_family="2D MRI substitute", subject_isolation="not_checkable")
    split_hash = role_indices_digest({role: getattr(bundle, role).indices for role in ROLES})
    split_ref = {
        **split_ref,
        "source_indices_sha256": split_ref["indices_sha256"],
        "indices_sha256": split_hash,
    }
    bundle, encoder, image_info, preprocessing = prepare_image_bundle(
        bundle, protocol, seed, dataset=dataset, with_preprocessing=True
    )
    if support is not None:
        support = prepare_image_support(
            support, training_path="native_cnn", preprocessing=preprocessing
        )
    profile = protocol["method_profiles"][method]
    algorithm = profile["algorithm"]
    view = resolve_training_view(
        load_ledger(),
        algorithm,
        profile_training_view_request(protocol, method, None),
        is_oracle=False,
        estimator_class=get_algorithm(algorithm),
    )
    generator = SCARGenerator()
    observed = {
        role: generator.generate(getattr(bundle, role).X, getattr(bundle, role).labels, c, seed)
        for role in ("train", "pu_val")
    }
    prior = training_prior(algorithm, population, observed["train"][0], view)
    estimator, parameters = build_model(
        method,
        protocol,
        encoder,
        prior,
        seed=seed,
        device=device,
        probe=probe,
    )
    candidates = protocol["candidate_pool"]
    if candidates != [{}]:
        raise ValueError("the baseline expects one default candidate")
    identity = {
        "experiment_path": EXPERIMENT_PATH,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": digest(protocol),
        "dataset": dataset,
        "method": method,
        "algorithm": algorithm,
        "seed": seed,
        "mode": "probe" if probe else "full",
        "c": float(c),
        "mechanism": "scar",
        "device": device,
        "source_files": files,
        "split_sha256": split_hash,
        "code_identity": code,
        "dependency_lock": dependency_lock(),
        "support_receipt": None if product is None else product["receipt_sha256"],
        "label_hashes": {role: meta["label_view_sha256"] for role, (_, meta) in observed.items()},
        "sampling": "os",
        "risk_view": view,
        "class_prior_population": population,
        "class_prior_training": prior,
        "class_prior_source": "split_manifest.json class_prior.population",
        "encoder": image_info,
        "parameters": parameters,
        "candidate_pool": candidates,
        "recipe_variant": "author_staged_histogram" if algorithm == "dist_pu" else "native_cnn",
    }
    staged_budget = None if probe else protocol["budgets"][profile["budget"]].get("staged_budget")
    return run_joint_training(
        output,
        bundle,
        encoder,
        estimator,
        identity,
        generator,
        split_ref,
        support,
        None if product is None else product["support_adapter_options"],
        staged_budget,
    )
