"""Run one matched frozen-versus-trainable image experiment from prepared inputs."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pu_toolbox.core.training_views import ROLES
from pu_toolbox.experiment._paired_image_audit import OptimizedWeightsAudit
from pu_toolbox.experiment._paired_image_receipts import ARMS, compare_pair
from pu_toolbox.experiment._paired_image_recipe import METHODS, build_model, training_prior
from pu_toolbox.experiment._paired_image_run import COMPONENT_LIMIT, run_arm, write_json
from pu_toolbox.experiment.bundle import (
    DatasetBundle,
    DatasetPart,
    role_indices_digest,
    validate_bundle,
)
from pu_toolbox.experiment.datasets import survey_dataset_catalog
from pu_toolbox.experiment.feature_adapter import encoder_state_sha256
from pu_toolbox.experiment.method_ledger import load_ledger
from pu_toolbox.experiment.strategies import SCARGenerator
from pu_toolbox.experiment.survey_profile_identity import profile_training_view_request
from pu_toolbox.experiment.survey_protocol import PROTOCOL_PATH, load_protocol
from pu_toolbox.experiment.training_views import resolve_training_view
from pu_toolbox.registry import get_algorithm, get_metadata
from pu_toolbox.utils.serialization import (
    array_hash,
    file_hash,
    json_scalars,
    strict_canonical_hash,
)


@dataclass(frozen=True)
class PairedImageContext:
    """Source and train-only preprocessing identity for an already prepared image bundle.

    ``class_mapping`` gives positive and negative raw class names for custom data.
    ``preprocessing`` identifies the applied transformation; ``source`` identifies the
    dataset revision across seeds. The role IDs supply the per-seed split identity.
    """

    dataset_id: str
    source: str
    image_shape: tuple[int, int, int]
    encoder_output_width: int
    preprocessing: dict[str, Any]
    population_prior: float
    prior_source: str
    class_mapping: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    split_feature_layer: str | None = None


@dataclass(frozen=True)
class PairedCleanSupport:
    """Custom support drawn without replacement from the ordered original train pool.

    Provide prepared images, clean non-selection labels, and the original ordered
    train indices so the draw can be checked independently of the supplied support.
    """

    part: DatasetPart
    original_train_indices: np.ndarray
    source: str
    prior_estimation_indices: tuple[int | str, ...] = ()
    group_policy: str = "not_applicable"
    role_groups: dict | None = None


@dataclass(frozen=True)
class _SurveyEvidence:
    study: str
    split_ref: dict
    source_files: dict
    support: DatasetPart | None
    support_product: dict | None
    source_commit: str | None
    dirty: bool = False


def _validate_part(part, shape, role):
    features = np.asarray(part.X)
    labels = np.asarray(part.labels)
    indices = np.asarray(part.indices)
    if (
        features.ndim != 4
        or features.shape[1:] != shape
        or len(features) == 0
        or labels.shape != (len(features),)
        or indices.shape != (len(features),)
    ):
        raise ValueError(f"{role} must contain aligned NCHW images, labels and indices")
    if features.dtype.kind not in "uif" or not np.isfinite(features).all():
        raise ValueError(f"{role} images must be finite real values")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError(f"{role} must contain both clean binary classes")
    ids = json_scalars(indices, name=f"{role} indices")
    if any(type(i) not in (int, str) or i == "" for i in ids):
        raise ValueError(f"{role} indices must be integer or non-empty string sample IDs")
    return ids


def _custom_support(clean_support, context, bundle, indices, seed):
    part = clean_support.part
    support_ids = _validate_part(part, context.image_shape, "clean_support")
    if part.view != "clean" or part.for_selection is not False:
        raise ValueError("clean_support must use clean labels and not be a selection role")
    if not isinstance(clean_support.source, str) or not clean_support.source.strip():
        raise ValueError("clean_support source is required")
    source_ids = json_scalars(
        np.asarray(clean_support.original_train_indices), name="original train indices"
    )
    prior_ids = json_scalars(
        np.asarray(clean_support.prior_estimation_indices), name="prior estimation indices"
    )
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("original train indices must be unique")
    all_ids = [*support_ids, *prior_ids, *(i for ids in indices.values() for i in ids)]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError(
            "clean_support, prior estimation and four experiment roles must be disjoint"
        )
    if set(source_ids) != set(support_ids) | set(indices["train"]):
        raise ValueError(
            "support and remaining train must exactly partition the original train pool"
        )
    positions = np.random.RandomState(seed).choice(len(source_ids), len(support_ids), replace=False)
    used = {source_ids[i] for i in positions}
    if set(support_ids) != used:
        raise ValueError("support does not match the fixed-seed uniform draw from original train")
    receipt = {
        "original_train_indices": source_ids,
        "remaining_train_indices": indices["train"],
        "support_indices": support_ids,
        "support_labels_sha256": array_hash(np.asarray(part.labels)),
        "support_images_sha256": array_hash(np.asarray(part.X)),
        "seed": seed,
        "source": clean_support.source,
        "group_policy": clean_support.group_policy,
        "role_groups": clean_support.role_groups,
        "prior_estimation_indices": prior_ids,
        "class_mapping": context.class_mapping,
        "budget": len(support_ids),
        "train_positive": int(np.sum(np.asarray(bundle.train.labels) == 1)),
        "support_positive": int(np.sum(np.asarray(part.labels) == 1)),
    }
    options = {
        "dataset": context.dataset_id,
        "source": clean_support.source,
        "prior_estimation_indices": prior_ids,
        "original_train_count": len(source_ids),
        "support_removed_from_train": True,
        "group_policy": clean_support.group_policy,
        "role_groups": clean_support.role_groups,
        "preparation_seed": seed,
        "sampling_rule": "uniform_without_replacement_from_original_train",
        "custom_class_mapping": context.class_mapping,
    }
    return part, options, receipt


def _make_template(encoder_factory, context, train, seed):
    import torch
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        template = encoder_factory()
        if not isinstance(template, nn.Module) or not any(
            isinstance(module, nn.Conv2d) for module in template.modules()
        ):
            raise ValueError("encoder_factory must produce a copyable CNN with an auditable Conv2d")
        try:
            check = deepcopy(template).cpu().eval()
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("paired CNN template must be independently copyable") from exc
        if context.split_feature_layer is not None:
            try:
                check.get_submodule(context.split_feature_layer)
            except AttributeError as exc:
                raise ValueError("split_feature_layer does not identify an encoder module") from exc
        with torch.no_grad():
            sample = torch.as_tensor(np.asarray(train[:2]), dtype=torch.float32)
            values = check(sample)
        expected = (len(sample), context.encoder_output_width)
        if (
            not isinstance(values, torch.Tensor)
            or values.shape != expected
            or not (torch.isfinite(values).all())
        ):
            raise ValueError(
                f"paired CNN must return finite encoder features with shape {expected}"
            )
    return template


def run_paired_image_experiment(
    prepared_bundle: DatasetBundle,
    *,
    profile: str,
    encoder_factory: Callable,
    dataset_context: PairedImageContext,
    seed: int,
    c: float,
    output_dir: str | Path,
    clean_support: PairedCleanSupport | None = None,
    device: str = "cpu",
    probe: bool = False,
) -> dict:
    """Fit two independent arms, returning PA/OA metrics and the final pair path.

    Custom callers prepare four clean roles beforehand; only full-meta uses an
    independent clean-support input, with all preprocessing fitted on remaining train.
    ``probe`` shortens training budgets and does not implicitly subset caller data.
    A failed run never writes ``pair.json``; retry into a new output directory.
    """
    return _run_pair(
        prepared_bundle,
        profile=profile,
        encoder_factory=encoder_factory,
        dataset_context=dataset_context,
        seed=seed,
        c=c,
        output_dir=output_dir,
        clean_support=clean_support,
        device=device,
        probe=probe,
    )


def _prepare_pair(
    bundle,
    *,
    profile,
    encoder_factory,
    dataset_context,
    seed,
    c,
    output_dir,
    clean_support=None,
    device="cpu",
    probe=False,
    survey=None,
):
    import torch

    context = dataset_context
    directory = Path(output_dir)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"paired output already exists: {directory}")
    if profile not in METHODS:
        raise ValueError(f"unknown paired image profile: {profile!r}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a non-negative 32-bit integer")
    if isinstance(c, bool) or not 0 < c <= 1:
        raise ValueError("c must belong to (0, 1]")
    c = float(c)
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unavailable paired image device: {device!r}")
    if not isinstance(context, PairedImageContext):
        raise TypeError("dataset_context must be a PairedImageContext")
    if any(
        not isinstance(v, str) or not v.strip()
        for v in (
            context.dataset_id,
            context.source,
            context.prior_source,
        )
    ):
        raise ValueError("dataset ID, split source and prior source must be recorded")
    if isinstance(context.population_prior, bool) or not 0 < context.population_prior < 1:
        raise ValueError("population prior must belong to (0, 1)")
    if len(context.image_shape) != 3 or any(
        type(d) is not int or d <= 0 for d in context.image_shape
    ):
        raise ValueError("image_shape must be a positive (C, H, W) tuple")
    if type(context.encoder_output_width) is not int or context.encoder_output_width <= 0:
        raise ValueError("encoder_output_width must be positive")
    if not isinstance(context.preprocessing, dict) or not context.preprocessing:
        raise ValueError("explicit train-only preprocessing identity is required")
    if survey is None:
        if context.dataset_id in survey_dataset_catalog():
            raise ValueError("use the built-in adapter for frozen Survey datasets")
        mapping = context.class_mapping
        if (
            not isinstance(mapping, tuple)
            or len(mapping) != 2
            or any(not isinstance(group, tuple) or not group for group in mapping)
            or any(not isinstance(v, str) or not v.strip() for group in mapping for v in group)
            or len(set(mapping[0] + mapping[1])) != sum(map(len, mapping))
        ):
            raise ValueError("custom class_mapping requires disjoint positive and negative classes")

    validate_bundle(bundle)
    indices = {
        role: _validate_part(getattr(bundle, role), context.image_shape, role) for role in ROLES
    }
    profile_support = clean_support if survey is None else survey.support
    if (profile == "self_pu_full_meta") != (profile_support is not None):
        raise ValueError("clean_support is required for self_pu_full_meta and only that profile")
    support = support_options = support_receipt = None
    if survey is not None and survey.support is not None:
        support = survey.support
        _validate_part(support, context.image_shape, "clean_support")
        support_options = survey.support_product["support_adapter_options"]
        support_receipt = survey.support_product["receipt_sha256"]
    elif clean_support is not None:
        if not isinstance(clean_support, PairedCleanSupport):
            raise TypeError("clean_support must be a PairedCleanSupport")
        support, support_options, support_receipt = _custom_support(
            clean_support, context, bundle, indices, seed
        )

    template = _make_template(encoder_factory, context, bundle.train.X, seed)
    protocol = load_protocol()
    candidates = protocol["candidate_pool"]
    if candidates != [{}]:
        raise ValueError("paired study requires the locked singleton candidate pool")
    recipe = protocol["method_profiles"][profile]
    algorithm = recipe["algorithm"]
    view = resolve_training_view(
        load_ledger(),
        algorithm,
        profile_training_view_request(protocol, profile, None),
        is_oracle=False,
        estimator_class=get_algorithm(algorithm),
    )
    generator = SCARGenerator()
    train_pu, train_meta = generator.generate(bundle.train.X, bundle.train.labels, c, seed)
    _, val_meta = generator.generate(bundle.pu_val.X, bundle.pu_val.labels, c, seed)
    population = float(context.population_prior)
    prior = training_prior(algorithm, population, train_pu, view)
    split_hash = role_indices_digest(indices)
    expected = {
        "study": survey.study if survey is not None else "custom-paired-image-v1",
        "dataset": context.dataset_id,
        "method": profile,
        "seed": seed,
        "mode": "probe" if probe else "full",
        "c": c,
    }
    if survey is not None:
        split_ref = survey.split_ref
        source_files = survey.source_files
    else:
        split_ref = {
            "dataset": context.dataset_id,
            "seed": seed,
            "indices_sha256": split_hash,
            "class_prior": {"population": population},
        }
        source_files = {
            role: strict_canonical_hash(
                {
                    "images": array_hash(np.asarray(getattr(bundle, role).X)),
                    "labels": array_hash(np.asarray(getattr(bundle, role).labels)),
                }
            )
            for role in ROLES
        }
    image_info = context.preprocessing | {
        "initialization_seed": seed,
        "encoder_state_sha256": encoder_state_sha256(template),
    }
    identity = expected | {
        "source_commit": survey.source_commit if survey is not None else None,
        "basis_sha256": file_hash(PROTOCOL_PATH),
        "recipe_registry_basis_sha256": file_hash(
            PROTOCOL_PATH.with_name("survey_recipe_registry_v1_3.json")
        ),
        "source_files": source_files,
        "split_hash": split_hash,
        "split_source": context.source,
        "class_mapping": context.class_mapping,
        "support_receipt": support_receipt,
        "label_hashes": [m["label_view_sha256"] for m in (train_meta, val_meta)],
        "sampling": "os",
        "risk_view": view,
        "class_prior_population": population,
        "class_prior_source": context.prior_source,
        "class_prior_training": prior,
        "encoder": image_info,
        "selection_names": ["PA" if support is None else "PA+clean-support", "OA"],
        "candidate_pool": candidates,
        "recipe_variant": "paired_author_staged_histogram"
        if algorithm == "dist_pu"
        else "survey_budget_native_cnn",
    }
    budget = None if probe else protocol["budgets"][recipe["budget"]].get("staged_budget")
    arm_models = []
    for arm in ARMS:
        args = SimpleNamespace(
            method=profile,
            dataset=context.dataset_id,
            seed=seed,
            arm=arm,
            probe=probe,
            device=device,
            output=directory / arm,
        )
        encoder = deepcopy(template)
        model, params, head_hash = build_model(
            args,
            protocol,
            encoder,
            prior,
            output_width=context.encoder_output_width,
            feature_layer=context.split_feature_layer,
        )
        arm_models.append((args, encoder, model, params, head_hash))
    if arm_models[0][-2:] != arm_models[1][-2:]:
        raise ValueError("arm recipes or classifier head initialization differ")
    params = arm_models[0][-2]
    identity.update(parameters=params, head_initial_state=arm_models[0][-1], device=device)
    execution = {
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    identity["execution"] = execution
    prior_params = get_metadata(algorithm).required_prior_parameters
    metadata = {
        key: identity[key]
        for key in (
            "basis_sha256",
            "recipe_registry_basis_sha256",
            "source_commit",
            "sampling",
            "risk_view",
            "class_prior_source",
            "selection_names",
            "recipe_variant",
            "class_mapping",
            "device",
        )
    }
    identity["aggregation_settings_sha256"] = strict_canonical_hash(
        metadata
        | {
            "params": {
                key: value
                for key, value in params.items()
                if key != "random_state" and key not in prior_params
            },
            "image_shape": context.image_shape,
            "encoder_output_width": context.encoder_output_width,
            "encoder_template": repr(template),
            "dataset_source": context.source,
            "execution": execution,
            "preprocessing": {
                key: value
                for key, value in context.preprocessing.items()
                if key
                not in {
                    "train_data_sha256",
                    "configuration_sha256",
                    "normalization",
                    "initialization_seed",
                    "encoder_state_sha256",
                }
            },
            "support": None
            if support is None
            else {
                "budget": len(support.X),
                "sampling_rule": support_options["sampling_rule"],
                "group_policy": support_options["group_policy"],
            },
        }
    )
    return _PreparedPair(
        directory,
        expected,
        identity,
        generator,
        split_ref,
        support,
        support_options,
        candidates,
        budget,
        arm_models,
    )


@dataclass
class _PreparedPair:
    directory: Path
    expected: dict
    identity: dict
    generator: SCARGenerator
    split_ref: dict
    support: DatasetPart | None
    support_options: dict | None
    candidates: list
    budget: dict | None
    arms: list


def _run_pair(bundle, *, survey=None, on_epoch=None, **options):
    prepared = _prepare_pair(bundle, survey=survey, **options)
    directory = prepared.directory
    directory.mkdir(parents=True, exist_ok=False)
    for args, encoder, model, _, _ in prepared.arms:
        args.output.mkdir()
        run_arm(
            args,
            bundle=bundle,
            encoder=encoder,
            estimator=model,
            identity=prepared.identity,
            generator=prepared.generator,
            split_ref=prepared.split_ref,
            prepared_support=prepared.support,
            support_options=prepared.support_options,
            candidate_pool=prepared.candidates,
            budget=prepared.budget,
            component_limit=COMPONENT_LIMIT,
            custom_dataset=survey is None,
            dirty=survey.dirty if survey is not None else False,
            initialization_audit=OptimizedWeightsAudit(args.arm),
            on_epoch=None if on_epoch is None else lambda epoch, arm=args.arm: on_epoch(arm, epoch),
        )
    pair = compare_pair(prepared.expected, directory)
    path = directory / "pair.json"
    write_json(path, pair)
    return pair | {"pair_path": path}
