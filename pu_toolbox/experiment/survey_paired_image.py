"""Adapt the frozen Survey split and clean support products to paired image inputs."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pu_toolbox.experiment.bundle import DatasetBundle
from pu_toolbox.experiment.paired_image import PairedImageContext, _run_pair, _SurveyEvidence
from pu_toolbox.experiment.split_io import load_split_parts, resolve_split_ref
from pu_toolbox.experiment.support_data import load_support_dataset
from pu_toolbox.experiment.survey_execution import prepare_image_bundle, prepare_image_support
from pu_toolbox.experiment.survey_protocol import image_spec, load_protocol
from pu_toolbox.utils.serialization import file_hash

BUILTIN_DATASETS = ("mnist", "cifar10", "fashion_mnist", "adni")
MNIST_STUDY = "mnist-paired-resnet18-scar-v1"
LEGACY_STUDY = "paired-resnet18-scar-c03-v1"
BUILTIN_STUDY = "survey-paired-image-v1"


def _load_survey_split(dataset, seed, split_root, support_root, *, probe, subset_meta_probe):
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
    source_files = {p.name: file_hash(p) for p in source_paths}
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
    if probe and (support is None or subset_meta_probe):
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


@dataclass(frozen=True)
class _SurveyInputs:
    bundle: DatasetBundle
    template: object
    context: PairedImageContext
    split_ref: dict
    source_files: dict
    support: object
    support_product: dict | None


def prepare_survey_paired_inputs(
    dataset, *, seed, split_root, support_root=None, probe=False, legacy_probe=False
):
    """Verify the declared split/support and prepare image geometry once per pair."""
    if dataset not in BUILTIN_DATASETS:
        raise ValueError(f"unknown built-in paired image dataset: {dataset!r}")
    protocol = load_protocol()
    spec = image_spec(protocol, dataset)
    bundle, ref, support, product, files = _load_survey_split(
        dataset,
        seed,
        Path(split_root),
        None if support_root is None else Path(support_root),
        probe=probe,
        subset_meta_probe=not legacy_probe,
    )
    folder = Path(split_root) / f"split_{seed}"
    if dataset == "adni":
        manifest = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))
        provenance = manifest.get("provenance") or {}
        ref = ref | {
            "source_family": "2D MRI substitute",
            "subject_isolation": "not_checkable",
            "dataset_provenance": provenance,
        }
        files = files | {"split_manifest.json": file_hash(folder / "split_manifest.json")}
    bundle, template, info, preprocessing = prepare_image_bundle(
        bundle, protocol, seed, dataset=dataset, with_preprocessing=True
    )
    if support is not None:
        support = prepare_image_support(
            support, training_path="native_cnn", preprocessing=preprocessing
        )
    context = PairedImageContext(
        dataset_id=dataset,
        source=str(Path(split_root).resolve()),
        image_shape=(spec["in_channels"], *spec["input_size"]),
        encoder_output_width=512,
        preprocessing=info,
        population_prior=float(ref["class_prior"]["population"]),
        prior_source="verified split_manifest.json class_prior.population",
    )
    return _SurveyInputs(bundle, template, context, ref, files, support, product)


def run_survey_paired_image(
    inputs,
    *,
    profile,
    seed,
    c,
    output_dir,
    device,
    probe=False,
    study=BUILTIN_STUDY,
    source_commit=None,
    dirty=False,
    on_epoch=None,
):
    """Run one independently accepted pair from verified Survey inputs."""
    if inputs.split_ref["seed"] != seed:
        raise ValueError("the requested seed differs from the prepared split")
    return _run_pair(
        inputs.bundle,
        profile=profile,
        encoder_factory=lambda: inputs.template,
        dataset_context=inputs.context,
        seed=seed,
        c=c,
        output_dir=output_dir,
        device=device,
        probe=probe,
        on_epoch=on_epoch,
        survey=_SurveyEvidence(
            study,
            inputs.split_ref,
            inputs.source_files,
            inputs.support,
            inputs.support_product,
            source_commit,
            dirty,
        ),
    )
