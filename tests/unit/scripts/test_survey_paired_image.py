"""Plans, real split loading, and paired checkpoint selection for unified image studies."""

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pu_toolbox.experiment import (
    DatasetBundle,
    DatasetPart,
    PairedCleanSupport,
    PairedImageContext,
    SCARGenerator,
    run_paired_image_experiment,
)
from pu_toolbox.experiment._paired_image_receipts import ARMS, compare_pair
from pu_toolbox.experiment._paired_image_recipe import build_model
from pu_toolbox.experiment._paired_image_run import _assert_consumed_prior
from pu_toolbox.experiment.datasets import prepare_survey_dataset
from pu_toolbox.experiment.paired_image import _prepare_pair, _SurveyEvidence
from pu_toolbox.experiment.support_data import (
    prepare_support_dataset,
    prepare_support_from_split,
    save_support_dataset,
)
from pu_toolbox.experiment.survey_paired_image import (
    MNIST_STUDY,
    prepare_survey_paired_inputs,
    run_survey_paired_image,
)
from pu_toolbox.experiment.survey_protocol import load_protocol
from pu_toolbox.utils.serialization import file_hash, strict_canonical_hash
from scripts import run_survey_paired_image as unified

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:validation_data was not supplied"),
]


LOCKED_METHODS = ("robust_pu", "split_pu", "holistic_pu", "self_pu", "self_pu_full_meta", "dist_pu")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def split_roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("mnist_inputs")
    rng = np.random.default_rng(19)
    images = rng.integers(256, size=(900, 1, 28, 28), dtype=np.uint8)
    test_images = rng.integers(256, size=(80, 1, 28, 28), dtype=np.uint8)
    options = dict(dataset="mnist", seed=0, X_test=test_images, y_test=np.arange(80) % 10)
    digits = np.arange(len(images)) % 10
    split, manifest = prepare_survey_dataset(images, digits, **options)
    split_root, support_root = root / "splits", root / "support"
    split_dir = split_root / "split_0"
    split_dir.mkdir(parents=True)
    for role in ("train", "pu_val", "clean_val", "test"):
        part = getattr(split, role)
        np.savez_compressed(
            split_dir / f"{role}.npz", X=part.X, y=part.labels, indices=part.indices
        )
    (split_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    augmented = prepare_support_dataset(
        images,
        digits,
        **options,
        support_size=500,
        support_seed=0,
        source="synthetic MNIST geometry",
        group_policy="not_applicable",
    )
    save_support_dataset(*augmented, support_root / "split_0")
    return split_root, support_root


@pytest.fixture
def small_encoder(monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    def build(preprocessing):
        return nn.Sequential(
            nn.Conv2d(preprocessing.in_channels, 4, 3, stride=4),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, 512),
        )

    monkeypatch.setattr("pu_toolbox.experiment.survey_execution.build_survey_image_encoder", build)
    monkeypatch.setattr("pu_toolbox.experiment.paired_image.COMPONENT_LIMIT", 2 * 1024**2)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


def test_basic_determ_full_plan_has_90_disjoint_pairs(capsys):
    argv = ["--dataset", "mnist", "--survey-grid", "--c", "0.1,0.3,0.5", "--dry-run"]
    assert unified.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 90
    assert [(row["method"], row["seed"], row["c"]) for row in plan] == [
        (method, seed, c) for method in LOCKED_METHODS for seed in range(5) for c in (0.1, 0.3, 0.5)
    ]
    assert [row["job_index"] for row in plan] == list(range(90))
    assert all(row["study"] == MNIST_STUDY and row["arms"] == list(ARMS) for row in plan)
    assert [row["directory"] for row in plan] == [
        f"full/{row['method']}/seed_{row['seed']}/c_{row['c']}" for row in plan
    ]
    assert unified.main([*argv, "--job-index", "52"]) == 0
    assert json.loads(capsys.readouterr().out) == [plan[52]]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--c", "0.3"], "full Survey grid requires the locked SCAR c values"),
        (["--probe", "--c", "0.3,3e-1"], "duplicate label frequency"),
        (["--probe", "--c", "nan"], "not finite"),
        (["--probe", "--c", "0.3", "--seed", "5"], "Survey split grid"),
        (["--probe", "--c", "0.3", "--job-index", "6"], "must select an item from --survey-grid"),
    ],
)
def test_param_invalid_plan_refuses_before_execution(argv, message, capsys):
    with pytest.raises(SystemExit) as error:
        unified.main(["--dataset", "mnist", "--survey-grid", *argv, "--dry-run"])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_edge_meta_requires_support_root(split_roots, tmp_path, capsys):
    split_root, _ = split_roots
    out = tmp_path / "missing_support_run"
    with pytest.raises(SystemExit):
        unified.main(
            [
                "--dataset",
                "mnist",
                "--seed",
                "0",
                "--probe",
                "--c",
                "0.3",
                "--method",
                "self_pu_full_meta",
                "--split-root",
                str(split_root),
                "--support-root",
                str(tmp_path / "missing_support"),
                "--output",
                str(out),
            ]
        )
    assert "self_pu_full_meta requires" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("method", "c", "consumer"),
    [
        ("robust_pu", 0.1, "robust_pu_warmup_risk"),
        ("split_pu", 0.3, "split_pu_teacher_risk"),
        ("holistic_pu", 0.5, None),
        ("self_pu", 0.3, "self_pu_training_risk"),
        ("self_pu_full_meta", 0.5, "self_pu_training_risk"),
        ("dist_pu", 0.1, "dist_pu_warmup_histogram"),
    ],
)
def test_basic_determ_six_methods_compare_actual_updates_and_replay(
    method,
    c,
    consumer,
    split_roots,
    small_encoder,
    tmp_path,
):
    split_root, support_root = split_roots
    inputs = prepare_survey_paired_inputs(
        "mnist",
        seed=0,
        split_root=split_root,
        probe=True,
        support_root=support_root if method == "self_pu_full_meta" else None,
    )
    directory = tmp_path / "unified"
    result = run_survey_paired_image(
        inputs,
        profile=method,
        seed=0,
        c=c,
        probe=True,
        study=MNIST_STUDY,
        output_dir=directory,
        device="cpu",
        source_commit="a" * 40,
    )
    pair = read_json(directory / "pair.json")
    assert result["pair_path"] == directory / "pair.json"
    assert pair == {key: value for key, value in result.items() if key != "pair_path"}
    frozen, trainable = [read_json(directory / arm / "manifest.json") for arm in ARMS]
    pa = "PA+clean-support" if method == "self_pu_full_meta" else "PA"
    assert set(pair["trainable_minus_frozen"]) == {pa, "OA"}
    assert pair["trainable_minus_frozen"][pa]["accuracy"] == pytest.approx(
        pair["arms"]["trainable"][pa]["accuracy"] - pair["arms"]["frozen"][pa]["accuracy"]
    )
    assert frozen["paired_study"] == trainable["paired_study"]
    assert pair["pair_identity"] == strict_canonical_hash(frozen["paired_study"])
    assert frozen["paired_study"]["c"] == c
    assert frozen["paired_study"]["candidate_pool"] == [{}]
    assert not frozen["encoder_audit"]["changed_networks"]
    assert trainable["encoder_audit"]["changed_networks"]
    for manifest in (frozen, trainable):
        assert manifest["checkpoint_replay_verified"]
        assert set(manifest["selection"]) == {pa, "OA"}
        assert all(row["head_updated"] for row in manifest["encoder_audit"]["optimized_heads"])
        for selection in manifest["selection"].values():
            checkpoint = selection["checkpoint"]
            assert file_hash(Path(checkpoint["path"])) == checkpoint["sha256"]
    bundle = inputs.bundle
    labels = SCARGenerator()
    assert frozen["paired_study"]["label_hashes"] == [
        labels.generate(part.X, part.labels, c, 0)[1]["label_view_sha256"]
        for part in (bundle.train, bundle.pu_val)
    ]
    assert all(row["encoder_updated"] for row in trainable["encoder_audit"]["optimized_heads"])
    if method == "dist_pu":
        assert frozen["paired_study"]["recipe_variant"] == "paired_author_staged_histogram"
    if method == "self_pu_full_meta":
        assert frozen["paired_study"]["support_receipt"]

    meta = method == "self_pu_full_meta"
    observed, _ = labels.generate(bundle.train.X, bundle.train.labels, c, 0)
    q = np.mean(observed == 1)
    for arm, manifest in zip(ARMS, (frozen, trainable), strict=True):
        request = read_json(directory / arm / "request.json")
        priors = {row["consumer"]: row for row in manifest["research_settings"]["prior"]}
        assert priors["pa_risk"]["value"] == 0.5
        assert priors["pa_risk"]["target"] == "population"
        assert priors["pa_risk"]["protocol"] == pa
        assert set(manifest["checkpoint_prediction_sha256"]) == {pa, "OA"}
        if consumer is None:
            assert all(row["partition"] != "train" for row in priors.values())
            assert request["class_prior_training"] is None
        else:
            expected = (0.5 - q) / (1 - q) if meta else 0.5
            target = "native_unlabeled" if meta else "positive_union_unlabeled"
            assert priors[consumer]["target"] == target
            assert request["class_prior_training"] == pytest.approx(expected)
            assert priors[consumer]["value"] == request["class_prior_training"]


def test_determ_c_only_changes_labels_on_shared_roles(split_roots, small_encoder):
    split_root, _ = split_roots
    inputs = prepare_survey_paired_inputs("mnist", seed=0, split_root=split_root, probe=True)
    bundle, ref = inputs.bundle, inputs.split_ref
    generator = SCARGenerator()
    grid = load_protocol()["c_tokens"]["scar"]
    rows = [generator.generate(bundle.train.X, bundle.train.labels, float(c), 0) for c in grid]
    assert ref["class_prior"]["population"] == 0.5
    assert len({audit["label_view_sha256"] for _, audit in rows}) == 3
    assert [np.count_nonzero(labels) for labels, _ in rows] == [4, 12, 20]


def test_edge_pair_rejects_different_initialization_even_with_valid_receipts(tmp_path):
    expected = dict(method="self_pu", dataset="mnist", seed=0, c=0.3, mode="probe")
    environment = {"device": "fixture"}
    metrics = {"PA": {}, "OA": {}}
    for arm in ARMS:
        arm_dir = tmp_path / arm
        arm_dir.mkdir()
        identity = {
            **expected,
            "initial_optimized_weights": [{"head": arm}],
            "aggregation_settings_sha256": "a" * 64,
        }
        manifest = {
            "paired_study": identity,
            "paired_arm": arm,
            "checkpoint_replay_verified": True,
            "environment": environment,
            "test_results": metrics,
            "checkpoint_prediction_sha256": dict.fromkeys(metrics, "b" * 64),
        }
        manifest_path = arm_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        receipt = {
            **expected,
            "arm": arm,
            "pair_identity": strict_canonical_hash(identity),
            "manifest_sha256": file_hash(manifest_path),
            "environment": environment,
            "environment_identity": strict_canonical_hash(environment),
            "metrics": metrics,
        }
        (arm_dir / "accepted.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="arms differ.*initial weights"):
        compare_pair(expected, tmp_path)


def test_determ_legacy_study_rebuilds_all_60_pairs_without_starting_campaign(capsys):
    assert (
        unified.main(
            [
                "--dataset",
                "cifar10",
                "--dataset",
                "fashion_mnist",
                "--study",
                "legacy-c03",
                "--survey-grid",
                "--c",
                "0.3",
                "--dry-run",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 60
    assert [
        (row["dataset"], row["method"], row["seed"], arm) for row in plan for arm in row["arms"]
    ] == [
        (dataset, method, seed, arm)
        for dataset in ("cifar10", "fashion_mnist")
        for seed in range(5)
        for method in LOCKED_METHODS
        for arm in ARMS
    ]
    assert {row["c"] for row in plan} == {0.3}


@pytest.mark.parametrize(
    ("dataset", "channels", "size"),
    [
        ("cifar10", 3, 32),
        ("fashion_mnist", 1, 28),
        ("adni", 1, 128),
    ],
)
def test_param_builtin_pair_uses_locked_geometry_and_provenance(
    dataset, channels, size, tmp_path, small_encoder
):
    rng = np.random.default_rng(29)
    shape = channels, size, size
    images = rng.integers(256, size=(900, *shape), dtype=np.uint8)
    classes = np.arange(len(images)) % (4 if dataset == "adni" else 10)
    extras = (
        {}
        if dataset == "adni"
        else {
            "X_test": rng.integers(256, size=(60, *shape), dtype=np.uint8),
            "y_test": np.arange(60) % 10,
        }
    )
    bundle, manifest = prepare_survey_dataset(images, classes, dataset=dataset, seed=0, **extras)
    root = tmp_path / "input"
    (root / "split_0").mkdir(parents=True)
    for role in ("train", "pu_val", "clean_val", "test"):
        part = getattr(bundle, role)
        np.savez(root / "split_0" / f"{role}.npz", X=part.X, y=part.labels, indices=part.indices)
    (root / "split_0/split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if dataset == "adni":
        product = prepare_support_from_split(
            root / "split_0",
            dataset=dataset,
            support_size=500,
            source="synthetic MRI fixture",
            group_policy="unverifiable",
            owner_approval="fixture-only",
        )
    else:
        product = prepare_support_dataset(
            images,
            classes,
            dataset=dataset,
            seed=0,
            support_size=500,
            support_seed=0,
            source=f"synthetic {dataset} fixture",
            group_policy="not_applicable",
            **extras,
        )
    support_root = tmp_path / "support"
    save_support_dataset(*product, support_root / "split_0")
    ordinary = prepare_survey_paired_inputs(dataset, seed=0, split_root=root, probe=True)
    meta = prepare_survey_paired_inputs(
        dataset, seed=0, split_root=root, probe=True, support_root=support_root
    )
    for profile in LOCKED_METHODS:
        inputs = meta if profile == "self_pu_full_meta" else ordinary
        planned = _prepare_pair(
            inputs.bundle,
            profile=profile,
            encoder_factory=lambda inputs=inputs: inputs.template,
            dataset_context=inputs.context,
            seed=0,
            c=0.3,
            output_dir=tmp_path / "plan",
            survey=_SurveyEvidence(
                "fixture",
                inputs.split_ref,
                inputs.source_files,
                inputs.support,
                inputs.support_product,
                None,
            ),
        )
        assert planned.expected["method"] == profile
        assert planned.identity["candidate_pool"] == [{}]
        assert not planned.directory.exists()
    inputs = ordinary
    assert inputs.context.image_shape == shape
    if dataset == "cifar10":
        option_list = [
            "--dataset",
            dataset,
            "--method",
            "robust_pu",
            "--seed",
            "0",
            "--c",
            "0.3",
            "--probe",
            "--device",
            "cpu",
            "--split-root",
            str(root),
            "--output",
            str(tmp_path / "fit"),
        ]
        assert unified.main(option_list) == 0
        out = tmp_path / "fit/cifar10/probe/robust_pu/seed_0/c_0.3"
        result = read_json(out / "pair.json")
        assert all((out / arm / "epochs.log").is_file() for arm in ARMS)
        with pytest.raises(SystemExit, match="2"):
            unified.main(option_list)
    else:
        result = run_survey_paired_image(
            inputs,
            profile="robust_pu",
            seed=0,
            c=0.3,
            output_dir=tmp_path / "fit",
            device="cpu",
            probe=True,
        )
    assert set(result["arms"]) == set(ARMS)
    if dataset == "adni":
        detail = read_json(tmp_path / "fit/frozen/manifest.json")["split_ref"]
        assert detail["source_family"] == "2D MRI substitute"
        assert detail["subject_isolation"] == "not_checkable"


def test_basic_determ_custom_full_meta_runs_with_fixed_support_and_non_512_encoder(
    tmp_path, small_encoder
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(8)
    features = rng.random((410, 1, 12, 12), dtype=np.float32)
    labels = np.arange(len(features)) % 2
    original_ids = np.arange(260)
    support_ids = np.sort(np.random.RandomState(0).choice(len(original_ids), 32, replace=False))
    train_ids = np.setdiff1d(original_ids, support_ids)

    def part(ids, select=True):
        return DatasetPart(features[ids], labels[ids], "clean", ids, for_selection=select)

    bundle = DatasetBundle(
        part(train_ids),
        part(np.arange(260, 310)),
        part(np.arange(310, 360)),
        part(np.arange(360, 410), select=False),
    )
    support = PairedCleanSupport(
        part(support_ids, select=False), original_ids, "synthetic train pool"
    )
    context = PairedImageContext(
        dataset_id="paired_fixture",
        source="generated seed 8",
        image_shape=(1, 12, 12),
        encoder_output_width=7,
        preprocessing={"mode": "identity", "data": "unit interval"},
        population_prior=0.5,
        prior_source="balanced generator design",
        class_mapping=(("one",), ("zero",)),
    )

    def build():
        nn = torch.nn
        return nn.Sequential(
            nn.Conv2d(1, 7, 3), nn.BatchNorm2d(7), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )

    options = dict(
        profile="self_pu_full_meta",
        encoder_factory=build,
        dataset_context=context,
        seed=0,
        c=0.3,
        probe=True,
    )
    for profile in LOCKED_METHODS:
        is_meta = profile == "self_pu_full_meta"
        prepared = _prepare_pair(
            bundle if is_meta else replace(bundle, train=part(original_ids)),
            **(options | {"profile": profile}),
            clean_support=support if is_meta else None,
            output_dir=tmp_path / "plan",
        )
        assert prepared.expected["method"] == profile and not prepared.directory.exists()
    bad = replace(support, part=part(np.arange(260, 292), select=False))
    bad_dir = tmp_path / "bad"
    with pytest.raises(ValueError, match="must be disjoint"):
        run_paired_image_experiment(bundle, clean_support=bad, output_dir=bad_dir, **options)
    assert not (bad_dir / "pair.json").exists()
    result = run_paired_image_experiment(
        bundle, clean_support=support, output_dir=tmp_path / "fit", **options
    )
    assert set(result["trainable_minus_frozen"]) == {"PA+clean-support", "OA"}
    manifests = [read_json(tmp_path / "fit" / arm / "manifest.json") for arm in ARMS]
    first, second = [m["paired_study"]["support_receipt"] for m in manifests]
    assert first == second
    assert first["support_indices"] == support_ids.tolist()
    assert first["remaining_train_indices"] == train_ids.tolist()
    assert first["budget"] == 32 and first["seed"] == 0
    assert all(m["checkpoint_replay_verified"] for m in manifests)
    assert all(
        m["research_settings"]["supervision"]["extra_supervision"]["custom_positive_classes"]
        == ["one"]
        for m in manifests
    )


@pytest.mark.parametrize(
    "uses",
    [
        [],
        [{"target": "positive_union_unlabeled", "value": 0.5}],
        [{"target": "native_unlabeled", "value": 0.4}],
    ],
    ids=["missing-evidence", "wrong-pool", "wrong-value"],
)
def test_edge_prior_audit_refuses_missing_or_mismatched_evidence(uses):
    estimator = Namespace(
        _runner_prior_parameter="risk_prior",
        risk_prior=0.5,
        _prior_consumptions_=[
            {"partition": "train", "source": "estimator.risk_prior", **use} for use in uses
        ],
    )
    with pytest.raises(ValueError, match="did not consume risk_prior"):
        _assert_consumed_prior(estimator, "os")


def test_determ_self_pu_arms_share_the_seeded_head_and_parameters():
    torch = pytest.importorskip("torch")
    protocol = load_protocol()
    runs = []
    for arm in ("frozen", "trainable"):
        args = Namespace(method="self_pu", seed=5, arm=arm, device="cpu", probe=True)
        _, params, head_hash = build_model(args, protocol, torch.nn.Identity(), 0.5)
        runs.append((params, head_hash))

    assert runs[0] == runs[1]
    assert len(runs[0][1]) == 64


def test_edge_staged_dist_pu_refuses_an_explicit_full_batch():
    torch = pytest.importorskip("torch")
    protocol = load_protocol()
    protocol["method_profiles"]["dist_pu"]["params"]["batch_size"] = None
    args = Namespace(method="dist_pu", seed=0, device="cpu", arm="frozen", probe=True)
    with pytest.raises(ValueError, match="requires mini-batches"):
        build_model(args, protocol, torch.nn.Identity(), 0.5)
