"""Independent scheduling and delivery for the Survey end-to-end path."""

import csv
import json
import shutil

import numpy as np
import pytest

from pu_toolbox.experiment.datasets import prepare_survey_dataset
from pu_toolbox.experiment.runner import ExperimentRunner
from pu_toolbox.experiment.support_data import prepare_support_dataset, save_support_dataset
from pu_toolbox.experiment.survey_end_to_end_results import ACCEPTED_NAME, validate_delivery
from scripts import export_survey_end_to_end as export
from scripts import run_survey_end_to_end as cli

pytestmark = pytest.mark.unit

DATASETS = ("mnist", "cifar10", "fashion_mnist", "adni")
METHODS = {"dist_pu", "split_pu", "robust_pu", "holistic_pu", "self_pu", "self_pu_full_meta"}


def test_basic_determ_grid_plans_one_end_to_end_run_per_scar_condition(capsys):
    args = [arg for name in DATASETS for arg in ("--dataset", name)]
    assert cli.main([*args, "--survey-grid", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 4 * 6 * 5 * 3
    assert len({entry["directory"] for entry in plan}) == len(plan)
    assert {entry["method"] for entry in plan} == METHODS
    assert {entry["mechanism"] for entry in plan} == {"scar"}
    assert {entry["experiment_path"] for entry in plan} == {"End-to-end"}
    assert all("arms" not in entry for entry in plan)
    assert cli.main([*args, "--survey-grid", "--job-index", "91", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == [plan[91]]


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
    monkeypatch.setattr("pu_toolbox.experiment._end_to_end_training.COMPONENT_LIMIT", 2 * 1024**2)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_param_real_fit_only_updates_end_to_end_and_delivers_immediately(
    method, split_roots, small_encoder, tmp_path, monkeypatch
):
    split, support = split_roots
    output = tmp_path / "output"
    fit = ExperimentRunner.fit
    calls = []

    def counted(runner, estimator, train, *parts):
        calls.append((train.X.ndim, runner.config["training_path"]))
        return fit(runner, estimator, train, *parts)

    def unexpected(*args, **kwargs):
        pytest.fail("the fixed-feature experiment was invoked")

    monkeypatch.setattr(ExperimentRunner, "fit", counted)
    monkeypatch.setattr("pu_toolbox.experiment.survey_execution.cached_adapter", unexpected)
    monkeypatch.setattr("scripts.run_survey_experiment.main", unexpected)
    extra = ["--support-root", str(support)] if method == "self_pu_full_meta" else []
    assert (
        cli.main(
            [
                "--dataset",
                "mnist",
                "--method",
                method,
                "--seed",
                "0",
                "--c",
                "0.3",
                "--probe",
                "--device",
                "cpu",
                "--split-root",
                str(split),
                "--output",
                str(output),
                *extra,
            ]
        )
        == 0
    )
    assert calls == [(4, "native_cnn")]
    (receipt_path,) = output.rglob(ACCEPTED_NAME)
    (manifest_path,) = output.rglob("manifest.json")
    assert not list(output.rglob("pair.json"))
    assert not list(output.rglob("frozen"))
    assert (receipt_path.parent / "epochs.log").is_file()
    manifest = read_json(manifest_path)
    assert manifest["end_to_end"]["experiment_path"] == "End-to-end"
    assert manifest["end_to_end"]["protocol_version"] == "survey-v3.3"
    assert manifest["checkpoint_replay_verified"]
    assert all(
        item["encoder_updated"] and item["head_updated"]
        for item in manifest["encoder_audit"]["optimized_heads"]
    )
    names = {"PA+clean-support", "OA"} if extra else {"PA", "OA"}
    assert set(manifest["selection"]) == set(manifest["test_results"]) == names
    assert validate_delivery(receipt_path.parent)["metrics"] == manifest["test_results"]

    if method == "robust_pu":
        delivered = tmp_path / "delivered"
        shutil.copytree(receipt_path.parent, delivered)
        assert validate_delivery(delivered)["metrics"] == manifest["test_results"]
        # An old result or any other path's results are not inputs to this export.
        (delivered / "pair.json").write_text("not an input", encoding="utf-8")
        with pytest.raises(ValueError, match="no accepted"):
            export.export_rows([delivered])
        csv_path = tmp_path / "delivered.csv"
        assert export.main([str(delivered), "--output", str(csv_path), "--include-probes"]) == 0
        with csv_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert {row["selection"] for row in rows} == names
        assert all(row["experiment_path"] == "End-to-end" and "delta" not in row for row in rows)
        checkpoint = delivered / manifest["selection"]["OA"]["checkpoint"]["path"]
        checkpoint.write_bytes(b"wrong weights")
        with pytest.raises(ValueError, match="checkpoint digest mismatch"):
            validate_delivery(delivered)


def test_edge_full_meta_requires_support_before_execution(split_roots, tmp_path, capsys):
    split, _ = split_roots
    with pytest.raises(SystemExit):
        cli.main(
            [
                "--dataset",
                "mnist",
                "--method",
                "self_pu_full_meta",
                "--seed",
                "0",
                "--c",
                "0.3",
                "--probe",
                "--device",
                "cpu",
                "--split-root",
                str(split),
                "--output",
                str(tmp_path / "output"),
                "--support-root",
                str(tmp_path / "absent"),
            ]
        )
    assert "audited clean support" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
