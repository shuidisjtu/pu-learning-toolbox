"""SCAR cohort and observed fit timing contracts, without CUDA or external data."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pu_toolbox.experiment.bundle import DatasetPart
from scripts import run_survey_paired_resnet as worker

pytestmark = pytest.mark.unit


def _part(n_positive=12, n_negative=28):
    size = n_positive + n_negative
    return DatasetPart(
        np.zeros((size, 1)),
        np.r_[np.ones(n_positive, dtype=int), np.zeros(n_negative, dtype=int)],
        "clean",
        np.arange(size),
    )


@pytest.mark.parametrize(("c", "suffix", "count"), [(0.1, "01", 1), (0.3, "03", 4), (0.5, "05", 6)])
def test_param_rate_locks_positive_count_and_native_u_prior(c, suffix, count):
    part = _part()
    labels, metadata = worker._label_scar_role(worker.SCARGenerator(), part, c, 2)
    assert worker.study_for_c(c) == f"paired-resnet18-scar-c{suffix}-v1"
    assert labels.sum() == metadata["n_labeled"] == count
    assert metadata["c_requested"] == c
    assert metadata["c_realized"] == count / 12
    prior_class = SimpleNamespace(requires_class_prior=True)
    assert worker._training_prior(prior_class, "os", 0.3, labels) == pytest.approx(
        (12 - count) / (40 - count)
    )
    assert worker._training_prior(prior_class, "ts", 0.3, labels) == 0.3
    assert worker._training_prior(
        SimpleNamespace(requires_class_prior=False), "os", 0.3, labels
    ) is (None)


def test_determ_cli_default_matches_existing_c03_and_explicit_rate(monkeypatch):
    captured = []
    monkeypatch.setattr(worker, "run", captured.append)
    required = "--data-root d --dataset cifar10 --method robust_pu --seed 0 --arm frozen --output p"
    worker.main(required.split())
    worker.main([*required.split(), "--c", "0.5"])
    assert [args.c for args in captured] == [0.3, 0.5]
    assert worker.study_for_c(captured[0].c) == "paired-resnet18-scar-c03-v1"
    with pytest.raises(SystemExit) as failure:
        worker.main([*required.split(), "--c", "0.2"])
    assert failure.value.code == 2


def test_determ_fixed_count_views_replay_same_seed_and_change_with_rate():
    part = _part(n_positive=100)
    generator = worker.SCARGenerator()
    history = {}
    for c in worker.C_VALUES:
        labels, first = worker._label_scar_role(generator, part, c, 4)
        replay, second = worker._label_scar_role(generator, part, c, 4)
        np.testing.assert_array_equal(labels, replay)
        assert first == second
        history[c] = first["label_view_sha256"]
    assert len(set(history.values())) == len(worker.C_VALUES)


def test_edge_minimum_positive_and_no_labels_on_negative_rows(monkeypatch):
    part = _part(n_positive=1)
    generator = worker.SCARGenerator()
    labels, metadata = worker._label_scar_role(generator, part, 0.1, 3)
    assert metadata["n_labeled_requested"] == 0 and metadata["n_labeled"] == 1
    negative_row = np.roll(labels, 1)
    monkeypatch.setattr(generator, "generate", lambda *args: (negative_row, metadata))
    with pytest.raises(ValueError, match="no false positives"):
        worker._label_scar_role(generator, part, 0.1, 3)


def test_basic_fit_timing_uses_actual_callbacks_and_separates_teardown(monkeypatch):
    instants = iter(
        (tick, f"2026-11-26T00:00:{stamp:02d}+00:00")
        for tick, stamp in [(0, 0), (2, 2), (5, 5), (12, 12), (14, 14)]
    )
    monkeypatch.setattr(worker.FitTiming, "_now", staticmethod(lambda: next(instants)))
    timing = worker.FitTiming()
    # Epoch labels may differ from the checkpoint positions (e.g. zero-based).
    timing.record(0, "warmup")
    timing.record(1, "warmup")
    timing.record(2, "self_paced")
    result = timing.finish()
    rows = result["checkpoint_intervals"]
    assert [(r["epoch_position"], r["epoch_label"]) for r in rows] == [(1, 0), (2, 1), (3, 2)]
    assert result["stage_elapsed_seconds"] == {"warmup": 5, "self_paced": 7}
    assert rows[0]["started_at_utc"] == result["fit_window"]["started_at_utc"]
    assert rows[0]["completed_at_utc"] == rows[1]["started_at_utc"]
    assert result["post_last_checkpoint"]["started_at_utc"] == rows[-1]["completed_at_utc"]
    assert result["post_last_checkpoint"]["elapsed_seconds"] == 2
    assert result["fit_window"]["elapsed_seconds"] == 14


def test_edge_self_pu_refuses_stage_disagreement_between_students():
    history = [
        {"student": 1, "epoch": 0, "stage": "base_nnpu"},
        {"student": 2, "epoch": 0, "stage": "base_nnpu"},
    ]
    fitted = SimpleNamespace(training_history_=history)
    assert worker._self_pu_stage(fitted, 0) == "base_nnpu"
    history[-1]["stage"] = "self_paced"
    with pytest.raises(ValueError, match="live training history"):
        worker._self_pu_stage(fitted, 0)


def test_edge_runner_receipt_rejects_wrong_prior_and_validation_roles():
    priors = {"training": {"value": 0.25}}
    supervision = {
        "training_label_view": "pu",
        "selection_roles": {"PA+clean-support": "pu_val", "OA": "clean_val"},
    }
    payload = {
        "generation": {"train": {"n_labeled": 1}, "pu_val": {"n_labeled": 3}},
        "research_settings": {
            "sampling": {"input_sampling": "os"},
            "risk": {"requested_view": "os"},
            "prior": priors,
            "supervision": supervision,
        },
    }
    args = ({"n_labeled": 1}, {"n_labeled": 3}, 0.25, "os")
    protocols = [worker.ProtocolPACleanSupport(), worker.ProtocolOA()]
    worker._verify_runner_contract(payload, *args, protocols)
    payload["generation"]["train"]["n_labeled"] = 2
    with pytest.raises(ValueError, match="label hash/count"):
        worker._verify_runner_contract(payload, *args, protocols)
    payload["generation"]["train"]["n_labeled"] = 1
    priors["training"]["value"] = 0.3
    with pytest.raises(ValueError, match="training prior"):
        worker._verify_runner_contract(payload, *args, protocols)
    priors["training"]["value"] = 0.25
    supervision["selection_roles"]["OA"] = "test"
    with pytest.raises(ValueError, match="selection roles"):
        worker._verify_runner_contract(payload, *args, protocols)
