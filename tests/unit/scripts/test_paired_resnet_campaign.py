"""Check campaign safety gates without training or claiming a device."""

from __future__ import annotations

import csv
import json
import sys
from argparse import Namespace

import pytest

from pu_toolbox.utils.serialization import file_hash, strict_canonical_hash
from scripts import run_paired_resnet_campaign as campaign

pytestmark = pytest.mark.unit

COMMIT = "c" * 40
GPU = "GPU-f4af1aef-0099-034d-81bc-7c4fa44b2a95"
MODEL = "NVIDIA RTX A6000"


def _state(c_values=(0.3,)):
    return {job.key: {"status": "pending", "attempts": []} for job in campaign.jobs(c_values)}


def _metrics(value):
    return {metric: value for metric in campaign.METRICS}


def _set_pair(state, dataset, seed, method="robust_pu", c=0.3):
    for arm, value in zip(campaign.ARMS, (0.7, 0.8), strict=True):
        job = campaign.Job(dataset, method, seed, arm, c)
        state[job.key].update(
            status="completed",
            accepted={
                "c": c,
                "pair_identity": f"pair-{c}-{seed}",
                "environment_identity": "env",
                "metrics": {"PA": _metrics(value), "OA": _metrics(value)},
                "elapsed_seconds": 1.0,
                "peak_gpu_bytes": 128,
                "peak_rss_bytes": 32,
            },
        )


def _write_receipt(output, job):
    output.mkdir()
    model = output / "weights"
    model.write_bytes(b"persistent checkpoint")
    references = {"path": str(model), "sha256": file_hash(model), "persistent": True}
    pa = "PA+clean-support" if job.method == "self_pu_full_meta" else "PA"
    metrics = {pa: _metrics(0.72), "OA": _metrics(0.75)}
    pair = {
        "study": job.study,
        "dataset": job.dataset,
        "method": job.method,
        "seed": job.seed,
        "mode": "full",
        "c": job.c,
        "sampling": "os",
        "source_commit": COMMIT,
    }
    env = {"cuda_available": True, "gpu_devices": [{"index": 0, "name": MODEL}]}
    manifest = output / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "seed": job.seed,
                "failures": [],
                "paired_study": pair,
                "paired_arm": job.arm,
                "environment": env,
                "checkpoint_replay_verified": True,
                "selection": {key: {"checkpoint": references} for key in metrics},
                "test_results": metrics,
            }
        ),
        encoding="utf-8",
    )
    receipt = {
        **job.identity(),
        "schema_version": 1,
        "mode": "full",
        "study": job.study,
        "source_commit": COMMIT,
        "pair_identity": strict_canonical_hash(pair),
        "environment_identity": strict_canonical_hash(env),
        "environment": env,
        "metrics": metrics,
        "manifest_sha256": file_hash(manifest),
        "checkpoints": [references],
        "elapsed_seconds": 12.0,
        "peak_gpu_bytes": 128,
        "peak_rss_bytes": 32,
    }
    (output / "accepted.json").write_text(json.dumps(receipt), encoding="utf-8")
    return receipt


def test_basic_dry_run_has_exact_grid_without_touching_host(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(campaign, "gpu_snapshot", lambda: pytest.fail("read GPU"))
    monkeypatch.setattr(campaign, "source_commit", lambda: pytest.fail("read git"))
    root = tmp_path / "untouched"
    assert campaign.main(["--dry-run", "--root", str(root), "--data-root", str(tmp_path)]) == 0
    grid = json.loads(capsys.readouterr().out)
    assert len(grid) == len({tuple(row.values()) for row in grid}) == 120
    assert [row["arm"] for row in grid[:2]] == ["frozen", "trainable"]
    assert {row["c"] for row in grid} == {0.3}
    assert campaign.Job("cifar10", "robust_pu", 0, "frozen").key == (
        "cifar10/robust_pu/seed0/frozen"
    )
    assert not root.exists()


def test_multi_rate_dry_run_has_240_distinct_fits_without_touching_host(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(campaign, "gpu_snapshot", lambda: pytest.fail("read GPU"))
    monkeypatch.setattr(campaign, "source_commit", lambda: pytest.fail("read git"))
    root = tmp_path / "untouched"
    assert (
        campaign.main(
            [
                "--dry-run",
                "--root",
                str(root),
                "--data-root",
                str(tmp_path),
                "--c-values",
                "0.1,0.5",
            ]
        )
        == 0
    )
    grid = json.loads(capsys.readouterr().out)
    assert len(grid) == len({campaign.Job(**row).key for row in grid}) == 240
    for c in (0.1, 0.5):
        subgrid = [row for row in grid if row["c"] == c]
        assert len(subgrid) == 120
        assert {row["dataset"] for row in subgrid} == set(campaign.DATASETS)
        assert {row["method"] for row in subgrid} == set(campaign.METHODS)
        assert {row["seed"] for row in subgrid} == set(range(5))
        assert {row["arm"] for row in subgrid} == set(campaign.ARMS)
    assert not root.exists()


@pytest.mark.parametrize("value", ("", "0.1,0.10", "0.4", "0.1,nan"))
def test_rejects_duplicate_or_unsupported_label_rates(value):
    with pytest.raises(campaign.argparse.ArgumentTypeError, match="expected unique"):
        campaign._parse_rates(value)


def test_worker_invocation_preserves_dispatched_label_rate(tmp_path):
    job = campaign.Job("cifar10", "robust_pu", 0, "frozen", 0.5)
    args = campaign._workspace_args(
        job, {"python": sys.executable, "data_root": str(tmp_path)}, tmp_path / "out"
    )
    assert args[args.index("--c") + 1] == "0.5"


def test_guard_gpu_busy_compute_even_when_used_and_utilization_look_idle(monkeypatch):
    def output(args):
        if "--query-compute-apps=gpu_uuid,pid" in args:
            return f"{GPU}, 2135"
        return f"1, {GPU}, NVIDIA RTX A6000, 1, 0"

    monkeypatch.setattr(campaign, "_output", output)
    [device] = campaign.gpu_snapshot()
    assert device.compute_pids == (2135,)
    assert not device.idle


def test_invalid_nvml_snapshot_is_not_available(monkeypatch):
    answer = iter([f"1, {GPU}, NVIDIA RTX A6000, 1, 0", "unknown-card, 323"])
    monkeypatch.setattr(campaign, "_output", lambda args: next(answer))
    with pytest.raises(ValueError, match="inconsistent physical"):
        campaign.gpu_snapshot()


def test_canary_gate_uses_matched_pair_dependencies_not_accuracy():
    state = _state()
    enabled = {"robust_pu", "split_pu"}
    job = campaign.Job("cifar10", "robust_pu", 1, "frozen")
    assert campaign.waiting_reason(job, state, enabled, 0) == (
        "seed-zero paired canary not accepted"
    )
    _set_pair(state, "cifar10", 0)
    canary_t = campaign.Job("cifar10", "robust_pu", 0, "trainable")
    state[canary_t.key]["accepted"]["metrics"] = {"PA": _metrics(0.1), "OA": _metrics(0.1)}
    assert campaign.waiting_reason(job, state, enabled, 0) is None
    state[canary_t.key]["accepted"]["environment_identity"] = "different"
    assert campaign.waiting_reason(job, state, enabled, 0).startswith("unmatched paired receipt")
    other = campaign.Job("cifar10", "split_pu", 0, "frozen")
    assert campaign.waiting_reason(other, state, enabled, 0) is None


def test_fashion_waits_until_enabled_cifar_family_is_complete_or_isolated():
    state = _state()
    for seed in range(5):
        _set_pair(state, "cifar10", seed)
    enabled = {"robust_pu", "dist_pu"}
    job = campaign.Job("fashion_mnist", "robust_pu", 0, "trainable")
    assert campaign.waiting_reason(job, state, enabled, 0) == (
        "waiting for enabled CIFAR families to complete or be isolated"
    )
    failed = campaign.Job("cifar10", "dist_pu", 0, "trainable")
    state[failed.key]["status"] = "failed"
    assert campaign.waiting_reason(job, state, enabled, 0) is None
    assert "failed fit" in campaign.waiting_reason(
        campaign.Job("fashion_mnist", "dist_pu", 0, "trainable"), state, enabled, 0
    )


def test_cross_rate_pair_neither_releases_a_canary_nor_holds_another_rate():
    state = _state((0.1, 0.5))
    enabled = {"robust_pu"}
    for seed in range(5):
        _set_pair(state, "cifar10", seed, c=0.1)
    first = campaign.Job("cifar10", "robust_pu", 1, "frozen", 0.1)
    second = campaign.Job("cifar10", "robust_pu", 1, "frozen", 0.5)
    fashion = campaign.Job("fashion_mnist", "robust_pu", 0, "frozen", 0.5)
    assert campaign.waiting_reason(first, state, enabled, 0) is None
    assert campaign.waiting_reason(second, state, enabled, 0) == (
        "seed-zero paired canary not accepted"
    )
    assert campaign.waiting_reason(fashion, state, enabled, 0) == (
        "CIFAR five paired seeds not accepted"
    )
    for arm in campaign.ARMS:
        wrong = campaign.Job("cifar10", "robust_pu", 0, arm, 0.1)
        right = campaign.Job("cifar10", "robust_pu", 0, arm, 0.5)
        state[right.key] = state[wrong.key].copy()
    assert campaign.waiting_reason(second, state, enabled, 0).startswith("unmatched paired receipt")
    _set_pair(state, "cifar10", 0, c=0.5)
    state[first.key]["status"] = "failed"
    assert campaign.waiting_reason(second, state, enabled, 0) is None
    assert campaign.waiting_reason(first, state, enabled, 0).startswith("failed fit")


def test_method_readiness_is_explicit_per_rate(tmp_path):
    ready = tmp_path / "ready.json"
    args = Namespace(methods="", ready_file=ready)
    ready.write_text(json.dumps({"source_commit": COMMIT, "methods": ["robust_pu"]}))
    assert campaign._read_enabled(args, COMMIT, (0.3,)) == {0.3: {"robust_pu"}}
    with pytest.raises(ValueError, match="rate-specific"):
        campaign._read_enabled(args, COMMIT, (0.1, 0.5))
    ready.write_text(json.dumps({"source_commit": COMMIT, "methods_by_c": {"0.1": ["robust_pu"]}}))
    assert campaign._read_enabled(args, COMMIT, (0.1, 0.5)) == {
        0.1: {"robust_pu"},
        0.5: set(),
    }


def test_rejects_cross_rate_receipt_and_mismatched_hashed_manifest(tmp_path):
    first = campaign.Job("cifar10", "robust_pu", 0, "frozen", 0.1)
    second = campaign.Job("cifar10", "robust_pu", 0, "frozen", 0.5)
    root = tmp_path / "result"
    receipt = _write_receipt(root, first)
    assert campaign.verify_receipt(first, root, COMMIT, MODEL) == receipt
    with pytest.raises(ValueError, match="wrong experiment identity"):
        campaign.verify_receipt(second, root, COMMIT, MODEL)
    receipt["study"] = second.study
    accepted_path = root / "accepted.json"
    accepted_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="wrong labeling rate"):
        campaign.verify_receipt(second, root, COMMIT, MODEL)
    receipt["c"] = second.c
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["paired_study"]["study"] = second.study
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    receipt["manifest_sha256"] = file_hash(manifest_path)
    receipt["pair_identity"] = strict_canonical_hash(manifest["paired_study"])
    accepted_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="wrong paired design"):
        campaign.verify_receipt(second, root, COMMIT, MODEL)


def test_accepts_c03_legacy_receipt_without_redundant_label_rate(tmp_path):
    job = campaign.Job("cifar10", "robust_pu", 0, "frozen")
    root = tmp_path / "legacy"
    receipt = _write_receipt(root, job)
    del receipt["c"]
    (root / "accepted.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert campaign.verify_receipt(job, root, COMMIT, MODEL) == receipt


def test_full_meta_receipt_requires_correct_selection_and_replays_artifact_identity(tmp_path):
    job = campaign.Job("cifar10", "self_pu_full_meta", 3, "frozen")
    root = tmp_path / "result"
    expected = _write_receipt(root, job)
    assert campaign.verify_receipt(job, root, COMMIT, MODEL) == expected
    assert set(expected["metrics"]) == {"PA+clean-support", "OA"}
    (root / "weights").write_bytes(b"unexpected checkpoint")
    with pytest.raises(ValueError, match="selected checkpoint digest mismatch"):
        campaign.verify_receipt(job, root, COMMIT, MODEL)


def test_rejects_unrelated_checkpoint_even_when_digest_matches(tmp_path):
    job = campaign.Job("cifar10", "robust_pu", 0, "trainable")
    root = tmp_path / "result"
    receipt = _write_receipt(root, job)
    unrelated = root / "extra_weights"
    unrelated.write_bytes(b"persistent but not selected")
    receipt["checkpoints"] = [{"path": str(unrelated), "sha256": file_hash(unrelated)}]
    (root / "accepted.json").write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="do not cover distinct PA/OA"):
        campaign.verify_receipt(job, root, COMMIT, MODEL)


@pytest.mark.skipif(sys.platform != "linux", reason="local host campaign uses flock")
def test_retry_once_even_if_controller_died_before_attempt_folder(tmp_path):
    job = campaign.Job("cifar10", "robust_pu", 0, "frozen")
    row = _state()[job.key]
    row.update(
        status="running",
        attempts=[{"root": str(tmp_path / "unlaunched"), "gpu": GPU, "launched_at": 0}],
    )
    campaign._reconcile(job, row, {}, 240)
    assert row["status"] == "pending"
    assert row["not_before"] == 240 + campaign.RETRY_BACKOFF_SECONDS
    root = tmp_path / "second"
    root.mkdir()
    row["status"] = "running"
    row["attempts"].append({"root": str(root), "gpu": GPU, "launched_at": 420})
    (root / "exit.json").write_text('{"exit_code":1}', encoding="utf-8")
    campaign._reconcile(job, row, {}, 421)
    assert row["status"] == "failed"
    assert len(row["attempts"]) == 2


@pytest.mark.skipif(sys.platform != "linux", reason="local host campaign uses flock")
def test_restart_does_not_treat_a_live_worker_as_failed(tmp_path):
    job = campaign.Job("cifar10", "robust_pu", 0, "frozen")
    row = _state()[job.key]
    row.update(status="running", attempts=[{"root": str(tmp_path), "gpu": GPU, "launched_at": 0}])
    with campaign._lock(tmp_path / "worker.lock"):
        campaign._reconcile(job, row, {}, 300)
    assert row["status"] == "running"


def test_five_seed_summary_never_mixes_hardware_or_missing_pairs(tmp_path):
    state = _state()
    for seed in range(4):
        _set_pair(state, "cifar10", seed)
    report = campaign.write_summary(tmp_path, state)
    assert report["paired_seed_count"] == 4
    assert report["five_seed_metric_rows"] == 0
    _set_pair(state, "cifar10", 4)
    report = campaign.write_summary(tmp_path, state)
    assert report["five_seed_metric_rows"] == 10
    with (tmp_path / "paired_five_seed.csv").open(encoding="utf-8-sig") as stream:
        result = next(csv.DictReader(stream))
    assert result["wins"] == "5"
    assert float(result["delta_mean"]) == pytest.approx(0.1)
    for arm in campaign.ARMS:
        job = campaign.Job("cifar10", "robust_pu", 4, arm)
        state[job.key]["accepted"]["environment_identity"] = "another-env"
    assert campaign.write_summary(tmp_path, state)["five_seed_metric_rows"] == 0


def test_summaries_keep_metrics_resources_and_status_separate_by_rate(tmp_path):
    rates = (0.1, 0.5)
    state = _state(rates)
    for seed in range(4):
        _set_pair(state, "cifar10", seed, c=0.1)
    _set_pair(state, "cifar10", 4, c=0.5)
    report = campaign.write_summary(tmp_path, state, rates)
    assert report["fit_count"] == 240
    assert report["paired_seed_count"] == 5
    assert report["five_seed_metric_rows"] == 0
    assert report["by_c"]["0.1"]["counts"] == {"completed": 8, "pending": 112}
    assert report["by_c"]["0.5"]["counts"] == {"completed": 2, "pending": 118}
    _set_pair(state, "cifar10", 4, c=0.1)
    report = campaign.write_summary(tmp_path, state, rates)
    assert report["by_c"]["0.1"]["five_seed_metric_rows"] == 10
    assert report["by_c"]["0.5"]["five_seed_metric_rows"] == 0
    for filename, expected in (
        ("paired_per_seed.csv", {"0.1", "0.5"}),
        ("paired_resources.csv", {"0.1", "0.5"}),
        ("paired_five_seed.csv", {"0.1"}),
    ):
        with (tmp_path / filename).open(encoding="utf-8-sig") as stream:
            assert {row["c"] for row in csv.DictReader(stream)} == expected


@pytest.mark.parametrize(
    ("rates", "methods", "expected"),
    [
        ((0.3,), ("robust_pu",), {"completed": 20, "held": 100}),
        ((0.1, 0.5), campaign.METHODS, {"completed": 240}),
    ],
)
def test_campaign_advances_all_enabled_work_and_keeps_unapproved_methods_held(
    monkeypatch, tmp_path, rates, methods, expected
):
    config = Namespace(
        root=tmp_path,
        methods=",".join(methods),
        ready_file=None,
        gpu_model=MODEL,
        gpus=(1, 2, 3, 4, 5),
        max_parallel=4,
        poll_seconds=2,
    )
    monkeypatch.setattr(campaign, "source_commit", lambda: COMMIT)
    monkeypatch.setattr(campaign.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        campaign,
        "gpu_snapshot",
        lambda: [campaign.GPU(i, f"GPU-{i}", MODEL, 1, 0, ()) for i in config.gpus],
    )
    monkeypatch.setattr(
        campaign.shutil,
        "disk_usage",
        lambda _: Namespace(free=5 * campaign.MIN_DISK_BYTES),
    )
    dispatched = []
    leased = set()

    def launch(job, row, device, _config, _state_path, _state):
        dispatched.append(job)
        assert device.uuid not in leased
        assert len(leased) < config.max_parallel
        leased.add(device.uuid)
        row.update(status="running", attempts=[{"gpu": device.uuid}])

    def reconcile(job, row, _config, _now):
        leased.remove(row["attempts"][-1]["gpu"])
        row.update(
            status="completed",
            accepted={
                "c": job.c,
                "pair_identity": f"{job.dataset}/{job.method}/{job.c}/{job.seed}",
                "environment_identity": "fixed-env",
                "metrics": {"PA": _metrics(0.7), "OA": _metrics(0.8)},
                "elapsed_seconds": 1.0,
                "peak_gpu_bytes": 128,
                "peak_rss_bytes": 32,
            },
        )

    monkeypatch.setattr(campaign, "_launch", launch)
    monkeypatch.setattr(campaign, "_reconcile", reconcile)
    assert campaign.campaign_loop(config, {"source_commit": COMMIT, "c_values": list(rates)}) == (
        2 if "held" in expected else 0
    )
    assert not leased
    assert len(dispatched) == len({job.key for job in dispatched}) == expected["completed"]
    assert {job.method for job in dispatched} == set(methods)
    for c in rates:
        wave = [job for job in dispatched if job.c == c]
        assert all(job.dataset == "cifar10" for job in wave[: len(wave) // 2])
        assert all(job.dataset == "fashion_mnist" for job in wave[len(wave) // 2 :])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"] == expected
    assert summary["complete"] is ("held" not in expected)
