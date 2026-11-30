"""Native grid delegation, fresh attempts, and paired receipt acceptance."""

import copy
import json
import sys
from pathlib import Path

import pytest

from pu_toolbox.experiment._paired_image_receipts import compare_pair
from pu_toolbox.utils.serialization import file_hash, strict_canonical_hash
from scripts import run_paired_image_queue as queue

pytestmark = pytest.mark.unit


@pytest.fixture
def paired_receipts(tmp_path):
    # Synthetic receipt fixtures only: no claimed training or benchmark results.
    row = dict(
        study="test",
        dataset="adni",
        method="robust_pu",
        seed=0,
        c=0.1,
        mode="probe",
        job_index=0,
        directory="adni/probe/robust_pu/seed_0/c_0.1",
    )
    expected = {k: row[k] for k in queue.IDENTITY}
    identity = expected | {
        "source_commit": "commit",
        "initial_optimized_weights": {"x": "y"},
        "aggregation_settings_sha256": "settings",
    }
    env = {"cuda_available": False}
    directory = tmp_path / "pair"
    for arm, value in (("frozen", 0.6), ("trainable", 0.8)):
        folder = directory / arm
        folder.mkdir(parents=True)
        checkpoint = folder / "selected.pt"
        checkpoint.write_bytes(b"synthetic unit-test checkpoint")
        ck = {"path": str(checkpoint), "sha256": file_hash(checkpoint)}
        metrics = {
            p: dict.fromkeys(("accuracy", "auc", "f1", "precision", "recall"), value)
            for p in ("PA", "OA")
        }
        manifest = {
            "paired_study": identity,
            "paired_arm": arm,
            "environment": env,
            "checkpoint_replay_verified": True,
            "test_results": metrics,
            "checkpoint_prediction_sha256": {"PA": "test", "OA": "test"},
            "selection": {p: {"checkpoint": ck} for p in metrics},
        }
        queue.write(folder / "manifest.json", manifest)
        queue.write(
            folder / "accepted.json",
            expected
            | {
                "arm": arm,
                "source_commit": "commit",
                "metrics": metrics,
                "pair_identity": strict_canonical_hash(identity),
                "environment": env,
                "environment_identity": strict_canonical_hash(env),
                "manifest_sha256": file_hash(folder / "manifest.json"),
                "checkpoints": [ck],
                "elapsed_seconds": 1.5,
                "peak_gpu_bytes": 1024**2,
            },
        )
    queue.write(directory / "pair.json", compare_pair(expected, directory))
    return row, directory


def test_basic_determ_plan_delegates_to_native_cli(capsys):
    argv = ["--dry-run", "--", "--dataset", "adni", "--survey-grid", "--c", "0.1,0.3,0.5"]
    assert queue.main(argv) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 90
    assert {r["dataset"] for r in rows} == {"adni"}
    assert {r["seed"] for r in rows} == set(range(5))
    assert all(r["arms"] == ["frozen", "trainable"] for r in rows)
    assert queue.main(argv) == 0
    assert rows == json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("option", ["--output", "--out=x", "--job-index=3", "--device=cpu"])
def test_param_caller_cannot_override_queue_owned_options(option):
    with pytest.raises(ValueError, match="unsupported forwarded"):
        queue.plan(["--survey-grid", option])


def test_edge_existing_legacy_root_or_changed_manifest_is_refused(tmp_path):
    queue.write(tmp_path / "summary.json", {"complete": True})
    with pytest.raises(ValueError, match="legacy"):
        queue.initialize(tmp_path, {"plan": []})
    root = tmp_path / "new"
    root.mkdir()
    manifest = {"plan": [{"job_index": 0}], "source_commit": "a"}
    state = queue.initialize(root, manifest)
    assert queue.initialize(root, manifest) == state
    with pytest.raises(ValueError, match="changed"):
        queue.initialize(root, manifest | {"source_commit": "b"})
    assert queue.read(tmp_path / "summary.json") == {"complete": True}


def test_basic_verify_uses_native_pair_and_actual_checkpoint_hash(paired_receipts):
    row, directory = paired_receipts
    receipt = queue.verify(row, directory, "commit")
    assert receipt == {
        "pair_path": str(directory / "pair.json"),
        "peak_gpu_mib": 1,
        "elapsed_seconds": 3,
    }
    with pytest.raises(ValueError, match="source commit"):
        queue.verify(row, directory, "other")
    (directory / "frozen" / "selected.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint digest"):
        queue.verify(row, directory, "commit")


def test_edge_tampered_pair_is_not_complete(paired_receipts):
    row, directory = paired_receipts
    pair = queue.read(directory / "pair.json")
    pair["seed"] = 4
    queue.write(directory / "pair.json", pair)
    with pytest.raises(ValueError, match="differs"):
        queue.verify(row, directory, "commit")


def test_basic_determ_gate_is_per_method_rate_and_requested_seed():
    rows = [
        dict(job_index=i, dataset="adni", method="robust_pu", c=0.1, seed=s)
        for i, s in enumerate((3, 2))
    ]
    state = {"0": {"status": "pending"}, "1": {"status": "pending"}}
    assert queue.gate(rows[1], state, rows) is None
    assert queue.gate(rows[0], state, rows).startswith("waiting")
    state["1"]["status"] = "failed"
    assert queue.gate(rows[0], state, rows).startswith("held:")
    state["1"]["status"] = "completed"
    assert queue.gate(rows[0], state, rows) is None


def test_edge_orphan_attempt_is_preserved_and_skipped(tmp_path, monkeypatch):
    orphan = tmp_path / "attempts" / "0" / "001"
    orphan.mkdir(parents=True)
    queue.write(orphan / "launch.json", {"orphan": True})
    state = {"0": {"status": "pending", "attempts": []}}
    monkeypatch.setattr(queue.subprocess, "Popen", lambda *a, **k: None)
    queue.launch(tmp_path, {"arguments": []}, state, {"job_index": 0}, None, 0)
    attempt = state["0"]["attempts"][-1]
    assert Path(attempt["directory"]).name == "002"
    assert queue.read(orphan / "launch.json") == {"orphan": True}
    assert queue.read(tmp_path / "queue_state.json")["0"]["attempts"] == [attempt]


def test_edge_acceptance_failure_is_terminal_not_automatic_retraining(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "leased", lambda path: False)

    def invalid(*args):
        raise ValueError("checkpoint digest mismatch")

    monkeypatch.setattr(queue, "verify", invalid)
    queue.write(tmp_path / "exit.json", {"exit_code": 0})
    item = {"status": "running", "attempts": [{"directory": str(tmp_path), "launched_at": 0}]}
    queue.reconcile({"directory": "native-pair"}, item, "commit", 100, 2)
    assert item["status"] == "failed"
    assert item["error"] == "acceptance: checkpoint digest mismatch"


@pytest.mark.parametrize("deferred,status", [(True, "pending"), (False, "failed")])
def test_param_edge_bounded_retry_does_not_consume_resource_deferral(
    tmp_path, monkeypatch, deferred, status
):
    monkeypatch.setattr(queue, "leased", lambda path: False)
    item = {"status": "running", "attempts": [{"directory": str(tmp_path), "launched_at": 0}]}
    queue.write(tmp_path / "exit.json", {"exit_code": 1, "deferred": deferred})
    queue.reconcile({}, item, "commit", 200, 1)
    assert item["status"] == status
    assert item["not_before"] == 320


def test_edge_live_worker_lease_prevents_duplicate_reconciliation(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "leased", lambda path: True)
    item = {"status": "running", "attempts": [{"directory": str(tmp_path), "launched_at": 0}]}
    before = copy.deepcopy(item)
    queue.reconcile({}, item, "commit", 9999, 2)
    assert item == before


@pytest.mark.skipif(sys.platform != "linux", reason="background leases are Linux-only")
def test_edge_controller_lease_excludes_second_writer(tmp_path):
    path = tmp_path / "controller.lock"
    with queue.lease(path):
        assert queue.leased(path)
        with pytest.raises(BlockingIOError), queue.lease(path):
            pass
    assert not queue.leased(path)
