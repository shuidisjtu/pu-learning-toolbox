"""Read-only queue projections, incomplete evidence and bounded local log access."""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import _paired_dashboard as dashboard

pytestmark = pytest.mark.unit


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def campaign(tmp_path):
    manifest = {
        "schema": "unified-paired-image-queue-v1",
        "source_commit": "test-commit",
        "device": "cuda",
        "gpus": [2],
        "poll_seconds": 2,
        "max_parallel": 2,
        "plan": [
            {
                "job_index": index,
                "dataset": "adni",
                "method": "robust_pu",
                "study": "test",
                "seed": index,
                "c": 0.3,
                "mode": "full",
                "directory": f"adni/seed_{index}",
            }
            for index in range(2)
        ],
    }
    state = {str(index): {"status": "pending", "attempts": []} for index in range(2)}
    save(tmp_path / "queue_manifest.json", manifest)
    save(tmp_path / "queue_state.json", state)
    save(tmp_path / "summary.json", {"updated_at": 99, "complete": False})
    return tmp_path, manifest, state


def attempt(root, *, gpu=True):
    return {
        "directory": str(root / "attempts" / "0" / "001"),
        "gpu": {"index": 2, "uuid": "GPU-2"} if gpu else None,
        "launched_at": 80,
    }


def devices():
    return [
        {
            "index": i,
            "uuid": f"GPU-{i}",
            "name": "Test GPU",
            "used_mib": 1024,
            "free_mib": 40960,
            "util": 55,
        }
        for i in (1, 2)
    ]


def test_basic_determ_pending_counts_and_first_seed_gate(campaign):
    root, _, _ = campaign
    first = dashboard.snapshot(root, now=100, telemetry=devices)
    assert first == dashboard.snapshot(root, now=100, telemetry=devices)
    assert first["available"]
    assert first["queue"]["counts"] == dict(pending=2, running=0, completed=0, failed=0, held=0)
    assert first["queue"]["planned_fits"] == 4
    assert first["jobs"][1]["reason"] == "waiting for first requested seed pair"
    assert first["telemetry"]["devices"][0]["in_pool"] is False
    assert first["telemetry"]["devices"][1]["in_pool"] is True


def test_basic_running_native_logs_and_gpu_assignment(campaign):
    root, _, state = campaign
    run = attempt(root)
    state["0"].update(status="running", attempts=[run])
    save(root / "queue_state.json", state)
    directory = Path(run["directory"])
    folder = directory / "output" / "adni" / "seed_0"
    save(folder / "frozen" / "accepted.json", {})
    (folder / "trainable").mkdir()
    (folder / "trainable" / "epochs.log").write_text("epoch_complete 1\nepoch_complete 2\n")
    (directory / "console.log").write_text("preparing\ntraining\n")
    result = dashboard.snapshot(root, now=100, telemetry=devices)
    job = result["jobs"][0]
    assert job["device"] == "GPU 2"
    assert job["elapsed_seconds"] == 20
    assert job["arms"][0]["status"] == "receipt"
    assert job["arms"][1]["progress"] == "epoch_complete 2"
    assert job["console_tail"] == "preparing\ntraining"
    assert result["telemetry"]["devices"][1]["owned_jobs"] == [0]
    assert not result["queue"]["complete"]


def test_basic_completion_uses_state_not_stale_summary_or_epoch(campaign, monkeypatch):
    root, _, state = campaign
    for item in state.values():
        item.update(status="completed", attempts=[attempt(root)])
        item["accepted"] = {"pair_path": str(root / "pair.json"), "elapsed_seconds": 12}
    save(root / "queue_state.json", state)
    monkeypatch.setattr(dashboard.queue, "verify", lambda *args: pytest.fail("must not rehash"))
    result = dashboard.snapshot(root, now=1000, telemetry=lambda: [])
    assert result["queue"]["complete"]
    assert result["queue"]["completed_percent"] == 100
    assert not result["queue"]["stale"]
    assert result["jobs"][0]["elapsed_seconds"] == 12


@pytest.mark.parametrize(
    "changed",
    ["schema", "missing_state", "status", "empty_plan", "nan", "no_attempt", "no_receipt"],
)
def test_param_edge_malformed_inputs_are_unavailable(campaign, changed):
    root, manifest, state = campaign
    if changed == "schema":
        manifest["schema"] = "old-queue"
    elif changed == "missing_state":
        state.pop("1")
    elif changed == "status":
        state["0"]["status"] = "made_up"
    elif changed == "empty_plan":
        manifest["plan"] = []
    elif changed == "nan":
        manifest["plan"][0]["c"] = float("nan")
    elif changed == "no_attempt":
        state["0"]["status"] = "running"
    else:
        state["0"].update(status="completed", attempts=[attempt(root)])
    save(root / "queue_manifest.json", manifest)
    save(root / "queue_state.json", state)
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert not result["available"]
    assert result["error"]
    assert result["queue"] is None
    assert result["jobs"] == []


@pytest.mark.parametrize("content", [None, "{", "[]", '{"updated_at": "bad"}'])
def test_param_edge_missing_or_corrupt_summary(campaign, content):
    root, _, _ = campaign
    path = root / "summary.json"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert result["available"] is (content is None)
    if content is None:
        assert result["queue"]["stale"]
        assert result["queue"]["heartbeat_age_seconds"] is None


def test_edge_pause_heartbeat_retry_and_failed_gate(campaign):
    root, _, state = campaign
    state["0"].update(status="failed", error="CUDA OOM", attempts=[attempt(root)])
    state["1"]["not_before"] = 300
    save(root / "queue_state.json", state)
    (root / "PAUSE").touch()
    result = dashboard.snapshot(root, now=200, telemetry=lambda: [])
    assert result["queue"]["paused"]
    assert result["queue"]["stale"]
    assert result["jobs"][1]["retry_in_seconds"] == 100
    assert result["jobs"][1]["reason"] == "held: first requested seed failed"
    assert result["jobs"][0]["error"] == "CUDA OOM"


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.TimeoutExpired("nvidia-smi", 10),
        ValueError("invalid snapshot"),
    ],
)
def test_param_telemetry_failure_does_not_hide_queue(campaign, error):
    def broken():
        raise error

    result = dashboard.snapshot(campaign[0], now=100, telemetry=broken)
    assert result["available"]
    assert not result["telemetry"]["available"]
    assert result["telemetry"]["devices"] == []
    assert result["telemetry"]["error"]


def test_edge_escaped_attempt_never_reads_external_log(campaign, tmp_path):
    root, _, state = campaign
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "console.log").write_text("PRIVATE OUTSIDE CONTENT")
    run = attempt(root)
    run["directory"] = str(outside)
    state["0"].update(status="running", attempts=[run])
    save(root / "queue_state.json", state)
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert result["available"]
    assert "PRIVATE OUTSIDE CONTENT" not in json.dumps(result)
    assert result["warnings"]
    assert result["jobs"][0]["arms"][0]["status"] == "unavailable"


def test_edge_symlinked_metadata_is_not_followed(campaign, tmp_path):
    root, _, _ = campaign
    outside = tmp_path.parent / f"{tmp_path.name}-secret.json"
    outside.write_text('{"secret": "PRIVATE OUTSIDE CONTENT"}')
    path = root / "queue_state.json"
    path.unlink()
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert not result["available"]
    assert "outside the selected queue root" in result["error"]
    assert "PRIVATE OUTSIDE CONTENT" not in json.dumps(result)


def test_edge_bounded_tail_and_snapshot_do_not_write(campaign):
    root, _, state = campaign
    run = attempt(root)
    state["0"].update(status="running", attempts=[run])
    save(root / "queue_state.json", state)
    directory = Path(run["directory"])
    directory.mkdir(parents=True)
    (directory / "console.log").write_text("ignored prefix\n" * 3000 + "latest line\n")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    after = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert before == after
    tail = result["jobs"][0]["console_tail"]
    assert tail.endswith("latest line")
    assert len(tail.encode()) <= dashboard.TAIL_BYTES
    assert len(tail.splitlines()) <= dashboard.TAIL_LINES


def test_param_cpu_probe_is_explicit_and_does_not_claim_formal_results(campaign):
    root, manifest, state = campaign
    manifest["device"] = "cpu"
    for row in manifest["plan"]:
        row["mode"] = "probe"
    state["0"].update(status="running", attempts=[attempt(root, gpu=False)])
    save(root / "queue_manifest.json", manifest)
    save(root / "queue_state.json", state)
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert result["queue"]["mode"] == "probe"
    assert result["queue"]["max_parallel"] == 1
    assert result["jobs"][0]["device"] == "CPU"
    assert any("probe" in warning for warning in result["warnings"])
    assert "ETA" in result["queue"]["eta_note"]


def test_edge_nonexistent_root_is_not_created(tmp_path):
    root = tmp_path / "missing"
    result = dashboard.snapshot(root, now=100, telemetry=lambda: [])
    assert not result["available"]
    assert not root.exists()
