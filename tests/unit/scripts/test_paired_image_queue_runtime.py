"""Shared-card admission, backfill and visibility without real GPU allocation."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts import run_paired_image_queue as queue

pytestmark = pytest.mark.unit


def gpu(index=5, *, used=33000, free=16000, util=0, pids=(123,)):
    return dict(
        index=index,
        uuid=f"GPU-{index}",
        name="test GPU",
        used_mib=used,
        free_mib=free,
        util=util,
        pids=list(pids),
    )


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    rows = [
        dict(
            job_index=i,
            dataset="adni",
            method=m,
            c=0.3,
            seed=0,
            mode="probe",
            directory=f"{m}/0",
            study="test",
        )
        for i, m in enumerate(("robust_pu", "self_pu", "split_pu"))
    ]
    manifest = dict(
        plan=rows,
        source_commit="commit",
        device="cuda",
        gpus=[5, 6],
        max_parallel=2,
        max_attempts=2,
        poll_seconds=2,
        policy=dict(share=True, min_free_mib=16384, max_util=20, stable_seconds=30),
    )
    state = {str(r["job_index"]): dict(status="pending", attempts=[]) for r in rows}
    monkeypatch.setattr(queue, "source_commit", lambda **kwargs: "commit")
    launched = []

    def launch(root, manifest, state, row, device, required):
        launched.append((row["job_index"], device["index"], required))
        item = state[str(row["job_index"])]
        item.update(status="running", attempts=[dict(gpu=device, launched_at=0)])

    monkeypatch.setattr(queue, "launch", launch)
    return tmp_path, manifest, state, launched


def test_basic_determ_full_parallel_backfill_uses_allowlist(campaign, monkeypatch):
    root, manifest, state, launched = campaign
    devices = [gpu(i, used=0, free=49000, pids=()) for i in (0, 5, 6)]
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: devices)
    stable = {}
    queue.dispatch(root, manifest, state, stable, 0)
    assert launched == [(0, 5, 16384), (1, 6, 16384)]
    queue.dispatch(root, manifest, state, stable, 1)
    assert len(launched) == 2
    state["0"].update(status="completed", accepted={"peak_gpu_mib": 1000})
    queue.dispatch(root, manifest, state, stable, 2)
    assert launched[-1] == (2, 5, 16384)


def test_edge_shared_memory_skips_unfit_head_and_requires_stability(campaign, monkeypatch):
    root, manifest, state, launched = campaign
    manifest["plan"][1]["method"] = "split_pu"
    state["2"].update(
        status="completed", accepted={"peak_gpu_mib": 1000}, attempts=[{"gpu": gpu()}]
    )
    device = gpu()
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: [device])
    stable = {}
    queue.dispatch(root, manifest, state, stable, 0)
    assert not launched
    queue.dispatch(root, manifest, state, stable, 29)
    assert not launched
    queue.dispatch(root, manifest, state, stable, 30)
    assert launched == [(1, 5, 4096)]


@pytest.mark.parametrize("interruption", ["busy", "missing", "pause"])
def test_param_edge_stability_resets_after_interruptions(campaign, monkeypatch, interruption):
    root, manifest, state, launched = campaign
    device = gpu(free=20000)
    devices = [device]
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: devices)
    stable = {}
    queue.dispatch(root, manifest, state, stable, 0)
    if interruption == "busy":
        device["util"] = 99
    elif interruption == "missing":
        devices.clear()
    else:
        (root / "PAUSE").touch()
    queue.dispatch(root, manifest, state, stable, 29)
    assert not stable and not launched
    devices[:] = [gpu(free=20000)]
    if interruption == "pause":
        (root / "PAUSE").unlink()
    queue.dispatch(root, manifest, state, stable, 31)
    assert not launched
    queue.dispatch(root, manifest, state, stable, 61)
    assert len(launched) == 1


def test_param_sharing_disabled_and_insufficient_free_memory(campaign):
    _, manifest, _, _ = campaign
    assert not queue.admissible(gpu(), 16384, manifest["policy"])
    assert queue.admissible(gpu(), 4096, manifest["policy"])
    assert not queue.admissible(gpu(), 4096, manifest["policy"] | {"share": False})
    assert not queue.admissible(gpu(used=0, free=3000, pids=()), 4096, manifest["policy"])


def test_param_memory_estimate_uses_matching_hardware_and_method(campaign):
    _, manifest, state, _ = campaign
    state["0"].update(
        status="completed", attempts=[{"gpu": gpu()}], accepted={"peak_gpu_mib": 1500}
    )
    assert queue.required_mib(manifest["plan"][0], gpu(), state, manifest) == 5120
    assert queue.required_mib(manifest["plan"][1], gpu(), state, manifest) == 16384
    other = gpu() | {"name": "other GPU"}
    assert queue.required_mib(manifest["plan"][0], other, state, manifest) == 16384


def test_edge_worker_rechecks_gpu_before_any_native_training(tmp_path, monkeypatch):
    row = {"job_index": 0, "mode": "probe"}
    queue.write(
        tmp_path / "launch.json",
        {
            "row": row,
            "manifest": {
                "source_commit": "commit",
                "device": "cuda",
                "policy": {"share": True, "max_util": 20},
            },
            "gpu": gpu(),
            "required_mib": 16384,
            "queue_root": str(tmp_path),
            "directory": str(tmp_path),
        },
    )
    queue.write(
        tmp_path / "queue_state.json",
        {"0": {"status": "running", "attempts": [{"directory": str(tmp_path)}]}},
    )
    monkeypatch.setattr(queue, "lease", lambda path: nullcontext(None))
    monkeypatch.setattr(queue, "source_commit", lambda **kwargs: "commit")
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: [gpu(util=99)])

    def forbidden(*args, **kwargs):
        pytest.fail("training must not start on a failed GPU recheck")

    monkeypatch.setattr(queue.subprocess, "run", forbidden)
    assert queue.worker(tmp_path) == 1
    assert queue.read(tmp_path / "exit.json")["deferred"]


def test_basic_worker_calls_only_unified_pair_entry(tmp_path, monkeypatch):
    row = {"job_index": 3, "mode": "probe"}
    arguments = ["--dataset", "adni", "--survey-grid", "--c", ".3", "--probe"]
    spec = {
        "row": row,
        "manifest": {
            "source_commit": "commit",
            "device": "cuda",
            "python": "python",
            "arguments": arguments,
            "policy": {"share": True, "max_util": 20},
        },
        "gpu": gpu(),
        "required_mib": 4096,
        "queue_root": str(tmp_path),
    }
    queue.write(tmp_path / "launch.json", spec)
    queue.write(
        tmp_path / "queue_state.json",
        {"3": {"status": "running", "attempts": [{"directory": str(tmp_path)}]}},
    )
    monkeypatch.setattr(queue, "lease", lambda path: nullcontext(SimpleNamespace(fileno=lambda: 9)))
    monkeypatch.setattr(queue, "source_commit", lambda **kwargs: "commit")
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: [gpu()])
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(queue.subprocess, "run", run)
    assert queue.worker(tmp_path) == 0
    command, kwargs = calls[0]
    assert command[:3] == ["python", "-m", "scripts.run_survey_paired_image"]
    assert command[3 : 3 + len(arguments)] == arguments
    assert command[-6:] == [
        "--device",
        "cuda",
        "--job-index",
        "3",
        "--output",
        str(tmp_path / "output"),
    ]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-5"
    assert kwargs["pass_fds"] == (9,)


def test_edge_snapshot_error_keeps_pending_visible(campaign, monkeypatch):
    root, manifest, state, _ = campaign

    def failed():
        raise OSError("telemetry unavailable")

    monkeypatch.setattr(queue, "gpu_snapshot", failed)
    assert queue.loop(root, manifest, state, once=True) == 0
    summary = queue.read(root / "summary.json")
    assert summary["dispatch_error"] == "telemetry unavailable"
    assert summary["counts"] == {"pending": 3}
    assert not summary["complete"]


def test_basic_status_is_readonly_and_shows_epochs_and_card(campaign, monkeypatch, capsys):
    root, manifest, state, launched = campaign
    monkeypatch.setattr(queue, "gpu_snapshot", lambda: [gpu()])
    logroot = root / "attempt" / "output" / manifest["plan"][0]["directory"] / "frozen"
    logroot.mkdir(parents=True)
    (logroot / "epochs.log").write_text("epoch_complete 0\nepoch_complete 1\n", encoding="utf-8")
    state["0"].update(
        status="running",
        attempts=[{"gpu": gpu(), "directory": str(root / "attempt"), "launched_at": 0}],
    )
    queue.write(root / "queue_manifest.json", manifest)
    queue.write(root / "queue_state.json", state)
    queue.write(
        root / "summary.json",
        dict(
            updated_at=0,
            counts={"running": 1, "pending": 2},
            complete=False,
            paused=False,
            dispatch_error=None,
        ),
    )
    before = (root / "queue_state.json").read_bytes()
    assert queue.main(["--root", str(root), "--status"]) == 0
    text = capsys.readouterr().out
    assert "epoch_complete 1" in text and "device=5" in text and "USED/FREE" in text
    assert (root / "queue_state.json").read_bytes() == before


def test_basic_summary_excludes_partial_and_failed_attempts(campaign, monkeypatch):
    from scripts import summarize_paired_image as native

    root, manifest, state, _ = campaign
    state["0"].update(status="completed", accepted={"pair_path": str(root / "chosen/pair.json")})
    state["1"].update(status="failed", attempts=[{"directory": str(root / "bad")}])
    queue.write(root / "queue_manifest.json", manifest)
    queue.write(root / "queue_state.json", state)
    checked = []
    monkeypatch.setattr(queue, "verify", lambda row, directory, commit: checked.append(directory))

    def pairs(paths):
        assert paths == [root / "chosen"]
        return iter([])

    monkeypatch.setattr(native, "_verified_pairs", pairs)
    report = queue.summarize(root)
    assert checked == [root / "chosen"]
    assert report["queue_counts"] == {"completed": 1, "failed": 1, "pending": 1}
    assert not report["queue_complete"]
