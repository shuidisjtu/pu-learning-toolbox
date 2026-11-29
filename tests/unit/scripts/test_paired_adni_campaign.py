"""ADNI-only dispatch, support plumbing and shared-card admission contracts."""
from pathlib import Path

from scripts import run_paired_adni_campaign as queue
from scripts import run_survey_paired_resnet as worker


def test_adni_grid_is_complete_unique_and_seed_zero_gated():
    grid = queue.jobs((0.1, 0.3, 0.5))
    assert len(grid) == len({job.key for job in grid}) == 180
    assert {job.dataset for job in grid} == {"adni"}
    state = {job.key: {"status": "pending", "attempts": []} for job in grid}
    for job in grid:
        reason = queue.waiting_reason(job, state, set(queue.METHODS), 0)
        assert reason == (None if job.seed == 0 else "seed-zero paired canary not accepted")


def test_support_override_reaches_worker(monkeypatch):
    job = queue.Job("adni", "self_pu_full_meta", 0, "trainable", 0.3)
    campaign = {"python": "python", "data_root": "/data", "support_root": "/support"}
    argv = queue._workspace_args(job, campaign, Path("/output"))
    captured = []
    monkeypatch.setattr(worker, "run", captured.append)
    worker.main(argv[3:])
    assert captured[0].support_root == Path("/support")
    assert captured[0].dataset == "adni"
    assert captured[0].probe is False


def test_shared_admission_requires_headroom_and_continuous_samples():
    gpu = queue.GPU(3, "uuid", "NVIDIA RTX A6000", 20000, 10, (123,), 49140)
    history = {}
    for tick in (0, 15, 29):
        assert queue.shared_devices([gpu], set(), history, tick, (3,), gpu.model) == []
    assert queue.shared_devices([gpu], set(), history, 30, (3,), gpu.model) == [gpu]
    assert queue.shared_devices([gpu], {gpu.uuid}, history, 31, (3,), gpu.model) == []
    assert history == {}
    busy = queue.GPU(3, "uuid", gpu.model, 20000, 99, (123,), 49140)
    full = queue.GPU(3, "uuid", gpu.model, 40000, 0, (123,), 49140)
    assert not busy.available and not full.available
