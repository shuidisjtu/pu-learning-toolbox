"""Exercise the local read-only progress example and its acceptance boundary."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
EXAMPLE = Path(__file__).resolve().parents[2] / "examples/minimal/experiment_progress"


@pytest.fixture(scope="module")
def viewer():
    return runpy.run_path(str(EXAMPLE / "show.py"))["main"]


@pytest.mark.parametrize("reject", [False, True], ids=["accepted", "rejected"])
def test_basic_determ_real_callbacks_precede_result_acceptance(tmp_path, monkeypatch, reject):
    torch = pytest.importorskip("torch")
    demo = runpy.run_path(str(EXAMPLE / "train.py"))
    run = demo["run_experiment"]
    output = tmp_path / "run"
    events = output / "events.jsonl"
    accept = demo["accept_manifest"]
    observed = []

    def observe_acceptance(path, **kwargs):
        rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
        observed.extend(rows)
        assert rows[-1] == {"event": "stage_started", "method": "nnpu", "stage": "acceptance"}
        assert [row["epoch"] for row in rows if row["event"] == "epoch_completed"] == [0, 1, 0, 1]
        assert [row["candidate"] for row in rows if row["event"] == "candidate_fit_finished"] == [
            "batch_size=16",
            "batch_size=32",
        ]
        assert not any(row["event"] == "experiment_accepted" for row in rows)
        accept(path, **kwargs)
        if reject:
            raise ValueError("caller rejects the result")

    monkeypatch.setitem(run.__globals__, "accept_manifest", observe_acceptance)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if reject:
            with pytest.raises(ValueError, match="caller rejects the result"):
                run(output)
        else:
            assert run(output) == events
    finally:
        torch.set_num_threads(threads)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert rows[:-1] == observed
    if reject:
        assert rows[-1] == {"event": "experiment_failed", "method": "nnpu", "error": "ValueError"}
    else:
        assert rows[-1] == {
            "event": "experiment_accepted",
            "method": "nnpu",
            "artifact": "manifest.json",
        }
    original = events.read_bytes()
    with pytest.raises(FileExistsError):
        run(output)
    assert events.read_bytes() == original


@pytest.mark.parametrize(
    ("view", "visible", "hidden"),
    [
        ("epoch", "epoch 1 completed", "stage fit started"),
        ("candidate", "candidate training finished", "epoch 1 completed"),
        ("stage", "stage fit started", "candidate training finished"),
    ],
)
def test_param_edge_views_ignore_incomplete_acceptance_and_are_read_only(
    viewer, tmp_path, capsys, view, visible, hidden
):
    events = tmp_path / "events.jsonl"
    rows = [
        {"event": "experiment_started"},
        {"event": "candidate_started", "candidate": "A"},
        {"event": "stage_started", "stage": "fit"},
        {"event": "epoch_completed", "epoch": 1},
        {"event": "candidate_fit_finished", "candidate": "A"},
        {"event": "experiment_accepted", "artifact": "manifest.json"},
    ]
    # Even a syntactically complete final object is unpublished until its newline arrives.
    content = "\n".join(json.dumps({"method": "custom-pu", **row}) for row in rows).encode()
    events.write_bytes(content)
    assert viewer([str(events), "--view", view]) == 0
    rendered = capsys.readouterr().out
    assert visible in rendered and hidden not in rendered
    assert "experiment accepted" not in rendered
    assert "No final acceptance or failure event observed." in rendered
    assert events.read_bytes() == content

    events.write_bytes(content + b"\n")
    assert viewer([str(events), "--view", view]) == 0
    assert "experiment accepted (manifest.json)" in capsys.readouterr().out


def test_edge_missing_log_and_explicit_failure_have_distinct_states(viewer, tmp_path, capsys):
    events = tmp_path / "events.jsonl"
    assert viewer([str(events)]) == 0
    assert "No event log yet" in capsys.readouterr().out
    assert not events.exists()
    events.write_text(
        '{"event":"experiment_failed","method":"nnpu","error":"ValueError"}\n', encoding="utf-8"
    )
    assert viewer([str(events), "--view", "stage"]) == 0
    output = capsys.readouterr().out
    assert "experiment failed (ValueError)" in output
    assert "experiment accepted" not in output
