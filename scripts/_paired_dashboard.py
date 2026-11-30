"""Read-only projection of a unified paired-image queue for the local dashboard."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path

from scripts import run_paired_image_queue as queue

STATUSES = ("pending", "running", "completed", "failed", "held")
TAIL_BYTES = 8192
TAIL_LINES = 40


def _inside(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("path outside the selected queue root")
    return resolved


def _read(root, path):
    with _inside(root, path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _number(value, label, *, minimum=0):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
    ):
        raise ValueError(f"invalid {label}")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid {label}")
    return value


def _optional_text(value, label):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"invalid {label}")
    return value


def _validate(manifest, state):
    if manifest["schema"] != "unified-paired-image-queue-v1":
        raise ValueError("unsupported queue schema; archived queues are not converted")
    rows = manifest["plan"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("queue plan must be a nonempty list")
    _text(manifest["source_commit"], "source_commit")
    if manifest["device"] not in ("cuda", "cpu"):
        raise ValueError("invalid device")
    _number(manifest["poll_seconds"], "poll_seconds", minimum=2)
    _number(manifest["max_parallel"], "max_parallel", minimum=1)
    if not isinstance(manifest["gpus"], list) or any(
        type(index) is not int or index < 0 for index in manifest["gpus"]
    ):
        raise ValueError("invalid GPU allowlist")
    if not isinstance(state, dict) or set(state) != {str(i) for i in range(len(rows))}:
        raise ValueError("queue state does not cover the plan")
    for index, row in enumerate(rows):
        if type(row["job_index"]) is not int or row["job_index"] != index:
            raise ValueError("queue plan indices must be consecutive")
        for key in ("dataset", "method", "study", "directory"):
            _text(row[key], key)
        if type(row["seed"]) is not int or row["seed"] < 0:
            raise ValueError("invalid seed")
        if _number(row["c"], "c") > 1 or row["mode"] not in ("full", "probe"):
            raise ValueError("invalid c or mode")
        item = state[str(index)]
        if item["status"] not in STATUSES or not isinstance(item["attempts"], list):
            raise ValueError("invalid queue status or attempts")
        for key in ("error", "reason"):
            _optional_text(item.get(key), key)
        if item.get("not_before") is not None:
            _number(item["not_before"], "retry time")
        for attempt in item["attempts"]:
            _text(attempt["directory"], "attempt directory")
            _number(attempt["launched_at"], "launch time")
            gpu = attempt["gpu"]
            if gpu is not None and (
                type(gpu["index"]) is not int or gpu["index"] < 0 or not gpu.get("uuid")
            ):
                raise ValueError("invalid attempt GPU")
        if item["status"] in ("running", "completed") and not item["attempts"]:
            raise ValueError("running/completed pair has no attempt")
        if item["status"] == "completed":
            _number(item["accepted"]["elapsed_seconds"], "accepted elapsed time")
            _text(item["accepted"]["pair_path"], "accepted pair path")


def _tail(root, path):
    """Read a bounded suffix; never follow an artifact outside the chosen root."""
    target = _inside(root, path)
    try:
        with target.open("rb") as stream:
            size = stream.seek(0, 2)
            offset = max(0, size - TAIL_BYTES)
            stream.seek(offset)
            value = stream.read(TAIL_BYTES).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    if offset:
        value = value.partition("\n")[2]
    return "\n".join(value.splitlines()[-TAIL_LINES:])


def _arms(root, row, attempt, warnings):
    arms = []
    for name in ("frozen", "trainable"):
        arm = dict(
            name=name,
            status="pending",
            progress="暂无 epoch 日志；可能在准备中或尚未写入",
            log_tail="",
        )
        if attempt:
            folder = Path(attempt["directory"]) / "output" / row["directory"] / name
            try:
                arm["log_tail"] = _tail(root, folder / "epochs.log")
                if _inside(root, folder / "accepted.json").is_file():
                    arm.update(status="receipt", progress="单臂回执已写入；整对验收以队列为准")
                elif arm["log_tail"]:
                    arm.update(status="progress", progress=arm["log_tail"].splitlines()[-1])
            except (OSError, ValueError) as exc:
                arm.update(status="unavailable", progress=f"日志不可读取：{exc}")
                warnings.append(f"任务 {row['job_index']} / {name}: {exc}")
        arms.append(arm)
    return arms


def _job(root, row, item, state, rows, now, warnings):
    attempt = item["attempts"][-1] if item["attempts"] else None
    reason = item.get("reason")
    if item["status"] in ("pending", "held"):
        reason = reason or queue.gate(row, state, rows)
    elapsed = None
    if item["status"] == "completed":
        elapsed = item["accepted"]["elapsed_seconds"]
    elif attempt and item["status"] == "running":
        elapsed = max(0, now - attempt["launched_at"])
    console = ""
    if attempt:
        try:
            console = _tail(root, Path(attempt["directory"]) / "console.log")
        except (OSError, ValueError) as exc:
            console = f"日志不可读取：{exc}"
            warnings.append(f"任务 {row['job_index']} / console: {exc}")
    gpu = attempt["gpu"] if attempt else None
    return {
        **{key: row[key] for key in ("job_index", "dataset", "method", "seed", "c", "mode")},
        "status": item["status"],
        "reason": reason,
        "error": item.get("error"),
        "attempt_count": len(item["attempts"]),
        "device": f"GPU {gpu['index']}" if gpu else ("CPU" if attempt else "未分配"),
        "elapsed_seconds": elapsed,
        "retry_in_seconds": (
            max(0, item["not_before"] - now)
            if item["status"] == "pending" and item.get("not_before") is not None
            else None
        ),
        "arms": _arms(root, row, attempt, warnings),
        "console_tail": console,
    }


def _telemetry(manifest, state, telemetry):
    try:
        devices = []
        for gpu in telemetry():
            for key in ("index", "used_mib", "free_mib", "util"):
                _number(gpu[key], f"GPU {key}")
            if gpu["util"] > 100:
                raise ValueError("GPU utilization exceeds 100%")
            _text(gpu["name"], "GPU name")
            _text(gpu["uuid"], "GPU UUID")
            owned = [
                int(index)
                for index, item in state.items()
                if item["status"] == "running"
                and item["attempts"][-1]["gpu"] is not None
                and item["attempts"][-1]["gpu"]["uuid"] == gpu["uuid"]
            ]
            devices.append(
                {
                    **{key: gpu[key] for key in ("index", "name", "used_mib", "free_mib", "util")},
                    "in_pool": gpu["index"] in manifest["gpus"],
                    "owned_jobs": owned,
                }
            )
        return {"available": True, "error": None, "devices": devices}
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": f"GPU 遥测不可用：{exc}", "devices": []}


def snapshot(root: Path, *, now=None, telemetry=None):
    """Return display evidence only, without touching scheduler state or checkpoints."""
    root = Path(root).resolve()
    now = time.time() if now is None else now
    output = {
        "schema": "paired-image-dashboard-v1",
        "generated_at": now,
        "root": str(root),
        "available": False,
        "error": None,
        "queue": None,
        "jobs": [],
        "telemetry": {"available": False, "error": "队列不可用，未查询 GPU", "devices": []},
        "warnings": [],
    }
    try:
        manifest = _read(root, root / "queue_manifest.json")
        state = _read(root, root / "queue_state.json")
        _validate(manifest, state)
        try:
            summary = _read(root, root / "summary.json")
        except FileNotFoundError:
            summary = {}
        if not isinstance(summary, dict):
            raise ValueError("invalid queue summary")
        updated = summary.get("updated_at")
        if updated is not None:
            _number(updated, "heartbeat time")
        _optional_text(summary.get("dispatch_error"), "dispatch_error")
        age = max(0, now - updated) if updated is not None else None
        counts = dict.fromkeys(STATUSES, 0)
        counts.update(Counter(item["status"] for item in state.values()))
        complete = counts["completed"] == len(state)
        stale = not complete and (age is None or age > max(30, 5 * manifest["poll_seconds"]))
        if stale:
            output["warnings"].append("队列心跳过期或缺失；运行状态可能滞后，请检查后台控制器。")
        modes = sorted({row["mode"] for row in manifest["plan"]})
        if "probe" in modes:
            output["warnings"].append("包含 probe 短测，不属于正式预算实验，不能当作五 seed 结果。")
        output["queue"] = {
            "source_commit": manifest["source_commit"],
            "device": manifest["device"],
            "total": len(state),
            "planned_fits": 2 * len(state),
            "counts": counts,
            "completed_percent": 100 * counts["completed"] / len(state),
            "paused": (root / "PAUSE").exists(),
            "heartbeat_age_seconds": age,
            "stale": stale,
            "complete": complete,
            "dispatch_error": summary.get("dispatch_error"),
            "max_parallel": 1 if manifest["device"] == "cpu" else manifest["max_parallel"],
            "gpus": manifest["gpus"],
            "mode": ", ".join(modes),
            "eta_note": (
                "不推算整队列 ETA：不同方法、阶段与共享 GPU 负载不可直接外推。"
                "运行任务显示墙钟用时，已完成任务显示回执记录的训练用时。"
            ),
        }
        output["jobs"] = [
            _job(
                root,
                row,
                state[str(row["job_index"])],
                state,
                manifest["plan"],
                now,
                output["warnings"],
            )
            for row in manifest["plan"]
        ]
        output["telemetry"] = _telemetry(manifest, state, telemetry or queue.gpu_snapshot)
        output["available"] = True
    except (KeyError, OSError, TypeError, ValueError, AttributeError) as exc:
        output.update(available=False, error=f"无法读取统一队列：{exc}", queue=None, jobs=[])
    return output
