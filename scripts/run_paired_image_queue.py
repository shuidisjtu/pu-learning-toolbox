"""Linux background dispatch for the unified paired-image CLI, not a training recipe."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
ENTRY = "scripts.run_survey_paired_image"
ALLOWED = {
    "--dataset",
    "--method",
    "--seed",
    "--c",
    "--survey-grid",
    "--study",
    "--probe",
    "--split-root",
    "--support-root",
    "--data-root",
}
IDENTITY = ("study", "dataset", "method", "seed", "c", "mode")


def gpu_snapshot():
    base = ["nvidia-smi", "--format=csv,noheader,nounits"]
    devices = subprocess.check_output(
        [*base, "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu"],
        text=True,
        timeout=10,
    )
    processes = subprocess.check_output(
        [*base, "--query-compute-apps=gpu_uuid,pid"],
        text=True,
        timeout=10,
    )
    owners = {}
    for uuid, pid in csv.reader(
        line for line in processes.splitlines() if line and line != "No running processes found"
    ):
        owners.setdefault(uuid.strip(), []).append(int(pid))
    rows = []
    for index, uuid, name, used, total, util in csv.reader(devices.splitlines()):
        rows.append(
            dict(
                index=int(index),
                uuid=uuid.strip(),
                name=name.strip(),
                used_mib=int(used),
                free_mib=int(total) - int(used),
                util=int(util),
                pids=owners.pop(uuid.strip(), []),
            )
        )
    if owners or not rows:
        raise ValueError("inconsistent GPU/process snapshot")
    return rows


def idle(gpu):
    return gpu["used_mib"] < 500 and gpu["util"] <= 10 and not gpu["pids"]


def admissible(gpu, required, policy):
    return gpu["free_mib"] >= required and (
        idle(gpu) or (policy["share"] and gpu["util"] <= policy["max_util"])
    )


def required_mib(row, gpu, state, manifest):
    peaks = [
        state[str(r["job_index"])]["accepted"]["peak_gpu_mib"]
        for r in manifest["plan"]
        if all(r[k] == row[k] for k in ("dataset", "method", "mode"))
        and state[str(r["job_index"])]["status"] == "completed"
        and state[str(r["job_index"])]["attempts"][-1]["gpu"]["name"] == gpu["name"]
    ]
    if not peaks:
        return manifest["policy"]["min_free_mib"]
    return max(4096, math.ceil((2 * max(peaks) + 2048) / 256) * 256)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


@contextmanager
def lease(path):
    import fcntl

    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def leased(path):
    try:
        with lease(path):
            return False
    except BlockingIOError:
        return True


def source_commit(*, full):
    git = ["git", "-C", str(SOURCE)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if full and subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise ValueError("full queue requires clean committed source")
    return commit


def plan(arguments):
    if "--survey-grid" not in arguments:
        raise ValueError("forward --survey-grid after -- to use native job indices")
    for token in arguments:
        if token.startswith("-") and token.split("=", 1)[0] not in ALLOWED:
            raise ValueError(f"unsupported forwarded option: {token}")
    output = subprocess.check_output(
        [sys.executable, "-m", ENTRY, *arguments, "--dry-run"],
        cwd=SOURCE,
        text=True,
    )
    rows = json.loads(output)
    if not rows or [r["job_index"] for r in rows] != list(range(len(rows))):
        raise ValueError("native CLI returned an invalid grid")
    return rows


def initialize(root, manifest):
    target = root / "queue_manifest.json"
    if target.exists():
        if read(target) != manifest:
            raise ValueError("queue settings or source changed; use a fresh output root")
    elif any(p.name != "controller.lock" for p in root.iterdir()):
        raise ValueError("fresh queue root required; legacy runs cannot be imported")
    else:
        write(target, manifest)
    state_path = root / "queue_state.json"
    if state_path.exists():
        state = read(state_path)
    else:
        state = {
            str(r["job_index"]): {"status": "pending", "attempts": []} for r in manifest["plan"]
        }
        write(state_path, state)
    if set(state) != {str(r["job_index"]) for r in manifest["plan"]}:
        raise ValueError("queue state does not cover the native grid")
    return state


def verify(row, directory, commit):
    from pu_toolbox.experiment._paired_image_receipts import ARMS, compare_pair
    from pu_toolbox.utils.serialization import file_hash

    expected = {key: row[key] for key in IDENTITY}
    pair = compare_pair(expected, directory)
    if pair != read(directory / "pair.json"):
        raise ValueError("native pair.json differs from verified arms")
    peaks, elapsed = [], 0
    for arm in ARMS:
        receipt = read(directory / arm / "accepted.json")
        if receipt["source_commit"] != commit:
            raise ValueError("pair belongs to a different source commit")
        manifest = read(directory / arm / "manifest.json")
        actual = {}
        for checkpoint in receipt["checkpoints"]:
            path = Path(checkpoint["path"]).resolve()
            if not path.is_relative_to((directory / arm).resolve()):
                raise ValueError("checkpoint outside this attempt")
            if file_hash(path) != checkpoint["sha256"]:
                raise ValueError("checkpoint digest mismatch")
            actual[str(path)] = checkpoint["sha256"]
        selected = {
            str(Path(v["checkpoint"]["path"]).resolve()): v["checkpoint"]["sha256"]
            for v in manifest["selection"].values()
        }
        if not actual or actual != selected:
            raise ValueError("selected checkpoints do not match retained receipts")
        peaks.append(receipt["peak_gpu_bytes"] / 1024**2)
        elapsed += receipt["elapsed_seconds"]
    return {
        "pair_path": str(directory / "pair.json"),
        "peak_gpu_mib": max(peaks),
        "elapsed_seconds": elapsed,
    }


def reconcile(row, item, commit, now, max_attempts):
    attempt = item["attempts"][-1]
    directory = Path(attempt["directory"])
    if leased(directory / "worker.lock"):
        return
    exit_path = directory / "exit.json"
    if not exit_path.exists() and now - attempt["launched_at"] < 60:
        return
    result = read(exit_path) if exit_path.exists() else {"exit_code": 1, "error": "worker lost"}
    attempt.update(result)
    if result.get("exit_code") == 0:
        try:
            item["accepted"] = verify(row, directory / "output" / row["directory"], commit)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            item.update(status="failed", error=f"acceptance: {exc}")
        else:
            item.update(status="completed", error=None)
    else:
        used = sum(not a.get("deferred", False) for a in item["attempts"])
        item.update(
            status="pending" if used < max_attempts else "failed",
            not_before=now + 120,
            error=result.get("error", "native worker failed"),
        )


def gate(row, state, rows):
    family = [r for r in rows if all(r[k] == row[k] for k in ("dataset", "method", "c"))]
    first = min(family, key=lambda r: r["seed"])
    if first["job_index"] == row["job_index"]:
        return None
    status = state[str(first["job_index"])]["status"]
    if status == "failed":
        return "held: first requested seed failed"
    return None if status == "completed" else "waiting for first requested seed pair"


def launch(root, manifest, state, row, gpu, required):
    item = state[str(row["job_index"])]
    number = len(item["attempts"]) + 1
    while True:
        directory = root / "attempts" / str(row["job_index"]) / f"{number:03d}"
        try:
            directory.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            # A prior controller can exit before recording the reserved directory.
            number += 1
    spec = {
        "manifest": manifest,
        "row": row,
        "gpu": gpu,
        "required_mib": required,
        "queue_root": str(root),
        "directory": str(directory),
    }
    write(directory / "launch.json", spec)
    item.update(status="running", error=None)
    item["attempts"].append({"directory": str(directory), "gpu": gpu, "launched_at": time.time()})
    write(root / "queue_state.json", state)
    try:
        with (directory / "console.log").open("xb") as log:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "scripts.run_paired_image_queue",
                    "--worker",
                    str(directory),
                ],
                cwd=SOURCE,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as exc:
        write(directory / "exit.json", {"exit_code": 1, "error": str(exc)})


def worker(directory):
    spec = read(directory / "launch.json")
    manifest, row = spec["manifest"], spec["row"]
    with lease(directory / "worker.lock") as lock:
        if (directory / "exit.json").exists():
            raise ValueError("attempt already finished")
        result = {"exit_code": 1}
        try:
            active = read(Path(spec["queue_root"]) / "queue_state.json")[str(row["job_index"])]
            if active["status"] != "running" or active["attempts"][-1]["directory"] != str(
                directory
            ):
                raise ValueError("attempt no longer owns this pair")
            if source_commit(full=row["mode"] == "full") != manifest["source_commit"]:
                raise ValueError("source changed after dispatch")
            env = {
                **os.environ,
                "PYTHONPATH": str(SOURCE),
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
            }
            if manifest["device"] == "cuda":
                result["deferred"] = True
                gpu = next((g for g in gpu_snapshot() if g["uuid"] == spec["gpu"]["uuid"]), None)
                if gpu is None or not admissible(gpu, spec["required_mib"], manifest["policy"]):
                    raise ValueError("GPU no longer meets admission policy; no fit started")
                result.pop("deferred")
                env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            command = [
                manifest["python"],
                "-m",
                ENTRY,
                *manifest["arguments"],
                "--device",
                manifest["device"],
                "--job-index",
                str(row["job_index"]),
                "--output",
                str(directory / "output"),
            ]
            result["exit_code"] = subprocess.run(
                command,
                cwd=SOURCE,
                env=env,
                pass_fds=(lock.fileno(),),
                check=False,
            ).returncode
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            result["error"] = str(exc)
        write(directory / "exit.json", result)
    return result["exit_code"]


def dispatch(root, manifest, state, stable, now):
    running = [r["attempts"][-1] for r in state.values() if r["status"] == "running"]
    capacity = 1 if manifest["device"] == "cpu" else manifest["max_parallel"]
    slots = capacity - len(running)
    if slots <= 0 or (root / "PAUSE").exists():
        stable.clear()
        return []
    pending = [
        r
        for r in manifest["plan"]
        if state[str(r["job_index"])]["status"] == "pending"
        and not state[str(r["job_index"])].get("reason")
        and now >= state[str(r["job_index"])].get("not_before", 0)
    ]
    if not pending:
        stable.clear()
        return []
    if source_commit(full=any(r["mode"] == "full" for r in pending)) != manifest["source_commit"]:
        raise ValueError("source changed; refusing new dispatch")
    if manifest["device"] == "cpu":
        launch(root, manifest, state, pending[0], None, 0)
        return []
    devices = gpu_snapshot()
    owned = {a["gpu"]["uuid"] for a in running}
    seen = set()
    for row in pending:
        if slots == 0:
            break
        for gpu in sorted(devices, key=lambda g: (not idle(g), g["util"], g["used_mib"])):
            if gpu["index"] not in manifest["gpus"] or gpu["uuid"] in owned:
                continue
            required = required_mib(row, gpu, state, manifest)
            key = (gpu["uuid"], required)
            if not admissible(gpu, required, manifest["policy"]):
                continue
            seen.add(key)
            stable.setdefault(key, now)
            if not idle(gpu) and now - stable[key] < manifest["policy"]["stable_seconds"]:
                continue
            launch(root, manifest, state, row, gpu, required)
            owned.add(gpu["uuid"])
            slots -= 1
            break
    for key in set(stable) - seen:
        del stable[key]
    return devices


def loop(root, manifest, state, *, once=False):
    stable = {}
    while True:
        now = time.time()
        for row in manifest["plan"]:
            item = state[str(row["job_index"])]
            if item["status"] == "running":
                reconcile(row, item, manifest["source_commit"], now, manifest["max_attempts"])
            if item["status"] in ("pending", "held"):
                reason = gate(row, state, manifest["plan"])
                item.update(
                    status="held" if reason and reason.startswith("held:") else "pending",
                    reason=reason,
                )
        devices, dispatch_error = [], None
        try:
            devices = dispatch(root, manifest, state, stable, now)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            stable.clear()
            dispatch_error = str(exc)
        write(root / "queue_state.json", state)
        counts = dict(Counter(r["status"] for r in state.values()))
        complete = counts.get("completed", 0) == len(state)
        write(
            root / "summary.json",
            {
                "updated_at": time.time(),
                "pid": os.getpid(),
                "pairs": len(state),
                "planned_fits": 2 * len(state),
                "counts": counts,
                "complete": complete,
                "formal_admission": False,
                "paused": (root / "PAUSE").exists(),
                "dispatch_error": dispatch_error,
                "gpu_snapshot": devices,
                "poll_seconds": manifest["poll_seconds"],
            },
        )
        if (
            once
            or complete
            or not any(r["status"] in ("pending", "running") for r in state.values())
        ):
            return 0 if complete or once else 1
        time.sleep(manifest["poll_seconds"])


def summarize(root):
    from scripts.summarize_paired_image import _summarize, _verified_pairs

    manifest, state = read(root / "queue_manifest.json"), read(root / "queue_state.json")
    paths = []
    for row in manifest["plan"]:
        item = state[str(row["job_index"])]
        if item["status"] == "completed":
            directory = Path(item["accepted"]["pair_path"]).parent
            verify(row, directory, manifest["source_commit"])
            paths.append(directory)
    report = _summarize(_verified_pairs(paths)) if paths else {"results": [], "incomplete": []}
    counts = dict(Counter(r["status"] for r in state.values()))
    return report | {
        "queue_counts": counts,
        "queue_pairs": len(state),
        "queue_complete": counts.get("completed", 0) == len(state),
    }


def status(root):
    manifest, state, summary = (
        read(root / name) for name in ("queue_manifest.json", "queue_state.json", "summary.json")
    )
    age = int(time.time() - summary["updated_at"])
    activity = "COMPLETE" if summary["complete"] else f"heartbeat {age}s ago"
    print(f"Unified paired image queue | {activity} | pair counts: {summary['counts']}")
    print(f"Planned {len(state)} pairs / {2 * len(state)} fits; poll {manifest['poll_seconds']}s")
    print(f"Paused: {summary['paused']} | dispatch error: {summary['dispatch_error'] or '-'}")
    if manifest["device"] == "cuda":
        try:
            print("GPU  UTIL   USED/FREE MiB    IN POOL")
            for gpu in gpu_snapshot():
                print(
                    f"{gpu['index']:>3} {gpu['util']:>4}% {gpu['used_mib']:>6}/{gpu['free_mib']:<6}"
                    f"     {gpu['index'] in manifest['gpus']}"
                )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"GPU telemetry unavailable: {exc}")
    for row in manifest["plan"]:
        item = state[str(row["job_index"])]
        if item["status"] not in ("running", "failed", "held"):
            continue
        print(
            f"{item['status']:>7} | {row['dataset']}/{row['method']}"
            f" c={row['c']} seed={row['seed']}"
            f" | {item.get('error') or item.get('reason') or ''}"
        )
        if item["status"] == "running":
            attempt = item["attempts"][-1]
            gpu = attempt["gpu"]
            print(
                f"  device={gpu['index'] if gpu else 'cpu'}"
                f" elapsed={int(time.time() - attempt['launched_at'])}s"
            )
            for arm in ("frozen", "trainable"):
                folder = Path(attempt["directory"]) / "output" / row["directory"] / arm
                log = folder / "epochs.log"
                lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
                progress = lines[-1] if lines else "prep / not started"
                if (folder / "accepted.json").is_file():
                    progress = "arm receipt written (pair acceptance still required)"
                print(f"  {arm:>9}: {progress}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--poll-seconds", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--gpus", default="", help="explicit physical GPU indices, comma separated")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--share", action="store_true", help="allow stable low-utilization sharing")
    parser.add_argument("--min-free-mib", type=int, default=16384)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--summarize", action="store_true", help="aggregate accepted attempts only")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.worker is not None:
            return worker(args.worker)
        if args.status or args.summarize:
            if args.root is None:
                raise ValueError("status/summary requires --root")
            if args.summarize:
                print(json.dumps(summarize(args.root), indent=2, allow_nan=False))
            else:
                status(args.root)
            return 0
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        rows = plan(arguments)
        if args.dry_run:
            print(json.dumps(rows, indent=2))
            return 0
        if sys.platform != "linux":
            raise ValueError("background queue requires Linux; use the native CLI elsewhere")
        if args.root is None or args.poll_seconds < 2 or args.max_attempts < 1:
            raise ValueError("root required; poll >=2 seconds; max-attempts >=1")
        if args.device == "cpu" and any(r["mode"] != "probe" for r in rows):
            raise ValueError("CPU queue is only for explicit probe validation")
        gpus = [int(value) for value in args.gpus.split(",") if value]
        if len(set(gpus)) != len(gpus) or any(g < 0 for g in gpus):
            raise ValueError("GPU indices must be unique and nonnegative")
        if not 1 <= args.max_parallel <= 4 or args.min_free_mib < 4096:
            raise ValueError("max-parallel must be 1..4; min-free-mib >=4096")
        if args.device == "cuda" and not gpus:
            raise ValueError("CUDA queue requires an explicit --gpus allowlist")
        manifest = {
            "schema": "unified-paired-image-queue-v1",
            "source_path": str(SOURCE),
            "source_commit": source_commit(full=any(r["mode"] == "full" for r in rows)),
            "python": sys.executable,
            "arguments": arguments,
            "plan": rows,
            "device": args.device,
            "max_attempts": args.max_attempts,
            "poll_seconds": args.poll_seconds,
            "gpus": gpus,
            "max_parallel": args.max_parallel,
            "policy": {
                "share": args.share,
                "min_free_mib": args.min_free_mib,
                "max_util": 20,
                "stable_seconds": 30,
            },
        }
        root = args.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with lease(root / "controller.lock"):
            return loop(root, manifest, initialize(root, manifest), once=args.once)
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
