"""Local, restartable scheduler for the supplemental ResNet-18 paired study."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import BinaryIO

from pu_toolbox.utils.serialization import file_hash, strict_canonical_hash

DEFAULT_C = 0.3
STUDIES = {
    0.1: "paired-resnet18-scar-c01-v1",
    DEFAULT_C: "paired-resnet18-scar-c03-v1",
    0.5: "paired-resnet18-scar-c05-v1",
}
STUDY = STUDIES[DEFAULT_C]
SWEEP = "paired-resnet18-scar-rate-sweep-v1"
# Operational wrapper only: all scientific worker imports remain pinned here.
SOURCE = Path(__file__).resolve().parents[1]
SHARED_MAX_UTIL = 20
SHARED_MIN_FREE_MIB = 16384
SHARED_STABLE_SECONDS = 30
METHODS = (
    "robust_pu",
    "split_pu",
    "holistic_pu",
    "self_pu",
    "self_pu_full_meta",
    "dist_pu",
)
DATASETS = ("adni",)
ARMS = ("frozen", "trainable")
METRICS = ("accuracy", "auc", "f1", "recall", "precision")
MAX_ATTEMPTS = 2
LAUNCH_GRACE_SECONDS = 45
RETRY_BACKOFF_SECONDS = 120
MIN_DISK_BYTES = 30 * 1024**3


@dataclass(frozen=True)
class Job:
    """A single fit; PA and OA selections do not multiply hardware jobs."""

    dataset: str
    method: str
    seed: int
    arm: str
    c: float = DEFAULT_C

    @property
    def key(self) -> str:
        rate = "" if self.c == DEFAULT_C else f"/c{self.c:.1f}"
        return f"{self.dataset}/{self.method}{rate}/seed{self.seed}/{self.arm}"

    @property
    def study(self) -> str:
        return STUDIES[self.c]

    def identity(self, *, include_c: bool = True) -> dict:
        identity = dict(dataset=self.dataset, method=self.method, seed=self.seed, arm=self.arm)
        if include_c:
            identity["c"] = self.c
        return identity


@dataclass(frozen=True)
class GPU:
    """Read-only host snapshot keyed by physical GPU UUID."""

    index: int
    uuid: str
    model: str
    used_mib: int
    utilization: int
    compute_pids: tuple[int, ...]
    total_mib: int = 0

    @property
    def idle(self) -> bool:
        return self.used_mib < 500 and self.utilization <= 10 and not self.compute_pids

    @property
    def available(self) -> bool:
        """Shared launch admission; never preempt existing compute processes."""
        return self.idle or (
            self.total_mib - self.used_mib >= SHARED_MIN_FREE_MIB
            and self.utilization <= SHARED_MAX_UTIL
        )


def shared_devices(devices, owned, stable_since, now, allowed, model):
    """Require continuous observed headroom; a missing/busy snapshot resets it."""
    seen = set()
    ready = []
    for gpu in devices:
        if gpu.index not in allowed or gpu.model != model or gpu.uuid in owned:
            continue
        if not gpu.available:
            continue
        seen.add(gpu.uuid)
        stable_since.setdefault(gpu.uuid, now)
        if gpu.idle or now - stable_since[gpu.uuid] >= SHARED_STABLE_SECONDS:
            ready.append(gpu)
    for uuid in set(stable_since) - seen:
        del stable_since[uuid]
    return sorted(ready, key=lambda gpu: (not gpu.idle, gpu.utilization, gpu.used_mib))


def jobs(c_values: tuple[float, ...] = (DEFAULT_C,)) -> tuple[Job, ...]:
    """Prioritize seed-zero pairs before seeded siblings in the same dataset."""
    return tuple(
        Job(dataset, method, seed, arm, c)
        for dataset in DATASETS
        for seed in range(5)
        for method in METHODS
        for c in c_values
        for arm in ARMS
    )


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: dict) -> None:
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


@contextmanager
def _lock(path: Path) -> Iterator[BinaryIO]:
    # The host launcher is Linux-only; plan and report logic stay portable.
    import fcntl

    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def _locked(path: Path) -> bool:
    try:
        with _lock(path):
            return False
    except BlockingIOError:
        return True


def _output(args: list[str]) -> str:
    return subprocess.check_output(args, cwd=SOURCE, text=True, timeout=10).strip()


def source_commit() -> str:
    """Reject dirty or changed code before dispatching any governed fit."""
    if _output(["git", "status", "--porcelain"]):
        raise ValueError("campaign requires a clean, committed source checkout")
    return _output(["git", "rev-parse", "HEAD"])


def gpu_snapshot() -> list[GPU]:
    """Fail closed on query/parse errors, rather than infer GPU availability."""
    command = ["nvidia-smi", "--format=csv,noheader,nounits"]
    rows = _output(
        [
            *command,
            "--query-gpu=index,uuid,name,memory.used,utilization.gpu,memory.total",
        ]
    )
    processes = _output([*command, "--query-compute-apps=gpu_uuid,pid"])
    owners: dict[str, list[int]] = {}
    for uuid, pid in csv.reader(
        line for line in processes.splitlines() if line and line != "No running processes found"
    ):
        owners.setdefault(uuid.strip(), []).append(int(pid))
    devices = [
        GPU(
            int(index),
            uuid.strip(),
            model.strip(),
            int(used),
            int(util),
            tuple(owners.pop(uuid.strip(), ())),
            int(total),
        )
        for index, uuid, model, used, util, total in csv.reader(rows.splitlines())
    ]
    if owners or not devices or len({gpu.uuid for gpu in devices}) != len(devices):
        raise ValueError("inconsistent physical GPU/process snapshot")
    return devices


def _digest(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(byte in "0123456789abcdef" for byte in value)
    )


def _numeric(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def verify_receipt(job: Job, out: Path, commit: str, gpu_model: str) -> dict:
    """Bind one full-budget receipt to its manifest, scores and local checkpoints."""
    receipt = _read(out / "accepted.json")
    expected = {
        **job.identity(include_c=False),
        "schema_version": 1,
        "study": job.study,
        "mode": "full",
        "source_commit": commit,
    }
    if type(receipt.get("seed")) is not int or any(
        receipt.get(k) != value for k, value in expected.items()
    ):
        raise ValueError("wrong experiment identity or source commit")
    # Old 0.3 receipts did not repeat the rate outside the hashed manifest.
    if receipt.get("c", DEFAULT_C) != job.c:
        raise ValueError("receipt has the wrong labeling rate")
    if not _digest(receipt.get("pair_identity")):
        raise ValueError("missing paired scientific identity")
    filename = out / "manifest.json"
    if file_hash(filename) != receipt.get("manifest_sha256"):
        raise ValueError("manifest digest mismatch")
    manifest = _read(filename)
    if manifest.get("failures") != [] or manifest.get("seed") != job.seed:
        raise ValueError("manifest has a different seed or failed candidates")
    pair = manifest["paired_study"]
    if (
        strict_canonical_hash(pair) != receipt["pair_identity"]
        or any(
            pair.get(k) != expected[k]
            for k in ("study", "dataset", "method", "seed", "mode", "source_commit")
        )
        or pair.get("c") != job.c
        or pair.get("sampling") != "os"
        or manifest.get("paired_arm") != job.arm
        or manifest.get("checkpoint_replay_verified") is not True
    ):
        raise ValueError("manifest has wrong paired design or unverified checkpoint replay")
    env = manifest["environment"]
    devices = env["gpu_devices"]
    if (
        env != receipt.get("environment")
        or strict_canonical_hash(env) != receipt.get("environment_identity")
        or env.get("cuda_available") is not True
        or len(devices) != 1
        or devices[0]["name"] != gpu_model
    ):
        raise ValueError("manifest has wrong or unverified CUDA environment")
    pa = "PA+clean-support" if job.method == "self_pu_full_meta" else "PA"
    metrics = receipt["metrics"]
    if set(metrics) != {pa, "OA"} or set(manifest["selection"]) != set(metrics):
        raise ValueError("missing or mixed PA/OA selections")
    for protocol, values in metrics.items():
        for metric in METRICS:
            value = values[metric]
            if value != manifest["test_results"][protocol].get(metric):
                raise ValueError(f"receipt does not match manifest: {protocol}/{metric}")
            if value is None and metric != "accuracy":
                continue
            if not _numeric(value) or not 0 <= value <= 1:
                raise ValueError(f"non-finite or out-of-range metric: {protocol}/{metric}")
    if not _numeric(receipt["elapsed_seconds"]) or receipt["elapsed_seconds"] <= 0:
        raise ValueError("elapsed_seconds must be a positive finite number")
    for field in ("peak_gpu_bytes", "peak_rss_bytes"):
        if type(receipt[field]) is not int or receipt[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    checkpoints = receipt.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("selected checkpoint receipts are required")
    paths = {}
    for checkpoint in checkpoints:
        path = Path(checkpoint["path"]).resolve()
        if not path.is_relative_to(out.resolve()) or path in paths:
            raise ValueError("checkpoint missing from private run directory or repeated")
        if not _digest(checkpoint["sha256"]) or file_hash(path) != checkpoint["sha256"]:
            raise ValueError(f"selected checkpoint digest mismatch: {path}")
        paths[path] = checkpoint["sha256"]
    expected_checkpoints = {}
    for selection in manifest["selection"].values():
        checkpoint = selection["checkpoint"]
        if checkpoint.get("reclaimed") or checkpoint.get("persistent") is not True:
            raise ValueError("selected checkpoint was not retained")
        expected_checkpoints[Path(checkpoint["path"]).resolve()] = checkpoint["sha256"]
    if expected_checkpoints != paths:
        raise ValueError("checkpoint receipts do not cover distinct PA/OA selected states")
    return receipt


def _accepted(
    state: dict, dataset: str, method: str, seed: int, c: float = DEFAULT_C
) -> tuple[dict, dict] | None:
    pair = tuple(state[Job(dataset, method, seed, arm, c).key] for arm in ARMS)
    if not all(row["status"] == "completed" for row in pair):
        return None
    frozen, trainable = (row["accepted"] for row in pair)
    if any(receipt.get("c", DEFAULT_C) != c for receipt in (frozen, trainable)):
        return None
    if frozen["pair_identity"] != trainable["pair_identity"]:
        return None
    if frozen.get("environment_identity") != trainable.get("environment_identity"):
        return None
    return frozen, trainable


def family_failure(state: dict, dataset: str, method: str, c: float = DEFAULT_C) -> str | None:
    """Only failures of the same method/rate/dataset or its CIFAR wave hold siblings."""
    phases = DATASETS if dataset == "fashion_mnist" else (dataset,)
    for phase, seed in product(phases, range(5)):
        keys = [Job(phase, method, seed, arm, c).key for arm in ARMS]
        statuses = [state[key]["status"] for key in keys]
        if "failed" in statuses:
            return f"failed fit: {keys[statuses.index('failed')]}"
        if (
            all(status == "completed" for status in statuses)
            and _accepted(state, phase, method, seed, c) is None
        ):
            return f"unmatched paired receipt: {keys[0].rsplit('/', 1)[0]}"
    return None


def waiting_reason(job: Job, state: dict, enabled: set[str], now: float) -> str | None:
    """Determine dispatch eligibility without consulting held-out scores."""
    row = state[job.key]
    if job.method not in enabled:
        return "method not enabled by the operator"
    if reason := family_failure(state, job.dataset, job.method, job.c):
        return reason
    if job.dataset == "fashion_mnist":
        if not all(_accepted(state, "cifar10", job.method, seed, job.c) for seed in range(5)):
            return "CIFAR five paired seeds not accepted"
        if not all(
            family_failure(state, "cifar10", method, job.c)
            or all(_accepted(state, "cifar10", method, seed, job.c) for seed in range(5))
            for method in enabled
        ):
            return "waiting for enabled CIFAR families to complete or be isolated"
    if job.seed and _accepted(state, job.dataset, job.method, 0, job.c) is None:
        return "seed-zero paired canary not accepted"
    if now < row.get("not_before", 0):
        return "same-seed retry cooldown"
    return None


def _workspace_args(job: Job, campaign: dict, output: Path) -> list[str]:
    return [
        campaign["python"],
        "-m",
        "scripts.run_survey_paired_resnet",
        "--data-root",
        campaign["data_root"],
        "--support-root",
        campaign["support_root"],
        "--dataset",
        job.dataset,
        "--method",
        job.method,
        "--seed",
        str(job.seed),
        "--arm",
        job.arm,
        "--c",
        str(job.c),
        "--device",
        "cuda",
        "--output",
        str(output),
    ]


def run_attempt(spec_path: Path) -> int:
    """Own one worker until an atomic exit receipt can be persisted."""
    spec = _read(spec_path)
    root = spec_path.parent
    with _lock(root / "worker.lock") as lease:
        if (root / "exit.json").exists():
            return 1
        status = {"exit_code": 1}
        try:
            if source_commit() != spec["source_commit"]:
                raise ValueError("source changed after dispatch")
            active = _read(Path(spec["queue_state"]))[spec["job_key"]]
            if active["status"] != "running" or active["attempts"][-1]["root"] != str(root):
                raise ValueError("attempt no longer owns the fit")
            device = next((g for g in gpu_snapshot() if g.uuid == spec["gpu_uuid"]), None)
            if device is None or device.model != spec["gpu_model"] or not device.available:
                # No fit was started: scheduling contention does not consume a retry.
                status["deferred"] = True
                raise ValueError("GPU no longer meets idle/shared headroom policy")
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": device.uuid,
                "PYTHONPATH": str(SOURCE),
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
            }
            # A child surviving its wrapper still owns the lease. A restarted
            # scheduler must not start a duplicate on another idle card.
            process = subprocess.run(spec["argv"], cwd=SOURCE, env=env, pass_fds=(lease.fileno(),))
            status["exit_code"] = process.returncode
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            status["error"] = str(exc)
        _atomic_json(root / "exit.json", status)
        return status["exit_code"]


def _reconcile(job: Job, row: dict, campaign: dict, now: float) -> None:
    attempt = row["attempts"][-1]
    root = Path(attempt["root"])
    path = root / "exit.json"
    if root.is_dir() and _locked(root / "worker.lock"):
        return
    if not path.exists() and now - attempt["launched_at"] < LAUNCH_GRACE_SECONDS:
        return
    result = (
        _read(path)
        if path.exists()
        else {
            "exit_code": 1,
            "error": "worker disappeared without an exit receipt",
        }
    )
    attempt.update(result)
    row.pop("not_before", None)
    if result.get("deferred"):
        row.update(status="pending", not_before=now + 5)
    elif result.get("exit_code") == 0:
        try:
            receipt = verify_receipt(
                job, root / "result", campaign["source_commit"], campaign["gpu_model"]
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            row.update(status="failed", failure=f"artifact verification: {exc}")
        else:
            row.update(status="completed", accepted=receipt)
    elif sum(not item.get("deferred", False) for item in row["attempts"]) < MAX_ATTEMPTS:
        row.update(status="pending", not_before=now + RETRY_BACKOFF_SECONDS)
    else:
        row.update(status="failed", failure=result.get("error", "worker failed twice"))


def _launch(job: Job, row: dict, gpu: GPU, campaign: dict, state_path: Path, state: dict) -> None:
    root = state_path.parent / "attempts" / job.key / f"{len(row['attempts']) + 1:03d}"
    launch = {
        "argv": _workspace_args(job, campaign, root / "result"),
        "gpu_uuid": gpu.uuid,
        "gpu_model": gpu.model,
        "source_commit": campaign["source_commit"],
        "queue_state": str(state_path),
        "job_key": job.key,
        "scheduler_path": str(Path(__file__).resolve()),
        "scheduler_sha256": file_hash(Path(__file__)),
        "admission_policy": {"max_util_percent": SHARED_MAX_UTIL,
                             "min_free_mib": SHARED_MIN_FREE_MIB,
                             "stable_seconds": SHARED_STABLE_SECONDS},
    }
    row["attempts"].append({"root": str(root), "gpu": gpu.uuid, "launched_at": time.time()})
    row["status"] = "running"
    # The reserved attempt is durable before launch; a crash on either side
    # cannot reuse its directory or produce two writers for that fit.
    _atomic_json(state_path, state)
    root.mkdir(parents=True, exist_ok=False)
    spec_path = root / "launch.json"
    _atomic_json(spec_path, launch)
    try:
        with (root / "console.log").open("xb") as log:
            subprocess.Popen(
                [
                    campaign["python"],
                    str(Path(__file__).resolve()),
                    "--attempt-spec",
                    str(spec_path),
                ],
                cwd=SOURCE,
                env={**os.environ, "PYTHONPATH": str(SOURCE)},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as exc:
        _atomic_json(root / "exit.json", {"exit_code": 1, "error": str(exc)})


def write_summary(root: Path, state: dict, c_values: tuple[float, ...] = (DEFAULT_C,)) -> dict:
    """Compute paired effects from exact accepted pairs, not standalone best seeds."""
    raw_fields = [
        "dataset",
        "method",
        "c",
        "seed",
        "selection",
        "metric",
        "frozen",
        "trainable",
        "delta",
    ]
    combined_fields = [
        "dataset",
        "method",
        "c",
        "selection",
        "metric",
        "n",
        "frozen_mean",
        "frozen_sd",
        "trainable_mean",
        "trainable_sd",
        "delta_mean",
        "delta_sd",
        "wins",
        "ties",
        "losses",
    ]
    raw, combined, resources = [], [], []
    pair_counts: Counter[float] = Counter()
    for c, dataset in product(c_values, DATASETS):
        for method in METHODS:
            pairs = [
                (seed, pair)
                for seed in range(5)
                if (pair := _accepted(state, dataset, method, seed, c)) is not None
            ]
            pair_counts[c] += len(pairs)
            for seed, pair in pairs:
                for arm, receipt in zip(ARMS, pair, strict=True):
                    resources.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "c": c,
                            "seed": seed,
                            "arm": arm,
                            **{
                                key: receipt[key]
                                for key in (
                                    "elapsed_seconds",
                                    "peak_gpu_bytes",
                                    "peak_rss_bytes",
                                )
                            },
                            "peak_checkpoint_payload_bytes": receipt.get(
                                "peak_checkpoint_payload_bytes"
                            ),
                        }
                    )
            if not pairs:
                continue
            for selection in pairs[0][1][0]["metrics"]:
                for metric in METRICS:
                    values = []
                    for seed, (frozen, trainable) in pairs:
                        f = frozen["metrics"][selection][metric]
                        t = trainable["metrics"][selection][metric]
                        delta = t - f if t is not None and f is not None else None
                        raw.append(
                            dict(
                                dataset=dataset,
                                method=method,
                                c=c,
                                seed=seed,
                                selection=selection,
                                metric=metric,
                                frozen=f,
                                trainable=t,
                                delta=delta,
                            )
                        )
                        if delta is not None:
                            values.append((f, t, delta))
                    environments = {pair[0].get("environment_identity") for _, pair in pairs}
                    if len(values) == 5 and len(environments) == 1:
                        f, t, d = zip(*values, strict=True)
                        combined.append(
                            dict(
                                dataset=dataset,
                                method=method,
                                c=c,
                                selection=selection,
                                metric=metric,
                                n=5,
                                frozen_mean=statistics.mean(f),
                                frozen_sd=statistics.stdev(f),
                                trainable_mean=statistics.mean(t),
                                trainable_sd=statistics.stdev(t),
                                delta_mean=statistics.mean(d),
                                delta_sd=statistics.stdev(d),
                                wins=sum(v > 0 for v in d),
                                ties=sum(v == 0 for v in d),
                                losses=sum(v < 0 for v in d),
                            )
                        )
    _write_csv(root / "paired_per_seed.csv", raw, raw_fields)
    _write_csv(root / "paired_five_seed.csv", combined, combined_fields)
    _write_csv(
        root / "paired_resources.csv",
        resources,
        [
            "dataset",
            "method",
            "c",
            "seed",
            "arm",
            "elapsed_seconds",
            "peak_gpu_bytes",
            "peak_rss_bytes",
            "peak_checkpoint_payload_bytes",
        ],
    )
    n_pairs = sum(pair_counts.values())
    status = dict(Counter(row["status"] for row in state.values()))
    fit_counts = {c: Counter(state[job.key]["status"] for job in jobs((c,))) for c in c_values}
    metric_counts = Counter(row["c"] for row in combined)
    summary = {
        "study": STUDIES[c_values[0]] if len(c_values) == 1 else SWEEP,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fit_count": len(state),
        "paired_seed_count": n_pairs,
        "complete": n_pairs * 2 == len(state),
        "counts": status,
        "formal_admission": False,
        "active": {
            key: row["attempts"][-1] for key, row in state.items() if row["status"] == "running"
        },
        "held_or_failed": {
            key: row.get("failure", row.get("reason"))
            for key, row in state.items()
            if row["status"] in {"failed", "held"}
        },
        "five_seed_metric_rows": len(combined),
        "by_c": {
            str(c): {
                "study": STUDIES[c],
                "c": c,
                "fit_count": sum(fit_counts[c].values()),
                "paired_seed_count": pair_counts[c],
                "complete": pair_counts[c] * 2 == sum(fit_counts[c].values()),
                "counts": dict(fit_counts[c]),
                "five_seed_metric_rows": metric_counts[c],
            }
            for c in c_values
        },
    }
    _atomic_json(root / "summary.json", summary)
    return summary


def _read_enabled(
    args: argparse.Namespace, commit: str, c_values: tuple[float, ...]
) -> dict[float, set[str]]:
    enabled = set(args.methods.split(",")) if args.methods else set()
    by_c = {c: set(enabled) for c in c_values}
    if args.ready_file is not None and args.ready_file.exists():
        gate = _read(args.ready_file)
        if not isinstance(gate, dict) or gate.get("source_commit") != commit:
            raise ValueError("method readiness file does not match the committed campaign source")
        if "methods_by_c" in gate:
            rate_methods = gate["methods_by_c"]
            if (
                "methods" in gate
                or not isinstance(rate_methods, dict)
                or set(rate_methods) - {str(c) for c in c_values}
            ):
                raise ValueError("method readiness file has malformed labeling-rate keys")
        elif c_values == (DEFAULT_C,) and "methods" in gate:
            rate_methods = {str(DEFAULT_C): gate["methods"]}
        else:
            raise ValueError("non-default campaigns require rate-specific methods_by_c readiness")
        for c, methods in rate_methods.items():
            if not isinstance(methods, list) or not all(isinstance(m, str) for m in methods):
                raise ValueError(f"invalid readiness methods at c={c}")
            by_c[float(c)].update(methods)
    unknown = (set().union(*by_c.values())) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown enabled methods: {unknown}")
    return by_c


def campaign_loop(args: argparse.Namespace, campaign: dict) -> int:
    """Advance only eligible fits while giving already-running jobs their lifetime."""
    root = args.root
    state_path = root / "queue_state.json"
    immutable = root / "queue_manifest.json"
    c_values = tuple(campaign.get("c_values", (DEFAULT_C,)))
    grid = jobs(c_values)
    if immutable.exists() and _read(immutable) != campaign:
        raise ValueError("campaign settings/source changed; use a separate result root")
    if not immutable.exists():
        _atomic_json(immutable, campaign)
    state = (
        _read(state_path)
        if state_path.exists()
        else {job.key: {"status": "pending", "attempts": []} for job in grid}
    )
    if set(state) != {job.key for job in grid}:
        raise ValueError("state does not contain the campaign's full fit grid")
    changed = True
    stable_since = {}
    while True:
        now = time.time()
        for job in grid:
            row = state[job.key]
            if row["status"] == "running":
                _reconcile(job, row, campaign, now)
                changed = True
        try:
            enabled_by_c = _read_enabled(args, campaign["source_commit"], c_values)
        except (OSError, ValueError, TypeError) as exc:
            print(f"method gate refused dispatch: {exc}", flush=True)
            enabled_by_c = {c: set() for c in c_values}
        pending = []
        for job in grid:
            row = state[job.key]
            if row["status"] in {"pending", "held"}:
                enabled = enabled_by_c[job.c]
                reason = waiting_reason(job, state, enabled, now)
                if job.method == "self_pu_full_meta" and not (
                    Path(campaign["support_root"]) / job.dataset
                    / f"split_{job.seed}" / "support_manifest.json"
                ).is_file():
                    reason = "waiting for independent clean-support product"
                fundamental_hold = (
                    job.method not in enabled
                    or family_failure(state, job.dataset, job.method, job.c) is not None
                )
                if reason != row.get("reason") or (row["status"] == "held") != fundamental_hold:
                    changed = True
                row.update(status="held" if fundamental_hold else "pending", reason=reason)
                if reason is None:
                    pending.append(job)
        running = [row["attempts"][-1] for row in state.values() if row["status"] == "running"]
        owned = {attempt["gpu"] for attempt in running}
        free_slots = args.max_parallel - len(running)
        if pending and free_slots > 0 and not (root / "PAUSE").exists():
            try:
                if source_commit() != campaign["source_commit"]:
                    raise ValueError("source commit changed")
                free_disk = shutil.disk_usage(root).free
                if free_disk < MIN_DISK_BYTES * (len(running) + 1):
                    raise ValueError(f"insufficient disk reserve: {free_disk} bytes")
                devices = shared_devices(
                    gpu_snapshot(), owned, stable_since, time.monotonic(),
                    args.gpus, args.gpu_model,
                )[: min(free_slots, free_disk // MIN_DISK_BYTES - len(running))]
                for job, gpu in zip(pending, devices, strict=False):
                    _launch(job, state[job.key], gpu, campaign, state_path, state)
                    changed = True
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                stable_since.clear()
                print(f"dispatch held: {exc}", flush=True)
        _atomic_json(root / "controller_heartbeat.json", {
            "pid": os.getpid(), "updated_at": time.time(),
            "scheduler": str(Path(__file__).resolve()),
            "shared_policy": {"max_util_percent": SHARED_MAX_UTIL,
                              "min_free_mib": SHARED_MIN_FREE_MIB,
                              "stable_seconds": SHARED_STABLE_SECONDS},
            "max_parallel": args.max_parallel,
        })
        if changed:
            _atomic_json(state_path, state)
            report = write_summary(root, state, c_values)
            print(json.dumps(report["counts"], sort_keys=True), flush=True)
            changed = False
        active = any(row["status"] in {"pending", "running"} for row in state.values())
        if not active:
            return 0 if write_summary(root, state, c_values)["complete"] else 2
        time.sleep(args.poll_seconds)


def _parse_rates(raw: str) -> tuple[float, ...]:
    error = "expected unique comma-separated labeling rates from 0.1, 0.3, 0.5"
    try:
        values = tuple(float(value) for value in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(error) from exc
    if len(set(values)) != len(values) or any(c not in STUDIES for c in values):
        raise argparse.ArgumentTypeError(error)
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--support-root", type=Path)
    parser.add_argument("--gpus", default="1,2", help="approved physical GPU indices")
    parser.add_argument("--gpu-model", default="NVIDIA RTX A6000")
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument(
        "--c-values",
        type=_parse_rates,
        default=(DEFAULT_C,),
        help="comma-separated labeling rates (default: 0.3)",
    )
    parser.add_argument("--methods", default="", help="methods approved at all requested rates")
    parser.add_argument(
        "--ready-file",
        type=Path,
        help="JSON with source_commit and methods_by_c; legacy methods only for 0.3",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--attempt-spec", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.attempt_spec is not None:
        return run_attempt(args.attempt_spec)
    if args.root is None or args.data_root is None or not args.data_root.is_dir():
        parser.error("--root and an existing --data-root are required")
    try:
        args.gpus = tuple(dict.fromkeys(int(gpu) for gpu in args.gpus.split(",")))
    except ValueError:
        parser.error("--gpus must contain comma-separated physical indices")
    if any(gpu < 0 for gpu in args.gpus):
        parser.error("--gpus cannot contain negative physical indices")
    if not 1 <= args.max_parallel <= min(4, len(args.gpus)) or args.poll_seconds < 2:
        parser.error("max-parallel must fit the approved card pool (cap 4); poll at least 2 s")
    if args.dry_run:
        print(json.dumps([job.identity() for job in jobs(args.c_values)], indent=2))
        return 0
    if sys.platform != "linux":
        parser.error("live campaign scheduling requires a Linux GPU host")
    if not (args.methods or args.ready_file):
        parser.error("enable smoke-validated methods explicitly with --methods or --ready-file")
    if args.support_root is None or not args.support_root.is_dir():
        parser.error("--support-root must name the prepared five-role product root")
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    campaign = {
        "study": STUDIES[args.c_values[0]] if len(args.c_values) == 1 else SWEEP,
        "source_path": str(SOURCE),
        "source_commit": source_commit(),
        "python": sys.executable,
        "data_root": str(args.data_root.resolve()),
        "support_root": str(args.support_root.resolve()),
        "gpu_pool": list(args.gpus),
        "gpu_model": args.gpu_model,
        "max_parallel": args.max_parallel,
        "jobs": [
            job.identity(include_c=args.c_values != (DEFAULT_C,)) for job in jobs(args.c_values)
        ],
    }
    if args.c_values != (DEFAULT_C,):
        campaign["c_values"] = list(args.c_values)
    with _lock(args.root / "controller.lock"):
        return campaign_loop(args, campaign)


if __name__ == "__main__":
    raise SystemExit(main())
