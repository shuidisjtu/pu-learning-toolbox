# Running Experiments and Generating Reports

This guide covers the repository's Survey example scripts. To call `ExperimentRunner`
directly, prepare four data roles, or extend generators, trainers, and selection strategies,
see [custom experiments](../../user/howto/custom_experiments.md).

Run commands from the repository root with Python 3.11:

```powershell
uv sync --python 3.11 --extra dev --extra torch --extra report
```

New runs use `survey-v3.2` (revision `2026-11-08-clean-support-coverage`) and
`survey-recipes-v1.3`. Summarize historical v3 artifacts read-only under their original
records; do not reinterpret them as new runs.

## Prepare four data roles

`ExperimentRunner` accepts caller-prepared train, pu_val, clean_val, and test partitions.
The toolbox also supplies a preparation script:

```powershell
uv run python scripts/prepare_survey_splits.py --datasets spambase --seeds 0,1,2,3,4
```

By default it reads `data/raw` and writes `data/splits/<dataset>/split_<seed>/`.
Each split contains `train.npz`, `pu_val.npz`, `clean_val.npz`, `test.npz`, and
`split_manifest.json`. NPZ files contain true labels and disjoint global indices;
the generator constructs PU labels during execution. Use the prior recorded in the split's
`class_prior.population`.

PULNS, LaGAM, and full-meta Self-PU use independent clean support. For the five original
tabular/image datasets, rebuild it through the reviewed raw reader. For IMDB, 20News,
and the `adni` substitute-data slot, carve directly from a frozen split:

```powershell
# Original five datasets: reviewed raw reader.
uv run python scripts/prepare_clean_support.py --dataset spambase --seed 0 --support-size 100 --group-policy not_applicable --raw-dir data/raw --out-dir data/clean-support/spambase/split_0 --write

# Text: SBERT features from a frozen split.
uv run python scripts/prepare_clean_support.py --dataset imdb --split-dir data/splits/imdb/split_0 --seed 0 --support-size 500 --group-policy not_applicable --out-dir data/clean-support/imdb/split_0 --write

# ADNI slot: frozen raw images; explicitly record the subject-isolation gap.
uv run python scripts/prepare_clean_support.py --dataset adni --split-dir data/splits/adni/split_0 --seed 0 --support-size 500 --group-policy unverifiable --owner-approval approved_by_protocol_owner_20261108 --out-dir data/clean-support/adni/split_0 --write
```

Support is disjoint from the remaining four roles. The configured support size is 100 for
Spambase and 500 for other datasets. `--support-seed` must equal `--seed`; omission uses
`--seed`, and an explicit mismatch is rejected. The output directory must not exist;
omit `--write` to preview. For the ADNI slot, `unverifiable` records that subject isolation
cannot be checked; it does not establish isolation. The approval token above records a
specific protocol-owner decision, not general authorization for another study. See the
[data-source and interpretation limits](data/README.md).

For `self_pu_full_meta`, omit `--os-or-ts` or set `--os-or-ts os`. The single-unit
and batch paths reject `ts` for this versioned profile. Report its OS clean-support
results separately from the TS-compatible `self_pu` ablation; see
[protocol §2.3](pu_survey_protocol.md#23-pu-data-generation).

## Run the supplied Survey example

Validate the current recipes:

```powershell
uv run python scripts/check_survey_recipe_registry.py --require-present --require-locked
```

Run one unit using a prepared split:

```powershell
uv run python scripts/run_survey_experiment.py data/splits/spambase/split_0 --protocol survey-v3.2 --recipe-registry pu_toolbox/experiment/survey_recipe_registry_v1_3.json --dataset spambase --method upu --training-path native_2d --labeling-mechanism scar --seeds 0 --c 0.1 --population-prior 0.3940447729 --device cpu --out-dir results/example
```

The prior above illustrates the current Spambase setting; use your split's own
`class_prior.population`. Supply it explicitly to this prior-requiring single-unit method;
the batch entry reads recorded split priors. For uPU, PA uses this population prior in both
views. The Survey default (`ts`-compatible) also fits with it; explicit `--os-or-ts os` fits
with the native-U prior derived from the training split's realized labeled fraction.
See `research_settings.prior` in the manifest for both values and sources.

For PUSBKernel on OS input, `--population-prior` supplies the default training-table threshold
prior and PA's validation population prior. The kernel risk reuses the table value by default.
The manifest records the fit risk pool and the native-U internal CV validation pool separately.
For a PN oracle, replace `--method upu` with
`--oracle` and remove `--population-prior`; selection is OA only. Support methods require the
corresponding `--support-dir`. The audited product keeps clean support as a fifth role,
with original sample IDs disjoint from `train`, `pu_val`, `clean_val`, and `test`. The
unit command verifies the product and its match to the actual split before training or
evaluation. Each seed must use its own split; do not pass `split_0` as input for multiple seeds.

Use the batch entry for deterministic grid execution and resumption:

```powershell
uv run python scripts/run_survey_pilot.py --protocol survey-v3.2 --recipe-registry pu_toolbox/experiment/survey_recipe_registry_v1_3.json --splits data/splits --results results/example-grid --datasets spambase --methods upu --device cpu --dry-run
```

Review the plan before removing `--dry-run`. Narrow the scope with `--datasets`,
`--methods`, and `--training-paths`; `--plan-json` saves the dry-run plan. Repeating the same
request skips runs whose manifests satisfy the completion and identity checks.
`--keep-going` records a failure and continues. Methods requiring support need
`--support-root`. The batch driver checks all five role files and their sample IDs
before planning or resuming runs.

Batch runs store shared code/dependency evidence under `<results>/batch_evidence`, referenced
by each manifest; single-unit execution records those identities directly. Retain shared
evidence and selected weights when moving results. Reading results does not require the
original machine's absolute paths to exist.

For four-role data construction, parameter changes, and strategy extension through Python,
see [custom experiments](../../user/howto/custom_experiments.md). Exact signatures are in the
[API reference](../../user/reference/api/tools.md#four-role-execution-and-strategy-injection).

## Summarize and export results

New manifests record sampling, labeling policy, risk pool, training/selection priors,
validation supervision, and representation in `research_settings`. `summary.json` retains
the full settings per seed; `summary.md/csv`, workbooks, and diagnostic cards show summaries.
Historical results are identified as records read under their original manifest settings
and retain their original protocol identities. Field contracts are in the
[API reference](../../user/reference/api/tools.md#result-reading-statistics-and-export-results--reporting).

Summarize manifest files or directories directly, writing to a separate output directory:

```powershell
uv run python scripts/summarize_survey_results.py --manifests results/example-grid --out-dir results/report
uv run python scripts/export_survey_results.py --summary results/report/summary.json --out-dir results/report
```

Alternatively, run both stages with one command:

```powershell
uv run python scripts/export_survey_results.py --manifests results/example-grid --out-dir results/report
```

Multiple input paths are accepted; repeated paths are read once. Different files claiming
the same result identity are rejected to prevent silent replacement. Expected seeds default
to 0–4; use `--expected-seeds 0` for single-seed verification, retaining the single observation.
Mark pending and excluded paths with `--pending <path...>` and `--exclude <path...>`;
they remain in sources/coverage without contributing to means. When only a summary is
available, its aggregated sources cannot be separated again; check its original review status.

Summarization writes `summary.json/md/csv`, `coverage.csv`, and `refusals.json`. JSON is
authoritative for complete details, costs, sources, selections, and reproduction identities.
Export creates a workbook with four result-sheet groups, diagnostic cards, and conclusions.
Missing seeds remain visible in coverage rather than being filled to five. Undefined additional
metrics retain available counts and reasons; PA/OA rows do not double-count shared fit costs.

Optional `--literature facts.json` accepts `{"facts": [...]}`; each fact needs `fact_id`,
`method`, `statement`, `signals`, and `source`. Optional `--native-views views.json` accepts
a method-to-os/ts/both mapping such as `{"nnpu": "ts"}` to interpret native assumptions,
without changing the actual run_view. Missing metadata does not justify inferring literature
agreement or native-view groups.

Reading and export use only information actually recorded in the inputs. They do not retrain,
backfill original manifests, or automatically approve pending results.

## Unified paired image entry (standalone research)

The unified entry runs a fresh pair, with no old queue state or arm reuse. Both
arms share a prepared four-role split, SCAR labels, recipe, prior and initial
encoder template. The frozen encoder stays online but does not update. The two
arms independently select checkpoints on PA (PA+clean-support for full-meta)
and OA, replay their choices, and use `test` only for final evaluation. The manifest
records the prior used for each training objective and the population prior used
for PA. Both Dist-PU arms use the standalone staged histogram recipe and image-space
mixup; these are not standard Survey recipe results. Each arm needs disk space for
its full checkpoint trajectory before unused checkpoints are pruned.

MNIST plan (90 pairs) and the legacy CIFAR-10 / Fashion-MNIST plan (60 pairs):

```powershell
uv run python -m scripts.run_survey_paired_image --dataset mnist --survey-grid --c 0.1,0.3,0.5 --dry-run
uv run python -m scripts.run_survey_paired_image --dataset cifar10 --dataset fashion_mnist --study legacy-c03 --survey-grid --c 0.3 --dry-run
```

Use `--job-index` with the unchanged grid arguments and a fresh output root to
run one planned pair. Summarize multiple independently written roots together.
For a single short check with a verified local split:

```powershell
uv run python -m scripts.run_survey_paired_image --dataset cifar10 --method robust_pu --seed 0 --c 0.3 --probe --device cpu --split-root data/splits/cifar10 --output results/paired-cifar10-probe
```

Remove `--probe`, use a new output root and run from a clean committed checkout
for a full-budget study. `--study legacy-c03` selects the historical `c=0.3`
input conventions and recipe budgets; provide `--split-root` and `--support-root`
for relocated verified products when running one dataset. Do not use relocated
paths as evidence of data identity; compare the recorded source files and split.
The unified entry requires matched initialization in every Split-PU stage, also
under `legacy-c03`. The historical worker used its original RNG stream instead.
A same-environment CPU probe changed selected checkpoints and metrics, so the
unified plan is not a numerical replay of historical Split-PU results. Use the
archived source and instructions below for numerical replay.

The built-in IDs are `mnist`, `cifar10`, `fashion_mnist` and `adni` (existing 2D
MRI substitute, not official ADNI; subject isolation is not checkable). Standard
split roots are `data/splits/<dataset>`. Full-meta requires the applicable audited
500-row support product plus a matching four-role split. A missing MRI support
product is a preflight blocker, not a reason to substitute validation data or
reuse another data set's approval.

Each arm writes `request.json`, `manifest.json`, `accepted.json`, and an epoch
log for fits launched through the CLI. Only a verified pair writes `pair.json`.
Moving an experiment directory does not update the paths embedded in its manifests.
Summarize complete five-seed groups, without mixing recipe or environment IDs:

```powershell
uv run python -m scripts.summarize_paired_image results/paired-full
```

Use the [paired image Python API](../../user/reference/api/tools.md#paired-image-experiments)
for custom datasets.

### Queue the unified CLI on a shared Linux host

`scripts.run_paired_image_queue` only schedules the native CLI above. It obtains
the grid through its `--dry-run`, dispatches its `--job-index`, and accepts the
native `pair.json` only after rechecking both arms and retained checkpoint hashes.
One job is one complete pair on one GPU, not a single arm. It adds no training,
prior, initialization or selection recipe. Custom dataset/encoder users still
use the Python API; this queue handles the four built-in CLI datasets.

Keep queue options before `--` and native experiment options after it. Preview
the same 90 ADNI pairs (180 fits) without touching data or reserving a GPU:

```bash
python -m scripts.run_paired_image_queue --dry-run -- \
  --dataset adni --survey-grid --c 0.1,0.3,0.5
```

For **a new, explicitly requested campaign**, use a clean committed checkout,
verified split/support products, a fresh output root, and an approved GPU pool.
Replace the example paths and GPU indices before launching. This is not an
instruction to rerun the completed historical ADNI supplement.

```bash
tmux new-session -s paired-image
python -u -m scripts.run_paired_image_queue \
  --root /path/to/new-paired-queue --gpus 0,1,2,3 --max-parallel 2 --share -- \
  --dataset adni --survey-grid --c 0.1,0.3,0.5 \
  --split-root /path/to/splits/adni --support-root /path/to/support/adni
```

Detach with `Ctrl-b`, then `d`. Closing SSH/VS Code does not stop the tmux
controller or detached workers; server reboot is not covered. The queue polls
every two seconds, uses at most one of its pairs per GPU, and never kills other
processes. Idle GPUs are admitted immediately. `--share` additionally permits
cards observed at <=20% utilization for 30 seconds with enough free memory,
rechecked immediately before training. Unobserved methods require 16 GiB free
by default (`--min-free-mib`); successful pairs on the same dataset, method,
mode and GPU model use twice their largest observed allocated peak plus 2 GiB,
rounded up to 256 MiB, with a 4 GiB floor. This is admission headroom, not a
reservation or a guarantee against another process growing. The cap is four
parallel pairs; the default is two. Temporarily unfit jobs do not block smaller
eligible jobs. Scientific budgets and batch sizes are never reduced to fit.

The numerically smallest requested seed for each dataset/method/c gates the
other seeds, irrespective of CLI argument order. A failed gate pair holds only
that family. Two non-resource-deferred attempts are allowed by default
(`--max-attempts`); each retry has a fresh directory and reruns both arms, never reusing a
half pair. Failed attempts and resource deferrals wait 120 seconds before retry;
resource deferrals before training do not consume a retry. Each worker caps
OpenMP/MKL/OpenBLAS threads at two; native execution receipts record the runtime.
Keep the
source and launch arguments unchanged for recovery; rerunning the same command
reattaches to state and worker leases without launching duplicates. An orphan
directory created before state was saved is preserved and skipped, never reused.
If native training exits successfully but pair/checkpoint acceptance fails,
the job fails closed immediately; inspect the retained evidence rather than
automatically retraining to mask an acceptance problem. A `PAUSE`
file in the queue root prevents new dispatch, without stopping existing jobs.

From another terminal:

```bash
watch -n 2 'python -m scripts.run_paired_image_queue --root /path/to/new-paired-queue --status'
python -m scripts.run_paired_image_queue --root /path/to/new-paired-queue --summarize > /path/to/paired-summary.json
```

The status view shows live GPU utilization/free memory, queue counts, heartbeat,
resource-query errors, and native per-arm epoch logs. Epoch progress is not
acceptance. Summary uses the existing paired-image aggregator on **accepted
attempts only**, reports queue coverage separately, and excludes probes from
five-seed results. Do not recursively summarize all attempt directories: an
interrupted attempt may retain a pair even though the queue later retried it.
For a short engineering check only, add queue `--device cpu` and native
`--probe --method robust_pu --seed 0 --c 0.3`; CPU probes use one slot and do
not produce full-budget study results.

### Local browser dashboard

For a readable, read-only view of **one unified queue**, run from this source checkout:

```bash
python -m scripts.serve_paired_image_dashboard --root /path/to/new-paired-queue --port 8765
```

Open `http://127.0.0.1:8765`. On a remote server, forward port 8765 in VS Code's
**Ports** panel, then open the forwarded localhost address. Alternatively use an SSH
tunnel from your own computer: `ssh -N -L 8765:127.0.0.1:8765 user@server` (add your
SSH port as needed). Do not expose the service through a public proxy. It binds only
to loopback, rejects foreign hosts/origins, and has no write or training endpoints.
No frontend packages, CDN, or additional runtime dependencies are needed; this is
a repository script, not an installed-wheel UI.

The dashboard provides five-second refresh, refresh pause/manual refresh, task filters,
per-arm progress/log tails, retry/gate reasons, live GPU compute/memory utilization,
and a downloadable **status snapshot**, not a verified results workbook. GPU figures
describe the whole card; assigned queue job IDs do not identify all processes on it.
The page displays missing telemetry, unavailable data and stale heartbeats explicitly.
It preserves filters and the last successful view during a connection failure.
Log reads are bounded and remain inside the selected root; no checkpoint scan or hash
verification runs on refresh. Global ETA is intentionally unavailable because methods,
GPU sharing and acceptance stages have different costs; recorded elapsed time is shown.

The completion fraction counts scheduler-recorded accepted **pairs**, not epochs or
individual arm receipts. It is not a fresh re-verification or formal protocol admission.
Probe mode remains visible and does not become a full-budget result. Follow the queue's
`--summarize` step above to re-verify and aggregate accepted attempts before delivery.
Unknown/legacy queue formats are rejected, not silently imported. This view covers only
the selected queue, not all historical project experiments.

To keep the viewer available after disconnecting, launch the command in its own tmux
session and detach with `Ctrl-b`, then `d`. Closing the page or stopping this viewer
does not stop the separate training controller/workers. Pausing **page refresh** also
does not create the queue's `PAUSE` file. A server reboot is not covered. If the port
is occupied, choose another `--port` and forward that port instead.

### Replay historical paired results

The former MNIST launcher, CIFAR-10 / Fashion-MNIST controller and shared
single-arm worker are retired from the current checkout. Do not resume an old
queue or mix its outputs into a new run.

The historical ADNI supplement at source `87aa1453` and the SCAR sweep at
`9110eeff` likewise remain archived studies, not resumable inputs to the unified
queue. Keep their fixed sources, original receipts and result deliveries.
Migrating orchestration does not recast those results as new-interface runs;
in particular the Split-PU initialization difference described above remains.

- For the archived local CIFAR-10 Split-PU `c=0.3`, seed 0 CPU probe, follow
  `local-legacy/cifar10-split-pu-replay/README.md` inside the saved
  `results/mnist-paired-autodl-20261127-final/` bundle. It restores the recorded Git
  base, patch and standalone files in a separate checkout. It verifies both arms'
  checkpoint hashes, PA/OA selections, test metrics and paired differences against
  the saved baseline. This is a short same-environment check, not a rerun of the
  full historical CUDA study.
- For the completed AutoDL MNIST run, retain the separate `source.tar.gz`,
  `source-commit.txt`, `plan.json` and run receipts in the same bundle. The local
  replay snapshot is not a substitute for that source archive.

The old MNIST progress viewer is retained only in the completed run bundle for
reading that queue's historical logs. For new experiments, adapt the
[read-only progress example](../../user/howto/custom_experiments.md#watch-a-local-experiment)
into a one-off script that reads the events your experiment records.
