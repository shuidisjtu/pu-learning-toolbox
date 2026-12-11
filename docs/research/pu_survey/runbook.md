# Running Experiments and Generating Reports

This guide covers the repository's Survey example scripts. To call `ExperimentRunner`
directly, prepare four data roles, or extend generators, trainers, and selection strategies,
see [custom experiments](../../user/howto/custom_experiments.md).

Run commands from the repository root with Python 3.11:

```powershell
uv sync --python 3.11 --extra dev --extra torch --extra report
```

New runs use `survey-v3.3`  and`survey-recipes-v1.4`. `lbe_neural` runs use OS inputs, fixed image features or prepared 2-D text/tabular features, and no external training prior.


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
Both Self-PU recipes run 200 outer epochs with four sampled optimizer updates per
student per epoch (1,600 updates total). Trusted-set refresh, the learning-rate
schedule, and regular EMA use the outer epoch. Full-meta applies a one-time 50%
teacher blend at the start of epoch 50; the ablation keeps regular EMA and weights
its TS marginal by each student's current untrusted U pool and the full P pool.

## Run the supplied Survey example

Validate the current recipes:

```powershell
uv run python scripts/check_survey_recipe_registry.py --require-present --require-locked
```

Run one unit using a prepared split:

```powershell
uv run python scripts/run_survey_experiment.py data/splits/spambase/split_0 --protocol survey-v3.3 --recipe-registry pu_toolbox/experiment/survey_recipe_registry_v1_4.json --dataset spambase --method upu --training-path native_2d --labeling-mechanism scar --seeds 0 --c 0.1 --population-prior 0.3940447729 --device cpu --out-dir results/example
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

For `lbe_neural`, use `--method lbe_neural` and omit `--population-prior`: PA reads the
recorded population prior from the split; it is not a training input. Image units use
`--training-path cnn_feature_adapter`, and text and tabular units use `native_2d`.
SCAR selects separately with PA and OA. Each SAR mechanism (`sar_lbe_a` and `sar_lbe_b`)
uses OA and the label frequencies `0.05` and `0.5`.

Use the batch entry for deterministic grid execution and resumption:

```powershell
uv run python scripts/run_survey_pilot.py --protocol survey-v3.3 --recipe-registry pu_toolbox/experiment/survey_recipe_registry_v1_4.json --splits data/splits --results results/example-grid --datasets spambase --methods upu --device cpu --dry-run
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

## End-to-end Survey image runs

The **End-to-end** entry trains ResNet-18 jointly with Dist-PU, Split-PU, Robust-PU,
Holistic-PU, Self-PU, or Self-PU full-meta. It covers `mnist`, `cifar10`,
`fashion_mnist` and `adni` on the Survey SCAR grid: seeds 0–4 and `c` of 0.1,
0.3 or 0.5. Dist-PU uses the staged histogram recipe. The `adni` slot is the
existing 2-D MRI substitute; subject isolation is not checkable.

For these methods, `run_survey_experiment.py` is the separate **Survey**
fixed-feature entry. Both paths use the same four-role and labeling rules. Each
selects on PA and OA independently and then evaluates on `test`; full-meta uses
`PA+clean-support` and OA. The two paths deliver their own results, and
cross-path comparison is a separate reporting step.

Plan the full grid or run one named cell:

```powershell
uv run python -m scripts.run_survey_end_to_end --dataset mnist --dataset cifar10 --dataset fashion_mnist --dataset adni --survey-grid --dry-run
uv run python -m scripts.run_survey_end_to_end --dataset mnist --method dist_pu --seed 0 --c 0.3 --probe --device cpu --output results/End-to-end
```

`--job-index` selects one entry from the same grid arguments. Distinct jobs can
use one output root; each needs an unused cell directory. To run the full
recipe, omit `--probe` and use a clean committed checkout. Probes have a
reduced training schedule and data subset and are not full results.

By default inputs come from `data/splits/<dataset>`. Use `--split-root` for
relocated splits. Self-PU full-meta requires the approved 500-row clean support
product for the same split. Use `--support-root` for a nondefault product
location; validation data cannot substitute for missing support.

Each cell writes `request.json`, `epochs.log`, `manifest.json` and, after
verification, `end_to_end.accepted.json`. The manifest records checkpoint
selection, test metrics and evidence that encoder and head weights changed.
Export any accepted cell, without waiting for other seeds or the Survey path:

```powershell
uv run python -m scripts.export_survey_end_to_end results/End-to-end --output results/end-to-end-metrics.csv
```

The export checks the manifest and selected checkpoint hashes and writes
one row per selection and seed. Use `--include-probes` to inspect probe results;
they remain labeled `probe`. To move a delivery, copy the entire cell directory
so its relative checkpoint paths remain valid.

### Replay historical paired results

The paired-image entry and its GPU queue are retired. Do not resume an old
queue or mix its outputs into a new run. Use the independent Survey and
End-to-end entries above for new experiments.

The November 2026 ADNI paired ResNet SCAR supplement is archived at `87aa1453`.
The tag also preserves the preceding SCAR sweep at `9110eeff` in its history.
Browse the [archived source](https://github.com/shuidisjtu/pu-learning-toolbox/tree/archive/paired-resnet-adni-20261129).

```bash
git fetch origin refs/tags/archive/paired-resnet-adni-20261129:refs/tags/archive/paired-resnet-adni-20261129
git worktree add --detach ../paired-resnet-adni-archive refs/tags/archive/paired-resnet-adni-20261129
```

For historical replay, use the original split and clean-support products,
environment, run receipts, and result delivery with the archived source. Split-PU
initialization differs across the historical implementations; keep the results
under their original study identity.

- For the archived local CIFAR-10 Split-PU `c=0.3`, seed 0 CPU probe, follow
  `local-legacy/cifar10-split-pu-replay/README.md` inside the saved
  `results/mnist-paired-autodl-20261127-final/` bundle. It restores the recorded Git
  base, patch and standalone files in a separate checkout. It verifies both arms'
  checkpoint hashes, PA/OA selections, test metrics and paired differences against
  the saved baseline. This is a short same-environment check, not a rerun of the
  full historical CUDA study.
- For the completed AutoDL MNIST run, retain the separate `source.tar.gz`,
  `source-commit.txt`, `plan.json` and run receipts in the same bundle. The local
  replay snapshot is not a substitute for that source archive. For the former
  paired-image commands, see the runbook at Git revision `f17c200a`.

The old MNIST progress viewer is retained only in the completed run bundle for
reading that queue's historical logs. For new experiments, adapt the
[read-only progress example](../../user/howto/custom_experiments.md#watch-a-local-experiment)
into a one-off script that reads the events your experiment records.
