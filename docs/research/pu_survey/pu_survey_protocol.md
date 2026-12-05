# PU Survey Experiment Protocol

> This protocol outlines the experiment requirements: objectives, data and splits,
> model-selection protocols, result grouping, and delivery acceptance. It is a lasting
> reference for the study design.
>
> Related documents: [experiment_layer.md](../../dev/experiment_layer.md) provides optional
> Chinese design and implementation background. See the [README](README.md) for current
> capability boundaries and the [runbook](runbook.md) for commands.
> [dual_architecture_plan.md, section 7](../../dev/dual_architecture_plan.md) provides optional Chinese
> background on architecture planning; [method cards](../method_cards/) provide optional
> Chinese research background on individual implementations and their limitations.

> **Revision, 2026-10-21:** Q1–Q3 and training-time clean support (section 2.4) were finalized.
> This revision adds paper-first adjudication of sampling assumptions and the
> “calibration not applicable” category; defines the canonical prior and view conversion;
> lists clean-support runs separately as `PA+clean-support` in the same table; and states
> architecture-exception criteria and recipe registration. See sections 1.2, 2.3, 2.4, 2.5,
> 3, 4, and 5.
>
> **Revision, 2026-11-08:** clean support covers all eight datasets. IMDB/20News support is
> carved from frozen-split SBERT features; ADNI support is carved from frozen-split raw images.
> ADNI permits only `group_policy="unverifiable"`, recording unverifiable subject isolation
> and owner approval `approved_by_protocol_owner_20261108`. The support seed must equal
> the split seed and be declared before inspecting labels. The execution matrix remains
> `survey-v3.2`, revision `2026-11-08-clean-support-coverage`; the recipe registry is
> `survey-recipes-v1.3`.
>
> **Revision, 2026-12-01:** the next comparison asks which methods are competitive after
> method-specific tuning under matched PU conditions and comparable tuning budgets.
> Internal tuning is distinct from formal evaluation. Saved results from `survey-v3.2`
> and `survey-recipes-v1.3` retain their recorded identities and metrics.
>
> **Baseline execution, 2026-12-01:** `survey-v3.3` and `survey-recipes-v1.4` use
> `lbe_neural` with its default schedule. Image units use features from the existing
> frozen, seeded ResNet-18; text and tabular units use their prepared 2-D inputs.
> The classifier fits on OS PU labels without an external training prior. PA uses
> the recorded population prior on SCAR validation only. Historical `lbe` results
> from v3.2 and earlier use linear LBE, not `lbe_neural`.
>
> **Revision, 2026-12-02:** for the tuned comparison, each method uses one shared set of
> training hyperparameters per applicable selection protocol. Checkpoints and thresholds
> are selected per condition and seed. This research-design revision does not change the
> frozen baseline execution matrix, recipe registry, or historical results.

## 0. References

1. *Accessible, Realistic, and Fair Evaluation of Positive-Unlabeled Learning Algorithms*
   (Wang et al., ICLR 2026).
   Source repository: https://github.com/wu-dd/PUBench
2. *PU-Bench: A Unified Benchmark for Rigorous and Reproducible PU Learning*
   (Chen et al., 2026).
   Source repository: https://github.com/XiXiphus/PU-Bench

## 1. Experiment objectives

This protocol chooses specific research conditions: OS input, SCAR or named LBE-A/B fixed-count
labeling, method-configured native-U or TS-compatible risk pools, the split-recorded population
prior, independent PA/OA selection, and specified representations.
For formulas and applicability conditions, see the public concepts on
[sampling](../../user/concepts/pu_sampling.md),
[labeling mechanisms](../../user/concepts/scar_sar.md),
[prior semantics](../../user/concepts/class_prior_semantics.md),
[model selection](../../user/concepts/pu_model_selection.md), and
[representations](../../user/concepts/representations.md).
New runs retain these dimensions in `research_settings`; reports preserve the original settings
per seed and display readable summaries.

### 1.1 Overview

**Primary question:** Under matched PU conditions and comparable tuning budgets, which
algorithms are more competitive when their selected hyperparameters are held fixed across
datasets, label frequencies, and seeds?

Secondary questions:

1. What advantages do the different PU method categories offer, and under which conditions?
2. How stable are PU methods at different labeling frequencies?
3. How large is the gap to fully supervised learning, and where can methods improve?

### 1.2 Clarifications

- Objective 1 uses the Survey taxonomy: A. data inspired methods, B. objective inspired
  methods, and C. optimization inspired methods. Following reference 2, add a fully
  supervised oracle comparison outside these three categories as a reference upper bound;
  it is not a guaranteed empirical upper bound for every finite run.
- Assess an “advantage” through two **independent** model-selection protocols: PA, the main
  PU protocol, and OA, the oracle comparison using true validation labels. For each method,
  PA selects one shared set of training hyperparameters on `pu_val`; OA independently
  selects one on `clean_val`. Each set is held fixed across all eight datasets and every
  prescribed label frequency and seed in that protocol's evaluation grid. The sets may
  coincide, but an OA selection cannot substitute for a PA selection. Within each condition
  and seed, each protocol still selects its own checkpoint (or fitted endpoint) and threshold.
- Report independent true-label test Accuracy as the mean and standard deviation over five
  repetitions. AUC, F1 score, Precision, and Recall are additional final-test metrics recorded
  in run manifests and summaries. They do not select hyperparameters or checkpoints and are
  not combined with PA/OA into one score. F1/Precision/Recall use positive label `1`. When a
  metric is undefined because of degenerate test labels or predictions, record `null` and a
  reason, rather than inserting zero or discarding the run.
- Match the dataset and split, input sampling design, labeling mechanism and frequency,
  seeds, population-prior rule, representation/training path, validation supervision, and
  test metrics within a comparison. Retain each method's documented risk-pool and prior
  consumption semantics. Do not force different training algorithms to use identical
  optimization settings to make a comparison fair.
- Objective 2 uses **label ratio / label frequency** for the mean proportion of true positives
  observed as labeled positives, as in references 1 and 2: $`c=P(S=1\mid Y=1)`$.
  It is distinct from the class prior, written separately as $`\pi=P(Y=1)`$.

## 2. Datasets

### 2.1 Dataset selection

Use eight datasets spanning images, text, and tables (references 1 and 2):

- Text: IMDB and 20News.
- Images: CIFAR-10, the ADNI slot, MNIST, and F-MNIST.
- Tables: Spambase and Connect-4.

> Follow PU-Bench's processing approach: fixed `all-MiniLM-L6-v2` produces 384-dimensional
> SBERT vectors for text, which enter an MLP as two-dimensional numeric features.
> Tables use an MLP and images use a CNN. PU-Bench does not train an end-to-end Transformer
> for these text tasks.

### 2.2 Dataset properties and binary class definitions

![Original dataset properties](assets/Dataset.png)
![Positive and negative class definitions](assets/Dateset_PU.png)

Lock binary mappings as follows: 20News `0,1,2,3 vs 4,5,6`; IMDb `1 vs 0`; MNIST even vs odd;
F-MNIST `0,2,3,4,6 vs 1,5,7,8,9`; CIFAR-10 `0,1,8,9 vs 2--7`; the ADNI slot `0 vs 1,2,3`;
Connect-4 Win vs Loss/Draw; Spambase Spam vs Not Spam. These mappings follow reference 2,
Table B.2, reproduced in `assets/Dateset_PU.png` above. A change in data version or label
encoding requires an auditable mapping conversion.

**P1.4-R input encoding policy (2026-10-14, determined before execution):**

- MNIST/F-MNIST retain official train/test boundaries and raw uint8 pixels as single-channel
  `N×1×28×28`, without resizing. Fit channel statistics only on the `train` role.
- 20News uses the `bydate` version, mapping newsgroup-name prefixes to Alt(0), Comp(1),
  Misc(2), Rec(3), Sci(4), Soc(5), and Talk(6), following Table B.1
  (`assets/Dataset.png`). Sort directories and filenames stably, decode with `latin-1`,
  and retain headers, footers, and quotations, following PU-Bench
  `data/News20_PU.py` with `remove=()`. Then use the pinned SBERT revision.
- Connect-4 retains win/loss/draw semantics. Order its 42 cells as
  `a1,a2,…,a6,b1,…,g6`, with three fixed `b,o,x` one-hot columns per cell, giving 126
  features. After splitting, fit per-column z-scores on `train` only; reuse them for the
  other three roles with zero-variance protection. This standardization is the maintainer's
  shared tabular policy. It differs from the reviewed PU-Bench loader's one-hot-only path,
  so feature equivalence is not claimed.

These rules govern input reading and split preprocessing. The selected v3.x protocol and its
bindings determine execution recipes, supported scope, and formal eligibility.

> **ADNI slot clarification (2026-10-12):** reference 2, Table B.1 calls this dataset Alzheimer
> MRI, with NonDemented 0, VeryMildDemented 1, ModerateDemented 2, and MildDemented 3.
> Thus `0 vs 1,2,3` treats NonDemented as positive, with prior 0.5. This project actually
> uses a mirror of the four-class Kaggle dataset, totaling 6400 images; it is **not official
> ADNI data**. See the [substitute-data receipt](data/adni_substitute_receipt_20261012.json)
> and [data-source and license boundaries](data/README.md). PU-Bench's loader treats
> Moderate+Mild as positive, unlike this protocol. Only its reading/preprocessing approach
> is reused (grayscale, resizing to 128×128); class definitions and splits follow this protocol.

### 2.3 PU data generation

1. Use OS generation throughout so methods share the same underlying training data.
   `os_or_ts` identifies the algorithm's **training view**: `os` is the original OS view;
   `ts` enables TS-OS calibration for native-TS methods, producing a TS-compatible view.
   The underlying data remain OS; `ts` does not independently resample TS data.

   > TS-OS calibration applies
   > $`D_{U}^{k} \leftarrow D_{U}^{k}\cup D_{P}^{k}`$
   > during each training mini-batch: the positive batch still supplies positive loss and also
   > joins the TS method's unlabeled-loss input. Validation and test retain the original OS
   > protocol without this merge. The default is `os_or_ts=os`. Use `os_or_ts=ts` only
   > for methods whose ledger declares a native-TS assumption and whose training interface
   > allows replacement of the unlabeled-loss input. This argument does not generate strictly
   > independently sampled TS data.

   > **Scope:** retaining OS validation/test views constrains views used for selection or
   > adjudication. If an upstream implementation defines a validation quantity on a merged
   > marginal pool, such as VPU validation variational risk whose upstream `val_x_loader`
   > covers the full validation partition, that quantity **may** be computed and recorded as a
   > source diagnostic or view comparison. It **must not** act as a PA/OA selection criterion.
   > Selecting with it would require a compliant OS view and separate documentation.
   > The method card must record both the upstream definition and this restriction.

   > **General calibration definition:** the unlabeled training-risk term operates on
   > $`D_U \cup D_P`$. Equivalent implementations for non-mini-batch methods also count,
   > such as PUET duplicating positive rows into the unlabeled-risk role at each tree root
   > under TS. A literal mini-batch is not required.
   >
   > **Calibration not applicable:** a native-TS method without a replaceable unlabeled-risk
   > term, such as PULNS reward-based training, may run with an `os` view. Its method card
   > and ledger must justify and register why the term is not replaceable, distinguishing it
   > from missing required calibration. The registered linear `pusb` baseline likewise has
   > no such replacement hook; it is distinct from the calibrated `pusb_kernel` path.
   > Native-TS methods with a replaceable term must be calibrated; this rule also governs
   > CVIR unless a separate justification is registered.
   >
   > **Separate OS clean-support variant:** `self_pu_full_meta` uses the native U risk pool
   > on OS-generated SCAR data, with an independently audited clean support set for meta training.
   > It is not part of the TS-OS calibration comparison. Report it separately from the calibrated
   > PU-only `self_pu` ablation. `PA+clean-support` uses `pu_val`, OA uses `clean_val`, and each
   > selected checkpoint and threshold is evaluated on independent `test`. The versioned profile
   > defaults to `os` and rejects explicit `ts`; the exploratory TS adapter is not a Survey recipe.
   >
   > **Shared approximations, recorded here rather than repeated in each method card:**
   > - The calibrated view has $`D_P \subset D_U'`$, so P and U are not independent,
   >   unlike strict case-control sampling.
   > - Balanced mini-batch sampling makes $`U \cup P`$ differ from exact population-mixture
   >   proportions; see the representation discussion in issue #122.

   > **Sampling-assumption adjudication:** determine `native_sampling_assumption` from the
   > original paper first. If paper and reference code disagree, retain the paper's assumption
   > and record the difference in the method card/ledger. If the paper is silent, use the
   > reference code and record “paper unspecified; classified from code.” This order governs
   > sampling assumptions only. Other paper/code differences, including losses and
   > hyperparameters, require case-specific adjudication.

2. Observe positive labels at **label ratio / label frequency**
   $`c\in\{0.1,0.3,0.5\}`$. When studying $`c`$, hold the dataset population prior
   $`\pi`$, split, labeling mechanism, and other settings fixed. Reference 1 describes the
   OS labeling design. SCAR requests a fixed count $`n_{L}=\mathrm{round}(c n_{+})`$
   sampled uniformly without replacement from true positives, recording
   $`c_{\mathrm{realized}}=n_{L}/n_{+}`$. It does not use per-row Bernoulli labeling.
   The implementation clamps the requested count to the available positives and labels at
   least one when positives exist; manifests retain requested and actual counts when they differ.

   > SCAR (instance-independent labeling) is the main experiment. SAR is a separate stress test:
   > - Use only $`c\in\{0.05,0.5\}`$, aligned with PU-Bench's SAR setting. Locked
   >   implementation details are in [strategies.py](../../../pu_toolbox/experiment/strategies.py).
   > - Keep a fixed $`n_{L}`$ and save requested/actual counts, weight/score versions, and
   >   generation seeds.
   > - Under SAR, PA may appear only as diagnostic logging; formal selection and conclusions
   >   use OA alone.
   > - Any algorithm passing input/training gates may participate in SAR OA, labeled either
   >   “natively applicable” or “robustness under violated assumptions” according to its assumptions.
   > - **Current execution scope:** this permission is a design principle. the matrix binds mechanisms
   >   through `method_profiles[*].labeling_mechanisms`; only methods without that field expand
   >   the SAR axis. `kldce`, `lagam`, `pulns`, and `self_pu_full_meta` are pinned to
   >   `["scar"]` and do not enter SAR in this matrix. The remaining 18 methods participate
   >   in SAR–OA; `pn_oracle` is a separate oracle baseline without a mechanism axis.
   >   The native-SAR entries are `lbe_neural`, `pusb_kernel`, and `gradpu`.

### 2.4 Training, validation, and test splits

The numbered requirements continue across four groups: roles, splitting, workflow, and delivery.

**(A) Data roles and uses**

1. `train` exposes only PU labels for fitting; `pu_val` exposes labeled positives and U
   for PA selection; `clean_val` has true labels for OA oracle comparison; `test` has true
   labels but cannot participate in model selection.
2. PA must not expose `clean_val` or `test` to models or callbacks; OA receives
   `clean_val`. When an algorithm explicitly requires training-time clean labels, provide
   the minimum necessary clean support and record its source and size in the method
   card/ledger. Report both applicable selections separately from pure-PU results; label the
   SCAR PA variant `PA+clean-support`. SAR remains OA-only.
   Clean support must be disjoint from train, pu_val, clean_val, and test. This study draws
   it uniformly from the already split train partition and removes those rows from train.
   Record this as benchmark-adapted, rather than original-paper reproduction. Use 100 support
   rows for Spambase and 500 for each other dataset, charging both positive and negative labels
   to the training-time true-label budget
   (`budget_approval=approved_by_protocol_owner_20261021`).
   Coverage includes all eight datasets: IMDB/20News support is carved from frozen-split
   SBERT features and ADNI support from frozen-split raw images. The support seed must equal
   the split seed and be declared before label inspection
   (`support_seed_policy="support_seed equals split_seed, predeclared before label inspection"`).
   The ADNI substitute has no subject IDs, so only `group_policy="unverifiable"` is permitted.
   Record `subject_isolation="not_checkable"`, known risks, and owner approval
   `approved_by_protocol_owner_20261108`. This exception does not verify subject isolation;
   ADNI results remain benchmark-adapted. The `PA+clean-support` route must retain separate
   selection results and cannot substitute OA for PA. PA runs cannot reuse `clean_val` or
   `test` as support.

**(B) Splitting and label regeneration**

3. The research team, acting as toolbox users, prepares train, PU validation, clean validation,
   and test according to references 1 and 2 and dataset constraints. Retain PU-Bench's independent
   test set. Stratify the original training source, holding out 10% for validation: 5% pu_val
   and 5% clean_val, leaving 90% train. The validation roles must be disjoint; clean_val and
   test retain natural class priors. Here user preparation means **splitting and preprocessing**.
   Supply four partitions with **true labels**; after splitting, the toolbox generator
   (item 8) creates the `{+1, 0}` PU views for train/pu_val and records `c_realized`.
   Clean_val/test retain their true labels.

   > **PU-Bench test-source audit (commit `2d95a19`, verified):** MNIST, F-MNIST,
   > CIFAR-10, IMDB, and 20News provide official test sets. Spambase, Connect-4, and the
   > ADNI slot do not; hold out 20% using `train_test_split(test_size=0.2, stratify=y)`.
   > Following PU-Bench, stratify validation within source train **before** PU sampling
   > (`split_source_before_pu_sampling`), preventing case-control duplicates across boundaries.
   > This study uses a seed-driven 10% validation pool. PU-Bench's `param_sweep_*.yaml`
   > uses `val_ratio: 0.01`; this study uses 5%+5% as specified in item 3.

4. Five experiment seeds jointly determine the original split, SCAR/SAR labeling, and training
   randomness. Within one seed, all methods, PA/OA, PN oracle, and all $`c`$ values share
   the same underlying split. Within one $`c`$, they share the same P/U labels. Scanning
   $`c`$ regenerates only $`S`$ labels, without changing samples, splits, or
   $`\pi_{population}`$.

**(C) Training, selection, and evaluation**

5. **Internal tuning.** Declare each method's tuning datasets, conditions, seeds, and
   budget before training. Include the current baseline (`{}`) in the candidate pool.
   The tuning datasets can include all eight; GEN-PU uses the validation roles of all eight
   in this round. Train each candidate once per condition and seed in the tuning panel
   under its declared training and stopping policy. Share each trajectory between the
   applicable selectors. For each candidate and unit, select the checkpoint (or fitted
   endpoint for non-epoch methods) and threshold offline: PA maximizes proxy Accuracy on
   generated `pu_val`; OA maximizes Accuracy on true-label `clean_val`.
   SAR remains OA-only. Use the same validation threshold grid, breaking ties by earliest
   checkpoint (epoch/component), then earliest threshold. Aggregate the resulting validation
   scores across tuning units separately for PA and OA according to the declared rule.
   Each selector chooses **one set of training hyperparameters per method** from those
   aggregates, breaking ties by candidate order, rather than choosing a candidate per unit.
6. **Evaluation with fixed hyperparameters.** Freeze each method's selected hyperparameters
   for the corresponding protocol across all datasets, prescribed label frequencies, and
   seeds. Train separately for each condition and seed, or reuse the matching training
   trajectory. Share that trajectory if PA and OA chose the same hyperparameters. Within
   each unit, select only the checkpoint or fitted endpoint and threshold by the applicable
   validation criterion. Freeze that selection before evaluating on independent `test` and
   reuse its validation threshold and score transformation. Do not tune on test or combine
   training and validation for retraining. Record selections, fitted checkpoint or endpoint
   references, and test results separately for each protocol.

**(D) Interfaces, deliverables, and provenance**

7. Provide `fit(model, train, pu_val, clean_val, test)` or an equivalent interface accepting
   an already split and preprocessed four-role `DatasetBundle`. The runner does not split raw
   data; users supply training, validation, and test partitions.

   > **Split scripts and runner responsibility:** item 7 means `ExperimentRunner.fit`
   > accepts prepared roles rather than splitting raw data. The toolbox also supplies
   > `scripts/prepare_survey_splits.py` and `datasets.py:prepare_survey_dataset` as tools for
   > the research team's preparation in item 3. Items 3 and 4 lock the 90/5/5 proportions,
   > policy, and seeds; scripts execute those choices. Design responsibility remains with
   > the protocol and research team.

8. The toolbox must support training models with user-supplied data and requirements through
   configurable training and generation APIs. These DIY interfaces serve all toolbox users.
   Keep candidate attempts and validation scores in internal run records. Use the adopted
   hyperparameters in the toolbox's Survey configuration (section 5, item 4).
9. Keep the research team's validation-only tuning script separate from the reproduction
   entry point. Reproducers train with the fixed Survey configuration and apply the usual
   validation-based checkpoint and threshold rules, without repeating the search.
10. PN oracle uses all true PN labels in the same underlying train partition as PU runs,
    with the same representation, backbone, split, and five seeds and a comparable tuning budget.
    It selects only by true-label clean_val Accuracy and appears as `PN oracle (OA only)`.
    Do not fabricate PA results.
11. Record random seeds, sample indices, and split manifests. This is a protocol requirement,
    not an automatic splitting responsibility of the runner.

> [experiment_layer.md](../../dev/experiment_layer.md) provides optional Chinese implementation
> background and automated-verification details for these requirements.

### 2.5 Feature representations and backbones

Use a shared representation/backbone and comparable tuning budgets **within a comparison
group**. Compare trends across datasets rather than pooling scores into one ranking.
This does not require the same backbone across all modalities or datasets.

1. Images use ResNet-18. A future PU-Bench dataset-specific backbone must have its own
   configuration and report, without replacing this study's main ResNet-18 protocol.
2. Tables use an MLP.
3. Text uses fixed `all-MiniLM-L6-v2` to generate 384-dimensional SBERT vectors for an MLP;
   an end-to-end Transformer is not a prerequisite.
4. Use the same representation/backbone within a comparison group, including matched PN
   oracle references. Report fixed-feature training on frozen embeddings separately from
   end-to-end backbone training, even when both use ResNet-18. Results with different
   backbones or representations also belong in separate comparisons. For Dist-PU, Split-PU,
   Robust-PU, Holistic-PU, Self-PU, and Self-PU full-meta, the four image datasets have a
   separate SCAR End-to-end entry for joint ResNet-18 training. A run is deliverable when its
   own checkpoints and selected test results pass validation. The fixed-feature Survey and
   End-to-end entries report their results independently.
5. Apply consistent grayscale/RGB handling as defined in
   [image.py](../../../pu_toolbox/experiment/image.py). Record input dimensions, first-layer
   settings, normalization, and augmentation in manifests. Method-private networks are
   reported only as `benchmark-adapted` paths.
6. Fit learnable preprocessing statistics only on each seed's train partition, then freeze
   them. Use image augmentation only for training. For text, record the
   `all-MiniLM-L6-v2` revision, 384-dimensional output, and embedding-cache hash.

**Architecture exceptions:** an exception exists only when the paper makes an architecture/recipe
part of the method or the method's mechanism depends on it. Replaceable author-code choices,
such as a backbone or optimizer, do not qualify; use the shared architecture above.
For exceptions, register paper evidence in the method card/ledger and report separately under
items 4–5. A shared-architecture comparison **SHOULD** also be provided where feasible; this is
a recommendation, not a hard admission gate. Otherwise explain its absence in the table/card.

#### Relationship to the dual-architecture plan

The dual-architecture plan is **not a prerequisite for text SBERT vectors or tabular MLP paths**.
It supplies part of the work required for fair image comparisons. See the optional Chinese
background in [dual_architecture_plan.md](../../dev/dual_architecture_plan.md),
section 5 (implementation phases) and section 7 (fairness policy), for implementation and later
independent work.

## 3. Class priors and related parameters

1. Distinguish the population/test-distribution prior $`\pi_{population}=P(Y=1)`$,
   the constructed training object's $`\pi_{train}`$, and the native-U prior
   $`\pi_{U}`$. Define $`\pi_{population}`$ as the empirical positive proportion in
   the complete binarized source pool before stratified splitting, so it is constant across
   seeds. It is generation metadata, not inferred from PU labels, train, U, or test subsets.
   Hold $`c`$ scans at a fixed $`\pi_{population}`$ and record all three priors and
   the realized $`c`$ in every run.

   **Canonical prior:** use $`\pi=\pi_{population}=P(Y=1)`$ as the canonical input.
   Convert for methods requiring an unlabeled-pool prior according to their training view:

   | View | Unlabeled risk pool | $`\pi_U`$ |
   |---|---|---|
   | `ts` (calibrated) | $`D_U \cup D_P`$, approximating the population marginal | $`\pi_U = \pi`$ |
   | `os` (SCAR, labeling frequency $`c`$) | Unlabeled subset only | $`\pi_U = \pi(1-c)/(1-\pi c)`$ |

   For fixed-count sampling $`n_L=\mathrm{round}(c n_+)`$, the corresponding count-based
   expression is $`\pi_U = (\pi n - n_L)/(n - n_L)`$, where $`n`$ is train size.
   It uses the known population prior $`\pi`$ and observed PU counts. This matches the probability
   expression when its labeling frequency corresponds to the observed labeled mass; finite-sample
   class proportions and count rounding need not reproduce the population identity exactly.

   The Survey layer must match each method's actual risk view and prior consumption: the
   calibrated `ts` view consumes $`\pi`$, while an `os` method requiring a native-U
   proportion consumes converted $`\pi_U`$. The caller supplies only $`\pi`$;
   run metadata records the mapping. For standalone APIs and Pipeline's declared-target
   conversion, see [prior semantics](../../user/concepts/class_prior_semantics.md) and the
   [API reference](../../user/reference/api/classifiers.md#classifiers-and-estimators). Estimator output targets, such as labeling
   frequency $`c`$ or mixture proportion, must be declared in their metadata and converted
   to $`\pi`$ before downstream use where a population prior is required.

2. The main study may supply true $`\pi_{population}`$ to methods requiring a population
   prior and to PA, but must label this as `known-prior` (oracle-prior). Do not pass
   $`\pi_{U}`$ or $`\pi_{train}`$ indiscriminately to every parameter named
   `class_prior`; each method's paper and implementation define its parameter semantics.
3. Sensitivity to $`\pi`$ estimators may be studied separately. Do not combine it with main results
   using true $`\pi_{population}`$.
4. Start from the reference studies, each method's original paper, and its official code.
   Record the starting values and their sources, and tune under this study's conditions.
   Learning rate, batch size, epochs, early stopping, and other optimization settings may
   differ by method or candidate. Do not tune experimental factors such as label frequency
   or protocol-defined settings such as the method's calibrated training risk view. See
   section 5 for tuning budgets, run records, and the adopted configuration.

## 4. Target algorithms

- **A.** PAN, GEN-PU, PULNS, RP, CVIR, Holistic-PU, P3MIX.
- **B.** uPU, nnPU, KLDCE, VPU, Dist-PU, PULDA, PUSB, and neural LBE.
- **C.** PUET, Grad-PU, Robust-PU, Split-PU, LAGAM, Self-PU.
- **Oracle:** fully supervised reference upper bound, giving 21 PU methods plus one oracle,
  or 22 target methods.

Maintain method interpretation records for the original paper/code versions, implementation
status, `native_sampling_assumption`, `run_view` (OS/TS-compatible), `calibration_applied`,
`prior_semantics`, `adaptation_level` (`source-faithful`/`benchmark-adapted`), modalities,
and backbones. Registry metadata owns implementation capability/source identity; method cards
own research details, and the ledger retains routing semantics rather than review history.

Record sampling-assumption evidence using the order in section 2.3: paper, code, or paper unspecified
and classified from code. Record paper/code differences. `prior_semantics` must identify
$`\pi`$, $`\pi_U`$, or no required prior. A native-TS method with
`calibration_applied=false` must be classified as “calibration not applicable” or
“required calibration missing.”

Each dataset×method cell must pass execution, prior-semantics, OS/TS-view, and
backbone-comparability gates before joining the main leaderboard; list reasons for failures.
Release of a complete main leaderboard requires all 22 target methods to pass their applicable
gates. Until then, results must be explicitly labeled `pilot / partial benchmark`.

> Capabilities and source identities come from the algorithm registry. Method cards document
> formulas, variants, and limitations. `method_ledger.json` retains sampling assumptions,
> calibration interfaces, and prior semantics, without an approval workflow.

## 5. Results, reproduction, and delivery acceptance

1. Keep SCAR–PA main results, SCAR–OA oracle comparisons, SAR–OA stress tests (LBE-A
   and LBE-B separately), and PN oracle references distinct. Within each, report by dataset,
   native assumptions, and training path (2-D `native_2d`, fixed-feature adapter, or
   end-to-end CNN). Report experiments with extra clean training support separately from
   pure-PU experiments for both PA and OA. Use `PA+clean-support` for the SCAR PA variant;
   record the support source, size, and label budget under section 2.4, item 2. Do not rank
   clean-support or end-to-end results against pure-PU or fixed-feature results in one table.
   ADNI support reports must identify the substitute data and state
   `subject isolation: not checkable`.
2. Compare methods only within matched conditions (section 1.2), using independent-test
   Accuracy averaged over the five seeds. Report standard deviation, single-configuration
   cost, complete tuning cost, and peak GPU memory. No significance threshold is prescribed.
   Test results on datasets whose validation roles were used for tuning assess performance
   on those datasets, not transfer to datasets excluded from tuning.
3. Before tuning, declare a comparable search budget for each comparison group: candidate
   counts and tuning coverage (datasets, label frequencies, and seeds), a common accounting
   policy for outer trials, internal searches and failed attempts, and a resource cap or
   a justified equivalent compute envelope. Declare how unit-level validation scores are
   aggregated, how failures are handled, and any screening stages. In staged tuning,
   each selector advances candidates using only its own validation criterion. Share
   training for the union of advanced candidates, but keep each selector's shortlist
   independent. Identical epoch or batch-size grids are not required. Equal trial counts
   alone do not establish comparable effort when individual trials or internal searches
   differ materially. Record the budget, actual expenditure, and deviations; where budgets
   are not comparable, disclose the difference and do not present a matched ranking.
4. Keep the baseline, attempted settings, source references, per-unit and aggregated
   validation scores, and separate PA/OA shared hyperparameter selections in internal run
   records. Record checkpoint and threshold choices per evaluation condition and seed.
   Record hardware/software and limits, per-configuration training plus validation cost,
   total tuning cost (including internal search and failed attempts), and peak GPU memory.
   Account for shared data preparation separately. Put the adopted settings for each
   applicable protocol in the toolbox's current Survey configuration; reproduction does
   not require exposing the candidate pool or rerunning the tuning search.
5. The internal tuning pass does not retry candidates and does not compute test metrics.
   Record failures and account for them in the tuning budget. A run with different parameters
   is a new trial; do not silently replace a failed trial. The original retry rules remain
   part of the runs and reproduction configurations that used them.
6. Every artifact must retain Python/PyTorch/CUDA/GPU information, method/data configuration,
   central-registry version, seed, split/label manifests, selection artifacts, and result schema.
   Record code commit and dependency-lock identity directly or through shared evidence referenced
   by the manifest's `batch` block; see the [runbook](runbook.md). Disclose missing information
   in source/row reasons. Export does not grant formal eligibility. Multiple runs may complete
   a seed×c grid if their environments, splits, and settings remain explainable and consistent.
   Historical manifests remain unchanged. Existing summary review conclusions remain facts
   of the original report and are not inferred again from new configurations.
7. Interpret results using method limitations, possible combinations/improvements, and the
   advantages/disadvantages of the three categories. Distinguish “literature facts,”
   “observations in this study,” and “inference.”

> [experiment_layer.md](../../dev/experiment_layer.md) provides optional Chinese implementation
> background and infrastructure acceptance checks.

## 6. Considerations during the study

1. Possible and observed limitations and strengths of each method.
2. Improvements or combinations relative to other methods.
3. Advantages and disadvantages of each method category.
4. Improvements or combinations across categories.
