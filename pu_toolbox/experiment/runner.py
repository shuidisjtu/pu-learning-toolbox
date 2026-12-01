"""ExperimentRunner — Template Method orchestration of the four-way protocol.

Design notes: fixed skeleton; every variation point is an injected
strategy (Generator/Trainer/SelectionProtocol) per docs/dev/experiment_layer.md
§2. Does NOT subclass — users inject their own strategy objects.
"""

from __future__ import annotations

import copy
import inspect
import tempfile
import time
import warnings
from collections.abc import Mapping
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone

from pu_toolbox.core.training_views import ROLES
from pu_toolbox.core.validation import validate_label_semantics, validate_true_binary_labels
from pu_toolbox.prior.semantics import population_to_native_unlabeled

from . import resources as resource_tools
from .bundle import DatasetBundle, DatasetPart, _validate_role_indices, validate_bundle
from .checkpoints import EpochCheckpointTrainer
from .classical_candidate import ClassicalCandidateTrainer
from .manifest import write_manifest
from .protocols import route_training_view, validate_training_view_request
from .research_settings import (
    build_research_settings,
    finalize_research_settings,
)
from .strategies import (
    DeepFitTrainer,
    FitTrainer,
    ProtocolOA,
    ProtocolPA,
    SCARGenerator,
    SupervisedTrainer,
)
from .survey_profile_identity import CURRENT_PROTOCOL_VERSION
from .survey_staged_budget import FIELD as STAGED_BUDGET_FIELD
from .survey_staged_budget import checkpoint_coverage, checkpoint_epochs, verify_trajectory
from .tracking import RunResult, RunTrajectory

_PRIOR_BINDING_TRAINERS = (
    FitTrainer,
    DeepFitTrainer,
    EpochCheckpointTrainer,
    ClassicalCandidateTrainer,
)


def _manifest_c_context(config: dict[str, Any]) -> dict[str, Any]:
    """Expose c-independence metadata without serializing arbitrary config."""
    if not config.get("c_independent"):
        return {}
    return {
        "c_independent": True,
        "broadcast_c_values": list(config.get("broadcast_c_values", [])),
    }


def _extra_supervision_context(trainer) -> dict[str, Any]:
    """Disclose opt-in extra training labels without changing legacy manifests."""
    context = getattr(trainer, "supervision_context", None)
    return {"extra_supervision": _artifact_value(context())} if callable(context) else {}


def _require_view_routable(config: dict[str, Any], trainer, model) -> None:
    """Refuse a calibrated request some hop in the chain cannot carry.

    Both hops are checked against their own ``fit`` signature: the trainer the
    config names, and the estimator it will be handed.
    """
    view = config.get("os_or_ts")
    validate_training_view_request(view)
    if view != "ts":
        return
    for target in (trainer, model):
        route_training_view({}, inspect.signature(type(target).fit).parameters, "ts", target)


def _effective_training_view(model, requested_view):
    if requested_view is not None:
        return requested_view
    parameter = inspect.signature(model.fit).parameters.get("os_or_ts")
    return parameter.default if parameter is not None else None


def _bind_training_prior(population_prior, model, trainer, labels, input_sampling, view):
    """Adapt only explicitly opted-in estimators on the built-in fit path."""
    if population_prior is None or type(trainer) not in _PRIOR_BINDING_TRAINERS:
        return population_prior, None
    if getattr(model, "_runner_prior_parameter", None) == "training_table_prior":
        return (population_prior if input_sampling == "os" else None), None
    if (
        getattr(model, "_convert_os_population_prior", False)
        and input_sampling == "os"
        and view == "os"
    ):
        q = float(np.mean(np.asarray(labels) == 1))
        return (
            population_to_native_unlabeled(population_prior, q, input_sampling="os"),
            {
                "rule": "population_to_native_unlabeled",
                "original_value": population_prior,
                "q": q,
            },
        )
    return population_prior, None


def _record_fit_priors(trajectory, params, trainer, prior_source, conversion):
    estimator = trajectory.model
    explicit = trajectory.prior_consumptions
    evidence_rows = getattr(estimator, "_prior_consumptions_", ()) if explicit is None else explicit
    runner_parameter = getattr(estimator, "_runner_prior_parameter", None)
    for evidence in evidence_rows:
        if not isinstance(evidence, Mapping) or not all(
            isinstance(evidence.get(key), str) and evidence[key].strip()
            for key in ("consumer", "partition", "target", "source")
        ):
            raise ValueError(
                "prior consumption must name its consumer, partition, target and source"
            )
        value = evidence.get("value")
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError("consumed prior must be a finite real value in [0, 1]")
        record = dict(evidence)
        if explicit is None and type(trainer) in _PRIOR_BINDING_TRAINERS:
            origin, _, parameter = record["source"].partition(".")
            if origin == "fit" and parameter == runner_parameter:
                record["source"] = prior_source
                if conversion is not None:
                    record["conversion"] = conversion
            elif origin == "estimator" and parameter in params:
                record["source"] = f"candidate.{parameter}"
        yield record


def _manifest_view_context(config: dict[str, Any]) -> dict[str, Any]:
    """Record which training view the run was bound to (protocol §2.3).

    Only ``"ts"`` changes training, so it alone reports the calibrated view.
    Written on every manifest -- including the rejected ones -- because a
    refusal that leaves no trace cannot be told apart from a run that was never
    requested, and the aggregation gates need the value to keep os and ts runs
    out of the same leaderboard group.  Values match the method ledger's
    ``run_view`` vocabulary.
    """
    calibrated = config.get("os_or_ts") == "ts"
    return {
        "run_view": "ts-compatible" if calibrated else "os-compatible",
        "calibration_applied": calibrated,
    }


def _protocol_context(model, bundle, config, seed, generator, protocols) -> dict[str, Any]:
    """Load Survey policy only for an explicitly bound experiment."""
    if config.get("survey_protocol") is None:
        return {
            "execution_mode": "technical_smoke",
            "formal_eligible": False,
            "formal_blockers": ["no_versioned_survey_protocol"],
        }
    from .survey_protocol import runner_protocol_context

    return runner_protocol_context(model, bundle, config, seed, generator, protocols)


def _recipe_context(
    model, config: dict[str, Any], protocol_context: dict[str, Any]
) -> dict[str, Any]:
    """Bind an explicitly supplied registry; never retrofit an unbound run."""
    registry = config.get("recipe_registry")
    if registry is None:
        if (
            "expected_recipe_registry_sha256" in config
            or config.get("recipe_binding_schema_version") is not None
        ):
            raise ValueError("a pinned recipe digest requires a recipe registry")
        return {}
    request = config.get("survey_protocol")
    if request is None or protocol_context.get("execution_mode") != "versioned_pilot":
        raise ValueError("recipe binding requires a versioned survey execution unit")
    from .survey_protocol import digest, load_protocol
    from .survey_recipe_binding import bind_recipe

    protocol = load_protocol(request["path"])
    if digest(protocol) != protocol_context["protocol_sha256"]:
        raise ValueError("survey protocol changed during recipe preflight")
    binding = bind_recipe(
        copy.deepcopy(registry),
        protocol,
        method=request["method"],
        dataset=request["dataset"],
        training_path=protocol_context["training_path"],
        candidates=config.get("candidates", [{}]),
        constructor_overrides=request.get("constructor_overrides"),
        expected_sha256=config.get("expected_recipe_registry_sha256"),
        binding_schema_version=config.get("recipe_binding_schema_version"),
    )
    declared = protocol["method_profiles"][request["method"]]["params"]
    # The protocol names only some constructor fields. Everything else must
    # remain a code default, except separately validated runtime inputs.
    runtime = {
        "risk_prior",
        "tree_weight_prior",
        "distribution_prior",
        "random_state",
        "device",
        "model",
        "backbone",
        "encoder",
    }
    # Execution-only tensor placement is separately recorded and narrowly
    # scoped; it must not become a general constructor-override exemption.
    if "gradpu_activation_memory" in config:
        from ..estimators.deep.grad_pu import GradPUClassifier

        memory = config["gradpu_activation_memory"]
        if (
            type(model) is not GradPUClassifier
            or request["method"] != "gradpu"
            or protocol["protocol_version"] != CURRENT_PROTOCOL_VERSION
            or memory not in ("device", "cpu_offload")
            or model.activation_memory != memory
        ):
            raise ValueError("invalid recorded GradPU activation memory policy")
        runtime.add("activation_memory")
    if any(name in config for name in ("gradpu_backward_mode", "gradpu_gp_chunk_size")):
        from ..estimators.deep.grad_pu import GradPUClassifier

        backward_mode = config.get("gradpu_backward_mode", "joint")
        chunk_size = config.get("gradpu_gp_chunk_size")
        if (
            type(model) is not GradPUClassifier
            or request["method"] != "gradpu"
            or protocol["protocol_version"] != CURRENT_PROTOCOL_VERSION
            or backward_mode not in ("joint", "split")
            or (chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1))
            or (chunk_size is not None and backward_mode != "split")
            or model.backward_mode != backward_mode
            or model.gp_chunk_size != chunk_size
        ):
            raise ValueError("invalid recorded GradPU backward execution policy")
        runtime.add("backward_mode")
        runtime.add("gp_chunk_size")
    # KLDCE's flip rate is derived from actual SCAR counts, not a constructor
    # default. Only accept values already recomputed by runner_protocol_context;
    # a caller-supplied config dictionary alone is never an exemption.
    profile = protocol["method_profiles"][request["method"]]
    validated_runtime = protocol_context.get("runtime_parameters", {})
    if set(validated_runtime) != set(profile.get("runtime_parameters", {})):
        raise ValueError("recipe runtime parameter binding is incomplete")
    for name, expected in validated_runtime.items():
        if digest(model.get_params(deep=False).get(name)) != digest(expected):
            raise ValueError("estimator differs from validated recipe runtime parameter")
    runtime.update(validated_runtime)
    signature = inspect.signature(type(model).__init__).parameters
    for name, value in model.get_params(deep=False).items():
        if name in declared or name in runtime:
            continue
        parameter = signature.get(name)
        if (
            parameter is None
            or parameter.default is inspect.Parameter.empty
            or digest(value) != digest(parameter.default)
        ):
            raise ValueError(f"estimator parameter is outside the resolved recipe/defaults: {name}")
    return binding


class ExperimentRunner:
    """Configured runner for a four-way PU experiment (§2.4).

    Epoch semantics: ``SelectionArtifact.epoch`` is a 1-based *position* inside the
    selected run's ``epochs`` list (``epochs[epoch - 1]`` holds the
    selected record). It is unrelated to the estimator's own epoch
    labels (``EpochRecord.epoch``); the runner never assumes equality.
    Callers who restore the checkpoint for a re-run must index
    ``trajectory.epochs[artifact.epoch - 1]``; weights are identified separately
    by ``artifact.checkpoint_index``. PA/OA do not share an internally best epoch.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        generator=None,
        protocols=None,
        training_population_prior: float | None = None,
        validation_population_prior: float | None = None,
        threshold_candidates=None,
        manifest_path: str | None = None,
        config: dict | None = None,
    ) -> None:
        self.seed = seed
        self.generator = generator or SCARGenerator()
        self.protocols = protocols or [ProtocolPA(), ProtocolOA()]
        self.training_population_prior = training_population_prior
        self.validation_population_prior = validation_population_prior
        self.threshold_candidates = threshold_candidates
        self.manifest_path = manifest_path
        self.config = config or {}

    def _resolve_selection_prior(self) -> tuple[float | None, str | None]:
        """The population class prior pi for selectors that use it.

        Resolve the explicit validation value, then
        the split's recorded population value.
        """
        if self.validation_population_prior is not None:
            return float(self.validation_population_prior), "runner.validation_population_prior"
        recorded = (self.config.get("split_ref") or {}).get("class_prior")
        if isinstance(recorded, dict) and recorded.get("population") is not None:
            return float(recorded["population"]), "split_ref.class_prior.population"
        return None, None

    def fit(
        self,
        model,
        train: DatasetPart,
        pu_val: DatasetPart,
        clean_val: DatasetPart,
        test: DatasetPart,
    ) -> RunResult:
        """Run the full pipeline; see bundle contract (views must be clean).

        Steps: validate → generate label views → verify the view contract →
        train the candidate pool → offline selection per protocol →
        independent test evaluation → manifest + ``RunResult``.

        Raises
        ------
        ValueError
            If the generator's declared view is not ``"pu"``/``"clean"``, if its
            reported mechanism contradicts that view, if a ``"clean"``
            declaration does not actually carry the real labels, if a clean-view
            run is handed a training prior or a trainer that does not declare
            ``trains_on_real_labels``, if a real-label (PN-oracle) trainer is
            paired with a ``"pu"`` view, if ``config["trainer"]`` is a class
            rather than an instance, or if the generated pu-val PU view ends up
            with no labeled positive (the pu-val split has no real positive or
            the labeling rate ``c`` is too low), or if ``config["os_or_ts"]``
            requests the calibrated view and either the trainer or the estimator
            declares no ``os_or_ts`` fit parameter to carry it.  Fail loudly
            instead of silently producing a wrong result.
        """
        return self._fit(model, train, pu_val, clean_val, test)

    def _fit(self, model, train, pu_val, clean_val, test, *, validation_only=False) -> RunResult:
        t0 = time.perf_counter()
        bundle = DatasetBundle(train=train, pu_val=pu_val, clean_val=clean_val, test=test)
        validate_bundle(bundle)
        max_attempts = self.config.get(
            "candidate_max_attempts", resource_tools.DEFAULT_CHECKPOINT_ATTEMPTS
        )
        if type(max_attempts) is not int or max_attempts not in (1, 2):
            raise ValueError("candidate_max_attempts must be 1 or 2")
        # The per-epoch networks this estimator promises to write.  Resolved
        # once, before any candidate runs: a malformed declaration is a code
        # defect, and discovering it per candidate would report it as an
        # excluded candidate rather than as the mistake it is.
        declared_components = _declared_epoch_components(model)
        # Resolved once and threaded through both the disk guard and _train:
        # the trainer this guard approved is the one that trains, even if the
        # config is mutated meanwhile, and reading it twice would hand a
        # config that answers differently each time two different trainers.
        trainer = self._trainer()
        # The view is a property of the run, so an unroutable request is a
        # configuration mistake rather than a candidate-local failure: refuse it
        # here instead of letting the retry loop report it once per candidate.
        _require_view_routable(self.config, trainer, model)

        disk_preflight: dict[str, Any] = {}
        selection_prior: float | None = None
        selection_prior_source: str | None = None
        recipe_context: dict[str, Any] = {}
        recipe_candidates = None
        try:
            if validation_only:
                from .survey_protocol import runner_protocol_context

                protocol_context = runner_protocol_context(
                    model,
                    bundle,
                    self.config,
                    self.seed,
                    self.generator,
                    self.protocols,
                    _validation_only=True,
                )
            else:
                protocol_context = _protocol_context(
                    model, bundle, self.config, self.seed, self.generator, self.protocols
                )
            recipe_context = _recipe_context(model, self.config, protocol_context)
            protocol_context.update(recipe_context)
            if recipe_context:
                from .survey_recipe_binding import candidate_binding_at

                # The candidate pool used after label generation must be the
                # one that passed binding, even if a strategy mutates config.
                recipe_candidates = copy.deepcopy(self.config.get("candidates", [{}]))
                model = clone(model)
            if STAGED_BUDGET_FIELD in protocol_context.get("budget", {}) and not (
                _captures_checkpoints(self.config, trainer, model)
            ):
                raise ValueError("staged budget requires the native checkpoint recorder")
            staged = protocol_context.get("budget", {}).get(STAGED_BUDGET_FIELD)
            if staged is not None:
                from .survey_episodic_budget import validate_view

                validate_view(
                    staged["algorithm_id"], staged["parameter_values"], self.config.get("os_or_ts")
                )
            _validate_model_capability(model, bundle, self.config.get("architecture"))
            _require_clean_support(model, trainer, bundle)
            # Opt-in experimental adapters validate extra supervision/prior
            # contracts against actual partitions, before generation or retries.
            validate_experiment = getattr(trainer, "validate_experiment", None)
            if callable(validate_experiment):
                validate_experiment(model, bundle, self.config, self.protocols)
            # Last of the preflight checks, but still inside it: a protocol/config
            # mismatch or a capability defect is the more fundamental problem and a
            # missing prior would bury it -- while a PA run that got past this point
            # without one would burn a full training budget before discovering that
            # its selection criterion had no weight to run with.
            if any(not isinstance(proto, ProtocolOA) for proto in self.protocols):
                selection_prior, selection_prior_source = self._resolve_selection_prior()
            _require_selection_prior(self.protocols, self.generator, selection_prior)
            disk_preflight = self._checkpoint_disk_preflight(
                model,
                trainer,
                protocol_context,
                declared_components,
                input_dim=int(bundle.train.X.shape[1]),
                attempts=max_attempts,
            )
            _enforce_disk_preflight(disk_preflight, protocol_context.get("execution_mode"))
        except (ValueError, TypeError, KeyError) as exc:
            if self.config.get("survey_protocol") is not None:
                self._write_manifest(
                    {
                        "seed": self.seed,
                        "split_ref": self.config.get("split_ref", {}),
                        "survey_protocol_request": self.config["survey_protocol"],
                        "execution_mode": "rejected_versioned_pilot",
                        "formal_eligible": False,
                        "formal_blockers": ["protocol_preflight_failure"],
                        **recipe_context,
                        **_manifest_view_context(self.config),
                        "generation": {},
                        "selection": {},
                        "test_results": {},
                        "elapsed": time.perf_counter() - t0,
                        "resources": _disk_resource_entry(disk_preflight),
                        "failures": [{"stage": "protocol_preflight", "error": str(exc)}],
                    }
                )
            raise

        # 2. generate label views (SCAR / SAR / clean via the injected generator)
        generation_t0 = time.perf_counter()
        c = self.config.get("c", 0.1)
        y_view_train, meta_train = self.generator.generate(train.X, train.labels, c, self.seed)
        y_view_val, meta_val = self.generator.generate(pu_val.X, pu_val.labels, c, self.seed)
        validate_generation = getattr(trainer, "validate_generation", None)
        if callable(validate_generation):
            validate_generation(meta_train, meta_val)
        # The generator declares the view it produces: "pu" for SCAR/SAR, and
        # "clean" for the PN oracle (real labels passed through).  Keeping the
        # declaration on the strategy keeps PA structurally excluded — a clean
        # view makes ProtocolPA raise instead of emitting a fake PA row.
        view = getattr(self.generator, "output_view", "pu")
        if view not in ("pu", "clean"):
            # Fail closed: a typo such as "Clean" would otherwise skip both the
            # clean-view verification below and the supervised-trainer guard.
            raise ValueError(f"generator declared output_view={view!r}; expected 'pu' or 'clean'.")
        for role, generated_meta in (("train", meta_train), ("pu_val", meta_val)):
            # The generator's two self-descriptions must agree: the pn_oracle
            # mechanism means real labels, i.e. the clean view.  Keeping the
            # oracle's mechanism while declaring a PU view would skip every
            # clean-view guard below and still be recorded as an oracle row.
            if view == "pu" and _mechanism(generated_meta) == "pn_oracle":
                raise ValueError(
                    f"generator reports mechanism='pn_oracle' for {role} but declares "
                    "output_view='pu'; the PN oracle mechanism implies real labels, "
                    "which is the 'clean' view. Declare output_view='clean' (as "
                    "CleanLabelGenerator does) or report a PU mechanism."
                )
        train_view = DatasetPart(X=train.X, labels=y_view_train, view=view, indices=train.indices)
        pu_val_view = DatasetPart(X=pu_val.X, labels=y_view_val, view=view, indices=pu_val.indices)

        # The trainer's declared label semantics and the view must agree: a PU
        # trainer reads label 0 as "unlabeled", a real-label (PN-oracle) trainer
        # reads it as a real negative. Mismatching them still trains something
        # and still writes a manifest, so both directions fail loudly here.
        trains_on_real_labels = getattr(trainer, "trains_on_real_labels", False)

        if view == "clean":
            # A "clean" declaration is verified, never trusted: a generator that
            # declares real labels but emits marked ones would otherwise produce
            # a silent fake oracle carrying a pn_oracle manifest.
            for role, produced, original in (
                ("train", train_view.labels, train.labels),
                ("pu_val", pu_val_view.labels, pu_val.labels),
            ):
                if not np.array_equal(np.asarray(produced), np.asarray(original)):
                    raise ValueError(
                        f"generator declared output_view='clean' but produced different "
                        f"{role} labels; a clean view must carry the real labels."
                    )
            if (
                self.training_population_prior is not None
                or self.validation_population_prior is not None
            ):
                # A prior on a real-label run would stop the oracle being an
                # upper bound at all, so refuse rather than silently ignore it.
                raise ValueError(
                    "PU prior inputs apply to PU methods; a clean-view (PN oracle) run "
                    "trains on real labels and must not receive a prior. Drop "
                    "prior inputs for clean-view runs."
                )
            if not trains_on_real_labels:
                # Defaulting to "PU trainer" is the fail-closed reading: it also
                # covers the default DeepFitTrainer and any trainer that never
                # declares the flag.
                raise ValueError(
                    f"{type(trainer).__name__} does not declare "
                    "trains_on_real_labels=True, so it cannot train on a clean "
                    "(PN oracle) view — a PU objective would read every real "
                    "negative as unlabeled. Use SupervisedTrainer, or declare the "
                    "flag on your own real-label trainer."
                )
        elif trains_on_real_labels:
            # A real-label (PN-oracle) trainer needs a clean view. Pairing it with
            # a PU-view generator trains on marked labels and silently produces a
            # fake upper bound — the mis-wiring this path shipped with.
            raise ValueError(
                f"{type(trainer).__name__} declares trains_on_real_labels=True "
                f"(PN oracle) but the generator produced a {view!r} view; it needs "
                "a clean label view. Use CleanLabelGenerator as the generator, or "
                "drop the real-label trainer. See docs/research/pu_survey/"
                "pn_oracle_integration.md §1."
            )

        # Numeric {0, 1} labels do not reveal whether 0 means unlabeled or a
        # real negative.  The estimator, not only the trainer, must declare
        # the meaning of the labels it receives.
        expected_semantics = "pn" if view == "clean" else "pu"
        validate_label_semantics(model, expected_semantics)

        # PA needs a labeled positive in its val view. The oracle trains on real
        # labels and runs OA only, so this generated-view check does not apply.
        if view == "pu" and int(np.sum(pu_val_view.labels == 1)) == 0:
            raise ValueError(
                "generated pu_val PU view has no labeled positive; "
                "ensure pu_val contains real positives (and/or raise c)."
            )
        generation_elapsed = time.perf_counter() - generation_t0

        input_sampling = meta_train.get("input_sampling")
        effective_view = _effective_training_view(model, self.config.get("os_or_ts"))
        if input_sampling == "ts" and effective_view == "ts":
            raise ValueError(
                "independent TS input already has a marginal U pool; "
                "os_or_ts='ts' requests OS-to-TS risk-pool reconstruction."
            )
        _require_pa_validation(self.protocols, meta_val)
        training_population_prior = self.training_population_prior
        training_prior_source = "runner.training_population_prior"
        training_prior, conversion = _bind_training_prior(
            training_population_prior,
            model,
            trainer,
            train_view.labels,
            input_sampling,
            effective_view,
        )

        selection_inputs = [
            (proto, _select_kwargs(proto, selection_prior)) for proto in self.protocols
        ]

        research_settings = _artifact_value(
            build_research_settings(
                model=model,
                trainer=trainer,
                config=self.config,
                context={**protocol_context, **_extra_supervision_context(trainer)},
                generation={"train": meta_train, "pu_val": meta_val},
                input_ndim=train.X.ndim,
                selection_roles={
                    getattr(proto, "name", type(proto).__name__): (
                        "clean_val" if isinstance(proto, ProtocolOA) else "pu_val"
                    )
                    for proto in self.protocols
                },
                label_view=view,
            )
        )

        # 3. train the candidate pool. A failed attempt is retried once from
        #    a fresh clone; a twice-failed candidate is excluded from ranking.
        candidates = (
            recipe_candidates
            if recipe_candidates is not None
            else self.config.get("candidates", [{}])
        )
        trajectories = []
        failures = []
        candidate_runs = []
        tuning_t0 = time.perf_counter()
        for candidate_index, params in enumerate(candidates):
            candidate_recipe = (
                candidate_binding_at(recipe_context, candidate_index) if recipe_context else {}
            )
            errors = []
            attempt_resources = []
            for attempt in range(1, max_attempts + 1):
                attempt_t0 = time.perf_counter()
                gpu_device = resource_tools.begin_peak_gpu_memory_measurement(model, params)
                try:
                    est = _clone_candidate(model, params, self.seed)
                    _validate_model_capability(
                        est,
                        bundle,
                        self.config.get("architecture"),
                    )
                    validate_label_semantics(est, expected_semantics)
                    trajectory = self._train(
                        est, train_view, pu_val_view, trainer, training_prior=training_prior
                    )
                    _validate_trajectory(trajectory, pu_val_view, declared_components)
                    consumed = [
                        _artifact_value({**receipt, "candidate_index": candidate_index})
                        for receipt in _record_fit_priors(
                            trajectory, params, trainer, training_prior_source, conversion
                        )
                    ]
                    staged = protocol_context.get("budget", {}).get(STAGED_BUDGET_FIELD)
                    staged_receipt = (
                        verify_trajectory(
                            est,
                            trajectory,
                            staged,
                            train_view.X,
                            train_view.labels,
                            self.config.get("os_or_ts"),
                            architecture=self.config.get("architecture") or "mlp",
                        )
                        if staged is not None
                        else None
                    )
                except Exception as exc:  # noqa: BLE001 - recorded retry boundary
                    errors.append(_exception_record(exc, attempt))
                    attempt_resources.append(
                        _attempt_resources(
                            attempt,
                            "failed",
                            attempt_t0,
                            gpu_device,
                        )
                    )
                    continue

                attempt_resources.append(
                    _attempt_resources(
                        attempt,
                        "succeeded",
                        attempt_t0,
                        gpu_device,
                    )
                )
                trajectory_index = len(trajectories)
                trajectories.append(trajectory)
                status = "recovered" if errors else "succeeded"
                candidate_runs.append(
                    {
                        "candidate_index": candidate_index,
                        **candidate_recipe,
                        "trajectory_index": trajectory_index,
                        "params": _artifact_value(params),
                        "seed": self.seed,
                        "attempts": attempt,
                        "status": status,
                        "resources": _candidate_resources(attempt_resources),
                        **({"staged_budget_receipt": staged_receipt} if staged_receipt else {}),
                        **(
                            {"training_provenance": _artifact_value(est.training_provenance_)}
                            if hasattr(est, "training_provenance_")
                            else {}
                        ),
                    }
                )
                research_settings["prior"].extend(consumed)
                if errors:
                    failures.append(
                        {
                            "candidate_index": candidate_index,
                            "params": _artifact_value(params),
                            "seed": self.seed,
                            "attempts": attempt,
                            "status": status,
                            "errors": errors,
                        }
                    )
                break
            else:
                candidate_runs.append(
                    {
                        "candidate_index": candidate_index,
                        **candidate_recipe,
                        "trajectory_index": None,
                        "params": _artifact_value(params),
                        "seed": self.seed,
                        "attempts": max_attempts,
                        "status": "excluded",
                        "resources": _candidate_resources(attempt_resources),
                    }
                )
                failures.append(
                    {
                        "candidate_index": candidate_index,
                        "params": _artifact_value(params),
                        "seed": self.seed,
                        "attempts": max_attempts,
                        "status": "excluded",
                        "errors": errors,
                    }
                )

        tuning_elapsed = time.perf_counter() - tuning_t0
        resources = _resource_summary(
            candidate_runs,
            generation_elapsed=generation_elapsed,
            tuning_elapsed=tuning_elapsed,
        )
        resources.update(_disk_resource_entry(disk_preflight))

        if not trajectories:
            finalize_research_settings(research_settings)
            elapsed = time.perf_counter() - t0
            resources["runner_elapsed_seconds"] = elapsed
            manifest = {
                **protocol_context,
                "research_settings": research_settings,
                "estimator_parameters": _artifact_value(model.get_params(deep=False)),
                **_extra_supervision_context(trainer),
                "seed": self.seed,
                "split_ref": self.config.get("split_ref", {}),
                **_manifest_c_context(self.config),
                **_manifest_view_context(self.config),
                "generation": {"train": meta_train, "pu_val": meta_val},
                "candidate_runs": candidate_runs,
                "selection": {},
                "test_results": {},
                "elapsed": elapsed,
                "failures": failures,
                "resources": resources,
            }
            self._write_manifest(manifest)
            detail = "after one same-seed retry" if max_attempts == 2 else "without retry"
            raise RuntimeError(
                f"all candidate runs failed {detail}; inspect manifest['failures'] for details."
            )

        # 4. offline selection: OA on the clean view; PA and any other protocol
        #    get the generated val view. That view holds PU labels on a PU run
        #    and real labels on a clean-view (PN oracle) run — so an unknown
        #    protocol is NOT guaranteed PU-only labels; only ProtocolPA enforces
        #    that, via its own view check.
        protocol_context = _checkpoint_context(protocol_context, trajectories)
        selection_started_at = time.perf_counter()
        selections = {}
        selection_roles = {}
        selection_priors = {}
        for proto, kwargs in selection_inputs:
            val_view = clean_val if isinstance(proto, ProtocolOA) else pu_val_view
            if validation_only:
                art = _select_tuning_candidates(
                    proto, trajectories, candidate_runs, val_view, self.threshold_candidates, kwargs
                )
            else:
                art = proto.select(trajectories, val_view, self.threshold_candidates, **kwargs)
            if art.protocol != getattr(proto, "name", art.protocol):
                raise ValueError("selection artifact disagrees with its protocol")
            selections[art.protocol] = art
            if isinstance(proto, ProtocolPA) and "validation_population_prior" in art.metrics:
                selection_priors[art.protocol] = {
                    "protocol": art.protocol,
                    "consumer": "pa_risk",
                    "partition": "pu_val",
                    "target": "population",
                    "value": art.metrics["validation_population_prior"],
                    "source": selection_prior_source,
                }
            selection_roles[art.protocol] = (
                "clean_val" if isinstance(proto, ProtocolOA) else "pu_val"
            )

        selection_elapsed = time.perf_counter() - selection_started_at
        _add_checkpoint_resources(resources, candidate_runs, trajectories, selection_elapsed)

        # 5. independent test evaluation (test never entered selection/training)
        test_metrics = {}
        selected_models = {}
        for name, art in ({} if validation_only else selections).items():
            trajectory = trajectories[art.run_index]
            if art.checkpoint_index is None:
                if trajectory.checkpoints:
                    raise ValueError("selection artifact must identify an epoch checkpoint")
                est = trajectory.model
            else:
                if not 0 <= art.checkpoint_index < len(trajectory.checkpoints):
                    raise ValueError("selection checkpoint index is outside the trajectory")
                checkpoint = trajectory.checkpoints[art.checkpoint_index]
                if art.epoch != checkpoint.epoch_position:
                    raise ValueError("selection epoch disagrees with its checkpoint")
                est = checkpoint.restore()
            selected_models[name] = est
            s_min = art.metrics.get("val_score_min")
            s_scale = art.metrics.get("val_score_scale")
            if art.threshold is not None:
                # OA picked its threshold in the VAL-side min-max space; reuse
                # the recorded val affine transform here, so the threshold keeps
                # its val semantics. Re-normalising with the test's own min/max
                # applies different affine constants and silently shifts the
                # threshold (F1 fix: fixed val transform, not "same convention").
                scores = est.decision_function(test.X)
                if s_min is not None and s_scale:
                    scores = (scores - s_min) / s_scale
                if art.checkpoint_index is not None:
                    est.set_selection(art.threshold, art.metrics)
                pred = (scores >= art.threshold).astype(int)
            else:
                pred = est.predict(test.X)
            auc, auc_unavailable_reason = _auc(est, test)
            additional_metrics = _binary_test_metrics(test.labels, pred)
            test_metrics[name] = {
                "accuracy": float(np.mean(pred == test.labels)),
                "auc": auc,
                "auc_unavailable_reason": auc_unavailable_reason,
                **additional_metrics,
            }

        # After test scoring and PA/OA selection, before any reference() call:
        # the manifest must describe the final on-disk state, and the gate that
        # asked for independent per-epoch selection was satisfied upstream.
        if self.config.get("reclaim_unselected_checkpoints", False):
            _reclaim_unselected_checkpoints(trajectories, selections)

        selection_payload = {}
        for name, artifact in selections.items():
            payload = asdict(artifact)
            selected_run = next(
                item for item in candidate_runs if item["trajectory_index"] == artifact.run_index
            )
            payload["candidate_index"] = selected_run["candidate_index"]
            if validation_only:
                payload["params"] = selected_run["params"]
            if recipe_context:
                payload.update(
                    candidate_binding_at(recipe_context, selected_run["candidate_index"])
                )
            if artifact.checkpoint_index is not None:
                payload["checkpoint"] = (
                    trajectories[artifact.run_index]
                    .checkpoints[artifact.checkpoint_index]
                    .reference()
                )
            if name in selection_priors:
                research_settings["prior"].append(selection_priors[name])
                del payload["metrics"]["validation_population_prior"]
            selection_payload[name] = payload

        for item in candidate_runs:
            if item["trajectory_index"] is not None:
                item["epoch_checkpoints"] = [
                    checkpoint.reference()
                    for checkpoint in trajectories[item["trajectory_index"]].checkpoints
                ]

        elapsed = time.perf_counter() - t0
        resources["runner_elapsed_seconds"] = elapsed
        research_settings["supervision"]["selection_roles"] = selection_roles
        finalize_research_settings(research_settings)
        manifest = {
            **protocol_context,
            "research_settings": research_settings,
            "estimator_parameters": _artifact_value(model.get_params(deep=False)),
            **_extra_supervision_context(trainer),
            "seed": self.seed,
            "split_ref": self.config.get("split_ref", {}),
            **_manifest_c_context(self.config),
            **_manifest_view_context(self.config),
            "generation": {"train": meta_train, "pu_val": meta_val},
            "candidate_runs": candidate_runs,
            "selection": selection_payload,
            "test_results": test_metrics,
            "elapsed": elapsed,
            "failures": failures,
            "resources": resources,
        }
        self._write_manifest(manifest)
        return RunResult(
            selections=selections,
            test_metrics=test_metrics,
            manifest=manifest,
            failures=failures,
            resources=resources,
            selected_models=selected_models,
        )

    def _trainer(self):
        """The configured trainer instance, or the PU-view default."""
        trainer = self.config.get("trainer", DeepFitTrainer())
        if inspect.isclass(trainer):
            # A class satisfies the view guard through its class attributes and
            # then never trains, leaving a failed-run manifest behind.
            raise ValueError(
                f"config['trainer'] must be an instance, got the class "
                f"{trainer.__name__}; pass {trainer.__name__}()."
            )
        return trainer

    def _checkpoint_disk_preflight(
        self,
        model,
        trainer,
        protocol_context: dict,
        declared_components: tuple[str, ...],
        *,
        input_dim: int | None = None,
        attempts: int = resource_tools.DEFAULT_CHECKPOINT_ATTEMPTS,
    ) -> dict[str, Any]:
        """Measure the checkpoint storage this run needs.

        Returns the payload so both the rejection manifest and the resource
        summary record what was measured, not only what was decided. Empty
        when the run writes no checkpoints or a non-formal run cannot be sized;
        formal runs must have a protocol-bound storage estimate.
        """
        custom_recorder = getattr(trainer, "records_epoch_checkpoints", False) is True
        if not _captures_checkpoints(self.config, trainer, model) and not custom_recorder:
            return {}
        checkpoint_root = _checkpoint_root(self.config, self.manifest_path)
        if custom_recorder:
            trainer.bind_checkpoint_directory(checkpoint_root)
        budget = protocol_context.get("budget") or {}
        bytes_per_component = self.config.get("checkpoint_bytes_per_component")
        # A bound unit knows its epoch cap from the protocol; an unbound one
        # only from the estimator's own budget.
        epochs = (
            checkpoint_epochs(budget)
            or getattr(model, "checkpoint_epoch_count", None)
            or getattr(model, "max_epochs", None)
        )
        if custom_recorder:
            epochs = trainer.checkpoint_epoch_bound()
        formal = protocol_context.get("execution_mode") == "versioned_pilot"
        if formal:
            from .survey_protocol import load_protocol, resolve_unit, unit_checkpoint_bytes

            request = self.config.get("survey_protocol") or {}
            if not request.get("path") or input_dim is None:
                raise ValueError(
                    "cannot estimate checkpoint disk usage for versioned pilot; "
                    "missing protocol path or input dimension. Refusing to train "
                    "without the protocol-bound storage estimate."
                )
            protocol = load_protocol(request["path"])
            row = resolve_unit(
                protocol,
                request["dataset"],
                request["method"],
                request.get("training_path"),
            )
            bound_bytes = unit_checkpoint_bytes(protocol, row, input_dim=input_dim)
            if bound_bytes is None:
                raise ValueError(
                    "cannot estimate checkpoint disk usage for versioned pilot; "
                    "the bound execution unit has no checkpoint storage profile."
                )
            if bytes_per_component is not None and bytes_per_component != bound_bytes:
                raise ValueError(
                    "checkpoint_bytes_per_component disagrees with the "
                    "protocol-bound storage profile."
                )
            bytes_per_component = bound_bytes
        if bytes_per_component is None or not epochs:
            missing = []
            if bytes_per_component is None:
                missing.append("checkpoint_bytes_per_component")
            if not epochs:
                missing.append("checkpoint epoch count")
            if formal:
                raise ValueError(
                    "cannot estimate checkpoint disk usage for versioned pilot; "
                    "missing "
                    + " and ".join(missing)
                    + ". Refusing to train without the protocol-bound storage estimate."
                )
            # For non-formal technical runs, sizing may be unknowable: networks
            # are built inside fit, so an unfitted estimator reports no
            # parameters. Unknown is not the same as "cannot fit", so retain
            # the existing warning-and-continue behavior outside formal runs.
            warnings.warn(
                "checkpoint disk usage cannot be estimated; skipping the pre-run disk check.",
                stacklevel=2,
            )
            return {}
        return resource_tools.disk_space_preflight(
            required_bytes=resource_tools.checkpoint_disk_requirement(
                bytes_per_component=bytes_per_component,
                epochs=epochs,
                components=len(declared_components),
                candidates=len(self.config.get("candidates", [{}])),
                attempts=attempts,
            ),
            directory=checkpoint_root or tempfile.gettempdir(),
        )

    def _train(
        self, est, train_view: DatasetPart, pu_val_view: DatasetPart, trainer, *, training_prior
    ):
        """Train one candidate with the trainer the view guard approved."""
        val_pu = (pu_val_view.X, pu_val_view.labels) if pu_val_view is not None else None
        if _captures_checkpoints(self.config, trainer, est):
            trainer = EpochCheckpointTrainer(
                supervised=trainer.trains_on_real_labels,
                checkpoint_dir=_checkpoint_root(self.config, self.manifest_path),
            )
        runner_parameter = getattr(est, "_runner_prior_parameter", None)
        if type(trainer) in _PRIOR_BINDING_TRAINERS and runner_parameter:
            if (
                runner_parameter == "training_table_prior"
                and getattr(est, "training_table_prior", None) is not None
            ):
                training_prior = None
            prior_input = {runner_parameter: training_prior}
        else:
            parameters = inspect.signature(type(trainer).fit).parameters
            if "training_population_prior" in parameters:
                prior_input = {"training_population_prior": training_prior}
            else:
                prior_input = {}
        return trainer.fit(
            est,
            train_view.X,
            train_view.labels,
            val_pu=val_pu,
            **self._view_kwargs(trainer),
            **prior_input,
        )

    def _view_kwargs(self, trainer) -> dict:
        """Route the requested training view, never dropping it silently.

        The probe runs on the trainer that will actually execute: the checkpoint
        path replaces the injected trainer wholesale (see ``_captures_checkpoints``),
        so only that object can answer whether the view is routable.
        """
        kwargs: dict = {}
        route_training_view(
            kwargs,
            inspect.signature(type(trainer).fit).parameters,
            self.config.get("os_or_ts"),
            trainer,
        )
        return kwargs

    def _write_manifest(self, manifest: dict) -> None:
        if self.manifest_path:
            path = Path(self.manifest_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_manifest(path, manifest)


def _select_tuning_candidates(proto, trajectories, candidate_runs, val_view, thresholds, kwargs):
    """Reuse the protocol's checkpoint/threshold selection within each trajectory."""
    metric = "val_accuracy" if isinstance(proto, ProtocolOA) else "val_proxy_accuracy"
    artifacts = []
    for item in candidate_runs:
        index = item["trajectory_index"]
        item.setdefault("validation", {})
        if index is None:
            continue
        artifact = proto.select([trajectories[index]], val_view, thresholds, **kwargs)
        artifact = replace(artifact, run_index=index)
        artifacts.append(artifact)
        record = asdict(artifact)
        record["metrics"].pop("validation_population_prior", None)
        item["validation"][artifact.protocol] = record
    # max preserves input order on ties, as the built-in pool selectors do.
    return max(artifacts, key=lambda artifact: artifact.metrics[metric])


def _checkpoint_context(context, trajectories):
    """Only actual complete trajectories can discharge the checkpoint blocker."""
    if context.get("execution_mode") != "versioned_pilot":
        return context
    context = dict(context)
    blockers = list(context["formal_blockers"])
    expected = checkpoint_epochs(context["budget"])
    complete = (
        all(checkpoint_coverage(trajectory, context["budget"]) for trajectory in trajectories)
        if expected is not None
        else all(
            not trajectory.checkpoints and len(trajectory.epochs) == 1
            for trajectory in trajectories
        )
    )
    blocker = "per_epoch_independent_PA_OA_checkpoint_selection"
    if complete:
        blockers = [item for item in blockers if item != blocker]
        if expected is not None and any(
            not checkpoint.persistent
            for trajectory in trajectories
            for checkpoint in trajectory.checkpoints
        ):
            blockers.append("epoch_checkpoint_persistence")
    elif blocker not in blockers:
        blockers.append(blocker)
    context["formal_blockers"] = blockers
    context["formal_eligible"] = not blockers
    context["selection_checkpoint_scope"] = (
        "independent_per_epoch"
        if complete and expected is not None
        else "single_point_no_epoch"
        if complete
        else "incomplete_or_internal_selected"
    )
    return context


def _add_checkpoint_resources(resources, candidate_runs, trajectories, selection_elapsed):
    """Include offline per-epoch scoring costs, with separate restore/dispatch overhead."""
    validation_total = 0.0
    for item, cost in zip(candidate_runs, resources["single_configuration_costs"], strict=True):
        index = item["trajectory_index"]
        checkpoints = [] if index is None else trajectories[index].checkpoints
        elapsed = sum(checkpoint.validation_elapsed_seconds for checkpoint in checkpoints)
        validation_total += elapsed
        for target in (item["resources"], cost):
            target["offline_checkpoint_validation_elapsed_seconds"] = elapsed
            target["elapsed_seconds"] += elapsed
            if target["successful_attempt_elapsed_seconds"] is not None:
                target["successful_attempt_elapsed_seconds"] += elapsed
        peaks = [
            resource_tools.peak_gpu_memory_bytes(checkpoint.device)
            for checkpoint in checkpoints
            if checkpoint.device.startswith("cuda")
        ]
        peak = max((value for value in peaks if value is not None), default=None)
        if peak is not None:
            resources["peak_gpu_memory_bytes"] = max(resources["peak_gpu_memory_bytes"] or 0, peak)
    resources["offline_selection_elapsed_seconds"] = selection_elapsed
    resources["offline_checkpoint_validation_elapsed_seconds"] = validation_total
    resources["offline_checkpoint_restore_dispatch_elapsed_seconds"] = max(
        0.0, selection_elapsed - validation_total
    )
    resources["tuning"]["elapsed_seconds"] += selection_elapsed


def _mechanism(generated_meta) -> object:
    """The generator's self-reported mechanism, or None when it reports none."""
    return generated_meta.get("mechanism") if isinstance(generated_meta, dict) else None


def _auc(est, test: DatasetPart) -> tuple[float, str | None]:
    """AUROC on real test labels, with an explicit degenerate-label reason."""
    from pu_toolbox.metrics import pu_auc_roc

    if np.unique(test.labels).size < 2:
        return (
            float("nan"),
            "ROC AUC is unavailable because the test labels contain only one class.",
        )
    # Score-generation and metric bugs are not an expected availability case:
    # let them surface instead of silently converting them to NaN.
    return float(pu_auc_roc(test.labels, est.decision_function(test.X))), None


def _binary_test_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Additional binary metrics for final test reporting, never model selection."""
    truth = np.asarray(y_true).astype(int)
    predicted = np.asarray(y_pred).astype(int)
    if (
        truth.shape != predicted.shape
        or not np.isin(truth, (0, 1)).all()
        or not np.isin(predicted, (0, 1)).all()
    ):
        raise ValueError("final binary metrics require aligned {0, 1} labels and predictions")

    true_positive = int(np.count_nonzero((truth == 1) & (predicted == 1)))
    false_positive = int(np.count_nonzero((truth == 0) & (predicted == 1)))
    false_negative = int(np.count_nonzero((truth == 1) & (predicted == 0)))
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else None
    recall = true_positive / recall_denominator if recall_denominator else None
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / f1_denominator if f1_denominator else None
    return {
        "precision": precision,
        "precision_unavailable_reason": (
            "Precision is undefined because the model predicted no positive examples."
            if precision is None
            else None
        ),
        "recall": recall,
        "recall_unavailable_reason": (
            "Recall is undefined because the test labels contain no positive examples."
            if recall is None
            else None
        ),
        "f1": f1,
        "f1_unavailable_reason": (
            "F1 is undefined because neither the test labels nor predictions contain positives."
            if f1 is None
            else None
        ),
    }


def _require_clean_support(model, trainer, bundle: DatasetBundle) -> None:
    if not getattr(model, "requires_clean_support", False):
        return
    support = getattr(trainer, "support", None)
    stock_fits = (FitTrainer.fit, DeepFitTrainer.fit, SupervisedTrainer.fit)
    if not isinstance(support, DatasetPart) or type(trainer).fit in stock_fits:
        raise ValueError(
            f"{type(model).__name__} requires independent clean support. "
            "Set config['trainer'] to a clean-support adapter or a custom trainer that "
            "supplies its own support DatasetPart to fit; clean_val is not support."
        )
    if support.view != "clean" or support.for_selection is not False:
        raise ValueError("support must be clean and for_selection=False")
    features = np.asarray(support.X)
    labels = np.asarray(support.labels)
    indices = np.asarray(support.indices, dtype=object)
    if features.shape[1:] != bundle.train.X.shape[1:] or features.ndim != bundle.train.X.ndim:
        raise ValueError("support feature shape must match training")
    validate_true_binary_labels(labels, estimator_name="support.labels")
    if labels.shape != (len(features),) or np.unique(labels).size != 2:
        raise ValueError("support requires nonempty positive and negative clean labels")
    if indices.shape != (len(features),):
        raise ValueError("support IDs must match feature rows")
    roles = {role: getattr(bundle, role).indices for role in ROLES}
    _validate_role_indices({**roles, "support": indices})


def _validate_model_capability(
    model,
    bundle: DatasetBundle,
    architecture: str | None,
) -> None:
    """Reject unsupported input/architecture combinations before training."""
    cls = type(model)
    allowed_ndims = frozenset(getattr(cls, "input_ndims", frozenset({2})))
    for role in ROLES:
        ndim = getattr(getattr(bundle, role).X, "ndim", None)
        if ndim not in allowed_ndims:
            raise ValueError(
                f"{cls.__name__} does not support {role} input ndim={ndim}; "
                f"declared input_ndims={sorted(allowed_ndims)!r}."
            )

    if architecture not in (None, "mlp", "cnn"):
        raise ValueError("experiment architecture must be 'mlp', 'cnn', or None.")

    native = frozenset(getattr(cls, "native_architectures", frozenset()))
    if architecture is None:
        encoder_parameter = getattr(cls, "encoder_parameter", None)
        if encoder_parameter and getattr(model, encoder_parameter, None) is not None:
            architecture = "cnn"
        elif "mlp" in native:
            architecture = "mlp"
        else:
            # An empty declaration is the project's explicit tabular-only
            # capability.  The input_ndims check above is its complete gate.
            return

    # Legacy tabular estimators declare no native architecture.  They remain
    # compatible with an explicit ``architecture='mlp'`` when their declared
    # input contract is two-dimensional.
    if architecture == "mlp" and not native and allowed_ndims == frozenset({2}):
        return
    if architecture not in native:
        raise ValueError(
            f"{cls.__name__} does not support architecture={architecture!r}; "
            f"declared native_architectures={sorted(native)!r}."
        )

    if architecture == "cnn":
        encoder_parameter = getattr(cls, "encoder_parameter", None)
        if 4 not in allowed_ndims or not encoder_parameter or not hasattr(model, encoder_parameter):
            raise ValueError(
                f"{cls.__name__} has an inconsistent CNN capability declaration: "
                f"input_ndims={sorted(allowed_ndims)!r}, "
                f"encoder_parameter={encoder_parameter!r}."
            )


def _clone_candidate(model, params: dict, seed: int):
    """Create a clean retry candidate while preserving one run seed."""
    est = clone(model)
    if params:
        est.set_params(**params)
    est_params = est.get_params(deep=False)
    if "random_state" in est_params and est_params["random_state"] is None:
        est.set_params(random_state=seed)
    return est


def _reclaim_unselected_checkpoints(trajectories, selections) -> list[str]:
    """Delete epoch weights no protocol selected, keeping their references.

    Only the weights PA/OA actually selected are needed for model-level
    rechecking; the remaining per-epoch snapshots of a run are storage the
    experiment cannot afford to keep at B4 scale.  Each removed reference keeps
    its original path and digest and gains ``reclaimed=True``, so the manifest
    still records what existed and what it hashed to.

    A failed unlink is raised rather than swallowed: a half-reclaimed run whose
    manifest claims otherwise is worse than a failed run.
    """
    keep = set()
    for artifact in selections.values():
        if artifact.checkpoint_index is None:
            continue
        keep.add(trajectories[artifact.run_index].checkpoints[artifact.checkpoint_index].path)

    reclaimed = []
    for trajectory in trajectories:
        for checkpoint in trajectory.checkpoints:
            if not checkpoint.persistent or checkpoint.path in keep:
                continue
            Path(checkpoint.path).unlink()
            checkpoint.reclaimed = True
            reclaimed.append(checkpoint.path)
    return reclaimed


def _checkpoint_root(config: dict[str, Any], manifest_path: str | None) -> str | None:
    """Where checkpoints land, resolved in one place.

    The pre-run disk guard and the trainer must agree on this directory: a
    guard that measures somewhere else is not a guard.  ``None`` means the
    checkpoint writer falls back to a system temporary directory.
    """
    root = config.get("checkpoint_dir")
    if root is None and manifest_path:
        root = str(Path(manifest_path).resolve().parent / "checkpoints")
    return root


def _captures_checkpoints(config: dict[str, Any], trainer, model) -> bool:
    """Whether the runner will swap in a checkpoint-capturing trainer.

    Shared by the disk guard and ``_train`` so the two cannot drift into
    disagreeing about whether this run writes checkpoints at all.
    """
    return (
        type(trainer) in (DeepFitTrainer, SupervisedTrainer)
        and config.get("capture_epoch_checkpoints", True)
        and "epoch_callback" in inspect.signature(type(model).fit).parameters
    )


def _select_kwargs(proto, population_prior: float | None) -> dict[str, Any]:
    """Forward pi only to protocols that declare a pi parameter.

    Probed BEFORE the call, never by catching a TypeError from inside it: a
    TypeError raised by the protocol's own body would otherwise be read as "old
    signature" and the protocol re-run, double-counting ``record_validation``.
    """
    if isinstance(proto, ProtocolOA):
        return {}
    try:
        parameters = inspect.signature(proto.select).parameters
    except (TypeError, ValueError):
        return {}
    accepts_keywords = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if "validation_population_prior" in parameters or (
        isinstance(proto, ProtocolPA) and accepts_keywords
    ):
        return {"validation_population_prior": population_prior}
    return {}


def _require_pa_validation(protocols, generated_meta) -> None:
    """The built-in OS estimator does not apply to declared TS or SAR validation."""
    if not any(isinstance(proto, ProtocolPA) for proto in protocols):
        return
    if generated_meta.get("input_sampling") == "ts":
        raise ValueError("PA uses the OS validation formula; pu_val declares independent TS.")
    if _mechanism(generated_meta) in ("sar", "sar_lbe_a", "sar_lbe_b"):
        raise ValueError("PA requires SCAR validation; for SAR, use protocols=[ProtocolOA()].")


def _require_selection_prior(
    protocols: list[Any], generator: Any, selection_prior: float | None
) -> None:
    """Refuse a PA run whose selection has no pi to weight its criterion.

    Skipped on a clean-view run: there PA is refused by its own view guard, whose
    message names the real defect (generator/protocol mismatch), and a
    missing-prior error would both mislead and pre-empt it.
    """
    if selection_prior is not None or getattr(generator, "output_view", "pu") == "clean":
        return
    if not any(isinstance(p, ProtocolPA) for p in protocols):
        return
    raise ValueError(
        "PA selection needs the validation population class prior pi (protocol §3.1). "
        "Pass validation_population_prior=, use --population-prior for Survey, or supply a "
        "split_manifest.json that records class_prior.population."
    )


def _enforce_disk_preflight(payload: dict[str, Any], execution_mode: str | None) -> None:
    """Refuse a versioned pilot that cannot hold its checkpoints; warn otherwise.

    The execution mode already carries the question that matters -- whether
    this run's output counts -- so it decides the severity and no override flag
    is needed.  A smoke run is still told, because a shortage there is a
    symptom worth seeing before the formal batch.
    """
    if not payload or payload.get("ready", True):
        return
    message = (
        f"insufficient disk for checkpoints: need {payload['required_bytes']} bytes, "
        f"{payload['free_bytes']} free in {payload['directory']}"
    )
    if execution_mode == "versioned_pilot":
        raise ValueError(message)
    warnings.warn(f"{message}; continuing because this is not a versioned pilot.", stacklevel=3)


def _disk_resource_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """The resource mapping for a rejected run, empty when nothing was measured."""
    return {"checkpoint_disk_preflight": payload} if payload else {}


def _declared_epoch_components(model) -> tuple[str, ...]:
    """Return the estimator's declared per-epoch checkpoint components.

    The declaration, not the saved set, is what coverage is measured against.
    Deriving the expectation from ``trajectory.checkpoints`` lets a writer that
    dropped a component shrink the expectation until it matches, so the check
    would pass on exactly the drift it exists to catch.
    """
    declared = getattr(model, "epoch_components", ("model",))
    name = type(model).__name__
    if not isinstance(declared, tuple | list) or not declared:
        raise ValueError(f"{name}.epoch_components must be a non-empty sequence, got {declared!r}")
    components = tuple(declared)
    if any(not isinstance(component, str) or not component for component in components):
        raise ValueError(
            f"{name}.epoch_components must contain non-empty strings, got {declared!r}"
        )
    if len(set(components)) != len(components):
        raise ValueError(f"{name}.epoch_components contains duplicates: {declared!r}")
    return components


def _validate_trajectory(trajectory, pu_val: DatasetPart, components: tuple[str, ...]) -> None:
    """Turn non-finite output and trainer interface drift into retryable failures."""
    if not isinstance(trajectory, RunTrajectory):
        raise TypeError("trainer.fit must return a RunTrajectory instance.")
    if trajectory.checkpoints:
        expected = {
            (position, component)
            for position in range(1, len(trajectory.epochs) + 1)
            for component in components
        }
        actual = {
            (checkpoint.epoch_position, checkpoint.component)
            for checkpoint in trajectory.checkpoints
        }
        if actual != expected or len(actual) != len(trajectory.checkpoints):
            observed = tuple(
                sorted({checkpoint.component for checkpoint in trajectory.checkpoints})
            )
            raise ValueError(
                "trajectory checkpoint coverage must include every declared component "
                f"at every epoch once; declared {tuple(sorted(components))!r}, "
                f"observed {observed!r}."
            )
        for checkpoint in trajectory.checkpoints:
            if checkpoint.epoch_label != trajectory.epochs[checkpoint.epoch_position - 1].epoch:
                raise ValueError("checkpoint epoch label disagrees with training history")
    for record in trajectory.epochs:
        for metric_name, value in record.metrics.items():
            if not np.isfinite(value):
                raise FloatingPointError(
                    f"training history metric {metric_name!r} is not finite at "
                    f"epoch {record.epoch}."
                )
    scores = np.asarray(trajectory.model.decision_function(pu_val.X), dtype=float)
    if scores.shape != pu_val.labels.shape:
        raise ValueError(
            "candidate decision_function must return one score per sample; "
            f"got shape {scores.shape!r} for labels {pu_val.labels.shape!r}."
        )
    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("candidate validation scores contain NaN or infinity.")


def _exception_record(exc: Exception, attempt: int) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "type": type(exc).__name__,
        "message": str(exc),
    }


def _artifact_value(value):
    """Convert candidate parameters to stable JSON-compatible artifact values."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _artifact_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_artifact_value(item) for item in value]
    return repr(value)


def _attempt_resources(
    attempt: int,
    status: str,
    started_at: float,
    gpu_device: str | None,
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "status": status,
        "elapsed_seconds": time.perf_counter() - started_at,
        "peak_gpu_memory_bytes": resource_tools.peak_gpu_memory_bytes(gpu_device),
    }


def _candidate_resources(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    peaks = [item["peak_gpu_memory_bytes"] for item in attempts]
    successful = next((item for item in attempts if item["status"] == "succeeded"), None)
    return {
        "elapsed_seconds": sum(item["elapsed_seconds"] for item in attempts),
        "successful_attempt_elapsed_seconds": (
            successful["elapsed_seconds"] if successful is not None else None
        ),
        "peak_gpu_memory_bytes": max((item for item in peaks if item is not None), default=None),
        "attempts": attempts,
    }


def _resource_summary(
    candidate_runs: list[dict[str, Any]],
    *,
    generation_elapsed: float,
    tuning_elapsed: float,
) -> dict[str, Any]:
    candidate_costs = [
        {
            "candidate_index": item["candidate_index"],
            "status": item["status"],
            **item["resources"],
        }
        for item in candidate_runs
    ]
    peaks = [item["peak_gpu_memory_bytes"] for item in candidate_costs]
    return {
        "schema_version": "1.0",
        "single_configuration_costs": candidate_costs,
        "tuning": {
            "elapsed_seconds": tuning_elapsed,
            "candidate_count": len(candidate_runs),
            "seed_count": 1,
            "scope": "this ExperimentRunner seed",
        },
        "peak_gpu_memory_bytes": max(
            (item for item in peaks if item is not None),
            default=None,
        ),
        "data_generation_elapsed_seconds": generation_elapsed,
        "shared_preprocessing": {
            "elapsed_seconds": None,
            "status": "outside ExperimentRunner scope",
        },
        "environment": resource_tools.runtime_environment(),
    }
