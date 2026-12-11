# tests/unit/estimators/test_self_pu_ts_view.py

# ruff: noqa: E501, E402, N803, N806, S101, S311

"""Self-PU training views, mixture arithmetic, and known-positive isolation."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from pu_toolbox.estimators.deep import self_pu as self_pu_module  # noqa: E402
from pu_toolbox.estimators.deep.self_pu import SelfPUClassifier  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:validation_data was not supplied"),
]

# Sentinel: "call fit without os_or_ts at all", which is not the same request as
# passing any particular value -- including None, which is an invalid view.
_DEFAULT = object()

_CONF = dict(
    risk_prior=1 / 3,
    hidden_dim=4,
    warmup_epochs=0,
    self_paced_start=0,
    self_paced_end=2,
    distill_start=2,
    max_epochs=4,
    max_trust_ratio=0.2,
    pace_1=0.1,
    pace_2=0.2,
    batch_size=16,
    random_state=5,
    device="cpu",
)

_PROBE = np.array(
    [[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0], [0.0, 0.5, -0.5, 0.25]],
    dtype=np.float32,
)

_NETS = ("student_1_", "student_2_", "teacher_1_", "teacher_2_")


def _data():
    rng = np.random.RandomState(17)
    X = np.vstack([rng.normal(1.0, 0.4, (12, 4)), rng.normal(-1.0, 0.4, (24, 4))]).astype(
        np.float32
    )
    y_pu = np.r_[np.ones(6, dtype=int), np.zeros(30, dtype=int)]
    X_val = np.vstack([rng.normal(1.0, 0.4, (6, 4)), rng.normal(-1.0, 0.4, (6, 4))]).astype(
        np.float32
    )
    y_val = np.r_[np.ones(6, dtype=int), np.zeros(6, dtype=int)]
    y_pu_val = np.r_[np.ones(3, dtype=int), np.zeros(9, dtype=int)]
    return X, y_pu, X_val, y_val, y_pu_val


def _fit(config_key, view=_DEFAULT, **overrides):
    """Fit one validation configuration; ``_DEFAULT`` leaves the flag at its default.

    A distinct sentinel rather than ``None``, because passing ``None`` explicitly
    is one of the invalid values under test.
    """
    X, y_pu, X_val, y_val, y_pu_val = _data()
    if config_key == "A":
        kwargs = {"pu_validation_data": (X_val, y_pu_val)}
    else:
        kwargs = {"validation_data": (X_val, y_val)}
    if view is not _DEFAULT:
        kwargs["os_or_ts"] = view
    epochs = []
    model = SelfPUClassifier(**{**_CONF, **overrides})
    model.fit(X, y_pu, epoch_callback=lambda epoch, _est: epochs.append(epoch), **kwargs)
    return model, epochs


class TestTrainingView:
    @pytest.mark.parametrize("config_key", ["A", "B"])
    def test_determ_the_default_view_is_the_explicit_os_view(self, config_key):
        """Not "close to": the default and an explicit OS are the same run.

        A tolerance would hide a default that silently drifted to the calibrated
        path, which is exactly the failure this pair exists to catch.
        """
        default, default_epochs = _fit(config_key)
        explicit, explicit_epochs = _fit(config_key, "os")

        assert default_epochs == explicit_epochs
        assert default.history_ == explicit.history_
        assert default.training_history_ == explicit.training_history_
        for name in _NETS:
            first = getattr(default, name).state_dict()
            second = getattr(explicit, name).state_dict()
            assert first.keys() == second.keys()
            assert all(torch.equal(first[key], second[key]) for key in first)

    @pytest.mark.parametrize("config_key", ["A", "B"])
    def test_basic_the_ts_view_fits_and_moves_the_solution(self, config_key):
        """The flag has to reach the math, not merely be accepted."""
        os_model, os_epochs = _fit(config_key, "os")
        ts_model, ts_epochs = _fit(config_key, "ts")

        assert ts_epochs == os_epochs
        assert ts_model._X_shape_ == os_model._X_shape_
        assert [record["nnpu_loss"] for record in ts_model.training_history_] != [
            record["nnpu_loss"] for record in os_model.training_history_
        ]
        assert np.isfinite(ts_model.decision_function(_PROBE)).all()


class TestBlendedNegativeRole:
    """The calibrated negative term, against literals computed by hand."""

    # Six U rows already carrying the negative role, three positive rows.
    _U_LOSSES = [0.9, 0.7, 0.2, 0.1, 0.4, 0.6]
    _U_WEIGHTS = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1]
    _P_LOSSES = [0.05, 0.15, 0.35]

    def _u_side(self, weights):
        return float(
            torch.tensor(
                [w * loss for w, loss in zip(weights, self._U_LOSSES, strict=True)],
                dtype=torch.float64,
            ).sum()
        )

    def test_basic_the_blend_matches_independently_computed_literals(self):
        """Uniform U weights make the blend the plain union mean; non-uniform do not.

        The first identity is the whole justification for calibrating this term:
        with the U side already a mean, blending by row count *is* the empirical
        mean over the role union.  The second shows the blend is not claiming to
        be that mean once the meta weights re-weight the U side.
        """
        uniform = [1 / 6] * 6
        uniform_u = self._u_side(uniform)  # 0.4833333...
        non_uniform_u = self._u_side(self._U_WEIGHTS)  # 0.44
        positive = torch.tensor(self._P_LOSSES, dtype=torch.float64)

        blended_uniform = self_pu_module._marginal_negative_risk(
            uniform_u,
            positive,
            n_positive_role=3,
            n_unlabeled_role=6,
            include_positive_in_unlabeled=True,
        )
        blended_weighted = self_pu_module._marginal_negative_risk(
            non_uniform_u,
            positive,
            n_positive_role=3,
            n_unlabeled_role=6,
            include_positive_in_unlabeled=True,
        )
        untouched = self_pu_module._marginal_negative_risk(
            non_uniform_u,
            positive,
            n_positive_role=3,
            n_unlabeled_role=6,
            include_positive_in_unlabeled=False,
        )

        # Gate A: the no-meta blend is the empirical mean over U_role ∪ P.
        union_mean = (sum(self._U_LOSSES) + sum(self._P_LOSSES)) / 9
        assert float(blended_uniform) == pytest.approx(union_mean, rel=1e-12)
        # With meta weights it is the stated mixture, and not that mean.
        expected = (6 / 9) * non_uniform_u + (3 / 9) * (sum(self._P_LOSSES) / 3)
        assert float(blended_weighted) == pytest.approx(expected, rel=1e-12)
        assert float(blended_weighted) != pytest.approx(union_mean, rel=1e-12)
        # OS is untouched, not merely equal after arithmetic.
        assert float(untouched) == non_uniform_u

    @pytest.mark.parametrize(
        ("n_unlabeled_role", "n_positive"),
        [(6, 3), (12, 3), (5, 9)],
        ids=["u-heavy", "u-dominant", "p-heavy"],
    )
    def test_param_the_blend_weights_are_row_mass_not_a_fixed_half(
        self, n_unlabeled_role, n_positive
    ):
        """Unequal sides reproduce the union mean; a fixed half would not.

        The expected value is the mean of an explicitly built union array, so it
        does not restate the blend's own formula.
        """
        uniform_u = self._u_side([1 / 6] * 6)
        positives = [0.05] * n_positive
        union = np.r_[np.full(n_unlabeled_role, uniform_u), np.array(positives)]
        fixed_half = (uniform_u + sum(positives) / n_positive) / 2

        blended = self_pu_module._marginal_negative_risk(
            uniform_u,
            torch.tensor(positives, dtype=torch.float64),
            n_positive_role=n_positive,
            n_unlabeled_role=n_unlabeled_role,
            include_positive_in_unlabeled=True,
        )
        untouched = self_pu_module._marginal_negative_risk(
            uniform_u,
            torch.tensor(positives, dtype=torch.float64),
            n_positive_role=n_positive,
            n_unlabeled_role=n_unlabeled_role,
            include_positive_in_unlabeled=False,
        )

        assert float(blended) == pytest.approx(union.mean(), rel=1e-12)
        assert float(blended) != pytest.approx(fixed_half, rel=1e-12)
        assert float(untouched) == uniform_u


class TestViewFlag:
    """The flag's shape, its default, and its failure mode."""

    def test_param_the_view_flag_is_keyword_only_and_defaults_to_os(self):
        parameters = inspect.signature(SelfPUClassifier.fit).parameters

        assert parameters["os_or_ts"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["os_or_ts"].default == "os"

    @pytest.mark.parametrize("value", ["TS", "strict", "", None, "os_or_ts"])
    def test_param_an_unknown_view_value_is_refused(self, value):
        """A typo must not silently train the uncalibrated view."""
        with pytest.raises(ValueError, match="os_or_ts must be 'os' or 'ts'"):
            _fit("A", value)

    def test_edge_an_unknown_view_value_does_not_perturb_the_global_seed(self):
        """Validation precedes any RNG use, so a rejected call leaves no trace.

        The reference draw is taken *before* the rejected call and the next draw
        after it is compared against that reference: re-seeding before each
        comparison would make this pass no matter what the call did.
        """
        torch.manual_seed(1234)
        reference = torch.rand(3)

        torch.manual_seed(1234)
        with pytest.raises(ValueError, match="os_or_ts must be 'os' or 'ts'"):
            _fit("A", "strict")

        assert torch.equal(torch.rand(3), reference)


class _FirstFeatureBackbone(nn.Module):
    """A backbone whose score is monotone in the first feature.

    Lets a test place the known positives at the *bottom* of the ranking — the
    one arrangement in which a trusted-set manager that could see them would
    hand them a trusted-negative label.  The scale keeps one real parameter on
    the module, so the optimizer is not handed an empty parameter list.
    """

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, X):
        return self.scale * X[:, :1]


class TestKnownPositiveSafety:
    """Gate C: identity is not negotiable, whatever the scores say."""

    def _adversarial_data(self):
        # Known positives carry the LOWEST first feature; unlabeled rows are higher.
        rng = np.random.RandomState(3)
        positives = np.full((5, 4), -5.0, dtype=np.float32)
        positives[:, 1:] = rng.normal(0.0, 0.1, (5, 3))
        unlabeled = np.full((20, 4), 2.0, dtype=np.float32)
        unlabeled[:, 1:] = rng.normal(0.0, 0.1, (20, 3))
        X = np.vstack([positives, unlabeled])
        y_pu = np.r_[np.ones(5, dtype=int), np.zeros(20, dtype=int)]
        return X, y_pu

    @pytest.mark.parametrize("view", ["os", "ts"])
    def test_edge_a_known_positive_ranked_lowest_never_becomes_trusted(self, view):
        X, y_pu = self._adversarial_data()
        populations = []
        original_update = self_pu_module.TrustedSetManager.update

        def spy(manager, probabilities, target_size):
            populations.append((manager.n_unlabeled, len(probabilities)))
            return original_update(manager, probabilities, target_size)

        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(self_pu_module.TrustedSetManager, "update", spy)
            model = SelfPUClassifier(**_CONF, backbone=_FirstFeatureBackbone()).fit(
                X, y_pu, os_or_ts=view
            )

        assert populations  # the manager really ran
        assert {n_unlabeled for n_unlabeled, rows in populations} == {20}
        assert {rows for _n_unlabeled, rows in populations} == {20}
        trusted = [index for value in model.trusted_indices_.values() for index in value["indices"]]
        assert trusted  # the arrangement must actually produce a trusted set
        assert set(trusted).isdisjoint(set(np.flatnonzero(y_pu == 1).tolist()))
