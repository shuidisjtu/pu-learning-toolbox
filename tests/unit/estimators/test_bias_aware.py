# ruff: noqa: N806

import numpy as np
import pytest

from pu_toolbox.core.exceptions import ValidationError
from pu_toolbox.estimators.bias_aware import PUSBClassifier


def _data(rng):
    p = rng.normal(1.0, 0.7, size=(30, 3))
    u = rng.normal(0.0, 1.0, size=(80, 3))
    return np.vstack([p, u]), np.r_[np.ones(len(p), dtype=int), np.zeros(len(u), dtype=int)]


# ── basic ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_basic_fit_predict_output_shapes(rng):
    X, y = _data(rng)
    estimator = PUSBClassifier().fit(X, y)
    assert estimator.predict(X).shape == (len(X),)
    assert estimator.decision_function(X).shape == (len(X),)
    assert np.isfinite(estimator.predict_proba(X)).all()


@pytest.mark.unit
def test_invalid_pusb_params_raises(rng):
    X, y = _data(rng)
    with pytest.raises(ValueError):
        PUSBClassifier(threshold=0.0).fit(X, y)
    with pytest.raises(ValueError):
        PUSBClassifier(C=-1.0).fit(X, y)


@pytest.mark.unit
def test_edge_pusb_all_positive_raises(rng):
    X = rng.normal(size=(30, 3))
    y = np.ones(30, dtype=int)
    with pytest.raises((ValidationError, ValueError)):
        PUSBClassifier().fit(X, y)
