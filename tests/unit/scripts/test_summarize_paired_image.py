"""Five-seed paired aggregation and environment isolation."""

import pytest

from pu_toolbox.experiment._paired_image_receipts import ARMS, METRICS
from scripts.summarize_paired_image import _summarize

pytestmark = pytest.mark.unit


def _metrics(value):
    return dict.fromkeys(METRICS, value)


@pytest.mark.parametrize("separate_by", ["environment_identity", "aggregation_settings_sha256"])
def test_basic_determ_paired_sd_and_incomplete_groups(separate_by):
    entries = []
    for seed, values in enumerate(((0.7, 0.8), (0.6, 0.8), (0.5, 0.5), (0.8, 0.7), (0.6, 0.7))):
        arms = {
            arm: {protocol: _metrics(value) for protocol in ("PA", "OA")}
            for arm, value in zip(ARMS, values, strict=True)
        }
        entries.append(
            {
                "study": "study",
                "dataset": "cifar10",
                "seed": seed,
                "method": "robust_pu",
                "c": 0.3,
                "mode": "full",
                "environment_identity": "env",
                "arms": arms,
                "aggregation_settings_sha256": "a" * 64,
                "trainable_minus_frozen": dict.fromkeys(
                    arms["frozen"], _metrics(values[1] - values[0])
                ),
            }
        )
    assert not _summarize(entries[:-1])["results"]
    rows = _summarize(entries)["results"]
    assert len(rows) == 10
    summary = rows[0]["trainable_minus_frozen"]
    assert summary == pytest.approx({"mean": 0.06, "std": 0.1140175425099138})
    assert (rows[0]["wins"], rows[0]["ties"], rows[0]["losses"]) == (3, 1, 1)
    entries[-1][separate_by] = "different"
    split = _summarize(entries)
    assert not split["results"] and len(split["incomplete"]) == 2


@pytest.mark.parametrize("seeds", [(0, 0), (5,)], ids=["duplicate", "out-of-grid"])
def test_param_edge_invalid_seeds_are_refused(seeds):
    group = {
        "study": "study",
        "dataset": "cifar10",
        "method": "robust_pu",
        "c": 0.3,
        "mode": "full",
        "environment_identity": "env",
        "aggregation_settings_sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="unexpected or duplicate seed"):
        _summarize([group | {"seed": seed} for seed in seeds])
