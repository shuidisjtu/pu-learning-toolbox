"""Keep caller-declared class mappings separate from audited Survey products."""

import pytest

pytest.importorskip("torch")

from test_pulns_support_adapter import adapter, inputs, model  # noqa: E402

from pu_toolbox.experiment.bundle import DatasetBundle  # noqa: E402
from pu_toolbox.experiment.strategies import ProtocolOA  # noqa: E402

pytestmark = pytest.mark.unit


def test_basic_determ_custom_mapping_is_audited_without_verification_claim():
    roles, support = inputs()
    trainer = adapter(support, dataset="custom", custom_class_mapping=(("cat",), ("dog",)))
    trainer.validate_experiment(
        model(),
        DatasetBundle(*roles),
        {"paired_custom_dataset": True, "split_ref": {"dataset": "custom"}},
        [ProtocolOA()],
    )
    audit = trainer.supervision_context()
    trainer.validate_experiment(
        model(),
        DatasetBundle(*roles),
        {"paired_custom_dataset": True, "split_ref": {"dataset": "custom"}},
        [ProtocolOA()],
    )
    assert trainer.supervision_context() == audit
    assert audit["custom_positive_classes"] == ["cat"]
    assert audit["custom_negative_classes"] == ["dog"]
    assert audit["label_mapping_scope"] == "non_survey_custom_caller_declared"
    assert "survey_positive_classes" not in audit
    assert "survey_negative_classes" not in audit
    assert audit["raw_label_mapping_verified"] is False
    assert audit["formal_admission"] is False


@pytest.mark.parametrize(
    "mapping",
    [
        (),
        (("a",),),
        ((), ("b",)),
        (("a",), ()),
        (("a",), ("a",)),
        (("a", "a"), ("b",)),
        ((" ",), ("b",)),
        ((1,), ("b",)),
        (["a"], ("b",)),
        (("a",), ("b",), ("c",)),
    ],
)
def test_edge_custom_mapping_rejects_invalid_identities(mapping):
    roles, support = inputs()
    trainer = adapter(support, dataset="custom", custom_class_mapping=mapping)
    with pytest.raises(ValueError, match="custom_class_mapping"):
        trainer.validate_experiment(
            model(),
            DatasetBundle(*roles),
            {"paired_custom_dataset": True, "split_ref": {"dataset": "custom"}},
            [ProtocolOA()],
        )


@pytest.mark.parametrize(
    "dataset,config",
    [
        ("spambase", {"paired_custom_dataset": True, "split_ref": {"dataset": "spambase"}}),
        ("custom", {"split_ref": {"dataset": "custom"}}),
        ("custom", {"paired_custom_dataset": 1, "split_ref": {"dataset": "custom"}}),
        ("custom", {"paired_custom_dataset": True}),
        ("custom", {"paired_custom_dataset": True, "split_ref": {"dataset": "other"}}),
        (
            "custom",
            {
                "paired_custom_dataset": True,
                "split_ref": {"dataset": "custom"},
                "survey_protocol": {},
            },
        ),
        (
            "custom",
            {
                "paired_custom_dataset": True,
                "split_ref": {"dataset": "custom"},
                "recipe_registry": {},
            },
        ),
        (
            "custom",
            {
                "paired_custom_dataset": True,
                "split_ref": {"dataset": "custom"},
                "recipe_binding_schema_version": 1,
            },
        ),
    ],
)
def test_edge_custom_mapping_requires_standalone_custom_split(dataset, config):
    roles, support = inputs()
    trainer = adapter(support, dataset=dataset, custom_class_mapping=(("a",), ("b",)))
    with pytest.raises(ValueError):
        trainer.validate_experiment(model(), DatasetBundle(*roles), config, [ProtocolOA()])
