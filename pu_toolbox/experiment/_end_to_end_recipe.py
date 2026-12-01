"""Locked method recipes for the Survey end-to-end path."""

import numpy as np

from pu_toolbox.estimators.deep._encoder_policy import set_encoder_training_policy
from pu_toolbox.experiment.survey_execution import score_model
from pu_toolbox.prior import population_to_native_unlabeled
from pu_toolbox.registry import get_algorithm, get_metadata

DATASETS = ("mnist", "cifar10", "fashion_mnist", "adni")
EXPERIMENT_PATH = "End-to-end"
METHODS = ("robust_pu", "split_pu", "holistic_pu", "self_pu", "self_pu_full_meta", "dist_pu")


DIST_PARAMS = {
    "training_recipe": "author_staged",
    "distribution_loss": "author_histogram",
    "warmup_epochs": 60,
    "pu_epochs": 60,
    "warmup_learning_rate": 5e-4,
    "warmup_weight_decay": 5e-3,
    "pu_learning_rate": 5e-5,
    "pu_weight_decay": 1e-3,
    "warmup_entropy_weight": 2e-3,
    "pu_entropy_weight": 4e-3,
    "mixup_alpha": 6.0,
    "mixup_entropy_weight": 4e-2,
    "mixup_bce_weight": 5.0,
}


def build_model(profile_id, protocol, encoder, prior, *, seed, device, probe):
    import torch
    from torch import nn

    profile = protocol["method_profiles"][profile_id]
    params = dict(profile["params"])
    name = profile["algorithm"]
    if name == "dist_pu":
        params.update(DIST_PARAMS)
    if probe:
        reductions = {
            "robust_pu": dict(pretrain_epochs=1, episodes=2),
            "split_pu": dict(teacher_epochs=1, split_epochs=1, student_epochs=1),
            "holistic_pu": dict(warmup_epochs=2, max_epochs=1),
            "self_pu": dict(
                warmup_epochs=0, self_paced_start=0, self_paced_end=2, max_epochs=2, distill_start=2
            ),
            "dist_pu": dict(warmup_epochs=1, pu_epochs=1),
        }
        params.update(reductions[name])
    if name == "dist_pu" and params.get("batch_size") in (None, -1):
        raise ValueError("end-to-end staged Dist-PU requires mini-batches, not full-batch training")
    cls = get_algorithm(name)
    params["random_state"] = seed
    params["device"] = device
    params.update(dict.fromkeys(get_metadata(name).required_prior_parameters, prior))
    set_encoder_training_policy(encoder, trainable=True, stable_stage_initialization=True)
    if name == "self_pu":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head = score_model(512, "mlp128")
        estimator = cls(backbone=nn.Sequential(encoder, head), **params)
    else:
        estimator = cls(encoder=encoder, **params)
    locked_params = {
        k: v
        for k, v in estimator.get_params(deep=False).items()
        if k not in ("encoder", "backbone", "model", "device")
    }
    return estimator, locked_params


def training_prior(algorithm, population, observed_labels, view):
    if not get_metadata(algorithm).required_prior_parameters:
        return None
    if view == "ts":
        return population
    labeled_fraction = float(np.mean(observed_labels == 1))
    return population_to_native_unlabeled(population, labeled_fraction, input_sampling="os")
