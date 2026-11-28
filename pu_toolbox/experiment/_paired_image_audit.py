"""Audits of fit-owned networks for paired online image training."""

import hashlib
from contextlib import contextmanager
from weakref import WeakKeyDictionary

from pu_toolbox.estimators.deep._encoder_policy import is_policy_encoder
from pu_toolbox.experiment.feature_adapter import encoder_state_sha256


class EncoderAudit:
    """Check actual trained networks at every paid snapshot, not config flags."""

    def __init__(self, initial_encoder, arm, *, on_epoch=None):
        import torch

        self.baseline = encoder_state_sha256(initial_encoder)
        self.conv = next(m for m in initial_encoder.modules() if isinstance(m, torch.nn.Conv2d))
        self.initial_kernel = self.conv.weight.detach().cpu().clone()
        self.arm = arm
        self.on_epoch = on_epoch
        self.records = []
        self.changed = set()
        self.latest_kernels = {}
        self.changed_by_stage = {}
        self.observed_stages = set()
        self.head_states = {}
        self.head_updates = set()

    def record(self, epoch, fitted):
        import torch

        names = (
            ("student_1_", "student_2_", "teacher_1_", "teacher_2_")
            if hasattr(fitted, "teacher_1_")
            else ("model_",)
        )
        stage = getattr(fitted, "checkpoint_stage_", "fit")
        self.observed_stages.add(stage)
        for name in names:
            model = getattr(fitted, name)
            encoders = [m for m in model.modules() if is_policy_encoder(m)]
            if len(encoders) != 1:
                raise ValueError(f"{name} did not preserve exactly one paired encoder")
            encoder = encoders[0]
            kernel = (
                next(m.weight for m in encoder.modules() if isinstance(m, torch.nn.Conv2d))
                .detach()
                .cpu()
            )
            previous = self.latest_kernels.get(name, self.initial_kernel)
            if not torch.equal(kernel, previous):
                self.changed_by_stage.setdefault(stage, set()).add(name)
            self.latest_kernels[name] = kernel.clone()
            moved = not torch.equal(kernel, self.initial_kernel)
            if self.arm == "frozen":
                if encoder_state_sha256(encoder) != self.baseline or any(
                    p.requires_grad for p in encoder.parameters()
                ):
                    raise ValueError("frozen encoder changed parameter or buffer state")
                if any(m.training for m in encoder.modules()):
                    raise ValueError("frozen encoder was left in train mode")
                encoder_parameters = {id(p) for p in encoder.parameters()}
                head_hash = hashlib.sha256()
                for parameter in model.parameters():
                    if id(parameter) not in encoder_parameters:
                        head_hash.update(parameter.detach().cpu().numpy().tobytes())
                current = head_hash.hexdigest()
                if self.head_states.setdefault(name, current) != current:
                    self.head_updates.add(name)
            if moved:
                self.changed.add(name)
        self.records.append(int(epoch))
        if self.on_epoch is not None:
            self.on_epoch(int(epoch))

    def result(self):
        if not self.records or (self.arm == "trainable" and not self.changed):
            raise ValueError("no convolution weight update on the trainable arm")
        if (
            self.arm == "trainable"
            and "pretrain" in self.observed_stages
            and {"pretrain", "self_paced"} - self.changed_by_stage.keys()
        ):
            raise ValueError("Robust-PU encoder did not move in both training stages")
        if self.arm == "frozen" and not self.head_updates:
            raise ValueError("frozen arm did not update its classifier head between snapshots")
        return {
            "arm": self.arm,
            "epochs_checked": self.records,
            "changed_networks": sorted(self.changed),
            "convolution_updates_by_stage": {
                stage: sorted(networks) for stage, networks in self.changed_by_stage.items()
            },
            "initial_encoder": self.baseline,
            "frozen_arm_head_updates": sorted(self.head_updates),
        }


def _parameter_digest(parameters):
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class OptimizedWeightsAudit:
    """Observe actual fit-owned initial weights and a classifier update per network."""

    def __init__(self, arm):
        self._requires_encoder_update = arm == "trainable"
        self._networks = WeakKeyDictionary()
        self._optimizers = WeakKeyDictionary()
        self._records = []

    @contextmanager
    def track(self, estimator):
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )

        def before_step(optimizer, _args, _kwargs):
            if optimizer not in self._optimizers:
                self._register(optimizer, estimator)

        def after_step(optimizer, _args, _kwargs):
            head, convolution, record = self._optimizers[optimizer]
            initial = record["initial"]
            if not record["head_updated"]:
                record["head_updated"] = _parameter_digest(head) != initial["head"]
            if self._requires_encoder_update and not record["encoder_updated"]:
                record["encoder_updated"] = _parameter_digest(convolution) != initial["first_conv"]

        before = register_optimizer_step_pre_hook(before_step)
        after = register_optimizer_step_post_hook(after_step)
        try:
            yield
        finally:
            before.remove()
            after.remove()

    def _register(self, optimizer, estimator):
        from torch.nn import Conv2d

        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        matching = [
            (role, model)
            for role in ("student_1_", "student_2_", "model_")
            if (model := getattr(estimator, role, None)) is not None
            and optimized.intersection(id(p) for p in model.parameters())
        ]
        if len(matching) != 1:
            raise ValueError("cannot identify the paired network owned by this optimizer")
        role, model = matching[0]
        (encoder,) = (module for module in model.modules() if is_policy_encoder(module))
        conv = next(module for module in encoder.modules() if isinstance(module, Conv2d))
        convolution = (("weight", conv.weight),)
        encoder_parameters = tuple(encoder.named_parameters())
        encoder_ids = {id(p) for _, p in encoder_parameters}
        head = tuple((name, p) for name, p in model.named_parameters() if id(p) not in encoder_ids)
        if not head or not optimized.intersection(id(p) for _, p in head):
            raise ValueError("paired optimizer does not update the classifier head")
        if model not in self._networks:
            # Forward may already have updated BN buffers. Compare parameter weights only.
            record = {
                "initial": {
                    "role": role,
                    "network_index": len(self._records),
                    "encoder": _parameter_digest(encoder_parameters),
                    "head": _parameter_digest(head),
                    "first_conv": _parameter_digest(convolution),
                },
                "head_updated": False,
                "encoder_updated": False,
            }
            self._networks[model] = record
            self._records.append(record)
        self._optimizers[optimizer] = (head, convolution, self._networks[model])

    def result(self):
        if not self._records or not all(record["head_updated"] for record in self._records):
            raise ValueError("each optimized classifier head must change from initialization")
        if self._requires_encoder_update and not all(
            record["encoder_updated"] for record in self._records
        ):
            raise ValueError("each trainable encoder must update its first convolution")
        return self._records
