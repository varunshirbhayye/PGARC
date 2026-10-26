#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

RUN = (
    TAI / "E3_component_ablations"
    / "runs"
    / "RUN_E3_02_S42_FIXED_CRITIC_V001"
)

CACHE = (
    TAI / "E1_external_leakage"
    / "cache"
    / "seed42"
)

CRITIC_CKPT = (
    ROOT / "diagnostics"
    / "stage2_linear_critic_seed42"
    / "best_linear_critic.pt"
)


# ============================================================
# Same linear critic architecture as production Adv-v2
# ============================================================

class LinearPersonaCritic(nn.Module):

    def __init__(
        self,
        input_dim=128,
        num_persona_classes=200,
    ):
        super().__init__()

        self.classifier = nn.Linear(
            input_dim,
            num_persona_classes,
        )

    def forward(self, z):
        return self.classifier(z)


# ============================================================
# Load real training representations
# ============================================================

z_np = np.load(
    CACHE / "ZC_GATE_train.npy"
)

y_np = np.load(
    CACHE / "train_persona_labels.npy"
)

assert z_np.shape == (30000, 128)
assert y_np.shape == (30000,)


# Deterministic real training batch.
batch_size = 64

z = torch.tensor(
    z_np[:batch_size],
    dtype=torch.float32,
    requires_grad=True,
)

y = torch.tensor(
    y_np[:batch_size],
    dtype=torch.long,
)


# ============================================================
# Load and freeze critic
# ============================================================

critic = LinearPersonaCritic(
    input_dim=128,
    num_persona_classes=200,
)

ckpt = torch.load(
    CRITIC_CKPT,
    map_location="cpu",
)

critic.load_state_dict(
    ckpt["model_state_dict"]
)

critic.eval()

for p in critic.parameters():
    p.requires_grad = False


assert all(
    p.requires_grad is False
    for p in critic.parameters()
)


# ============================================================
# Forward through frozen critic
#
# CRITICAL:
# z is NOT detached.
# Therefore critic parameters remain frozen while autograd
# can still differentiate the adversarial objective wrt z.
# ============================================================

logits = critic(z)

persona_ce = F.cross_entropy(
    logits,
    y,
)

lambda_adv = 0.40

adv_representation_objective = (
    -lambda_adv * persona_ce
)


# ============================================================
# Compute gradient wrt representation
# ============================================================

z_grad = torch.autograd.grad(
    adv_representation_objective,
    z,
    retain_graph=True,
)[0]


grad_norm = float(
    torch.norm(
        z_grad,
        p=2,
    ).item()
)

grad_abs_max = float(
    torch.max(
        torch.abs(z_grad)
    ).item()
)

grad_abs_mean = float(
    torch.mean(
        torch.abs(z_grad)
    ).item()
)

finite_gradient = bool(
    torch.isfinite(z_grad).all().item()
)

nonzero_gradient = bool(
    grad_norm > 0.0
)


# ============================================================
# Confirm critic parameters receive NO gradients
# ============================================================

for p in critic.parameters():
    p.grad = None

adv_representation_objective.backward()

critic_parameter_grads_none = all(
    p.grad is None
    for p in critic.parameters()
)


# z should nevertheless have accumulated a gradient.
z_backward_grad_norm = float(
    torch.norm(
        z.grad,
        p=2,
    ).item()
)


# ============================================================
# Directionality audit
#
# CE gradient and -0.4*CE gradient should point in exactly
# opposite directions, with norm ratio 0.4.
# ============================================================

z2 = z.detach().clone().requires_grad_(True)

ce2 = F.cross_entropy(
    critic(z2),
    y,
)

ce_grad = torch.autograd.grad(
    ce2,
    z2,
)[0]

expected_adv_grad = (
    -lambda_adv * ce_grad
)

max_gradient_equivalence_error = float(
    torch.max(
        torch.abs(
            z_grad
            - expected_adv_grad
        )
    ).item()
)

ce_grad_norm = float(
    torch.norm(
        ce_grad,
        p=2,
    ).item()
)

observed_gradient_scale = (
    grad_norm / ce_grad_norm
    if ce_grad_norm > 0
    else float("nan")
)

cosine = float(
    F.cosine_similarity(
        z_grad.reshape(1, -1),
        ce_grad.reshape(1, -1),
    ).item()
)


# ============================================================
# Final result
# ============================================================

success = (
    finite_gradient
    and nonzero_gradient
    and critic_parameter_grads_none
    and z_backward_grad_norm > 0
    and abs(
        observed_gradient_scale
        - lambda_adv
    ) < 1e-5
    and abs(
        cosine + 1.0
    ) < 1e-5
    and max_gradient_equivalence_error < 1e-7
)

result = {
    "experiment": "E3",
    "subexperiment": "E3_02",
    "variant": "fixed_critic",

    "audit":
        "adversarial gradient through frozen critic",

    "seed": 42,

    "status":
        "SUCCESS"
        if success
        else "FAILED",

    "source_representation":
        "ZC_GATE_train",

    "examples_used":
        batch_size,

    "lambda_adv":
        lambda_adv,

    "critic_parameters_requires_grad":
        False,

    "critic_parameter_grads_none":
        critic_parameter_grads_none,

    "representation_detached":
        False,

    "persona_ce":
        float(persona_ce.item()),

    "representation_adv_gradient_norm":
        grad_norm,

    "representation_adv_gradient_abs_mean":
        grad_abs_mean,

    "representation_adv_gradient_abs_max":
        grad_abs_max,

    "representation_gradient_finite":
        finite_gradient,

    "representation_gradient_nonzero":
        nonzero_gradient,

    "backward_representation_gradient_norm":
        z_backward_grad_norm,

    "unscaled_ce_gradient_norm":
        ce_grad_norm,

    "observed_gradient_scale":
        observed_gradient_scale,

    "expected_gradient_scale":
        lambda_adv,

    "gradient_cosine_adv_vs_ce":
        cosine,

    "expected_cosine":
        -1.0,

    "max_gradient_equivalence_error":
        max_gradient_equivalence_error,

    "interpretation":
        "The critic parameters are frozen, but the "
        "negative persona-CE objective remains "
        "differentiable with respect to the content "
        "representation.",

    "validation_used":
        False,

    "test_split_used":
        False,
}

out = (
    RUN
    / "E3_02_fixed_critic_gradient_audit.json"
)

out.write_text(
    json.dumps(
        result,
        indent=2,
    ) + "\n"
)

print("=" * 72)
print("E3_02 FROZEN-CRITIC ADVERSARIAL GRADIENT AUDIT")
print("=" * 72)

print(json.dumps(result, indent=2))


assert success

