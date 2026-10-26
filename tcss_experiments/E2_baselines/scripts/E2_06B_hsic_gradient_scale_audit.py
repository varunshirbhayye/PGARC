#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

CACHE = (
    TAI / "E1_external_leakage"
    / "cache" / "seed42"
)

CRITIC_CKPT = (
    ROOT / "diagnostics"
    / "stage2_linear_critic_seed42"
    / "best_linear_critic.pt"
)

OUT_DIR = (
    TAI / "E2_baselines" / "runs"
    / "RUN_E2_06B_HSIC_GRADIENT_SCALE_AUDIT_V001"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

BATCH_SIZE = 64
NUM_BATCHES = 64
SIGMA = 1.0
LAMBDA_ADV = 0.4
SAMPLING_SEED = 42 + 17
EPS = 1e-12


def pairwise_sq_dists(x):

    x_norm = (
        (x ** 2)
        .sum(
            dim=1,
            keepdim=True,
        )
    )

    d = (
        x_norm
        + x_norm.T
        - 2.0 * (x @ x.T)
    )

    return torch.clamp(
        d,
        min=0.0,
    )


def normalized_hsic_rbf_delta(
    z,
    y,
    sigma=1.0,
    eps=1e-8,
):

    batch_size = z.size(0)

    if batch_size < 4:
        return z.new_tensor(0.0)

    dists = pairwise_sq_dists(z)

    k = torch.exp(
        -dists
        / (2.0 * sigma * sigma)
    )

    y = y.view(-1, 1)

    l = (
        y == y.T
    ).float()

    eye = torch.eye(
        batch_size,
        device=z.device,
        dtype=z.dtype,
    )

    ones = torch.ones(
        (batch_size, batch_size),
        device=z.device,
        dtype=z.dtype,
    )

    h = (
        eye
        - ones / batch_size
    )

    kc = h @ k @ h
    lc = h @ l @ h

    numerator = torch.sum(
        kc * lc
    )

    denominator = (
        torch.norm(kc, p="fro")
        * torch.norm(lc, p="fro")
        + eps
    )

    return numerator / denominator


# ----------------------------------------------------------
# Load exact common starting representation
# ----------------------------------------------------------

z_all = np.load(
    CACHE / "ZC_GATE_train.npy",
)

y_all = np.load(
    CACHE / "train_persona_labels.npy",
)

assert z_all.shape == (30000, 128)
assert y_all.shape == (30000,)

norms = np.linalg.norm(
    z_all,
    axis=1,
)

assert np.max(
    np.abs(norms - 1.0)
) < 1e-5


# ----------------------------------------------------------
# Load the exact pre-adversarial linear critic
# ----------------------------------------------------------

ckpt = torch.load(
    CRITIC_CKPT,
    map_location="cpu",
)

state = ckpt["model_state_dict"]

weight = state[
    "classifier.weight"
].detach().float()

bias = state[
    "classifier.bias"
].detach().float()

assert weight.shape == (200, 128)
assert bias.shape == (200,)


# ----------------------------------------------------------
# Deterministic training-only batches
# ----------------------------------------------------------

rng = np.random.default_rng(
    SAMPLING_SEED
)

perm = rng.permutation(
    len(z_all)
)

needed = (
    BATCH_SIZE
    * NUM_BATCHES
)

assert needed <= len(perm)

selected = perm[:needed]

records = []


for b in range(NUM_BATCHES):

    ids = selected[
        b * BATCH_SIZE:
        (b + 1) * BATCH_SIZE
    ]

    z = torch.tensor(
        z_all[ids],
        dtype=torch.float32,
        requires_grad=True,
    )

    y = torch.tensor(
        y_all[ids],
        dtype=torch.long,
    )

    # ------------------------------------------------------
    # Historical HSIC estimator
    # ------------------------------------------------------

    hsic = normalized_hsic_rbf_delta(
        z,
        y,
        sigma=SIGMA,
    )

    g_hsic = torch.autograd.grad(
        hsic,
        z,
        retain_graph=True,
    )[0]

    # ------------------------------------------------------
    # Ordinary critic CE gradient
    # GRL/Adv representation pressure = -0.4 * this gradient
    # ------------------------------------------------------

    logits = F.linear(
        z,
        weight,
        bias,
    )

    critic_ce = F.cross_entropy(
        logits,
        y,
    )

    g_ce = torch.autograd.grad(
        critic_ce,
        z,
    )[0]

    hsic_grad_norm = float(
        torch.linalg.vector_norm(
            g_hsic
        )
    )

    critic_grad_norm = float(
        torch.linalg.vector_norm(
            g_ce
        )
    )

    target_adv_grad_norm = (
        LAMBDA_ADV
        * critic_grad_norm
    )

    ratio = (
        target_adv_grad_norm
        / max(
            hsic_grad_norm,
            EPS,
        )
    )

    # Number of off-diagonal same-persona pairs.
    same = (
        y.view(-1, 1)
        == y.view(1, -1)
    )

    offdiag_same_pairs = int(
        (
            same.sum()
            - BATCH_SIZE
        ).item()
        // 2
    )

    # Directional diagnostic only.
    target_adv_direction = (
        -LAMBDA_ADV
        * g_ce
    )

    cosine = float(
        F.cosine_similarity(
            g_hsic.reshape(1, -1),
            target_adv_direction.reshape(
                1,
                -1,
            ),
            dim=1,
        ).item()
    )

    records.append({
        "batch": b,
        "hsic": float(hsic.item()),
        "critic_ce":
            float(critic_ce.item()),
        "hsic_grad_norm":
            hsic_grad_norm,
        "critic_ce_grad_norm":
            critic_grad_norm,
        "adv_scaled_grad_norm":
            target_adv_grad_norm,
        "lambda_ratio":
            ratio,
        "offdiag_same_persona_pairs":
            offdiag_same_pairs,
        "hsic_vs_adv_gradient_cosine":
            cosine,
    })


# ----------------------------------------------------------
# Aggregate
# ----------------------------------------------------------

def values(key):
    return np.asarray(
        [r[key] for r in records],
        dtype=np.float64,
    )


ratios = values(
    "lambda_ratio"
)

lambda_match = float(
    np.median(ratios)
)


summary = {
    "experiment": "E2",
    "subexperiment": "E2_06B",
    "audit":
        "HSIC gradient-scale matching",

    "status": "SUCCESS",

    "source_representation":
        "ZC_GATE_train",

    "source_seed": 42,

    "training_data_only": True,

    "batch_size": BATCH_SIZE,
    "num_batches": NUM_BATCHES,
    "examples_used":
        BATCH_SIZE * NUM_BATCHES,

    "sampling_seed":
        SAMPLING_SEED,

    "hsic_sigma":
        SIGMA,

    "reference_lambda_adv":
        LAMBDA_ADV,

    "critic_checkpoint":
        str(CRITIC_CKPT),

    "hsic_mean":
        float(values("hsic").mean()),

    "hsic_std":
        float(values("hsic").std()),

    "critic_ce_mean":
        float(
            values("critic_ce").mean()
        ),

    "hsic_grad_norm_mean":
        float(
            values(
                "hsic_grad_norm"
            ).mean()
        ),

    "hsic_grad_norm_median":
        float(
            np.median(
                values(
                    "hsic_grad_norm"
                )
            )
        ),

    "adv_scaled_grad_norm_mean":
        float(
            values(
                "adv_scaled_grad_norm"
            ).mean()
        ),

    "adv_scaled_grad_norm_median":
        float(
            np.median(
                values(
                    "adv_scaled_grad_norm"
                )
            )
        ),

    "lambda_ratio_mean":
        float(ratios.mean()),

    "lambda_ratio_std":
        float(ratios.std()),

    "lambda_ratio_min":
        float(ratios.min()),

    "lambda_ratio_median":
        lambda_match,

    "lambda_ratio_max":
        float(ratios.max()),

    "selected_lambda_hsic":
        lambda_match,

    "lambda_selection_policy":
        (
            "Median batch-wise ratio of "
            "Adv-v2/GRL initial representation "
            "gradient norm (0.4 * critic CE) "
            "to unweighted HSIC representation "
            "gradient norm."
        ),

    "same_persona_pairs_mean":
        float(
            values(
                "offdiag_same_persona_pairs"
            ).mean()
        ),

    "same_persona_pairs_min":
        int(
            values(
                "offdiag_same_persona_pairs"
            ).min()
        ),

    "same_persona_pairs_max":
        int(
            values(
                "offdiag_same_persona_pairs"
            ).max()
        ),

    "gradient_cosine_mean":
        float(
            values(
                "hsic_vs_adv_gradient_cosine"
            ).mean()
        ),

    "gradient_cosine_std":
        float(
            values(
                "hsic_vs_adv_gradient_cosine"
            ).std()
        ),

    "validation_used":
        False,

    "test_split_used":
        False,

    "results_verified":
        False,
}


# Basic validity conditions.
assert np.isfinite(
    lambda_match
)

assert lambda_match > 0.0

assert summary[
    "hsic_grad_norm_median"
] > 0.0

assert summary[
    "same_persona_pairs_mean"
] > 0.0


(
    OUT_DIR
    / "batchwise_metrics.json"
).write_text(
    json.dumps(
        records,
        indent=2,
    )
    + "\n"
)

(
    OUT_DIR
    / "summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

print(
    json.dumps(
        summary,
        indent=2,
    )
)
