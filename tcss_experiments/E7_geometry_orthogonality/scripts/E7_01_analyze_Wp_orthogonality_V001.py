#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E6 = (
    TAI / "E6_generalization_robustness"
)

E7 = (
    TAI / "E7_geometry_orthogonality"
)

CACHE = E7 / "cache" / "E7_01"
TABLES = E7 / "tables"
SUMMARY = E7 / "summary"

CACHE.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)


SEEDS = [42,43,44]


# ============================================================
# Exact selected Stage-1 checkpoints
# ============================================================

checkpoints = []


for seed in SEEDS:

    # Main production DistilBERT checkpoints
    checkpoints.append(
        {
            "backbone":
                "DISTILBERT",

            "model_name":
                "distilbert-base-uncased",

            "seed":
                seed,

            "checkpoint":
                (
                    ROOT
                    / "stage1_checkpoints"
                    / (
                        f"selected_persona_teacher_"
                        f"seed{seed}.pt"
                    )
                )
        }
    )


for backbone, model_name in [
    (
        "BERT",
        "bert-base-uncased",
    ),
    (
        "DEBERTA",
        "microsoft/deberta-base",
    ),
]:

    for seed in SEEDS:

        checkpoints.append(
            {
                "backbone":
                    backbone,

                "model_name":
                    model_name,

                "seed":
                    seed,

                "checkpoint":
                    (
                        E6
                        / "runs"
                        / (
                            f"RUN_E6_01_{backbone}_"
                            f"S{seed}_STAGE1_V001"
                        )
                        / "selected_persona_teacher.pt"
                    )
            }
        )


assert len(checkpoints) == 9


def load_checkpoint(path):

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def locate_wp(state_dict):

    # Production key should be persona_subspace.weight.
    preferred = [
        "persona_subspace.weight",
        "module.persona_subspace.weight",
    ]

    for key in preferred:

        if key in state_dict:

            W = state_dict[key]

            if tuple(W.shape) == (128, 768):

                return key, W

    # Conservative fallback:
    candidates = []

    for key, value in state_dict.items():

        if not torch.is_tensor(value):
            continue

        if tuple(value.shape) != (128, 768):
            continue

        if (
            "persona" in key.lower()
            and "subspace" in key.lower()
        ):

            candidates.append(
                (key, value)
            )

    if len(candidates) != 1:

        raise RuntimeError(
            "Could not uniquely identify Wp. "
            f"Candidates: {[x[0] for x in candidates]}"
        )

    return candidates[0]


rows = []


print("=" * 100)
print("E7_01 — PERSONA BASIS ORTHOGONALITY")
print("=" * 100)


for item in checkpoints:

    backbone = item[
        "backbone"
    ]

    seed = item[
        "seed"
    ]

    path = item[
        "checkpoint"
    ]

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    ckpt = load_checkpoint(
        path
    )

    if "model_state_dict" not in ckpt:

        raise RuntimeError(
            f"No model_state_dict: {path}"
        )

    key, W_t = locate_wp(
        ckpt[
            "model_state_dict"
        ]
    )

    W = (
        W_t
        .detach()
        .cpu()
        .double()
        .numpy()
    )

    assert W.shape == (128, 768)

    # ========================================================
    # Gram matrix
    # ========================================================

    G = W @ W.T

    I = np.eye(
        W.shape[0],
        dtype=np.float64,
    )

    error = (
        G - I
    )

    # ========================================================
    # Diagonal / off-diagonal
    # ========================================================

    diagonal = np.diag(
        G
    )

    offdiag_mask = ~np.eye(
        G.shape[0],
        dtype=bool,
    )

    offdiag = G[
        offdiag_mask
    ]

    fro_error = float(
        np.linalg.norm(
            error,
            ord="fro",
        )
    )

    normalized_fro = float(
        fro_error
        / np.sqrt(
            G.shape[0]
        )
    )

    max_diag_dev = float(
        np.max(
            np.abs(
                diagonal - 1.0
            )
        )
    )

    mean_abs_offdiag = float(
        np.mean(
            np.abs(
                offdiag
            )
        )
    )

    max_abs_offdiag = float(
        np.max(
            np.abs(
                offdiag
            )
        )
    )

    # ========================================================
    # Singular values of Wp
    # ========================================================

    singular_values = (
        np.linalg.svd(
            W,
            compute_uv=False,
        )
    )

    sigma_min = float(
        singular_values.min()
    )

    sigma_max = float(
        singular_values.max()
    )

    sigma_mean = float(
        singular_values.mean()
    )

    sigma_sd = float(
        singular_values.std(
            ddof=1
        )
    )

    condition_number = float(
        sigma_max
        / sigma_min
    )

    # ========================================================
    # Gram eigenvalues
    # ========================================================

    eigvals = (
        np.linalg.eigvalsh(
            G
        )
    )

    eig_min = float(
        eigvals.min()
    )

    eig_max = float(
        eigvals.max()
    )

    # ========================================================
    # Save numerical arrays
    # ========================================================

    out = (
        CACHE
        / backbone
        / f"seed{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        out / "Wp.npy",
        W,
    )

    np.save(
        out / "WpWpT.npy",
        G,
    )

    np.save(
        out / "WpWpT_minus_I.npy",
        error,
    )

    np.save(
        out / "singular_values.npy",
        singular_values,
    )

    np.save(
        out / "gram_eigenvalues.npy",
        eigvals,
    )

    # ========================================================
    # Metadata
    # ========================================================

    checkpoint_args = ckpt.get(
        "args",
        {}
    )

    recovered_model_name = None

    if isinstance(
        checkpoint_args,
        dict,
    ):

        recovered_model_name = (
            checkpoint_args.get(
                "model_name"
            )
        )

    else:

        recovered_model_name = getattr(
            checkpoint_args,
            "model_name",
            None,
        )

    if recovered_model_name is not None:

        assert (
            str(recovered_model_name)
            == item["model_name"]
        ), (
            backbone,
            recovered_model_name,
            item["model_name"],
        )

    row = {
        "backbone":
            backbone,

        "model_name":
            item[
                "model_name"
            ],

        "seed":
            seed,

        "checkpoint":
            str(path),

        "checkpoint_epoch":
            ckpt.get(
                "epoch"
            ),

        "Wp_state_key":
            key,

        "Wp_rows":
            int(W.shape[0]),

        "Wp_cols":
            int(W.shape[1]),

        "frobenius_error":
            fro_error,

        "normalized_frobenius_error":
            normalized_fro,

        "max_diagonal_deviation":
            max_diag_dev,

        "mean_absolute_offdiagonal":
            mean_abs_offdiag,

        "max_absolute_offdiagonal":
            max_abs_offdiag,

        "singular_value_min":
            sigma_min,

        "singular_value_max":
            sigma_max,

        "singular_value_mean":
            sigma_mean,

        "singular_value_sd":
            sigma_sd,

        "condition_number":
            condition_number,

        "gram_eigenvalue_min":
            eig_min,

        "gram_eigenvalue_max":
            eig_max,

        "hard_orthogonality_expected":
            True,

        "test_split_used":
            False,
    }

    rows.append(
        row
    )

    print()
    print(
        f"{backbone:10s} S{seed}"
    )

    print(
        f"  ||WpWpT-I||F       = "
        f"{fro_error:.10e}"
    )

    print(
        f"  normalized Fro     = "
        f"{normalized_fro:.10e}"
    )

    print(
        f"  max diag deviation = "
        f"{max_diag_dev:.10e}"
    )

    print(
        f"  mean |offdiag|     = "
        f"{mean_abs_offdiag:.10e}"
    )

    print(
        f"  max |offdiag|      = "
        f"{max_abs_offdiag:.10e}"
    )

    print(
        f"  singular range     = "
        f"[{sigma_min:.10f}, "
        f"{sigma_max:.10f}]"
    )

    print(
        f"  condition number   = "
        f"{condition_number:.10f}"
    )


# ============================================================
# Per-checkpoint table
# ============================================================

df = pd.DataFrame(
    rows
)

assert len(df) == 9


checkpoint_table = (
    TABLES
    / "E7_01_WP_ORTHOGONALITY_ALL9_V001.csv"
)

df.to_csv(
    checkpoint_table,
    index=False,
)


# ============================================================
# Three-seed backbone summary
# ============================================================

metric_cols = [
    "frobenius_error",
    "normalized_frobenius_error",
    "max_diagonal_deviation",
    "mean_absolute_offdiagonal",
    "max_absolute_offdiagonal",
    "singular_value_min",
    "singular_value_max",
    "singular_value_mean",
    "singular_value_sd",
    "condition_number",
    "gram_eigenvalue_min",
    "gram_eigenvalue_max",
]


summary_rows = []

for backbone, g in df.groupby(
    "backbone",
    sort=False,
):

    row = {
        "backbone":
            backbone,

        "seeds":
            len(g),
    }

    for col in metric_cols:

        row[
            f"{col}_mean"
        ] = float(
            g[col].mean()
        )

        row[
            f"{col}_sd"
        ] = float(
            g[col].std(
                ddof=1
            )
        )

    summary_rows.append(
        row
    )


summary_df = pd.DataFrame(
    summary_rows
)


backbone_table = (
    TABLES
    / "E7_01_WP_ORTHOGONALITY_BACKBONE_SUMMARY_V001.csv"
)

summary_df.to_csv(
    backbone_table,
    index=False,
)


# ============================================================
# Overall hard-orthogonality audit
# ============================================================

max_fro = float(
    df[
        "frobenius_error"
    ].max()
)

max_offdiag = float(
    df[
        "max_absolute_offdiagonal"
    ].max()
)

max_diag = float(
    df[
        "max_diagonal_deviation"
    ].max()
)

max_condition_deviation = float(
    np.max(
        np.abs(
            df[
                "condition_number"
            ].to_numpy()
            - 1.0
        )
    )
)


status = {
    "experiment":
        "E7",

    "subexperiment":
        "E7_01",

    "name":
        "persona_basis_orthogonality",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "checkpoints_analyzed":
        9,

    "backbones":
        [
            "DISTILBERT",
            "BERT",
            "DEBERTA",
        ],

    "seeds":
        SEEDS,

    "Wp_shape":
        [128,768],

    "gram_shape":
        [128,128],

    "quantity":
        "Wp @ Wp.T",

    "ideal":
        "I_128",

    "hard_orthogonal_retraction":
        True,

    "maximum_frobenius_error":
        max_fro,

    "maximum_absolute_offdiagonal":
        max_offdiag,

    "maximum_diagonal_deviation":
        max_diag,

    "maximum_condition_number_deviation_from_one":
        max_condition_deviation,

    "soft_basis_loss_claim":
        False,

    "test_split_used":
        False,

    "table_all9":
        str(
            checkpoint_table
        ),

    "table_backbone_summary":
        str(
            backbone_table
        ),
}

(
    SUMMARY
    / "E7_01_NUMERICAL_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console summary
# ============================================================

print()
print("=" * 120)
print("E7_01 — BACKBONE SUMMARY")
print("=" * 120)

show_cols = [
    "backbone",
    "frobenius_error_mean",
    "frobenius_error_sd",
    "max_absolute_offdiagonal_mean",
    "max_diagonal_deviation_mean",
    "singular_value_min_mean",
    "singular_value_max_mean",
    "condition_number_mean",
]

print(
    summary_df[
        show_cols
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.10e}",
    )
)

print()
print("=" * 120)
print("GLOBAL AUDIT")
print("=" * 120)

print(
    "Maximum Frobenius error            :",
    f"{max_fro:.10e}",
)

print(
    "Maximum absolute off-diagonal      :",
    f"{max_offdiag:.10e}",
)

print(
    "Maximum diagonal deviation         :",
    f"{max_diag:.10e}",
)

print(
    "Maximum condition deviation from 1 :",
    f"{max_condition_deviation:.10e}",
)

print("TEST USED                          : FALSE")
print("=" * 120)
