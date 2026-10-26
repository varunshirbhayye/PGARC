#!/usr/bin/env python3

from pathlib import Path
import shlex
import json
import gc

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"

E6 = TAI / "E6_generalization_robustness"

E7 = TAI / "E7_geometry_orthogonality"

CACHE_OUT = E7 / "cache" / "E7_03"
TABLES = E7 / "tables"
SUMMARY = E7 / "summary"

for p in [
    CACHE_OUT,
    TABLES,
    SUMMARY,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


BACKBONES = [
    "DISTILBERT",
    "BERT",
    "DEBERTA",
]

SEEDS = [
    42,
    43,
    44,
]

ZC_REPS = [
    "ZC_CONTENT_ONLY",
    "ZC_GATE",
    "ZC_FINAL_ADVV2",
]

N_VAL = 10000
DIM = 128

CCA_RIDGE = 1e-4
HSIC_N = 2000


# ============================================================
# Resolve exact E1 / E6_01 cache directories
# ============================================================

def parse_shell_command(text):

    tokens = shlex.split(
        text.strip()
    )

    while tokens and "=" in tokens[0]:

        key = tokens[0].split(
            "=",
            1,
        )[0]

        valid = (
            bool(key)
            and not key[0].isdigit()
            and all(
                c.isalnum()
                or c == "_"
                for c in key
            )
        )

        if not valid:
            break

        tokens = tokens[1:]

    if not tokens:
        raise RuntimeError(
            "No executable after environment parsing."
        )

    return tokens


def option_value(
    cmd,
    option,
):

    if option not in cmd:
        raise RuntimeError(
            f"Missing option: {option}"
        )

    i = cmd.index(option)

    if i + 1 >= len(cmd):
        raise RuntimeError(
            f"No value after: {option}"
        )

    return cmd[i + 1]


def resolve_cache(
    backbone,
    seed,
):

    if backbone == "DISTILBERT":

        p = (
            E1
            / "cache"
            / f"seed{seed}"
        )

        if not p.exists():
            raise FileNotFoundError(p)

        return p

    command_file = (
        E6
        / "runs"
        / (
            f"RUN_E6_01_{backbone}_"
            f"S{seed}_REPCACHE_V001"
        )
        / "command.txt"
    )

    if not command_file.exists():
        raise FileNotFoundError(
            command_file
        )

    cmd = parse_shell_command(
        command_file.read_text()
    )

    cache_dir = Path(
        option_value(
            cmd,
            "--cache-dir",
        )
    )

    if not cache_dir.exists():
        raise FileNotFoundError(
            cache_dir
        )

    return cache_dir


# ============================================================
# Load cached validation representation
# ============================================================

def load_rep(
    cache,
    representation,
):

    p = (
        cache
        / f"{representation}_val.npy"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    X = np.load(
        p,
        mmap_mode="r",
    )

    if X.shape != (
        N_VAL,
        DIM,
    ):
        raise RuntimeError(
            f"{p}: unexpected shape {X.shape}"
        )

    if not np.isfinite(X).all():
        raise RuntimeError(
            f"{p}: non-finite values"
        )

    return np.asarray(
        X,
        dtype=np.float64,
    )


# ============================================================
# Standardization
# ============================================================

def standardize(X):

    Xc = (
        X
        - X.mean(
            axis=0,
            keepdims=True,
        )
    )

    sd = Xc.std(
        axis=0,
        ddof=1,
        keepdims=True,
    )

    if np.any(sd < 1e-12):
        raise RuntimeError(
            "Near-zero variance latent dimension."
        )

    return Xc / sd


# ============================================================
# Coordinate-wise standardized cross correlation
# ============================================================

def correlation_metrics(
    X,
    Y,
):

    Xz = standardize(X)
    Yz = standardize(Y)

    n = len(Xz)

    R = (
        Xz.T @ Yz
    ) / (
        n - 1
    )

    A = np.abs(R)

    return {
        "corr_rms":
            float(
                np.sqrt(
                    np.mean(
                        R ** 2
                    )
                )
            ),

        "corr_mean_abs":
            float(
                A.mean()
            ),

        "corr_max_abs":
            float(
                A.max()
            ),
    }


# ============================================================
# Linear CKA
# ============================================================

def linear_cka(
    X,
    Y,
):

    Xc = (
        X
        - X.mean(
            axis=0,
            keepdims=True,
        )
    )

    Yc = (
        Y
        - Y.mean(
            axis=0,
            keepdims=True,
        )
    )

    XY = (
        Xc.T @ Yc
    )

    XX = (
        Xc.T @ Xc
    )

    YY = (
        Yc.T @ Yc
    )

    numerator = float(
        np.sum(
            XY ** 2
        )
    )

    denominator = float(
        np.sqrt(
            np.sum(
                XX ** 2
            )
            *
            np.sum(
                YY ** 2
            )
        )
    )

    if denominator <= 0:
        raise RuntimeError(
            "Invalid CKA denominator."
        )

    return numerator / denominator


# ============================================================
# Regularized CCA
# ============================================================

def inverse_sqrt_psd(A):

    vals, vecs = np.linalg.eigh(A)

    vals = np.maximum(
        vals,
        1e-12,
    )

    return (
        vecs
        @ np.diag(
            1.0
            / np.sqrt(vals)
        )
        @ vecs.T
    )


def canonical_correlations(
    X,
    Y,
):

    Xz = standardize(X)
    Yz = standardize(Y)

    n = len(Xz)

    Sxx = (
        Xz.T @ Xz
    ) / (
        n - 1
    )

    Syy = (
        Yz.T @ Yz
    ) / (
        n - 1
    )

    Sxy = (
        Xz.T @ Yz
    ) / (
        n - 1
    )

    Sxx += (
        CCA_RIDGE
        * np.eye(DIM)
    )

    Syy += (
        CCA_RIDGE
        * np.eye(DIM)
    )

    Wx = inverse_sqrt_psd(
        Sxx
    )

    Wy = inverse_sqrt_psd(
        Syy
    )

    T = (
        Wx
        @ Sxy
        @ Wy
    )

    rho = np.linalg.svd(
        T,
        compute_uv=False,
    )

    return np.clip(
        rho,
        0.0,
        1.0,
    )


# ============================================================
# RBF HSIC
# ============================================================

def pairwise_sqdist(X):

    norm = np.sum(
        X * X,
        axis=1,
        keepdims=True,
    )

    D = (
        norm
        + norm.T
        - 2.0
        * (
            X @ X.T
        )
    )

    np.maximum(
        D,
        0.0,
        out=D,
    )

    return D


def centered_rbf_kernel(X):

    X = standardize(X)

    D = pairwise_sqdist(X)

    iu = np.triu_indices(
        len(X),
        k=1,
    )

    values = D[iu]

    values = values[
        values > 0
    ]

    if values.size == 0:
        raise RuntimeError(
            "No positive distances for RBF bandwidth."
        )

    median_sqdist = float(
        np.median(values)
    )

    if median_sqdist <= 0:
        raise RuntimeError(
            "Invalid median bandwidth."
        )

    K = np.exp(
        -D
        / (
            2.0
            * median_sqdist
        )
    )

    del D
    del values

    row_mean = K.mean(
        axis=1,
        keepdims=True,
    )

    col_mean = K.mean(
        axis=0,
        keepdims=True,
    )

    grand_mean = float(
        K.mean()
    )

    Kc = (
        K
        - row_mean
        - col_mean
        + grand_mean
    )

    return (
        Kc,
        median_sqdist,
    )


def rbf_hsic_metrics(
    X,
    Y,
):

    Kc, bw_x = centered_rbf_kernel(X)
    Lc, bw_y = centered_rbf_kernel(Y)

    n = len(X)

    inner = float(
        np.sum(
            Kc * Lc
        )
    )

    biased_hsic = (
        inner
        / (
            (n - 1) ** 2
        )
    )

    denom = float(
        np.sqrt(
            np.sum(
                Kc * Kc
            )
            *
            np.sum(
                Lc * Lc
            )
        )
    )

    if denom <= 0:
        raise RuntimeError(
            "Invalid normalized HSIC denominator."
        )

    normalized_hsic = (
        inner
        / denom
    )

    del Kc
    del Lc

    gc.collect()

    return {
        "rbf_hsic_biased":
            biased_hsic,

        "rbf_hsic_normalized":
            normalized_hsic,

        "rbf_bandwidth_sq_zp":
            bw_x,

        "rbf_bandwidth_sq_zc":
            bw_y,
    }


# ============================================================
# Cross-backbone cache identity audit
# ============================================================

for seed in SEEDS:

    distil_cache = resolve_cache(
        "DISTILBERT",
        seed,
    )

    reference_indices = np.load(
        distil_cache
        / "val_indices.npy"
    )

    reference_persona = np.load(
        distil_cache
        / "val_persona_labels.npy"
    )

    reference_content = np.load(
        distil_cache
        / "val_content_labels.npy"
    )

    for backbone in [
        "BERT",
        "DEBERTA",
    ]:

        cache = resolve_cache(
            backbone,
            seed,
        )

        assert np.array_equal(
            np.load(
                cache
                / "val_indices.npy"
            ),
            reference_indices,
        )

        assert np.array_equal(
            np.load(
                cache
                / "val_persona_labels.npy"
            ),
            reference_persona,
        )

        assert np.array_equal(
            np.load(
                cache
                / "val_content_labels.npy"
            ),
            reference_content,
        )


print("=" * 110)
print("E7_03 — ZP / ZC DEPENDENCE ANALYSIS")
print("=" * 110)
print("CACHE IDENTITY ACROSS BACKBONES : PASS")
print("VAL SAMPLES PER SEED            : 10000")
print("RBF-HSIC SUBSET                 : 2000")
print("TEST USED                       : FALSE")


# ============================================================
# Fixed deterministic HSIC validation subsets
# ============================================================

hsic_indices = {}

for seed in SEEDS:

    rng = np.random.default_rng(
        700000 + seed
    )

    idx = rng.choice(
        N_VAL,
        size=HSIC_N,
        replace=False,
    )

    idx.sort()

    hsic_indices[
        seed
    ] = idx

    out = (
        CACHE_OUT
        / f"seed{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        out
        / "hsic_val_positions.npy",
        idx,
    )


# ============================================================
# Main 3 backbone x 3 seed x 3 zc-stage analysis
# ============================================================

rows = []


for backbone in BACKBONES:

    for seed in SEEDS:

        cache = resolve_cache(
            backbone,
            seed,
        )

        zp = load_rep(
            cache,
            "ZP_STAGE1",
        )

        subset = hsic_indices[
            seed
        ]

        zp_hsic = zp[
            subset
        ]

        for zc_name in ZC_REPS:

            zc = load_rep(
                cache,
                zc_name,
            )

            corr = correlation_metrics(
                zp,
                zc,
            )

            cka = linear_cka(
                zp,
                zc,
            )

            rho = canonical_correlations(
                zp,
                zc,
            )

            hsic = rbf_hsic_metrics(
                zp_hsic,
                zc[
                    subset
                ],
            )

            row = {
                "backbone":
                    backbone,

                "seed":
                    seed,

                "zc_representation":
                    zc_name,

                **corr,

                "linear_cka":
                    float(cka),

                "cca_top1":
                    float(
                        rho[0]
                    ),

                "cca_top10_mean":
                    float(
                        rho[:10].mean()
                    ),

                "cca_all_mean":
                    float(
                        rho.mean()
                    ),

                "cca_median":
                    float(
                        np.median(rho)
                    ),

                **hsic,

                "validation_samples":
                    N_VAL,

                "hsic_samples":
                    HSIC_N,

                "test_split_used":
                    False,
            }

            rows.append(row)

            print()
            print(
                f"{backbone:10s} "
                f"S{seed} "
                f"{zc_name}"
            )

            print(
                "  corr RMS          : "
                f"{row['corr_rms']:.6f}"
            )

            print(
                "  linear CKA        : "
                f"{row['linear_cka']:.6f}"
            )

            print(
                "  CCA top1          : "
                f"{row['cca_top1']:.6f}"
            )

            print(
                "  CCA top10 mean    : "
                f"{row['cca_top10_mean']:.6f}"
            )

            print(
                "  CCA all mean      : "
                f"{row['cca_all_mean']:.6f}"
            )

            print(
                "  normalized HSIC   : "
                f"{row['rbf_hsic_normalized']:.6f}"
            )

            del zc
            gc.collect()

        del zp
        del zp_hsic
        gc.collect()


# ============================================================
# Save 27-condition table
# ============================================================

df = pd.DataFrame(rows)

assert len(df) == 27

all_path = (
    TABLES
    / "E7_03_ZP_ZC_DEPENDENCE_ALL27_V001.csv"
)

df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# 3-seed backbone/stage summary
# ============================================================

metric_cols = [
    "corr_rms",
    "corr_mean_abs",
    "corr_max_abs",
    "linear_cka",
    "cca_top1",
    "cca_top10_mean",
    "cca_all_mean",
    "cca_median",
    "rbf_hsic_biased",
    "rbf_hsic_normalized",
]

summary_rows = []

for (
    backbone,
    rep,
), g in df.groupby(
    [
        "backbone",
        "zc_representation",
    ],
    sort=False,
):

    assert len(g) == 3

    r = {
        "backbone":
            backbone,

        "zc_representation":
            rep,

        "seeds":
            3,
    }

    for metric in metric_cols:

        r[
            f"{metric}_mean"
        ] = float(
            g[
                metric
            ].mean()
        )

        r[
            f"{metric}_sd"
        ] = float(
            g[
                metric
            ].std(
                ddof=1
            )
        )

    summary_rows.append(r)


summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    TABLES
    / "E7_03_ZP_ZC_DEPENDENCE_BACKBONE_SUMMARY_V001.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Final Adv-v2 versus content-only dependence
# ============================================================

delta_metrics = [
    "corr_rms",
    "linear_cka",
    "cca_top1",
    "cca_top10_mean",
    "cca_all_mean",
    "rbf_hsic_normalized",
]

delta_rows = []

for backbone in BACKBONES:

    base = summary_df[
        (
            summary_df[
                "backbone"
            ]
            == backbone
        )
        &
        (
            summary_df[
                "zc_representation"
            ]
            == "ZC_CONTENT_ONLY"
        )
    ].iloc[0]

    final = summary_df[
        (
            summary_df[
                "backbone"
            ]
            == backbone
        )
        &
        (
            summary_df[
                "zc_representation"
            ]
            == "ZC_FINAL_ADVV2"
        )
    ].iloc[0]

    r = {
        "backbone":
            backbone,
    }

    for metric in delta_metrics:

        b = float(
            base[
                f"{metric}_mean"
            ]
        )

        f = float(
            final[
                f"{metric}_mean"
            ]
        )

        r[
            f"{metric}_content_only"
        ] = b

        r[
            f"{metric}_final"
        ] = f

        r[
            f"{metric}_delta_final_minus_content"
        ] = (
            f - b
        )

        r[
            f"{metric}_relative_change"
        ] = (
            (f - b) / b
            if abs(b) > 1e-12
            else np.nan
        )

    delta_rows.append(r)


delta_df = pd.DataFrame(
    delta_rows
)

delta_path = (
    TABLES
    / "E7_03_FINAL_VS_CONTENT_DEPENDENCE_CHANGE_V001.csv"
)

delta_df.to_csv(
    delta_path,
    index=False,
)


# ============================================================
# Status
# ============================================================

status = {
    "experiment":
        "E7",

    "subexperiment":
        "E7_03",

    "name":
        "zp_zc_dependence",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "backbones":
        BACKBONES,

    "seeds":
        SEEDS,

    "conditions":
        27,

    "validation_samples_per_seed":
        N_VAL,

    "hsic_samples_per_seed":
        HSIC_N,

    "cca_ridge":
        CCA_RIDGE,

    "cache_identity_verified":
        True,

    "model_forward_passes":
        0,

    "model_retrained":
        False,

    "orthogonality_claim":
        False,

    "independence_claim":
        False,

    "p_values":
        False,

    "test_split_used":
        False,

    "all27_table":
        str(all_path),

    "summary_table":
        str(summary_path),

    "final_vs_content_table":
        str(delta_path),
}

(
    SUMMARY
    / "E7_03_NUMERICAL_STATUS_V001.json"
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
print("=" * 125)
print("E7_03 — BACKBONE / REPRESENTATION SUMMARY")
print("=" * 125)

show_cols = [
    "backbone",
    "zc_representation",
    "corr_rms_mean",
    "linear_cka_mean",
    "cca_top1_mean",
    "cca_top10_mean_mean",
    "cca_all_mean_mean",
    "rbf_hsic_normalized_mean",
]

print(
    summary_df[
        show_cols
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("=" * 125)
print("E7_03 — FINAL ADVV2 CHANGE VS CONTENT-ONLY")
print("=" * 125)

show_delta = delta_df[
    [
        "backbone",
        "corr_rms_delta_final_minus_content",
        "linear_cka_delta_final_minus_content",
        "cca_top1_delta_final_minus_content",
        "cca_top10_mean_delta_final_minus_content",
        "cca_all_mean_delta_final_minus_content",
        "rbf_hsic_normalized_delta_final_minus_content",
    ]
]

print(
    show_delta.to_string(
        index=False,
        float_format=lambda x: f"{x:+.6f}",
    )
)

print()
print("=" * 125)
print("AUDIT")
print("=" * 125)
print("CONDITIONS               : 27 / 27")
print("CACHE IDENTITY           : PASS")
print("MODEL FORWARD PASSES     : 0")
print("MODEL RETRAINED          : FALSE")
print("ORTHOGONALITY CLAIM      : FALSE")
print("INDEPENDENCE CLAIM       : FALSE")
print("P-VALUES                 : FALSE")
print("TEST USED                : FALSE")
print("=" * 125)
