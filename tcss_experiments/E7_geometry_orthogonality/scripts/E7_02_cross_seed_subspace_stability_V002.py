#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E7 = (
    ROOT / "tai_experiments"
    / "E7_geometry_orthogonality"
)

CACHE01 = E7 / "cache" / "E7_01"
CACHE02 = E7 / "cache" / "E7_02"
TABLES = E7 / "tables"
SUMMARY = E7 / "summary"

for p in [
    CACHE02,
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

SEED_PAIRS = [
    (42,43),
    (42,44),
    (43,44),
]

K = 128
D = 768


def load_wp(
    backbone,
    seed,
):

    p = (
        CACHE01
        / backbone
        / f"seed{seed}"
        / "Wp.npy"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    W = np.load(p)

    if W.shape != (K,D):
        raise RuntimeError(
            f"{p}: unexpected shape {W.shape}"
        )

    return W.astype(
        np.float64,
        copy=False,
    )


def orthogonality_error(W):

    return float(
        np.linalg.norm(
            W @ W.T
            - np.eye(K),
            ord="fro",
        )
    )


def orthonormalize_row_basis(W):
    """
    Return an exactly orthonormal numerical basis for the
    SAME row subspace as W.

    W has shape (K, D). QR is applied to W.T:

        W.T = Q R

    Q has shape (D, K) with orthonormal columns.
    Therefore Q.T is a row-orthonormal basis spanning the
    same K-dimensional subspace.

    This removes only floating-point orthogonality residue;
    it does not alter the learned subspace.
    """

    Q, R = np.linalg.qr(
        W.T,
        mode="reduced",
    )

    if Q.shape != (D, K):
        raise RuntimeError(
            f"Unexpected QR shape: {Q.shape}"
        )

    # Full-rank audit.
    diag_r = np.abs(
        np.diag(R)
    )

    if float(
        diag_r.min()
    ) < 1e-10:

        raise RuntimeError(
            "Numerically rank-deficient persona basis."
        )

    W_ortho = Q.T

    error = orthogonality_error(
        W_ortho
    )

    if error > 1e-10:

        raise RuntimeError(
            "QR row basis is not sufficiently "
            f"orthonormal: {error}"
        )

    return (
        W_ortho,
        error,
        float(diag_r.min()),
    )


rows = []


print("=" * 108)
print("E7_02 — CROSS-SEED PERSONA-SUBSPACE STABILITY")
print("=" * 108)


for backbone in BACKBONES:

    for seed_a, seed_b in SEED_PAIRS:

        Wa = load_wp(
            backbone,
            seed_a,
        )

        Wb = load_wp(
            backbone,
            seed_b,
        )

        # ----------------------------------------------------
        # Verify inputs remain orthonormal.
        # ----------------------------------------------------

        err_a = orthogonality_error(
            Wa
        )

        err_b = orthogonality_error(
            Wb
        )

        if err_a > 1e-4 or err_b > 1e-4:
            raise RuntimeError(
                f"Unexpected Wp orthogonality error: "
                f"{backbone} {seed_a}/{seed_b}"
            )

        # ----------------------------------------------------
        # Numerically orthonormalize each learned row basis.
        #
        # This preserves the exact learned row subspace while
        # removing the ~1e-6 floating-point residue measured
        # in E7_01.
        # ----------------------------------------------------

        Wa_o, ortho_err_a, rank_diag_a = (
            orthonormalize_row_basis(
                Wa
            )
        )

        Wb_o, ortho_err_b, rank_diag_b = (
            orthonormalize_row_basis(
                Wb
            )
        )

        # ----------------------------------------------------
        # Principal angles
        #
        # For exactly row-orthonormal bases:
        #
        # singular values of Wa_o @ Wb_o.T = cos(theta_i)
        # ----------------------------------------------------

        cross = (
            Wa_o @ Wb_o.T
        )

        singular_values = np.linalg.svd(
            cross,
            compute_uv=False,
        )

        # Numerical clipping is essential before arccos.
        cosines = np.clip(
            singular_values,
            0.0,
            1.0,
        )

        angles_rad = np.arccos(
            cosines
        )

        angles_deg = np.degrees(
            angles_rad
        )

        # ----------------------------------------------------
        # Basis-invariant subspace affinity
        # ----------------------------------------------------

        affinity = float(
            np.mean(
                cosines ** 2
            )
        )

        mean_cosine = float(
            np.mean(
                cosines
            )
        )

        # ----------------------------------------------------
        # Projection matrices
        #
        # Pa = Wa.T @ Wa
        # Pb = Wb.T @ Wb
        #
        # For equal-dimensional orthonormal subspaces:
        #
        # ||Pa-Pb||_F^2
        # = 2 * sum sin^2(theta_i)
        # ----------------------------------------------------

        Pa = (
            Wa_o.T @ Wa_o
        )

        Pb = (
            Wb_o.T @ Wb_o
        )

        projection_fro = float(
            np.linalg.norm(
                Pa - Pb,
                ord="fro",
            )
        )

        # Maximum possible projection Frobenius
        # distance for two orthogonal k-dimensional
        # subspaces is sqrt(2k).
        normalized_projection = float(
            projection_fro
            / np.sqrt(
                2.0 * K
            )
        )

        sin_sq = (
            np.sin(
                angles_rad
            ) ** 2
        )

        chordal_distance = float(
            np.sqrt(
                np.sum(
                    sin_sq
                )
            )
        )

        normalized_chordal = float(
            chordal_distance
            / np.sqrt(K)
        )

        # ----------------------------------------------------
        # Algebraic consistency check
        # ----------------------------------------------------

        projection_from_angles = float(
            np.sqrt(
                2.0
                * np.sum(
                    sin_sq
                )
            )
        )

        identity_error = abs(
            projection_fro
            - projection_from_angles
        )

        if identity_error > 1e-10:

            raise RuntimeError(
                "Projection/principal-angle identity "
                f"failed after exact numerical "
                f"orthonormalization: {identity_error}"
            )

        # ----------------------------------------------------
        # Save pair arrays
        # ----------------------------------------------------

        out = (
            CACHE02
            / backbone
            / f"S{seed_a}_S{seed_b}"
        )

        out.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            out
            / "Wp_seed_a_orthonormalized.npy",
            Wa_o,
        )

        np.save(
            out
            / "Wp_seed_b_orthonormalized.npy",
            Wb_o,
        )

        np.save(
            out
            / "cross_basis_matrix.npy",
            cross,
        )

        np.save(
            out
            / "principal_cosines.npy",
            cosines,
        )

        np.save(
            out
            / "principal_angles_deg.npy",
            angles_deg,
        )

        row = {
            "backbone":
                backbone,

            "seed_a":
                seed_a,

            "seed_b":
                seed_b,

            "mean_principal_angle_deg":
                float(
                    angles_deg.mean()
                ),

            "median_principal_angle_deg":
                float(
                    np.median(
                        angles_deg
                    )
                ),

            "min_principal_angle_deg":
                float(
                    angles_deg.min()
                ),

            "max_principal_angle_deg":
                float(
                    angles_deg.max()
                ),

            "principal_angle_sd_deg":
                float(
                    angles_deg.std(
                        ddof=1
                    )
                ),

            "mean_principal_cosine":
                mean_cosine,

            "subspace_affinity_mean_cos2":
                affinity,

            "projection_frobenius_distance":
                projection_fro,

            "normalized_projection_distance":
                normalized_projection,

            "chordal_distance":
                chordal_distance,

            "normalized_chordal_distance":
                normalized_chordal,

            "original_orthogonality_error_seed_a":
                err_a,

            "original_orthogonality_error_seed_b":
                err_b,

            "orthonormalized_error_seed_a":
                ortho_err_a,

            "orthonormalized_error_seed_b":
                ortho_err_b,

            "qr_min_abs_diag_seed_a":
                rank_diag_a,

            "qr_min_abs_diag_seed_b":
                rank_diag_b,

            "projection_angle_identity_error":
                identity_error,

            "test_split_used":
                False,
        }

        rows.append(row)

        print()
        print(
            f"{backbone:10s} "
            f"S{seed_a} vs S{seed_b}"
        )

        print(
            "  mean angle          : "
            f"{row['mean_principal_angle_deg']:.4f} deg"
        )

        print(
            "  median angle        : "
            f"{row['median_principal_angle_deg']:.4f} deg"
        )

        print(
            "  angle range         : "
            f"[{row['min_principal_angle_deg']:.4f}, "
            f"{row['max_principal_angle_deg']:.4f}] deg"
        )

        print(
            "  subspace affinity   : "
            f"{affinity:.6f}"
        )

        print(
            "  normalized P dist   : "
            f"{normalized_projection:.6f}"
        )


# ============================================================
# Pairwise table
# ============================================================

df = pd.DataFrame(
    rows
)

assert len(df) == 9

pair_path = (
    TABLES
    / "E7_02_CROSS_SEED_SUBSPACE_ALL9_V002.csv"
)

df.to_csv(
    pair_path,
    index=False,
)


# ============================================================
# Backbone summary
# ============================================================

metrics = [
    "mean_principal_angle_deg",
    "median_principal_angle_deg",
    "max_principal_angle_deg",
    "subspace_affinity_mean_cos2",
    "projection_frobenius_distance",
    "normalized_projection_distance",
    "chordal_distance",
    "normalized_chordal_distance",
]


summary_rows = []

for backbone, g in df.groupby(
    "backbone",
    sort=False,
):

    r = {
        "backbone":
            backbone,

        "seed_pairs":
            len(g),
    }

    for col in metrics:

        r[
            f"{col}_mean"
        ] = float(
            g[col].mean()
        )

        r[
            f"{col}_sd"
        ] = float(
            g[col].std(
                ddof=1
            )
        )

        r[
            f"{col}_min"
        ] = float(
            g[col].min()
        )

        r[
            f"{col}_max"
        ] = float(
            g[col].max()
        )

    summary_rows.append(r)


summary_df = pd.DataFrame(
    summary_rows
)

backbone_path = (
    TABLES
    / "E7_02_CROSS_SEED_SUBSPACE_BACKBONE_SUMMARY_V002.csv"
)

summary_df.to_csv(
    backbone_path,
    index=False,
)


# ============================================================
# Descriptive random-subspace reference
#
# For two independently oriented k-dimensional
# subspaces in d dimensions:
#
# E[ mean(cos^2 theta) ] = k / d
#
# Here: 128 / 768 = 1/6.
#
# This is a theoretical descriptive reference only,
# not a statistical test.
# ============================================================

random_affinity_reference = float(
    K / D
)


status = {
    "experiment":
        "E7",

    "subexperiment":
        "E7_02",

    "name":
        "cross_seed_persona_subspace_stability",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "backbones":
        BACKBONES,

    "seed_pairs":
        [
            list(x)
            for x in SEED_PAIRS
        ],

    "comparisons":
        9,

    "subspace_dimension":
        K,

    "ambient_dimension":
        D,

    "random_orientation_affinity_reference":
        random_affinity_reference,

    "random_reference_used_as_statistical_test":
        False,

    "cross_backbone_direct_angles":
        False,

    "principal_angle_basis_preprocessing":
        "QR orthonormalization of Wp.T; preserves the "
        "learned row subspace and removes only numerical "
        "orthogonality residue.",

    "learned_subspace_modified":
        False,

    "V001_failure":
        "Projection/principal-angle consistency tolerance "
        "was tighter than the approximately 1e-6 raw "
        "orthogonality residue in saved Wp checkpoints.",

    "V001_scientific_effect":
        "NONE",

    "test_split_used":
        False,

    "pair_table":
        str(pair_path),

    "backbone_summary":
        str(backbone_path),
}

(
    SUMMARY
    / "E7_02_NUMERICAL_STATUS_V002.json"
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
print("E7_02 — BACKBONE SUMMARY")
print("=" * 120)

show_cols = [
    "backbone",
    "mean_principal_angle_deg_mean",
    "mean_principal_angle_deg_sd",
    "max_principal_angle_deg_mean",
    "subspace_affinity_mean_cos2_mean",
    "subspace_affinity_mean_cos2_sd",
    "normalized_projection_distance_mean",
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
print("=" * 120)
print("REFERENCE / AUDIT")
print("=" * 120)

print(
    "Random-orientation affinity reference k/d :",
    f"{random_affinity_reference:.6f}",
)

print(
    "Direct cross-backbone angle comparison    : FALSE"
)

print(
    "Statistical test using random reference    : FALSE"
)

print(
    "Test split used                            : FALSE"
)

print("=" * 120)
