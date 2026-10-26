#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E7 = (
    ROOT
    / "tai_experiments"
    / "E7_geometry_orthogonality"
)

TABLES = E7 / "tables"
FIGURES = E7 / "figures"
SUMMARY = E7 / "summary"

FIGURES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Inputs
# ============================================================

subspace_path = (
    TABLES
    / "E7_02_CROSS_SEED_SUBSPACE_ALL9_V002.csv"
)

dependence_path = (
    TABLES
    / "E7_03_ZP_ZC_DEPENDENCE_BACKBONE_SUMMARY_V001.csv"
)

if not subspace_path.exists():
    raise FileNotFoundError(
        subspace_path
    )

if not dependence_path.exists():
    raise FileNotFoundError(
        dependence_path
    )


subspace = pd.read_csv(
    subspace_path
)

dependence = pd.read_csv(
    dependence_path
)


BACKBONES = [
    "DISTILBERT",
    "BERT",
    "DEBERTA",
]

DISPLAY = {
    "DISTILBERT":
        "DistilBERT",

    "BERT":
        "BERT",

    "DEBERTA":
        "DeBERTa",
}

STAGES = [
    "ZC_CONTENT_ONLY",
    "ZC_GATE",
    "ZC_FINAL_ADVV2",
]

STAGE_DISPLAY = [
    "Content-only",
    "Gate",
    "Final Adv-v2",
]


# ============================================================
# Figure 1
# Cross-seed persona-subspace affinity
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.8, 5.0)
)

positions = np.arange(
    len(BACKBONES)
)

means = []
sds = []

for backbone in BACKBONES:

    g = subspace[
        subspace[
            "backbone"
        ]
        == backbone
    ]

    means.append(
        g[
            "subspace_affinity_mean_cos2"
        ].mean()
    )

    sds.append(
        g[
            "subspace_affinity_mean_cos2"
        ].std(
            ddof=1
        )
    )


ax.bar(
    positions,
    means,
    yerr=sds,
    capsize=5,
)

ax.axhline(
    128 / 768,
    linestyle="--",
    linewidth=1.2,
    label="Random-orientation reference (128/768)",
)

ax.set_xticks(
    positions,
    [
        DISPLAY[x]
        for x in BACKBONES
    ],
)

ax.set_ylabel(
    "Subspace affinity"
)

ax.set_ylim(
    0,
    0.45,
)

ax.set_title(
    "Cross-seed persona-subspace affinity"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES
    / "E7_04_CROSS_SEED_SUBSPACE_AFFINITY_V001.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 2
# Principal-angle summary
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.8, 5.0)
)

means = []
sds = []

for backbone in BACKBONES:

    g = subspace[
        subspace[
            "backbone"
        ]
        == backbone
    ]

    means.append(
        g[
            "mean_principal_angle_deg"
        ].mean()
    )

    sds.append(
        g[
            "mean_principal_angle_deg"
        ].std(
            ddof=1
        )
    )


ax.bar(
    positions,
    means,
    yerr=sds,
    capsize=5,
)

ax.set_xticks(
    positions,
    [
        DISPLAY[x]
        for x in BACKBONES
    ],
)

ax.set_ylabel(
    "Mean principal angle (degrees)"
)

ax.set_title(
    "Cross-seed persona-subspace orientation"
)

ax.set_ylim(
    0,
    65,
)

fig.tight_layout()

fig.savefig(
    FIGURES
    / "E7_04_MEAN_PRINCIPAL_ANGLE_V001.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Helper for dependence trajectory
# ============================================================

def get_metric(
    backbone,
    metric,
):

    values = []

    for stage in STAGES:

        row = dependence[
            (
                dependence[
                    "backbone"
                ]
                == backbone
            )
            &
            (
                dependence[
                    "zc_representation"
                ]
                == stage
            )
        ]

        if len(row) != 1:

            raise RuntimeError(
                f"{backbone} {stage}: "
                f"expected one row, got {len(row)}"
            )

        values.append(
            float(
                row.iloc[0][
                    metric
                ]
            )
        )

    return values


# ============================================================
# Figure 3
# Dependence trajectory:
# Corr RMS, Linear CKA, normalized HSIC
#
# Separate plots stacked vertically.
# ============================================================

metrics = [
    (
        "corr_rms_mean",
        "RMS cross-correlation",
    ),
    (
        "linear_cka_mean",
        "Linear CKA",
    ),
    (
        "rbf_hsic_normalized_mean",
        "Normalized RBF-HSIC",
    ),
]


for metric, ylabel in metrics:

    fig, ax = plt.subplots(
        figsize=(7.8, 5.0)
    )

    x = np.arange(
        len(STAGES)
    )

    for backbone in BACKBONES:

        y = get_metric(
            backbone,
            metric,
        )

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            label=DISPLAY[
                backbone
            ],
        )

    ax.set_xticks(
        x,
        STAGE_DISPLAY,
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_xlabel(
        "Representation stage"
    )

    ax.set_title(
        f"{ylabel}: persona-content dependence"
    )

    ax.legend()

    fig.tight_layout()

    safe_name = (
        metric
        .replace(
            "_mean",
            ""
        )
        .upper()
    )

    fig.savefig(
        FIGURES
        / (
            f"E7_04_DEPENDENCE_"
            f"{safe_name}_V001.png"
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Figure 4
# CCA top-1
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.8, 5.0)
)

x = np.arange(
    len(STAGES)
)

for backbone in BACKBONES:

    y = get_metric(
        backbone,
        "cca_top1_mean",
    )

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=DISPLAY[
            backbone
        ],
    )

ax.set_xticks(
    x,
    STAGE_DISPLAY,
)

ax.set_ylabel(
    "Top canonical correlation"
)

ax.set_xlabel(
    "Representation stage"
)

ax.set_ylim(
    0.75,
    1.0,
)

ax.set_title(
    "Strongest remaining persona-content association"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES
    / "E7_04_CCA_TOP1_TRAJECTORY_V001.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 5
# CCA top-10 mean
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.8, 5.0)
)

for backbone in BACKBONES:

    y = get_metric(
        backbone,
        "cca_top10_mean_mean",
    )

    ax.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=DISPLAY[
            backbone
        ],
    )

ax.set_xticks(
    x,
    STAGE_DISPLAY,
)

ax.set_ylabel(
    "Mean top-10 canonical correlation"
)

ax.set_xlabel(
    "Representation stage"
)

ax.set_title(
    "Leading canonical dependence directions"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES
    / "E7_04_CCA_TOP10_TRAJECTORY_V001.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Synthesis table
# ============================================================

rows = []


for backbone in BACKBONES:

    sg = subspace[
        subspace[
            "backbone"
        ]
        == backbone
    ]

    content = dependence[
        (
            dependence[
                "backbone"
            ]
            == backbone
        )
        &
        (
            dependence[
                "zc_representation"
            ]
            == "ZC_CONTENT_ONLY"
        )
    ].iloc[0]

    final = dependence[
        (
            dependence[
                "backbone"
            ]
            == backbone
        )
        &
        (
            dependence[
                "zc_representation"
            ]
            == "ZC_FINAL_ADVV2"
        )
    ].iloc[0]

    cka_change_pct = (
        (
            final[
                "linear_cka_mean"
            ]
            - content[
                "linear_cka_mean"
            ]
        )
        / content[
            "linear_cka_mean"
        ]
        * 100.0
    )

    hsic_change_pct = (
        (
            final[
                "rbf_hsic_normalized_mean"
            ]
            - content[
                "rbf_hsic_normalized_mean"
            ]
        )
        / content[
            "rbf_hsic_normalized_mean"
        ]
        * 100.0
    )

    corr_change_pct = (
        (
            final[
                "corr_rms_mean"
            ]
            - content[
                "corr_rms_mean"
            ]
        )
        / content[
            "corr_rms_mean"
        ]
        * 100.0
    )

    rows.append(
        {
            "backbone":
                backbone,

            "cross_seed_affinity":
                float(
                    sg[
                        "subspace_affinity_mean_cos2"
                    ].mean()
                ),

            "mean_principal_angle_deg":
                float(
                    sg[
                        "mean_principal_angle_deg"
                    ].mean()
                ),

            "corr_rms_content":
                float(
                    content[
                        "corr_rms_mean"
                    ]
                ),

            "corr_rms_final":
                float(
                    final[
                        "corr_rms_mean"
                    ]
                ),

            "corr_rms_relative_change_percent":
                float(
                    corr_change_pct
                ),

            "linear_cka_content":
                float(
                    content[
                        "linear_cka_mean"
                    ]
                ),

            "linear_cka_final":
                float(
                    final[
                        "linear_cka_mean"
                    ]
                ),

            "linear_cka_relative_change_percent":
                float(
                    cka_change_pct
                ),

            "normalized_hsic_content":
                float(
                    content[
                        "rbf_hsic_normalized_mean"
                    ]
                ),

            "normalized_hsic_final":
                float(
                    final[
                        "rbf_hsic_normalized_mean"
                    ]
                ),

            "normalized_hsic_relative_change_percent":
                float(
                    hsic_change_pct
                ),

            "cca_top1_final":
                float(
                    final[
                        "cca_top1_mean"
                    ]
                ),
        }
    )


synthesis = pd.DataFrame(
    rows
)

synthesis_path = (
    TABLES
    / "E7_04_GEOMETRY_SYNTHESIS_V001.csv"
)

synthesis.to_csv(
    synthesis_path,
    index=False,
)


# ============================================================
# Status
# ============================================================

expected_figures = [
    "E7_04_CROSS_SEED_SUBSPACE_AFFINITY_V001.png",
    "E7_04_MEAN_PRINCIPAL_ANGLE_V001.png",
    "E7_04_DEPENDENCE_CORR_RMS_V001.png",
    "E7_04_DEPENDENCE_LINEAR_CKA_V001.png",
    "E7_04_DEPENDENCE_RBF_HSIC_NORMALIZED_V001.png",
    "E7_04_CCA_TOP1_TRAJECTORY_V001.png",
    "E7_04_CCA_TOP10_TRAJECTORY_V001.png",
]


for name in expected_figures:

    p = FIGURES / name

    if not p.exists():
        raise RuntimeError(
            f"Missing figure: {p}"
        )

    if p.stat().st_size <= 0:
        raise RuntimeError(
            f"Empty figure: {p}"
        )


status = {
    "experiment":
        "E7",

    "subexperiment":
        "E7_04",

    "name":
        "geometry_synthesis_visualization",

    "status":
        "DONE",

    "figures_created":
        len(
            expected_figures
        ),

    "figures":
        expected_figures,

    "synthesis_table":
        str(
            synthesis_path
        ),

    "model_retrained":
        False,

    "model_forward_passes":
        0,

    "test_split_used":
        False,

    "p_values":
        False,

    "orthogonality_claim_for_zp_zc":
        False,

    "independence_claim":
        False,
}


(
    SUMMARY
    / "E7_04_FINAL_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 105)
print("E7_04 — GEOMETRY SYNTHESIS")
print("=" * 105)

print(
    synthesis.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print()
print("=" * 105)
print("E7_04 AUDIT")
print("=" * 105)
print("FIGURES CREATED       :", len(expected_figures))
print("SYNTHESIS TABLE       : PASS")
print("MODEL RETRAINED       : FALSE")
print("MODEL FORWARD PASSES  : 0")
print("TEST USED             : FALSE")
print("INDEPENDENCE CLAIM    : FALSE")
print("=" * 105)
