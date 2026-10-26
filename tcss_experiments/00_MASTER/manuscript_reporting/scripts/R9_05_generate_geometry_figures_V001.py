#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

MASTER = (
    ROOT
    / "tai_experiments"
    / "00_MASTER"
)

REPORT = (
    MASTER
    / "manuscript_reporting"
)

TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"


def save(
    fig,
    name,
):

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=400,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# Dependence reduction
# ============================================================

df = pd.read_csv(
    TABLES
    / "R9_E7_DEPENDENCE_REDUCTION_V001.csv"
)

x = np.arange(
    len(df)
)

width = 0.22


fig, ax = plt.subplots(
    figsize=(7.0, 4.8)
)

ax.bar(
    x - width,
    df[
        "correlation_reduction_percent"
    ],
    width,
    label="Correlation",
)

ax.bar(
    x,
    df[
        "cka_reduction_percent"
    ],
    width,
    label="CKA",
)

ax.bar(
    x + width,
    df[
        "hsic_reduction_percent"
    ],
    width,
    label="HSIC",
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    df[
        "backbone"
    ]
)

ax.set_ylabel(
    "Reduction from content-only to Adv-v2 (%)"
)

ax.set_title(
    "Reduction in Persona–Content Dependence"
)

ax.legend()

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_12_DEPENDENCE_REDUCTION_V001",
)


# ============================================================
# Principal angles
# ============================================================

angles = pd.read_csv(
    TABLES
    / "R9_E7_PRINCIPAL_ANGLES_V001.csv"
)


fig, ax = plt.subplots(
    figsize=(6.3, 4.5)
)

ax.errorbar(
    angles[
        "backbone"
    ],
    angles[
        "principal_angle_mean_deg"
    ],
    yerr=angles[
        "principal_angle_sd_deg"
    ],
    fmt="o",
    capsize=5,
)

ax.set_ylabel(
    "Mean principal angle (degrees)"
)

ax.set_title(
    "Cross-Seed Persona-Subspace Geometry"
)

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_13_PRINCIPAL_ANGLES_V001",
)


# ============================================================
# Subspace affinity
# ============================================================

fig, ax = plt.subplots(
    figsize=(6.3, 4.5)
)

ax.bar(
    angles[
        "backbone"
    ],
    angles[
        "subspace_affinity"
    ],
)

ax.axhline(
    128 / 768,
    linestyle="--",
    linewidth=1,
    label=r"$k/d = 0.1667$ reference",
)

ax.set_ylabel(
    "Subspace affinity"
)

ax.set_title(
    "Cross-Seed Persona-Subspace Affinity"
)

ax.legend()

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_14_SUBSPACE_AFFINITY_V001",
)


print()
print("=" * 96)
print("E7 GEOMETRY FIGURES GENERATED")
print("=" * 96)

for p in sorted(
    FIGURES.glob(
        "R9_1[2-4]*"
    )
):
    print(p)

print("=" * 96)
