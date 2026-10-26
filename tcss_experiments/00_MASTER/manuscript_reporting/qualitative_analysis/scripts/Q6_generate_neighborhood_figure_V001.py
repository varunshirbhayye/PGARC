#!/usr/bin/env python3

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

QUAL = (
    ROOT
    / "tai_experiments"
    / "00_MASTER"
    / "manuscript_reporting"
    / "qualitative_analysis"
)

TABLES = QUAL / "tables"
FIGURES = QUAL / "figures"

FIGURES.mkdir(
    parents=True,
    exist_ok=True,
)


df = pd.read_csv(
    TABLES
    / "Q5_AGGREGATE_NEIGHBORHOOD_SUMMARY_V001.csv"
)


ks = [5, 10, 20]

raw = (
    df[
        df["representation"]
        ==
        "RAW_H"
    ]
    .set_index("k")
    .loc[ks]
)

final = (
    df[
        df["representation"]
        ==
        "FINAL_ADVV2_ZC"
    ]
    .set_index("k")
    .loc[ks]
)


# ================================================================
# Figure 1 — same-label neighborhood rate
# ================================================================

x = np.arange(
    len(ks)
)

width = 0.36


fig, ax = plt.subplots(
    figsize=(7.2, 4.8)
)


ax.bar(
    x - width / 2,
    raw[
        "content_same_label_rate"
    ].values * 100,
    width,
    label="Raw h",
)

ax.bar(
    x + width / 2,
    final[
        "content_same_label_rate"
    ].values * 100,
    width,
    label="Adv-v2 zc",
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    [f"k={k}" for k in ks]
)

ax.set_ylabel(
    "Same-content neighbors (%)"
)

ax.set_xlabel(
    "Neighborhood size"
)

ax.set_title(
    "Local Pseudo-Content Consistency"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25,
)

fig.tight_layout()


fig.savefig(
    FIGURES
    / "Q6_CONTENT_NEIGHBORHOOD_CONSISTENCY_V001.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    FIGURES
    / "Q6_CONTENT_NEIGHBORHOOD_CONSISTENCY_V001.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ================================================================
# Figure 2 — persona same-label rate
# ================================================================

fig, ax = plt.subplots(
    figsize=(7.2, 4.8)
)


ax.bar(
    x - width / 2,
    raw[
        "persona_same_label_rate"
    ].values * 100,
    width,
    label="Raw h",
)

ax.bar(
    x + width / 2,
    final[
        "persona_same_label_rate"
    ].values * 100,
    width,
    label="Adv-v2 zc",
)


ax.set_xticks(
    x
)

ax.set_xticklabels(
    [f"k={k}" for k in ks]
)

ax.set_ylabel(
    "Same-persona neighbors (%)"
)

ax.set_xlabel(
    "Neighborhood size"
)

ax.set_title(
    "Local Persona-Pseudo-Label Consistency"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25,
)

fig.tight_layout()


fig.savefig(
    FIGURES
    / "Q6_PERSONA_NEIGHBORHOOD_CONSISTENCY_V001.png",
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    FIGURES
    / "Q6_PERSONA_NEIGHBORHOOD_CONSISTENCY_V001.pdf",
    bbox_inches="tight",
)

plt.close(fig)


print(
    "Created:"
)

for name in [
    "Q6_CONTENT_NEIGHBORHOOD_CONSISTENCY_V001.png",
    "Q6_CONTENT_NEIGHBORHOOD_CONSISTENCY_V001.pdf",
    "Q6_PERSONA_NEIGHBORHOOD_CONSISTENCY_V001.png",
    "Q6_PERSONA_NEIGHBORHOOD_CONSISTENCY_V001.pdf",
]:

    print(
        FIGURES / name
    )
