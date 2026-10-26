#!/usr/bin/env python3

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"

REPORT = (
    MASTER
    / "manuscript_reporting"
)

FIG = REPORT / "figures"

FIG.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Helper
# ============================================================

def save(fig, stem):

    fig.tight_layout()

    fig.savefig(
        FIG / f"{stem}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        FIG / f"{stem}.png",
        dpi=400,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# FIGURE 2 — E2 MAIN PRIVACY / UTILITY TRADE-OFF
# ============================================================

methods = [
    "Raw h",
    "PCA-128",
    "Hard removal",
    "Content-only",
    "Matched GRL",
    "HSIC",
    "INLP",
    "LEACE",
    "Adv-v2",
]

persona = np.array([
    7.150,
    7.257,
    6.307,
    4.347,
    4.077,
    3.253,
    5.323,
    1.327,
    3.563,
])

content = np.array([
    73.783,
    64.443,
    72.720,
    75.763,
    76.967,
    76.553,
    63.867,
    65.410,
    76.897,
])


fig, ax = plt.subplots(
    figsize=(7.2, 5.2)
)

ax.scatter(
    persona,
    content,
    s=65,
)

for x, y, method in zip(
    persona,
    content,
    methods,
):

    offset = (5, 5)

    if method == "Adv-v2":
        offset = (7, -13)

    if method == "Matched GRL":
        offset = (6, 6)

    ax.annotate(
        method,
        (x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=8,
    )


ax.set_xlabel(
    r"Worst-case persona probe accuracy "
    r"$P_{\mathrm{worst}}$ (%) $\downarrow$"
)

ax.set_ylabel(
    r"Best content probe accuracy "
    r"$C_{\mathrm{best}}$ (%) $\uparrow$"
)

ax.set_title(
    "Recoverability–Utility Trade-off"
)

ax.grid(
    True,
    alpha=0.25,
)

save(
    fig,
    "R9_02_MAIN_PRIVACY_UTILITY_V001",
)


# ============================================================
# FIGURE 3 — ATTACKER TRAINING DATA SIZE
# ============================================================

sizes = np.array([
    5000,
    10000,
    20000,
    30000,
])

pworst = np.array([
    2.1833,
    2.7000,
    3.3333,
    3.5633,
])

cbest = np.array([
    75.8200,
    76.3533,
    76.6100,
    76.9500,
])


fig, ax = plt.subplots(
    figsize=(6.8, 4.8)
)

ax.plot(
    sizes,
    pworst,
    marker="o",
)

ax.set_xlabel(
    "Attacker-training examples"
)

ax.set_ylabel(
    r"$P_{\mathrm{worst}}$ (%)"
)

ax.set_title(
    "Persona Recoverability vs. Attacker Data"
)

ax.set_xticks(
    sizes
)

ax.grid(
    True,
    alpha=0.25,
)

save(
    fig,
    "R9_03_ATTACKER_DATA_SCALING_V001",
)


# ============================================================
# FIGURE 4 — FINAL FIVE ATTACKERS
# ============================================================

final_table = (
    MASTER
    / "final_test"
    / "tables"
    / "PT_06_PER_ATTACKER_SUMMARY_V001.csv"
)

df = pd.read_csv(
    final_table
)


required = {
    "attacker",
    "persona_accuracy_mean",
    "persona_accuracy_sd",
    "content_accuracy_mean",
    "content_accuracy_sd",
}

missing = (
    required
    - set(df.columns)
)

if missing:

    raise RuntimeError(
        f"Missing final-table columns: "
        f"{sorted(missing)}"
    )


fig, ax = plt.subplots(
    figsize=(7.0, 4.8)
)

x = np.arange(
    len(df)
)

ax.bar(
    x,
    df[
        "persona_accuracy_mean"
    ],
    yerr=df[
        "persona_accuracy_sd"
    ],
    capsize=4,
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    df[
        "attacker"
    ]
)

ax.set_ylabel(
    "Persona accuracy (%)"
)

ax.set_title(
    "Legacy-Test Persona Recoverability "
    "Across External Attackers"
)

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_04_FINAL_PERSONA_ATTACKERS_V001",
)


# ============================================================
# FIGURE 5 — FINAL CONTENT PROBES
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.0, 4.8)
)

ax.bar(
    x,
    df[
        "content_accuracy_mean"
    ],
    yerr=df[
        "content_accuracy_sd"
    ],
    capsize=4,
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    df[
        "attacker"
    ]
)

ax.set_ylabel(
    "Content accuracy (%)"
)

ax.set_title(
    "Legacy-Test Content Recoverability "
    "Across External Probes"
)

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_05_FINAL_CONTENT_PROBES_V001",
)


# ============================================================
# FIGURE 6 — VALIDATION VS LEGACY TEST
# ============================================================

labels = [
    "Validation",
    "Legacy test",
]

P = [
    3.6600,
    3.6379,
]

P_sd = [
    0.1136,
    0.1388,
]


fig, ax = plt.subplots(
    figsize=(5.7, 4.5)
)

ax.errorbar(
    labels,
    P,
    yerr=P_sd,
    fmt="o",
    capsize=5,
)

ax.set_ylabel(
    r"$P_{\mathrm{worst}}$ (%)"
)

ax.set_title(
    "Fixed-Probe Validation vs. Legacy Test"
)

ax.grid(
    True,
    axis="y",
    alpha=0.25,
)

save(
    fig,
    "R9_06_VALIDATION_TEST_CONSISTENCY_V001",
)


print()
print("=" * 90)
print("R9 MAIN FIGURE GENERATION COMPLETE")
print("=" * 90)

for p in sorted(
    FIG.glob(
        "R9_0[2-6]*"
    )
):
    print(p)

print("=" * 90)
