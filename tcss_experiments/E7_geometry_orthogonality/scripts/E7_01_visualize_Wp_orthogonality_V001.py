#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E7 = (
    ROOT / "tai_experiments"
    / "E7_geometry_orthogonality"
)

CACHE = E7 / "cache" / "E7_01"
FIG = E7 / "figures"

FIG.mkdir(
    parents=True,
    exist_ok=True,
)


BACKBONES = [
    "DISTILBERT",
    "BERT",
    "DEBERTA",
]

LABELS = {
    "DISTILBERT": "DistilBERT",
    "BERT": "BERT",
    "DEBERTA": "DeBERTa",
}

REPRESENTATIVE_SEED = 42


# ============================================================
# Load representative matrices
# ============================================================

grams = {}
residuals = {}

for backbone in BACKBONES:

    p = (
        CACHE
        / backbone
        / f"seed{REPRESENTATIVE_SEED}"
    )

    grams[backbone] = np.load(
        p / "WpWpT.npy"
    )

    residuals[backbone] = np.load(
        p / "WpWpT_minus_I.npy"
    )


# ============================================================
# Figure 1: Gram matrices
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13.2, 4.2),
    constrained_layout=True,
)

for ax, backbone in zip(
    axes,
    BACKBONES,
):

    im = ax.imshow(
        grams[backbone],
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
    )

    ax.set_title(
        LABELS[backbone]
    )

    ax.set_xlabel(
        "Persona basis index"
    )

    ax.set_ylabel(
        "Persona basis index"
    )

fig.colorbar(
    im,
    ax=axes,
    shrink=0.83,
    label=r"$W_pW_p^\top$",
)

fig.suptitle(
    r"Persona-basis Gram matrices $W_pW_p^\top$ "
    f"(seed {REPRESENTATIVE_SEED})",
    fontsize=13,
)

out = (
    FIG
    / "E7_01_WpWpT_HEATMAP_V001.png"
)

fig.savefig(
    out,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 2: residual matrices
# Use one global scale for all three panels.
# ============================================================

global_abs_max = max(
    float(
        np.abs(x).max()
    )
    for x in residuals.values()
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13.2, 4.2),
    constrained_layout=True,
)

for ax, backbone in zip(
    axes,
    BACKBONES,
):

    im = ax.imshow(
        residuals[backbone],
        vmin=-global_abs_max,
        vmax=global_abs_max,
        aspect="auto",
    )

    ax.set_title(
        LABELS[backbone]
    )

    ax.set_xlabel(
        "Persona basis index"
    )

    ax.set_ylabel(
        "Persona basis index"
    )

fig.colorbar(
    im,
    ax=axes,
    shrink=0.83,
    label=r"$W_pW_p^\top-I$",
)

fig.suptitle(
    r"Residual orthogonality error $W_pW_p^\top-I$ "
    f"(seed {REPRESENTATIVE_SEED})",
    fontsize=13,
)

out = (
    FIG
    / "E7_01_WpWpT_MINUS_I_HEATMAP_V001.png"
)

fig.savefig(
    out,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# Figure 3: all 9 singular-value spectra
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.8, 5.2),
)

for backbone in BACKBONES:

    for seed in [42,43,44]:

        sv = np.load(
            CACHE
            / backbone
            / f"seed{seed}"
            / "singular_values.npy"
        )

        # SVD returns descending order.
        ax.plot(
            np.arange(
                1,
                len(sv) + 1,
            ),
            sv,
            linewidth=1.0,
            alpha=0.75,
            label=(
                f"{LABELS[backbone]} S{seed}"
            ),
        )


ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1.0,
)

ax.set_xlabel(
    "Singular-value index"
)

ax.set_ylabel(
    r"Singular value of $W_p$"
)

ax.set_title(
    r"Singular-value spectra of persona basis $W_p$"
)

ax.legend(
    ncol=3,
    fontsize=8,
)

ax.ticklabel_format(
    axis="y",
    style="plain",
    useOffset=False,
)

out = (
    FIG
    / "E7_01_WP_SINGULAR_VALUES_ALL9_V001.png"
)

fig.savefig(
    out,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


print("=" * 82)
print("E7_01 VISUALIZATIONS COMPLETE")
print("=" * 82)
print("Representative heatmap seed : 42")
print("Gram heatmap                 : E7_01_WpWpT_HEATMAP_V001.png")
print("Residual heatmap             : E7_01_WpWpT_MINUS_I_HEATMAP_V001.png")
print("Singular spectra             : E7_01_WP_SINGULAR_VALUES_ALL9_V001.png")
print("TEST USED                    : FALSE")
print("=" * 82)
