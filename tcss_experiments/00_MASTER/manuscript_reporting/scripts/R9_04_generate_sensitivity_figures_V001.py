#!/usr/bin/env python3

from pathlib import Path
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


configs = [

    (
        "R9_E4_LAMBDA_ADV_V001.csv",
        "lambda_adv",
        r"$\lambda_{\mathrm{adv}}$",
        0.4,
        "R9_07_SENSITIVITY_LAMBDA_ADV_V001",
    ),

    (
        "R9_E4_LAMBDA_REF_V001.csv",
        "lambda_ref",
        r"$\lambda_{\mathrm{ref}}$",
        0.2,
        "R9_08_SENSITIVITY_LAMBDA_REF_V001",
    ),

    (
        "R9_E4_LAMBDA_NORM_V001.csv",
        "lambda_norm",
        r"$\lambda_{\mathrm{norm}}$",
        0.1,
        "R9_09_SENSITIVITY_LAMBDA_NORM_V001",
    ),

    (
        "R9_E4_PERSONA_DIM_V001.csv",
        "persona_dim",
        "Persona-subspace dimension",
        128,
        "R9_10_SENSITIVITY_PERSONA_DIM_V001",
    ),

    (
        "R9_E4_CRITIC_STEPS_V001.csv",
        "critic_steps",
        "Critic updates per main update",
        5,
        "R9_11_SENSITIVITY_CRITIC_STEPS_V001",
    ),
]


for (
    filename,
    xcol,
    xlabel,
    frozen_value,
    output,
) in configs:

    df = pd.read_csv(
        TABLES / filename
    )


    # --------------------------------------------------------
    # Privacy figure
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(5.8, 4.2)
    )

    ax.plot(
        df[xcol],
        df[
            "Pworst_percent"
        ],
        marker="o",
    )

    ax.axvline(
        frozen_value,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        xlabel
    )

    ax.set_ylabel(
        r"$P_{\mathrm{worst}}$ (%)"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    save(
        fig,
        output,
    )


print()
print("=" * 96)
print("E4 SENSITIVITY FIGURES GENERATED")
print("=" * 96)

for p in sorted(
    FIGURES.glob(
        "R9_0*_SENSITIVITY*"
    )
):
    print(p)

for p in sorted(
    FIGURES.glob(
        "R9_1*_SENSITIVITY*"
    )
):
    print(p)

print("=" * 96)
