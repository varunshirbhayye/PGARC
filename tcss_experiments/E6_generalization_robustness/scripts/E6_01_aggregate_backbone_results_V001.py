#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"

E6 = TAI / "E6_generalization_robustness"

TABLES = E6 / "tables"
SUMMARY = E6 / "summary"

TABLES.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]

ATTACKERS = {
    "RIDGE": "RIDGE",
    "LOGREG": "LOGREG",
    "MLP2": "MLP2",
    "MLP3": "MLP3",
    "KNN5": "KNN5",
}


# ============================================================
# Helpers
# ============================================================

def find_accuracy_columns(df):

    mapping = {
        str(c).lower(): c
        for c in df.columns
    }

    persona_candidates = [
        "persona_accuracy",
        "persona_acc",
        "persona_val_accuracy",
        "persona_val_acc",
    ]

    content_candidates = [
        "content_accuracy",
        "content_acc",
        "content_val_accuracy",
        "content_val_acc",
    ]

    pcol = None
    ccol = None

    for x in persona_candidates:
        if x in mapping:
            pcol = mapping[x]
            break

    for x in content_candidates:
        if x in mapping:
            ccol = mapping[x]
            break

    if pcol is None or ccol is None:
        raise RuntimeError(
            "Could not identify accuracy columns.\n"
            f"Columns = {df.columns.tolist()}"
        )

    return pcol, ccol


def read_final_row(path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if "representation" not in df.columns:
        raise RuntimeError(
            f"{path}: representation column missing."
        )

    rows = df[
        df["representation"].astype(str)
        == "ZC_FINAL_ADVV2"
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"{path}: expected exactly one "
            f"ZC_FINAL_ADVV2 row, found {len(rows)}"
        )

    pcol, ccol = find_accuracy_columns(df)

    row = rows.iloc[0]

    return {
        "persona_accuracy":
            float(row[pcol]),

        "content_accuracy":
            float(row[ccol]),
    }


# ============================================================
# DistilBERT — reuse E1
# ============================================================

records = []

E1_PATTERNS = {
    "RIDGE":
        "RUN_E1_01_S{seed}_RIDGE_V001",

    "LOGREG":
        "RUN_E1_02_S{seed}_LOGREG_V001",

    "MLP2":
        "RUN_E1_03_S{seed}_MLP2_V001",

    "MLP3":
        "RUN_E1_04_S{seed}_MLP3_V001",

    "KNN5":
        "RUN_E1_05_S{seed}_KNN5_V001",
}


for seed in SEEDS:

    for attacker, pattern in (
        E1_PATTERNS.items()
    ):

        run = (
            E1
            / "runs"
            / pattern.format(seed=seed)
        )

        metrics = (
            run / "metrics.csv"
        )

        x = read_final_row(metrics)

        records.append({
            "backbone": "DISTILBERT",
            "model_name":
                "distilbert-base-uncased",
            "seed": seed,
            "attacker": attacker,
            "persona_accuracy":
                x["persona_accuracy"],
            "content_accuracy":
                x["content_accuracy"],
            "source":
                "E1_REUSED",
            "metrics_csv":
                str(metrics),
            "test_split_used":
                False,
        })


# ============================================================
# BERT + DeBERTa — E6
# ============================================================

MODEL_NAMES = {
    "BERT":
        "bert-base-uncased",

    "DEBERTA":
        "microsoft/deberta-base",
}


for backbone in [
    "BERT",
    "DEBERTA",
]:

    for seed in SEEDS:

        for attacker in ATTACKERS:

            run = (
                E6
                / "runs"
                / (
                    f"RUN_E6_01_"
                    f"{backbone}_"
                    f"S{seed}_"
                    f"{attacker}_V001"
                )
            )

            metrics = (
                run / "metrics.csv"
            )

            status = (
                run
                / "E6_ATTACK_STATUS.json"
            )

            if not status.exists():
                raise FileNotFoundError(
                    status
                )

            status_obj = json.loads(
                status.read_text()
            )

            if (
                status_obj.get("status")
                != "DONE"
            ):
                raise RuntimeError(
                    f"Run not DONE: {run}"
                )

            if (
                status_obj.get(
                    "test_split_used"
                )
                is not False
            ):
                raise RuntimeError(
                    f"Test provenance invalid: {run}"
                )

            x = read_final_row(
                metrics
            )

            records.append({
                "backbone":
                    backbone,

                "model_name":
                    MODEL_NAMES[
                        backbone
                    ],

                "seed":
                    seed,

                "attacker":
                    attacker,

                "persona_accuracy":
                    x[
                        "persona_accuracy"
                    ],

                "content_accuracy":
                    x[
                        "content_accuracy"
                    ],

                "source":
                    "E6_NEW",

                "metrics_csv":
                    str(metrics),

                "test_split_used":
                    False,
            })


# ============================================================
# Full 45-run table
# ============================================================

all_df = pd.DataFrame(
    records
)

assert len(all_df) == 45

assert (
    all_df
    .groupby("backbone")
    .size()
    .to_dict()
    ==
    {
        "BERT": 15,
        "DEBERTA": 15,
        "DISTILBERT": 15,
    }
)

all_path = (
    TABLES
    / "E6_01_BACKBONE_EXTERNAL_ALL45_V001.csv"
)

all_df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Per-seed P_worst / C_best
# ============================================================

per_seed_rows = []

for (
    backbone,
    seed
), g in all_df.groupby(
    ["backbone", "seed"]
):

    p_idx = (
        g["persona_accuracy"]
        .idxmax()
    )

    c_idx = (
        g["content_accuracy"]
        .idxmax()
    )

    p_row = all_df.loc[
        p_idx
    ]

    c_row = all_df.loc[
        c_idx
    ]

    per_seed_rows.append({
        "backbone":
            backbone,

        "seed":
            int(seed),

        "P_worst":
            float(
                p_row[
                    "persona_accuracy"
                ]
            ),

        "P_worst_attacker":
            p_row[
                "attacker"
            ],

        "C_best":
            float(
                c_row[
                    "content_accuracy"
                ]
            ),

        "C_best_attacker":
            c_row[
                "attacker"
            ],
    })


per_seed = pd.DataFrame(
    per_seed_rows
).sort_values(
    ["backbone", "seed"]
)

per_seed_path = (
    TABLES
    / "E6_01_BACKBONE_PER_SEED_V001.csv"
)

per_seed.to_csv(
    per_seed_path,
    index=False,
)


# ============================================================
# Backbone-level summary
# ============================================================

summary_rows = []

for backbone, g in (
    per_seed.groupby(
        "backbone"
    )
):

    summary_rows.append({
        "backbone":
            backbone,

        "P_worst_mean":
            float(
                g["P_worst"].mean()
            ),

        "P_worst_sd":
            float(
                g["P_worst"].std(
                    ddof=1
                )
            ),

        "P_worst_min":
            float(
                g["P_worst"].min()
            ),

        "P_worst_max":
            float(
                g["P_worst"].max()
            ),

        "C_best_mean":
            float(
                g["C_best"].mean()
            ),

        "C_best_sd":
            float(
                g["C_best"].std(
                    ddof=1
                )
            ),

        "C_best_min":
            float(
                g["C_best"].min()
            ),

        "C_best_max":
            float(
                g["C_best"].max()
            ),
    })


backbone_summary = pd.DataFrame(
    summary_rows
).sort_values(
    "backbone"
)

summary_path = (
    TABLES
    / "E6_01_BACKBONE_SUMMARY_V001.csv"
)

backbone_summary.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Attacker-wise three-seed summary
# ============================================================

attacker_rows = []

for (
    backbone,
    attacker
), g in all_df.groupby(
    ["backbone", "attacker"]
):

    attacker_rows.append({
        "backbone":
            backbone,

        "attacker":
            attacker,

        "persona_mean":
            float(
                g[
                    "persona_accuracy"
                ].mean()
            ),

        "persona_sd":
            float(
                g[
                    "persona_accuracy"
                ].std(ddof=1)
            ),

        "content_mean":
            float(
                g[
                    "content_accuracy"
                ].mean()
            ),

        "content_sd":
            float(
                g[
                    "content_accuracy"
                ].std(ddof=1)
            ),
    })


attacker_summary = pd.DataFrame(
    attacker_rows
).sort_values(
    ["backbone", "attacker"]
)

attacker_path = (
    TABLES
    / "E6_01_BACKBONE_ATTACKER_SUMMARY_V001.csv"
)

attacker_summary.to_csv(
    attacker_path,
    index=False,
)


# ============================================================
# Numerical provenance
# ============================================================

final_summary = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_01",

    "name":
        "backbone_generalization",

    "status":
        "NUMERICAL_AGGREGATION_DONE",

    "backbones": [
        "DISTILBERT",
        "BERT",
        "DEBERTA",
    ],

    "seeds":
        [42,43,44],

    "attackers": [
        "RIDGE",
        "LOGREG",
        "MLP2",
        "MLP3",
        "KNN5",
    ],

    "total_external_results":
        45,

    "distilbert_results_reused":
        15,

    "new_e6_results":
        30,

    "representation":
        "L2-normalized ZC_FINAL_ADVV2",

    "primary_privacy_metric":
        "Per-seed maximum external persona probe accuracy",

    "primary_utility_metric":
        "Per-seed maximum external content probe accuracy",

    "p_values":
        False,

    "model_retuned":
        False,

    "test_split_used":
        False,

    "tables": {
        "all45":
            str(all_path),

        "per_seed":
            str(per_seed_path),

        "backbone_summary":
            str(summary_path),

        "attacker_summary":
            str(attacker_path),
    },

    "backbone_summary":
        backbone_summary.to_dict(
            orient="records"
        ),
}

summary_json = (
    SUMMARY
    / "E6_01_BACKBONE_FINAL_SUMMARY_V001.json"
)

summary_json.write_text(
    json.dumps(
        final_summary,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console report
# ============================================================

print()
print("=" * 100)
print("E6_01 BACKBONE GENERALIZATION — FINAL AGGREGATION")
print("=" * 100)

print()
print("PER-SEED RESULTS")
print(
    per_seed.to_string(
        index=False
    )
)

print()
print("BACKBONE SUMMARY")
print(
    backbone_summary.to_string(
        index=False
    )
)

print()
print("ATTACKER-WISE SUMMARY")
print(
    attacker_summary.to_string(
        index=False
    )
)

print()
print("=" * 100)
print("TOTAL EXTERNAL RESULTS : 45 / 45")
print("DISTILBERT REUSED      : 15")
print("NEW E6 RESULTS         : 30")
print("MODEL RETUNED          : FALSE")
print("P-VALUES               : FALSE")
print("TEST USED              : FALSE")
print("=" * 100)
