#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np
import pandas as pd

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

SIZES = [5000, 10000, 20000, 30000]
SEEDS = [42, 43, 44]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

E1_RUNS = {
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


def accuracy_columns(df):

    lower = {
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

    for name in persona_candidates:
        if name in lower:
            pcol = lower[name]
            break

    for name in content_candidates:
        if name in lower:
            ccol = lower[name]
            break

    if pcol is None or ccol is None:
        raise RuntimeError(
            "Could not identify accuracy columns. "
            f"Available={df.columns.tolist()}"
        )

    return pcol, ccol


def read_final_zc(path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if "representation" not in df.columns:
        raise RuntimeError(
            f"Missing representation column: {path}"
        )

    rows = df[
        df["representation"].astype(str)
        == "ZC_FINAL_ADVV2"
    ]

    if len(rows) != 1:
        raise RuntimeError(
            f"{path}: expected exactly one "
            f"ZC_FINAL_ADVV2 row, got {len(rows)}"
        )

    pcol, ccol = accuracy_columns(df)

    row = rows.iloc[0]

    return {
        "persona_accuracy":
            float(row[pcol]),

        "content_accuracy":
            float(row[ccol]),
    }


records = []


# ============================================================
# 5k / 10k / 20k — V004
# ============================================================

for n in [5000,10000,20000]:

    for seed in SEEDS:

        for attacker in ATTACKERS:

            run = (
                E6 / "runs"
                / (
                    f"RUN_E6_02_N{n}_"
                    f"S{seed}_{attacker}_V004"
                )
            )

            status_path = (
                run / "E6_02_STATUS.json"
            )

            metrics_path = (
                run / "metrics.csv"
            )

            assert status_path.exists(), status_path
            assert metrics_path.exists(), metrics_path

            status = json.loads(
                status_path.read_text()
            )

            assert status["status"] == "DONE"
            assert status["results_verified"] is True
            assert status["test_split_used"] is False

            x = read_final_zc(
                metrics_path
            )

            records.append({
                "train_samples": n,
                "seed": seed,
                "attacker": attacker,

                "persona_accuracy":
                    x["persona_accuracy"],

                "content_accuracy":
                    x["content_accuracy"],

                "source":
                    "E6_02_V004",

                "metrics_csv":
                    str(metrics_path),

                "test_split_used":
                    False,
            })


# ============================================================
# 30k — validated E1 reference
# ============================================================

for seed in SEEDS:

    for attacker in ATTACKERS:

        run = (
            E1 / "runs"
            / E1_RUNS[
                attacker
            ].format(seed=seed)
        )

        metrics_path = (
            run / "metrics.csv"
        )

        x = read_final_zc(
            metrics_path
        )

        records.append({
            "train_samples": 30000,
            "seed": seed,
            "attacker": attacker,

            "persona_accuracy":
                x["persona_accuracy"],

            "content_accuracy":
                x["content_accuracy"],

            "source":
                "E1_REUSED",

            "metrics_csv":
                str(metrics_path),

            "test_split_used":
                False,
        })


# ============================================================
# Full 60-result table
# ============================================================

df = pd.DataFrame(records)

assert len(df) == 60

counts = (
    df.groupby("train_samples")
    .size()
    .to_dict()
)

assert counts == {
    5000: 15,
    10000: 15,
    20000: 15,
    30000: 15,
}

all_path = (
    TABLES
    / "E6_02_ATTACKER_SIZE_ALL60_V001.csv"
)

df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Per-size / per-seed worst privacy and best utility
# ============================================================

per_seed_rows = []

for (
    n,
    seed
), g in df.groupby(
    ["train_samples", "seed"]
):

    p_idx = (
        g["persona_accuracy"]
        .idxmax()
    )

    c_idx = (
        g["content_accuracy"]
        .idxmax()
    )

    p = df.loc[p_idx]
    c = df.loc[c_idx]

    per_seed_rows.append({
        "train_samples":
            int(n),

        "seed":
            int(seed),

        "P_worst":
            float(
                p["persona_accuracy"]
            ),

        "P_worst_attacker":
            p["attacker"],

        "C_best":
            float(
                c["content_accuracy"]
            ),

        "C_best_attacker":
            c["attacker"],
    })


per_seed = pd.DataFrame(
    per_seed_rows
).sort_values(
    ["train_samples", "seed"]
)

per_seed_path = (
    TABLES
    / "E6_02_ATTACKER_SIZE_PER_SEED_V001.csv"
)

per_seed.to_csv(
    per_seed_path,
    index=False,
)


# ============================================================
# Size-level summary
# ============================================================

size_rows = []

for n, g in per_seed.groupby(
    "train_samples"
):

    size_rows.append({
        "train_samples":
            int(n),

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


size_summary = pd.DataFrame(
    size_rows
).sort_values(
    "train_samples"
)

size_path = (
    TABLES
    / "E6_02_ATTACKER_SIZE_SUMMARY_V001.csv"
)

size_summary.to_csv(
    size_path,
    index=False,
)


# ============================================================
# Attacker-wise summary by training size
# ============================================================

attacker_rows = []

for (
    n,
    attacker
), g in df.groupby(
    ["train_samples", "attacker"]
):

    attacker_rows.append({
        "train_samples":
            int(n),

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
    ["train_samples", "attacker"]
)

attacker_path = (
    TABLES
    / "E6_02_ATTACKER_SIZE_ATTACKER_SUMMARY_V001.csv"
)

attacker_summary.to_csv(
    attacker_path,
    index=False,
)


# ============================================================
# Delta analysis
# ============================================================

s5 = size_summary[
    size_summary["train_samples"]
    == 5000
].iloc[0]

s30 = size_summary[
    size_summary["train_samples"]
    == 30000
].iloc[0]

delta_p = float(
    s30["P_worst_mean"]
    - s5["P_worst_mean"]
)

delta_c = float(
    s30["C_best_mean"]
    - s5["C_best_mean"]
)

relative_p = (
    delta_p
    / float(s5["P_worst_mean"])
    if float(s5["P_worst_mean"]) != 0
    else None
)


# ============================================================
# Monotonicity diagnostics
# ============================================================

p_values = (
    size_summary[
        "P_worst_mean"
    ].to_numpy()
)

c_values = (
    size_summary[
        "C_best_mean"
    ].to_numpy()
)

p_monotonic_non_decreasing = bool(
    np.all(
        np.diff(p_values) >= -1e-12
    )
)

c_monotonic_non_decreasing = bool(
    np.all(
        np.diff(c_values) >= -1e-12
    )
)


# ============================================================
# Final provenance
# ============================================================

summary = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_02",

    "name":
        "attacker_training_data_robustness",

    "status":
        "NUMERICAL_AGGREGATION_DONE",

    "backbone":
        "distilbert-base-uncased",

    "representation":
        "L2-normalized ZC_FINAL_ADVV2",

    "train_sizes":
        SIZES,

    "validation_samples":
        10000,

    "seeds":
        SEEDS,

    "attackers":
        ATTACKERS,

    "total_results":
        60,

    "new_V004_results":
        45,

    "reused_E1_results":
        15,

    "primary_privacy_metric":
        "Per-seed maximum external persona probe accuracy",

    "primary_utility_metric":
        "Per-seed maximum external content probe accuracy",

    "delta_5k_to_30k": {
        "P_worst_absolute":
            delta_p,

        "P_worst_relative":
            relative_p,

        "C_best_absolute":
            delta_c,
    },

    "monotonicity": {
        "P_worst_mean_non_decreasing":
            p_monotonic_non_decreasing,

        "C_best_mean_non_decreasing":
            c_monotonic_non_decreasing,
    },

    "subset_protocol":
        "MIN2_PARENT_SUPPORT_PRESERVING_V004",

    "model_retrained":
        False,

    "model_retuned":
        False,

    "p_values":
        False,

    "test_split_used":
        False,

    "tables": {
        "all60":
            str(all_path),

        "per_seed":
            str(per_seed_path),

        "size_summary":
            str(size_path),

        "attacker_summary":
            str(attacker_path),
    },

    "size_summary":
        size_summary.to_dict(
            orient="records"
        ),
}

summary_path = (
    SUMMARY
    / "E6_02_FINAL_SUMMARY_V001.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console report
# ============================================================

display_seed = per_seed.copy()

for c in [
    "P_worst",
    "C_best",
]:
    display_seed[c] = (
        100.0
        * display_seed[c]
    )

display_size = size_summary.copy()

for c in [
    "P_worst_mean",
    "P_worst_sd",
    "P_worst_min",
    "P_worst_max",
    "C_best_mean",
    "C_best_sd",
    "C_best_min",
    "C_best_max",
]:
    display_size[c] = (
        100.0
        * display_size[c]
    )

display_attacker = attacker_summary.copy()

for c in [
    "persona_mean",
    "persona_sd",
    "content_mean",
    "content_sd",
]:
    display_attacker[c] = (
        100.0
        * display_attacker[c]
    )


print()
print("=" * 104)
print("E6_02 ATTACKER TRAINING-DATA ROBUSTNESS — FINAL AGGREGATION")
print("=" * 104)

print()
print("PER-SEED RESULTS (%)")
print(
    display_seed.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("SIZE SUMMARY (%)")
print(
    display_size.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("ATTACKER-WISE SUMMARY (%)")
print(
    display_attacker.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("5K -> 30K CHANGE")
print(
    f"P_worst absolute : "
    f"{100*delta_p:+.4f} percentage points"
)

if relative_p is not None:
    print(
        f"P_worst relative : "
        f"{100*relative_p:+.2f}%"
    )

print(
    f"C_best absolute  : "
    f"{100*delta_c:+.4f} percentage points"
)

print()
print(
    "P_worst monotonic non-decreasing:",
    p_monotonic_non_decreasing,
)

print(
    "C_best monotonic non-decreasing:",
    c_monotonic_non_decreasing,
)

print()
print("=" * 104)
print("TOTAL RESULTS      : 60 / 60")
print("NEW V004 RESULTS   : 45")
print("E1 30K REUSED      : 15")
print("MODEL RETRAINED    : FALSE")
print("MODEL RETUNED      : FALSE")
print("P-VALUES           : FALSE")
print("TEST USED          : FALSE")
print("=" * 104)
