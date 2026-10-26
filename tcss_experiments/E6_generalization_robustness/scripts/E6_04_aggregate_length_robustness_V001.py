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


def length_group(lengths):

    return np.where(
        lengths <= 12,
        "SHORT",
        np.where(
            lengths <= 16,
            "MEDIUM",
            "LONG",
        ),
    )


records = []


for seed in [42,43,44]:

    # ========================================================
    # Existing E6_03 Ridge predictions
    # ========================================================

    pred_run = (
        E6 / "runs"
        / f"RUN_E6_03_S{seed}_RIDGE_PERSONA_PRED_V001"
    )

    y_true = np.load(
        pred_run
        / "persona_true.npy"
    )

    y_pred = np.load(
        pred_run
        / "persona_pred.npy"
    )

    pred_indices = np.load(
        pred_run
        / "val_indices.npy"
    )

    assert len(y_true) == 10000
    assert len(y_pred) == 10000

    # ========================================================
    # Exact E6_04 validation lengths
    # ========================================================

    length_dir = (
        E6 / "cache"
        / "E6_04"
        / f"seed{seed}"
    )

    val_lengths = np.load(
        length_dir
        / "val_token_lengths.npy"
    )

    length_val_indices = np.load(
        length_dir
        / "val_indices.npy"
    )

    assert np.array_equal(
        pred_indices,
        length_val_indices,
    )

    val_groups = length_group(
        val_lengths
    )

    # ========================================================
    # Train labels + train lengths for conditioned baseline
    # ========================================================

    e1_cache = (
        E1 / "cache"
        / f"seed{seed}"
    )

    train_persona = np.load(
        e1_cache
        / "train_persona_labels.npy"
    )

    train_lengths = np.load(
        length_dir
        / "train_token_lengths.npy"
    )

    assert len(train_persona) == 30000
    assert len(train_lengths) == 30000

    train_groups = length_group(
        train_lengths
    )

    global_accuracy = float(
        np.mean(
            y_true == y_pred
        )
    )

    for group in [
        "SHORT",
        "MEDIUM",
        "LONG",
    ]:

        vm = (
            val_groups == group
        )

        tm = (
            train_groups == group
        )

        n = int(vm.sum())

        assert n > 0
        assert int(tm.sum()) > 0

        yt = y_true[vm]
        yp = y_pred[vm]

        correct = int(
            np.sum(
                yt == yp
            )
        )

        accuracy = float(
            correct / n
        )

        # ----------------------------------------------------
        # Train-derived length-conditioned majority baseline
        # ----------------------------------------------------

        classes, counts = np.unique(
            train_persona[tm],
            return_counts=True,
        )

        majority_persona = int(
            classes[
                np.argmax(counts)
            ]
        )

        baseline_accuracy = float(
            np.mean(
                yt == majority_persona
            )
        )

        train_majority_fraction = float(
            counts.max()
            / counts.sum()
        )

        persona_support = int(
            np.unique(
                yt
            ).size
        )

        mean_length = float(
            val_lengths[
                vm
            ].mean()
        )

        records.append({
            "seed":
                seed,

            "length_group":
                group,

            "val_samples":
                n,

            "mean_token_length":
                mean_length,

            "persona_classes_present":
                persona_support,

            "correct":
                correct,

            "ridge_persona_accuracy":
                accuracy,

            "global_seed_persona_accuracy":
                global_accuracy,

            "delta_from_global":
                accuracy
                - global_accuracy,

            "train_conditioned_majority_persona":
                majority_persona,

            "train_conditioned_majority_accuracy":
                baseline_accuracy,

            "excess_over_train_conditioned_baseline":
                accuracy
                - baseline_accuracy,

            "train_majority_fraction":
                train_majority_fraction,
        })


df = pd.DataFrame(
    records
)

assert len(df) == 9

group_order = pd.CategoricalDtype(
    [
        "SHORT",
        "MEDIUM",
        "LONG",
    ],
    ordered=True,
)

df["length_group"] = (
    df["length_group"]
    .astype(group_order)
)

df = df.sort_values(
    [
        "length_group",
        "seed",
    ]
)

all_path = (
    TABLES
    / "E6_04_LENGTH_STRATIFIED_ALL9_V001.csv"
)

df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Three-seed summary
# ============================================================

rows = []

for group, g in df.groupby(
    "length_group",
    observed=True,
):

    pooled_acc = float(
        g["correct"].sum()
        / g["val_samples"].sum()
    )

    rows.append({
        "length_group":
            str(group),

        "mean_val_samples":
            float(
                g[
                    "val_samples"
                ].mean()
            ),

        "mean_token_length":
            float(
                g[
                    "mean_token_length"
                ].mean()
            ),

        "persona_accuracy_mean":
            float(
                g[
                    "ridge_persona_accuracy"
                ].mean()
            ),

        "persona_accuracy_sd":
            float(
                g[
                    "ridge_persona_accuracy"
                ].std(
                    ddof=1
                )
            ),

        "persona_accuracy_pooled":
            pooled_acc,

        "delta_from_global_mean":
            float(
                g[
                    "delta_from_global"
                ].mean()
            ),

        "majority_baseline_mean":
            float(
                g[
                    "train_conditioned_majority_accuracy"
                ].mean()
            ),

        "excess_over_baseline_mean":
            float(
                g[
                    "excess_over_train_conditioned_baseline"
                ].mean()
            ),
    })


summary_df = pd.DataFrame(
    rows
)

summary_df[
    "length_group"
] = summary_df[
    "length_group"
].astype(group_order)

summary_df = (
    summary_df
    .sort_values(
        "length_group"
    )
)

summary_path = (
    TABLES
    / "E6_04_LENGTH_GROUP_SUMMARY_V001.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Short-to-long change
# ============================================================

short = summary_df[
    summary_df[
        "length_group"
    ] == "SHORT"
].iloc[0]

long = summary_df[
    summary_df[
        "length_group"
    ] == "LONG"
].iloc[0]

short_to_long_pp = float(
    long[
        "persona_accuracy_mean"
    ]
    - short[
        "persona_accuracy_mean"
    ]
)

short_to_long_excess_pp = float(
    long[
        "excess_over_baseline_mean"
    ]
    - short[
        "excess_over_baseline_mean"
    ]
)


# ============================================================
# Monotonicity
# ============================================================

accs = (
    summary_df[
        "persona_accuracy_mean"
    ].to_numpy()
)

monotonic_non_decreasing = bool(
    np.all(
        np.diff(accs)
        >= -1e-12
    )
)

monotonic_non_increasing = bool(
    np.all(
        np.diff(accs)
        <= 1e-12
    )
)


# ============================================================
# Final status
# ============================================================

obj = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_04",

    "name":
        "text_length_robustness",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "representation":
        "ZC_FINAL_ADVV2",

    "attacker":
        "RidgeClassifier",

    "attacker_train_samples":
        30000,

    "seeds":
        [42,43,44],

    "length_bins": {
        "SHORT": "L <= 12",
        "MEDIUM": "13 <= L <= 16",
        "LONG": "L >= 17",
    },

    "length_definition":
        "sum(attention_mask) under exact Stage-1 tokenizer",

    "truncated_samples":
        0,

    "short_to_long_persona_accuracy_change":
        short_to_long_pp,

    "short_to_long_excess_over_baseline_change":
        short_to_long_excess_pp,

    "persona_accuracy_monotonic_non_decreasing":
        monotonic_non_decreasing,

    "persona_accuracy_monotonic_non_increasing":
        monotonic_non_increasing,

    "thresholds_fixed_before_leakage_analysis":
        True,

    "attacker_predictions_reused_from":
        "E6_03 Ridge prediction runs",

    "model_retrained":
        False,

    "attacker_retrained":
        False,

    "p_values":
        False,

    "test_split_used":
        False,

    "results":
        summary_df.to_dict(
            orient="records"
        ),
}

status_path = (
    SUMMARY
    / "E6_04_FINAL_SUMMARY_V001.json"
)

status_path.write_text(
    json.dumps(
        obj,
        indent=2,
        default=str,
    )
    + "\n"
)


# ============================================================
# Console report
# ============================================================

show_seed = df[
    [
        "seed",
        "length_group",
        "val_samples",
        "mean_token_length",
        "ridge_persona_accuracy",
        "train_conditioned_majority_accuracy",
        "excess_over_train_conditioned_baseline",
        "delta_from_global",
    ]
].copy()

show_summary = summary_df.copy()

for col in [
    "ridge_persona_accuracy",
    "train_conditioned_majority_accuracy",
    "excess_over_train_conditioned_baseline",
    "delta_from_global",
]:
    show_seed[col] *= 100.0

for col in [
    "persona_accuracy_mean",
    "persona_accuracy_sd",
    "persona_accuracy_pooled",
    "delta_from_global_mean",
    "majority_baseline_mean",
    "excess_over_baseline_mean",
]:
    show_summary[col] *= 100.0


print()
print("=" * 108)
print("E6_04 — TEXT-LENGTH ROBUSTNESS")
print("=" * 108)

print()
print("PER-SEED RESULTS (%)")
print(
    show_seed.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("LENGTH-GROUP SUMMARY (%)")
print(
    show_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 108)
print("PRIMARY SUMMARY")
print("=" * 108)

print(
    f"Short -> Long persona change       : "
    f"{100*short_to_long_pp:+.4f} pp"
)

print(
    f"Short -> Long excess-baseline diff : "
    f"{100*short_to_long_excess_pp:+.4f} pp"
)

print(
    "Persona accuracy non-decreasing    :",
    monotonic_non_decreasing,
)

print(
    "Persona accuracy non-increasing    :",
    monotonic_non_increasing,
)

print()
print("THRESHOLDS PRE-LOCKED : TRUE")
print("TRUNCATED SAMPLES     : 0")
print("MODEL RETRAINED       : FALSE")
print("ATTACKER RETRAINED    : FALSE")
print("P-VALUES              : FALSE")
print("TEST USED             : FALSE")
print("=" * 108)
