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


# ============================================================
# Locked support groups
# ============================================================

support = pd.read_csv(
    TABLES
    / "E6_03_CONTENT_SUPPORT_GROUPS_V001.csv"
)

support["content_class"] = (
    support["content_class"]
    .astype(int)
)

support_map = dict(
    zip(
        support["content_class"],
        support["support_group"],
    )
)

assert len(support_map) == 49

assert sum(
    x == "STABLE_N_GE_100"
    for x in support_map.values()
) == 30


records = []


# ============================================================
# Seed-level stratified evaluation
# ============================================================

for seed in [42,43,44]:

    run = (
        E6 / "runs"
        / f"RUN_E6_03_S{seed}_RIDGE_PERSONA_PRED_V001"
    )

    y_true = np.load(
        run / "persona_true.npy"
    )

    y_pred = np.load(
        run / "persona_pred.npy"
    )

    content_val = np.load(
        run / "content_labels.npy"
    )

    assert len(y_true) == 10000
    assert len(y_pred) == 10000
    assert len(content_val) == 10000

    global_accuracy = float(
        np.mean(
            y_true == y_pred
        )
    )

    # --------------------------------------------------------
    # Attacker TRAIN labels for proper content-conditioned
    # majority baseline.
    # --------------------------------------------------------

    cache = (
        E1 / "cache"
        / f"seed{seed}"
    )

    persona_train = np.load(
        cache
        / "train_persona_labels.npy"
    )

    content_train = np.load(
        cache
        / "train_content_labels.npy"
    )

    assert len(persona_train) == 30000
    assert len(content_train) == 30000

    observed = sorted(
        np.unique(
            content_val
        ).astype(int).tolist()
    )

    assert len(observed) == 49
    assert 11 not in observed

    for c in observed:

        val_mask = (
            content_val == c
        )

        train_mask = (
            content_train == c
        )

        n = int(
            val_mask.sum()
        )

        y_c = y_true[
            val_mask
        ]

        pred_c = y_pred[
            val_mask
        ]

        accuracy = float(
            np.mean(
                y_c == pred_c
            )
        )

        correct = int(
            np.sum(
                y_c == pred_c
            )
        )

        persona_support = int(
            np.unique(
                y_c
            ).size
        )

        # ----------------------------------------------------
        # Train-derived content-conditioned majority baseline
        # ----------------------------------------------------

        if int(train_mask.sum()) > 0:

            train_persona_c = (
                persona_train[
                    train_mask
                ]
            )

            classes, counts = (
                np.unique(
                    train_persona_c,
                    return_counts=True,
                )
            )

            majority_idx = int(
                np.argmax(counts)
            )

            majority_persona = int(
                classes[
                    majority_idx
                ]
            )

            baseline_accuracy = float(
                np.mean(
                    y_c
                    == majority_persona
                )
            )

            train_majority_fraction = float(
                counts[
                    majority_idx
                ]
                / counts.sum()
            )

        else:

            majority_persona = None
            baseline_accuracy = np.nan
            train_majority_fraction = np.nan

        excess_over_baseline = float(
            accuracy
            - baseline_accuracy
        )

        # Descriptive validation skew only.
        _, val_counts = np.unique(
            y_c,
            return_counts=True,
        )

        val_empirical_majority = float(
            val_counts.max()
            / val_counts.sum()
        )

        records.append({
            "seed":
                seed,

            "content_class":
                c,

            "support_group":
                support_map[c],

            "val_samples":
                n,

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
                excess_over_baseline,

            "train_majority_fraction":
                train_majority_fraction,

            "val_empirical_majority_fraction":
                val_empirical_majority,
        })


all_df = pd.DataFrame(
    records
).sort_values(
    ["content_class", "seed"]
)

assert len(all_df) == 147

all_path = (
    TABLES
    / "E6_03_CONTENT_STRATIFIED_ALL147_V001.csv"
)

all_df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Content-level three-seed summary
# ============================================================

summary_rows = []

for c, g in all_df.groupby(
    "content_class"
):

    total_correct = int(
        g["correct"].sum()
    )

    total_n = int(
        g["val_samples"].sum()
    )

    summary_rows.append({
        "content_class":
            int(c),

        "support_group":
            g[
                "support_group"
            ].iloc[0],

        "mean_val_samples":
            float(
                g[
                    "val_samples"
                ].mean()
            ),

        "min_val_samples":
            int(
                g[
                    "val_samples"
                ].min()
            ),

        "mean_persona_support":
            float(
                g[
                    "persona_classes_present"
                ].mean()
            ),

        "ridge_accuracy_mean":
            float(
                g[
                    "ridge_persona_accuracy"
                ].mean()
            ),

        "ridge_accuracy_sd":
            float(
                g[
                    "ridge_persona_accuracy"
                ].std(
                    ddof=1
                )
            ),

        "ridge_accuracy_min":
            float(
                g[
                    "ridge_persona_accuracy"
                ].min()
            ),

        "ridge_accuracy_max":
            float(
                g[
                    "ridge_persona_accuracy"
                ].max()
            ),

        "ridge_accuracy_pooled":
            float(
                total_correct
                / total_n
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

        "delta_from_global_mean":
            float(
                g[
                    "delta_from_global"
                ].mean()
            ),
    })


content_summary = pd.DataFrame(
    summary_rows
).sort_values(
    "content_class"
)

assert len(content_summary) == 49

content_summary_path = (
    TABLES
    / "E6_03_CONTENT_LEVEL_SUMMARY_V001.csv"
)

content_summary.to_csv(
    content_summary_path,
    index=False,
)


# ============================================================
# Stable primary analysis
# ============================================================

stable = content_summary[
    content_summary[
        "support_group"
    ] == "STABLE_N_GE_100"
].copy()

assert len(stable) == 30

stable = stable.sort_values(
    "ridge_accuracy_mean",
    ascending=False,
)

stable_path = (
    TABLES
    / "E6_03_STABLE30_RANKED_V001.csv"
)

stable.to_csv(
    stable_path,
    index=False,
)


# ============================================================
# Support-group summary
# ============================================================

group_rows = []

for group, g in all_df.groupby(
    "support_group"
):

    macro_seed_stratum_accuracy = float(
        g[
            "ridge_persona_accuracy"
        ].mean()
    )

    weighted_accuracy = float(
        g["correct"].sum()
        / g["val_samples"].sum()
    )

    macro_excess = float(
        g[
            "excess_over_train_conditioned_baseline"
        ].mean()
    )

    group_rows.append({
        "support_group":
            group,

        "content_classes":
            int(
                g[
                    "content_class"
                ].nunique()
            ),

        "seed_strata":
            len(g),

        "macro_seed_stratum_accuracy":
            macro_seed_stratum_accuracy,

        "sample_weighted_accuracy":
            weighted_accuracy,

        "macro_excess_over_baseline":
            macro_excess,
    })


group_summary = pd.DataFrame(
    group_rows
)

group_path = (
    TABLES
    / "E6_03_SUPPORT_GROUP_SUMMARY_V001.csv"
)

group_summary.to_csv(
    group_path,
    index=False,
)


# ============================================================
# Stable-set diagnostics
# ============================================================

stable_max = stable.iloc[0]
stable_min = stable.iloc[-1]

stable_macro = float(
    stable[
        "ridge_accuracy_mean"
    ].mean()
)

stable_sd_across_content = float(
    stable[
        "ridge_accuracy_mean"
    ].std(
        ddof=1
    )
)

stable_excess_macro = float(
    stable[
        "excess_over_baseline_mean"
    ].mean()
)

stable_above_global = int(
    (
        stable[
            "delta_from_global_mean"
        ] > 0
    ).sum()
)

stable_below_global = int(
    (
        stable[
            "delta_from_global_mean"
        ] < 0
    ).sum()
)


# ============================================================
# Final summary
# ============================================================

obj = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_03",

    "name":
        "content_stratified_persona_leakage",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "attacker":
        "RidgeClassifier",

    "representation":
        "ZC_FINAL_ADVV2",

    "attacker_train_samples":
        30000,

    "validation_samples_per_seed":
        10000,

    "seeds":
        [42,43,44],

    "observed_content_classes":
        49,

    "absent_content_classes":
        [11],

    "stable_content_classes":
        30,

    "stable_threshold":
        "N >= 100 in every seed",

    "total_seed_content_strata":
        147,

    "stable_macro_accuracy":
        stable_macro,

    "stable_sd_across_content":
        stable_sd_across_content,

    "stable_macro_excess_over_train_conditioned_baseline":
        stable_excess_macro,

    "stable_classes_above_global_accuracy":
        stable_above_global,

    "stable_classes_below_global_accuracy":
        stable_below_global,

    "highest_stable_content": {
        "content_class":
            int(
                stable_max[
                    "content_class"
                ]
            ),

        "mean_persona_accuracy":
            float(
                stable_max[
                    "ridge_accuracy_mean"
                ]
            ),

        "mean_excess_over_baseline":
            float(
                stable_max[
                    "excess_over_baseline_mean"
                ]
            ),
    },

    "lowest_stable_content": {
        "content_class":
            int(
                stable_min[
                    "content_class"
                ]
            ),

        "mean_persona_accuracy":
            float(
                stable_min[
                    "ridge_accuracy_mean"
                ]
            ),
    },

    "baseline_definition":
        "Content-conditioned majority persona "
        "estimated from the 30k attacker-training "
        "split and evaluated on validation.",

    "threshold_fixed_before_leakage_results":
        True,

    "model_retrained":
        False,

    "adv_v2_retuned":
        False,

    "p_values":
        False,

    "test_split_used":
        False,

    "tables": {
        "all147":
            str(all_path),

        "content_summary":
            str(content_summary_path),

        "stable30":
            str(stable_path),

        "support_groups":
            str(group_path),
    },
}

summary_path = (
    SUMMARY
    / "E6_03_FINAL_SUMMARY_V001.json"
)

summary_path.write_text(
    json.dumps(
        obj,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console output (%)
# ============================================================

show = stable[
    [
        "content_class",
        "mean_val_samples",
        "ridge_accuracy_mean",
        "ridge_accuracy_sd",
        "majority_baseline_mean",
        "excess_over_baseline_mean",
        "delta_from_global_mean",
    ]
].copy()

for col in [
    "ridge_accuracy_mean",
    "ridge_accuracy_sd",
    "majority_baseline_mean",
    "excess_over_baseline_mean",
    "delta_from_global_mean",
]:
    show[col] *= 100.0


print()
print("=" * 108)
print("E6_03 — CONTENT-STRATIFIED PERSONA LEAKAGE")
print("=" * 108)

print()
print("STABLE 30 CONTENT CLASSES — RANKED BY PERSONA ACCURACY (%)")
print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 108)
print("PRIMARY SUMMARY")
print("=" * 108)

print(
    f"Stable-content macro persona accuracy : "
    f"{100*stable_macro:.4f}%"
)

print(
    f"SD across stable content classes      : "
    f"{100*stable_sd_across_content:.4f} pp"
)

print(
    f"Stable macro excess over baseline     : "
    f"{100*stable_excess_macro:+.4f} pp"
)

print(
    f"Highest stable content class          : "
    f"{int(stable_max['content_class'])}"
)

print(
    f"Highest stable persona accuracy       : "
    f"{100*float(stable_max['ridge_accuracy_mean']):.4f}%"
)

print(
    f"Lowest stable content class           : "
    f"{int(stable_min['content_class'])}"
)

print(
    f"Lowest stable persona accuracy        : "
    f"{100*float(stable_min['ridge_accuracy_mean']):.4f}%"
)

print(
    f"Stable classes above global accuracy  : "
    f"{stable_above_global}/30"
)

print(
    f"Stable classes below global accuracy  : "
    f"{stable_below_global}/30"
)

print()
print("ALL OBSERVED CONTENT CLASSES : 49")
print("STABLE PRIMARY CLASSES       : 30")
print("LOW/MODERATE                 : DESCRIPTIVE ONLY")
print("P-VALUES                     : FALSE")
print("TEST USED                    : FALSE")
print("=" * 108)
