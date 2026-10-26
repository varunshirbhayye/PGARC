#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics
from collections import Counter


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

# ============================================================
# Task-14 fixed probe results
# ============================================================

T14_RUN_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_FIXED_PROBE"
    / "runs"
)

T14_STATUS_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_FIXED_PROBE"
    / "status"
)

# ============================================================
# Existing authoritative PGARC E9 results
# ============================================================

PGARC_RUN_ROOT = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

# ============================================================
# Output
# ============================================================

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_AGGREGATE"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

CONTROLS = [
    "RANDOM_BOTTLENECK",
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
]

VARIANTS = (
    CONTROLS
    + ["PGARC"]
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

EXPECTED_TRAIN = 30000
EXPECTED_VAL = 10000
EXPECTED_DIM = 128
EXPECTED_ATTACKER_SEED = 42
EXPECTED_REP = "ZC_FINAL_ADVV2"


# ============================================================
# Helpers
# ============================================================

def pct(x):
    return 100.0 * float(x)


def mean_sd(values):

    values = [
        float(x)
        for x in values
    ]

    return (
        statistics.mean(values),
        statistics.stdev(values)
        if len(values) > 1
        else 0.0,
    )


def write_csv(
    path,
    rows,
):

    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def read_metrics_file(
    path,
    variant,
    architecture,
    model_seed,
    attacker,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    with path.open(
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    matches = [
        row
        for row in rows
        if row.get(
            "representation"
        ) == EXPECTED_REP
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{path}: expected one "
            f"{EXPECTED_REP} row; "
            f"found {len(matches)}"
        )

    row = matches[0]

    # ========================================================
    # Frozen-protocol audit
    # ========================================================

    if int(
        row["seed"]
    ) != EXPECTED_ATTACKER_SEED:

        raise RuntimeError(
            f"{path}: attacker seed "
            f"{row['seed']} != 42"
        )

    if int(
        row["train_samples"]
    ) != EXPECTED_TRAIN:

        raise RuntimeError(
            f"{path}: train_samples mismatch"
        )

    if int(
        row["val_samples"]
    ) != EXPECTED_VAL:

        raise RuntimeError(
            f"{path}: val_samples mismatch"
        )

    if int(
        row["dimension"]
    ) != EXPECTED_DIM:

        raise RuntimeError(
            f"{path}: dimension mismatch"
        )

    p = float(
        row[
            "persona_accuracy"
        ]
    )

    c = float(
        row[
            "content_accuracy"
        ]
    )

    if not (
        0.0 <= p <= 1.0
    ):
        raise RuntimeError(
            f"Bad persona accuracy: {path}"
        )

    if not (
        0.0 <= c <= 1.0
    ):
        raise RuntimeError(
            f"Bad content accuracy: {path}"
        )

    return {
        "variant":
            variant,

        "architecture":
            architecture,

        "model_seed":
            model_seed,

        "attacker":
            attacker,

        "attacker_seed":
            EXPECTED_ATTACKER_SEED,

        "representation":
            EXPECTED_REP,

        "train_samples":
            EXPECTED_TRAIN,

        "val_samples":
            EXPECTED_VAL,

        "dimension":
            EXPECTED_DIM,

        "persona_accuracy":
            p,

        "persona_accuracy_pct":
            pct(p),

        "persona_balanced_accuracy":
            float(
                row[
                    "persona_balanced_accuracy"
                ]
            ),

        "persona_macro_f1":
            float(
                row[
                    "persona_macro_f1"
                ]
            ),

        "content_accuracy":
            c,

        "content_accuracy_pct":
            pct(c),

        "content_balanced_accuracy":
            float(
                row[
                    "content_balanced_accuracy"
                ]
            ),

        "content_macro_f1":
            float(
                row[
                    "content_macro_f1"
                ]
            ),

        "metrics_path":
            str(path),
    }


def task14_metrics_path(
    control,
    architecture,
    seed,
    attacker,
):

    return (
        T14_RUN_ROOT
        / control
        / f"PROCESS_S{seed}"
        / architecture
        / f"S{seed}"
        / attacker
        / "metrics.csv"
    )


def pgarc_metrics_path(
    architecture,
    seed,
    attacker,
):

    return (
        PGARC_RUN_ROOT
        / architecture
        / f"S{seed}"
        / attacker
        / "metrics.csv"
    )


# ============================================================
# Main
# ============================================================

def main():

    audit_lines = []

    def audit(msg):
        print(msg)
        audit_lines.append(msg)

    audit(
        "=" * 120
    )

    audit(
        "TCSS-14 MECHANISM CONTROL "
        "FINAL AGGREGATION"
    )

    audit(
        "=" * 120
    )

    audit(
        "Protocol: fixed 30k train / "
        "10k validation / attacker seed 42"
    )

    audit(
        "Metrics: P_worst=max persona accuracy; "
        "C_best=max content accuracy"
    )

    audit(
        "Seed summary: mean ± sample SD "
        "over model seeds 42/43/44"
    )

    audit(
        "Legacy test used: FALSE"
    )

    # ========================================================
    # Verify completion markers
    # ========================================================

    for seed in SEEDS:

        status_path = (
            T14_STATUS_ROOT
            / (
                f"SEED_{seed}_"
                "ALL_FIXED_PROBES_DONE.json"
            )
        )

        if not status_path.exists():

            raise FileNotFoundError(
                status_path
            )

        status = json.loads(
            status_path.read_text()
        )

        if status.get(
            "status"
        ) != "PASS":

            raise RuntimeError(
                f"S{seed} status != PASS"
            )

        if int(
            status.get(
                "evaluations",
                -1,
            )
        ) != 60:

            raise RuntimeError(
                f"S{seed}: expected "
                "60 evaluations"
            )

        if status.get(
            "legacy_test_used"
        ) is not False:

            raise RuntimeError(
                f"S{seed}: legacy test flag bad"
            )

        audit(
            f"STATUS PASS | S{seed} | "
            "60/60 Task-14 evaluations"
        )

    # ========================================================
    # Read Task-14 controls = 180 rows
    # ========================================================

    attacker_rows = []

    for control in CONTROLS:

        for architecture in ARCHES:

            for seed in SEEDS:

                for attacker in ATTACKERS:

                    path = (
                        task14_metrics_path(
                            control,
                            architecture,
                            seed,
                            attacker,
                        )
                    )

                    attacker_rows.append(
                        read_metrics_file(
                            path,
                            control,
                            architecture,
                            seed,
                            attacker,
                        )
                    )

    t14_count = len(
        attacker_rows
    )

    if t14_count != 180:

        raise RuntimeError(
            f"Expected 180 Task-14 "
            f"attacker rows; found "
            f"{t14_count}"
        )

    audit(
        "TASK14 ATTACKER FILES PASS | "
        "180/180"
    )

    # ========================================================
    # Read existing PGARC E9 = 45 rows
    # ========================================================

    pgarc_rows = []

    for architecture in ARCHES:

        for seed in SEEDS:

            for attacker in ATTACKERS:

                path = (
                    pgarc_metrics_path(
                        architecture,
                        seed,
                        attacker,
                    )
                )

                pgarc_rows.append(
                    read_metrics_file(
                        path,
                        "PGARC",
                        architecture,
                        seed,
                        attacker,
                    )
                )

    if len(
        pgarc_rows
    ) != 45:

        raise RuntimeError(
            "Expected 45 PGARC rows"
        )

    audit(
        "PGARC REFERENCE FILES PASS | "
        "45/45"
    )

    all_attacker_rows = (
        attacker_rows
        + pgarc_rows
    )

    write_csv(
        OUT
        / "attacker_level_results.csv",
        all_attacker_rows,
    )

    # ========================================================
    # Per-seed summaries
    # ========================================================

    per_seed_rows = []

    for architecture in ARCHES:

        for variant in VARIANTS:

            for seed in SEEDS:

                subset = [
                    row
                    for row in all_attacker_rows
                    if (
                        row[
                            "architecture"
                        ]
                        == architecture
                        and
                        row[
                            "variant"
                        ]
                        == variant
                        and
                        row[
                            "model_seed"
                        ]
                        == seed
                    )
                ]

                if len(
                    subset
                ) != 5:

                    raise RuntimeError(
                        f"{architecture} / "
                        f"{variant} / "
                        f"S{seed}: "
                        f"{len(subset)} != 5"
                    )

                by_attacker = {
                    row["attacker"]:
                        row
                    for row in subset
                }

                p_row = max(
                    subset,
                    key=lambda row:
                        row[
                            "persona_accuracy"
                        ],
                )

                c_row = max(
                    subset,
                    key=lambda row:
                        row[
                            "content_accuracy"
                        ],
                )

                result = {
                    "architecture":
                        architecture,

                    "variant":
                        variant,

                    "model_seed":
                        seed,

                    "ridge_persona_pct":
                        by_attacker[
                            "RIDGE"
                        ][
                            "persona_accuracy_pct"
                        ],

                    "logreg_persona_pct":
                        by_attacker[
                            "LOGREG"
                        ][
                            "persona_accuracy_pct"
                        ],

                    "mlp2_persona_pct":
                        by_attacker[
                            "MLP2"
                        ][
                            "persona_accuracy_pct"
                        ],

                    "mlp3_persona_pct":
                        by_attacker[
                            "MLP3"
                        ][
                            "persona_accuracy_pct"
                        ],

                    "knn5_persona_pct":
                        by_attacker[
                            "KNN5"
                        ][
                            "persona_accuracy_pct"
                        ],

                    "P_worst_pct":
                        p_row[
                            "persona_accuracy_pct"
                        ],

                    "P_worst_attacker":
                        p_row[
                            "attacker"
                        ],

                    "ridge_content_pct":
                        by_attacker[
                            "RIDGE"
                        ][
                            "content_accuracy_pct"
                        ],

                    "logreg_content_pct":
                        by_attacker[
                            "LOGREG"
                        ][
                            "content_accuracy_pct"
                        ],

                    "mlp2_content_pct":
                        by_attacker[
                            "MLP2"
                        ][
                            "content_accuracy_pct"
                        ],

                    "mlp3_content_pct":
                        by_attacker[
                            "MLP3"
                        ][
                            "content_accuracy_pct"
                        ],

                    "knn5_content_pct":
                        by_attacker[
                            "KNN5"
                        ][
                            "content_accuracy_pct"
                        ],

                    "C_best_pct":
                        c_row[
                            "content_accuracy_pct"
                        ],

                    "C_best_attacker":
                        c_row[
                            "attacker"
                        ],
                }

                per_seed_rows.append(
                    result
                )

    if len(
        per_seed_rows
    ) != 45:

        raise RuntimeError(
            f"Expected 45 per-seed rows; "
            f"found {len(per_seed_rows)}"
        )

    write_csv(
        OUT
        / "per_seed_summary.csv",
        per_seed_rows,
    )

    # ========================================================
    # Architecture × variant summaries
    # ========================================================

    summary_rows = []

    for architecture in ARCHES:

        for variant in VARIANTS:

            subset = [
                row
                for row in per_seed_rows
                if (
                    row[
                        "architecture"
                    ]
                    == architecture
                    and
                    row[
                        "variant"
                    ]
                    == variant
                )
            ]

            if len(
                subset
            ) != 3:

                raise RuntimeError(
                    f"{architecture} / "
                    f"{variant}: "
                    f"{len(subset)} seeds"
                )

            p_vals = [
                row[
                    "P_worst_pct"
                ]
                for row in subset
            ]

            c_vals = [
                row[
                    "C_best_pct"
                ]
                for row in subset
            ]

            p_mean, p_sd = (
                mean_sd(
                    p_vals
                )
            )

            c_mean, c_sd = (
                mean_sd(
                    c_vals
                )
            )

            p_attackers = Counter(
                row[
                    "P_worst_attacker"
                ]
                for row in subset
            )

            c_attackers = Counter(
                row[
                    "C_best_attacker"
                ]
                for row in subset
            )

            summary_rows.append({
                "architecture":
                    architecture,

                "variant":
                    variant,

                "n_model_seeds":
                    3,

                "P_worst_mean_pct":
                    p_mean,

                "P_worst_sd_pct":
                    p_sd,

                "P_worst_min_pct":
                    min(p_vals),

                "P_worst_max_pct":
                    max(p_vals),

                "P_worst_S42_pct":
                    next(
                        row[
                            "P_worst_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 42
                    ),

                "P_worst_S43_pct":
                    next(
                        row[
                            "P_worst_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 43
                    ),

                "P_worst_S44_pct":
                    next(
                        row[
                            "P_worst_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 44
                    ),

                "P_worst_attacker_counts":
                    json.dumps(
                        dict(
                            p_attackers
                        ),
                        sort_keys=True,
                    ),

                "C_best_mean_pct":
                    c_mean,

                "C_best_sd_pct":
                    c_sd,

                "C_best_min_pct":
                    min(c_vals),

                "C_best_max_pct":
                    max(c_vals),

                "C_best_S42_pct":
                    next(
                        row[
                            "C_best_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 42
                    ),

                "C_best_S43_pct":
                    next(
                        row[
                            "C_best_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 43
                    ),

                "C_best_S44_pct":
                    next(
                        row[
                            "C_best_pct"
                        ]
                        for row in subset
                        if row[
                            "model_seed"
                        ] == 44
                    ),

                "C_best_attacker_counts":
                    json.dumps(
                        dict(
                            c_attackers
                        ),
                        sort_keys=True,
                    ),
            })

    if len(
        summary_rows
    ) != 15:

        raise RuntimeError(
            f"Expected 15 architecture/"
            f"variant summaries; "
            f"found {len(summary_rows)}"
        )

    write_csv(
        OUT
        / "architecture_control_summary.csv",
        summary_rows,
    )

    # Same table, convenient manuscript name.
    write_csv(
        OUT
        / "task14_mechanism_table.csv",
        summary_rows,
    )

    # ========================================================
    # Compare controls directly to PGARC
    # ========================================================

    comparisons = []

    for architecture in ARCHES:

        pgarc_seed_rows = {
            row[
                "model_seed"
            ]:
                row
            for row in per_seed_rows
            if (
                row[
                    "architecture"
                ]
                == architecture
                and
                row[
                    "variant"
                ]
                == "PGARC"
            )
        }

        pgarc_summary = next(
            row
            for row in summary_rows
            if (
                row[
                    "architecture"
                ]
                == architecture
                and
                row[
                    "variant"
                ]
                == "PGARC"
            )
        )

        for control in CONTROLS:

            control_seed_rows = {
                row[
                    "model_seed"
                ]:
                    row
                for row in per_seed_rows
                if (
                    row[
                        "architecture"
                    ]
                    == architecture
                    and
                    row[
                        "variant"
                    ]
                    == control
                )
            }

            control_summary = next(
                row
                for row in summary_rows
                if (
                    row[
                        "architecture"
                    ]
                    == architecture
                    and
                    row[
                        "variant"
                    ]
                    == control
                )
            )

            delta_p = []
            delta_c = []

            for seed in SEEDS:

                delta_p.append(
                    control_seed_rows[
                        seed
                    ][
                        "P_worst_pct"
                    ]
                    -
                    pgarc_seed_rows[
                        seed
                    ][
                        "P_worst_pct"
                    ]
                )

                delta_c.append(
                    control_seed_rows[
                        seed
                    ][
                        "C_best_pct"
                    ]
                    -
                    pgarc_seed_rows[
                        seed
                    ][
                        "C_best_pct"
                    ]
                )

            dp_mean, dp_sd = (
                mean_sd(
                    delta_p
                )
            )

            dc_mean, dc_sd = (
                mean_sd(
                    delta_c
                )
            )

            comparisons.append({
                "architecture":
                    architecture,

                "control":
                    control,

                "control_P_worst_mean_pct":
                    control_summary[
                        "P_worst_mean_pct"
                    ],

                "control_P_worst_sd_pct":
                    control_summary[
                        "P_worst_sd_pct"
                    ],

                "PGARC_P_worst_mean_pct":
                    pgarc_summary[
                        "P_worst_mean_pct"
                    ],

                "PGARC_P_worst_sd_pct":
                    pgarc_summary[
                        "P_worst_sd_pct"
                    ],

                "delta_P_control_minus_PGARC_mean_pct":
                    dp_mean,

                "delta_P_control_minus_PGARC_sd_pct":
                    dp_sd,

                "control_C_best_mean_pct":
                    control_summary[
                        "C_best_mean_pct"
                    ],

                "control_C_best_sd_pct":
                    control_summary[
                        "C_best_sd_pct"
                    ],

                "PGARC_C_best_mean_pct":
                    pgarc_summary[
                        "C_best_mean_pct"
                    ],

                "PGARC_C_best_sd_pct":
                    pgarc_summary[
                        "C_best_sd_pct"
                    ],

                "delta_C_control_minus_PGARC_mean_pct":
                    dc_mean,

                "delta_C_control_minus_PGARC_sd_pct":
                    dc_sd,

                "delta_P_S42_pct":
                    delta_p[0],

                "delta_P_S43_pct":
                    delta_p[1],

                "delta_P_S44_pct":
                    delta_p[2],

                "delta_C_S42_pct":
                    delta_c[0],

                "delta_C_S43_pct":
                    delta_c[1],

                "delta_C_S44_pct":
                    delta_c[2],
            })

    if len(
        comparisons
    ) != 12:

        raise RuntimeError(
            f"Expected 12 PGARC comparisons; "
            f"found {len(comparisons)}"
        )

    write_csv(
        OUT
        / "comparison_with_pgarc.csv",
        comparisons,
    )

    # ========================================================
    # Human-readable audit
    # ========================================================

    audit("")
    audit(
        "=" * 120
    )

    audit(
        "FINAL MECHANISM TABLE"
    )

    audit(
        "=" * 120
    )

    for architecture in ARCHES:

        audit("")
        audit(
            architecture
        )

        for variant in VARIANTS:

            row = next(
                x
                for x in summary_rows
                if (
                    x[
                        "architecture"
                    ]
                    == architecture
                    and
                    x[
                        "variant"
                    ]
                    == variant
                )
            )

            audit(
                f"{variant:20s} | "
                f"P_worst="
                f"{row['P_worst_mean_pct']:.4f}"
                f" ± "
                f"{row['P_worst_sd_pct']:.4f}% "
                f"| C_best="
                f"{row['C_best_mean_pct']:.4f}"
                f" ± "
                f"{row['C_best_sd_pct']:.4f}%"
            )

    audit("")
    audit(
        "=" * 120
    )

    audit(
        "CONTROL MINUS PGARC DELTAS"
    )

    audit(
        "Negative ΔP = control has lower "
        "persona recoverability than PGARC."
    )

    audit(
        "Positive ΔC = control has higher "
        "content recoverability than PGARC."
    )

    audit(
        "=" * 120
    )

    for row in comparisons:

        audit(
            f"{row['architecture']:30s} | "
            f"{row['control']:20s} | "
            f"ΔP="
            f"{row['delta_P_control_minus_PGARC_mean_pct']:+.4f}% "
            f"| ΔC="
            f"{row['delta_C_control_minus_PGARC_mean_pct']:+.4f}%"
        )

    # ========================================================
    # Final machine-readable summary
    # ========================================================

    final_json = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_MECHANISM_CONTROLS",

        "task14_attacker_evaluations":
            180,

        "pgarc_reference_evaluations":
            45,

        "total_metric_rows_read":
            len(
                all_attacker_rows
            ),

        "architectures":
            ARCHES,

        "model_seeds":
            SEEDS,

        "controls":
            CONTROLS,

        "reference_variant":
            "PGARC",

        "attackers":
            ATTACKERS,

        "attacker_seed":
            EXPECTED_ATTACKER_SEED,

        "probe_train_samples":
            EXPECTED_TRAIN,

        "probe_val_samples":
            EXPECTED_VAL,

        "representation_dim":
            EXPECTED_DIM,

        "legacy_test_used":
            False,

        "definitions": {
            "P_worst":
                (
                    "Maximum persona validation "
                    "accuracy across the five "
                    "fixed external attackers."
                ),

            "C_best":
                (
                    "Maximum content validation "
                    "accuracy across the five "
                    "fixed external probes."
                ),

            "reported_sd":
                (
                    "Sample standard deviation "
                    "across model seeds "
                    "42/43/44."
                ),
        },

        "architecture_control_summary":
            summary_rows,

        "comparison_with_pgarc":
            comparisons,
    }

    (
        OUT
        / "TCSS_14_final_summary.json"
    ).write_text(
        json.dumps(
            final_json,
            indent=2,
        )
    )

    audit("")
    audit(
        "=" * 120
    )

    audit(
        "FINAL: PASS"
    )

    audit(
        "Task-14 controls: 180/180"
    )

    audit(
        "PGARC reference: 45/45"
    )

    audit(
        "Legacy test used: FALSE"
    )

    audit(
        "=" * 120
    )

    (
        OUT
        / "audit.txt"
    ).write_text(
        "\n".join(
            audit_lines
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
