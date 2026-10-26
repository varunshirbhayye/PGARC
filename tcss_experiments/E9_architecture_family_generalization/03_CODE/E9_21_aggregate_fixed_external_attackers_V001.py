#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

RESULT_ROOT = (
    E9
    / "06_RESULTS"
    / "E9_21_FIXED_EXTERNAL_AGGREGATE_V001"
)

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# LOCKED EXPERIMENT
# ======================================================================

CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

MODEL_SEEDS = [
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

ATTACKER_SEED = 42

EXPECTED_TRAIN_N = 30000
EXPECTED_VAL_N = 10000
EXPECTED_DIM = 128

REPRESENTATION = (
    "ZC_FINAL_ADVV2"
)


# ======================================================================
# UTILITIES
# ======================================================================

def pct(x):
    return 100.0 * float(x)


def mean_sd(values):

    values = [
        float(v)
        for v in values
    ]

    mean = statistics.mean(
        values
    )

    sd = (
        statistics.stdev(values)
        if len(values) > 1
        else 0.0
    )

    return mean, sd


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
        writer.writerows(
            rows
        )


# ======================================================================
# READ ONE ATTACKER
# ======================================================================

def read_attacker_result(
    condition,
    model_seed,
    attacker,
):

    metrics_path = (
        RUN_ROOT
        / condition
        / f"S{model_seed}"
        / attacker
        / "metrics.csv"
    )

    if not metrics_path.exists():

        raise FileNotFoundError(
            metrics_path
        )

    with metrics_path.open(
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
        ) == REPRESENTATION
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{metrics_path}: expected "
            f"exactly one "
            f"{REPRESENTATION} row; "
            f"found {len(matches)}"
        )

    row = matches[0]

    # --------------------------------------------------------------
    # Frozen protocol checks
    # --------------------------------------------------------------

    if int(
        row["seed"]
    ) != ATTACKER_SEED:

        raise RuntimeError(
            f"{metrics_path}: attacker "
            f"seed != 42"
        )

    if int(
        row["train_samples"]
    ) != EXPECTED_TRAIN_N:

        raise RuntimeError(
            f"{metrics_path}: "
            f"train_samples mismatch"
        )

    if int(
        row["val_samples"]
    ) != EXPECTED_VAL_N:

        raise RuntimeError(
            f"{metrics_path}: "
            f"val_samples mismatch"
        )

    if int(
        row["dimension"]
    ) != EXPECTED_DIM:

        raise RuntimeError(
            f"{metrics_path}: "
            f"dimension mismatch"
        )

    p_acc = float(
        row[
            "persona_accuracy"
        ]
    )

    c_acc = float(
        row[
            "content_accuracy"
        ]
    )

    if not (
        0.0 <= p_acc <= 1.0
    ):

        raise RuntimeError(
            "Invalid persona accuracy."
        )

    if not (
        0.0 <= c_acc <= 1.0
    ):

        raise RuntimeError(
            "Invalid content accuracy."
        )

    return {

        "condition":
            condition,

        "model_seed":
            model_seed,

        "attacker":
            attacker,

        "attacker_seed":
            ATTACKER_SEED,

        "representation":
            REPRESENTATION,

        "train_samples":
            int(
                row["train_samples"]
            ),

        "val_samples":
            int(
                row["val_samples"]
            ),

        "dimension":
            int(
                row["dimension"]
            ),

        "persona_accuracy":
            p_acc,

        "persona_accuracy_pct":
            pct(p_acc),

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
            c_acc,

        "content_accuracy_pct":
            pct(c_acc),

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
            str(
                metrics_path
            ),
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print(
        "=" * 170
    )

    print(
        "E9_21 — FINAL ARCHITECTURE-FAMILY "
        "EXTERNAL-PROBE AGGREGATION"
    )

    print(
        "=" * 170
    )

    print(
        "Representation : "
        "ZC_FINAL_ADVV2"
    )

    print(
        "Attackers      : "
        "RIDGE / LOGREG / MLP2 / MLP3 / KNN5"
    )

    print(
        "Attacker seed  : 42 FIXED"
    )

    print(
        "Probe train    : 30000 FIXED"
    )

    print(
        "Probe val      : 10000 FIXED"
    )

    print(
        "Legacy test    : FALSE"
    )

    print(
        "=" * 170
    )

    # ==============================================================
    # Read all 45 results
    # ==============================================================

    attacker_rows = []

    for condition in CONDITIONS:

        for model_seed in MODEL_SEEDS:

            for attacker in ATTACKERS:

                attacker_rows.append(
                    read_attacker_result(
                        condition,
                        model_seed,
                        attacker,
                    )
                )

    if len(
        attacker_rows
    ) != 45:

        raise RuntimeError(
            f"Expected 45 results, "
            f"found {len(attacker_rows)}"
        )

    # ==============================================================
    # Per-model summaries
    # ==============================================================

    model_rows = []

    for condition in CONDITIONS:

        print()
        print(
            "#" * 170
        )

        print(
            condition
        )

        print(
            "#" * 170
        )

        for model_seed in MODEL_SEEDS:

            subset = [
                row
                for row
                in attacker_rows
                if (
                    row["condition"]
                    == condition
                    and
                    row["model_seed"]
                    == model_seed
                )
            ]

            if len(subset) != 5:

                raise RuntimeError(
                    f"{condition} "
                    f"S{model_seed}: "
                    f"expected 5 attackers"
                )

            by_attacker = {
                row["attacker"]:
                    row
                for row in subset
            }

            # ------------------------------------------------------
            # P_worst
            # ------------------------------------------------------

            p_worst_row = max(
                subset,
                key=lambda x:
                    x[
                        "persona_accuracy"
                    ],
            )

            # ------------------------------------------------------
            # C_best
            # ------------------------------------------------------

            c_best_row = max(
                subset,
                key=lambda x:
                    x[
                        "content_accuracy"
                    ],
            )

            model_row = {

                "condition":
                    condition,

                "model_seed":
                    model_seed,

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
                    p_worst_row[
                        "persona_accuracy_pct"
                    ],

                "P_worst_attacker":
                    p_worst_row[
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
                    c_best_row[
                        "content_accuracy_pct"
                    ],

                "C_best_attacker":
                    c_best_row[
                        "attacker"
                    ],
            }

            model_rows.append(
                model_row
            )

            print(
                f"S{model_seed} | "
                f"P: "
                f"R={model_row['ridge_persona_pct']:.4f}% "
                f"L={model_row['logreg_persona_pct']:.4f}% "
                f"M2={model_row['mlp2_persona_pct']:.4f}% "
                f"M3={model_row['mlp3_persona_pct']:.4f}% "
                f"K={model_row['knn5_persona_pct']:.4f}% "
                f"| P_worst="
                f"{model_row['P_worst_pct']:.4f}% "
                f"({model_row['P_worst_attacker']})"
            )

            print(
                f"    | "
                f"C: "
                f"R={model_row['ridge_content_pct']:.4f}% "
                f"L={model_row['logreg_content_pct']:.4f}% "
                f"M2={model_row['mlp2_content_pct']:.4f}% "
                f"M3={model_row['mlp3_content_pct']:.4f}% "
                f"K={model_row['knn5_content_pct']:.4f}% "
                f"| C_best="
                f"{model_row['C_best_pct']:.4f}% "
                f"({model_row['C_best_attacker']})"
            )

    # ==============================================================
    # Architecture summaries
    # ==============================================================

    architecture_rows = []

    print()
    print(
        "=" * 170
    )

    print(
        "ARCHITECTURE SUMMARY — "
        "MEAN ± SAMPLE SD ACROSS MODEL SEEDS"
    )

    print(
        "=" * 170
    )

    for condition in CONDITIONS:

        subset = [
            row
            for row
            in model_rows
            if row["condition"]
            == condition
        ]

        p_values = [
            row[
                "P_worst_pct"
            ]
            for row in subset
        ]

        c_values = [
            row[
                "C_best_pct"
            ]
            for row in subset
        ]

        p_mean, p_sd = (
            mean_sd(
                p_values
            )
        )

        c_mean, c_sd = (
            mean_sd(
                c_values
            )
        )

        # ----------------------------------------------------------
        # Per-attacker architecture means
        # ----------------------------------------------------------

        attacker_persona_means = {}

        attacker_content_means = {}

        for attacker in ATTACKERS:

            rows_a = [
                row
                for row
                in attacker_rows
                if (
                    row["condition"]
                    == condition
                    and
                    row["attacker"]
                    == attacker
                )
            ]

            attacker_persona_means[
                attacker
            ] = statistics.mean(
                row[
                    "persona_accuracy_pct"
                ]
                for row in rows_a
            )

            attacker_content_means[
                attacker
            ] = statistics.mean(
                row[
                    "content_accuracy_pct"
                ]
                for row in rows_a
            )

        architecture_row = {

            "condition":
                condition,

            "P_worst_mean_pct":
                p_mean,

            "P_worst_sd_pct":
                p_sd,

            "P_worst_min_pct":
                min(
                    p_values
                ),

            "P_worst_max_pct":
                max(
                    p_values
                ),

            "C_best_mean_pct":
                c_mean,

            "C_best_sd_pct":
                c_sd,

            "C_best_min_pct":
                min(
                    c_values
                ),

            "C_best_max_pct":
                max(
                    c_values
                ),

            "ridge_persona_mean_pct":
                attacker_persona_means[
                    "RIDGE"
                ],

            "logreg_persona_mean_pct":
                attacker_persona_means[
                    "LOGREG"
                ],

            "mlp2_persona_mean_pct":
                attacker_persona_means[
                    "MLP2"
                ],

            "mlp3_persona_mean_pct":
                attacker_persona_means[
                    "MLP3"
                ],

            "knn5_persona_mean_pct":
                attacker_persona_means[
                    "KNN5"
                ],

            "ridge_content_mean_pct":
                attacker_content_means[
                    "RIDGE"
                ],

            "logreg_content_mean_pct":
                attacker_content_means[
                    "LOGREG"
                ],

            "mlp2_content_mean_pct":
                attacker_content_means[
                    "MLP2"
                ],

            "mlp3_content_mean_pct":
                attacker_content_means[
                    "MLP3"
                ],

            "knn5_content_mean_pct":
                attacker_content_means[
                    "KNN5"
                ],
        }

        architecture_rows.append(
            architecture_row
        )

        print(
            f"{condition:28s} | "
            f"P_worst="
            f"{p_mean:.4f}% ± "
            f"{p_sd:.4f} pp | "
            f"C_best="
            f"{c_mean:.4f}% ± "
            f"{c_sd:.4f} pp"
        )

    # ==============================================================
    # Overall descriptive summary
    # ==============================================================

    all_p = [
        row[
            "P_worst_pct"
        ]
        for row in model_rows
    ]

    all_c = [
        row[
            "C_best_pct"
        ]
        for row in model_rows
    ]

    overall_p_mean, \
        overall_p_sd = (
            mean_sd(
                all_p
            )
        )

    overall_c_mean, \
        overall_c_sd = (
            mean_sd(
                all_c
            )
        )

    # ==============================================================
    # Save
    # ==============================================================

    write_csv(
        RESULT_ROOT
        / "attacker_level_results.csv",
        attacker_rows,
    )

    write_csv(
        RESULT_ROOT
        / "per_model_summary.csv",
        model_rows,
    )

    write_csv(
        RESULT_ROOT
        / "architecture_summary.csv",
        architecture_rows,
    )

    summary = {

        "experiment":
            "E9_21_FIXED_EXTERNAL_AGGREGATE",

        "version":
            "V001",

        "representation":
            REPRESENTATION,

        "attacker_seed":
            42,

        "probe_train_size":
            30000,

        "probe_val_size":
            10000,

        "num_architectures":
            3,

        "num_model_seeds":
            3,

        "num_attackers":
            5,

        "num_external_evaluations":
            45,

        "chance_persona_accuracy_pct":
            0.5,

        "architecture_results":
            architecture_rows,

        "overall_descriptive": {

            "P_worst_mean_pct":
                overall_p_mean,

            "P_worst_sd_pct":
                overall_p_sd,

            "C_best_mean_pct":
                overall_c_mean,

            "C_best_sd_pct":
                overall_c_sd,
        },

        "P_worst_definition":
            (
                "maximum persona validation "
                "accuracy across RIDGE, LOGREG, "
                "MLP2, MLP3, and KNN5"
            ),

        "C_best_definition":
            (
                "maximum content validation "
                "accuracy across RIDGE, LOGREG, "
                "MLP2, MLP3, and KNN5"
            ),

        "attacker_hyperparameter_retuning":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,
    }

    (
        RESULT_ROOT
        / "E9_21_final_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    # ==============================================================
    # Final output
    # ==============================================================

    print()
    print(
        "=" * 170
    )

    print(
        "E9_21 FINAL ARCHITECTURE-GENERALIZATION RESULTS"
    )

    print(
        "=" * 170
    )

    print()

    print(
        f"{'Architecture':28s} | "
        f"{'P_worst mean ± SD':23s} | "
        f"{'C_best mean ± SD':23s}"
    )

    print(
        "-" * 84
    )

    for row in architecture_rows:

        print(
            f"{row['condition']:28s} | "
            f"{row['P_worst_mean_pct']:.4f}% "
            f"± {row['P_worst_sd_pct']:.4f} pp"
            f"{'':3s}| "
            f"{row['C_best_mean_pct']:.4f}% "
            f"± {row['C_best_sd_pct']:.4f} pp"
        )

    print()

    print(
        "OVERALL DESCRIPTIVE"
    )

    print(
        f"P_worst = "
        f"{overall_p_mean:.4f}% "
        f"± {overall_p_sd:.4f} pp"
    )

    print(
        f"C_best  = "
        f"{overall_c_mean:.4f}% "
        f"± {overall_c_sd:.4f} pp"
    )

    print()

    print(
        "Persona chance level: "
        "0.5000% (Kp=200)"
    )

    print()

    print(
        "ATTACKER RNG SEED: 42 FIXED"
    )

    print(
        "PROBE POPULATION: "
        "30000 TRAIN / 10000 VAL FIXED"
    )

    print(
        "ATTACKER HYPERPARAMETER RETUNING: FALSE"
    )

    print(
        "ARCHITECTURE-SPECIFIC RETUNING: FALSE"
    )

    print(
        "MODEL-SEED-SPECIFIC RETUNING: FALSE"
    )

    print(
        "VALIDATION USED FOR MODEL SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print()

    print(
        "RESULT DIRECTORY:"
    )

    print(
        RESULT_ROOT
    )

    print(
        "=" * 170
    )


if __name__ == "__main__":
    main()
