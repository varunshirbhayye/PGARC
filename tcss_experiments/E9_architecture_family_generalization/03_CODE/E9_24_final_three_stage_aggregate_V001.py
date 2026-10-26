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

RAW_GATE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_23_RAW_GATE_EXTERNAL_ATTACKERS_V001"
)

FINAL_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

OUT = (
    E9
    / "06_RESULTS"
    / "E9_24_FINAL_THREE_STAGE_AGGREGATE_V001"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ======================================================================
# LOCKED CONFIG
# ======================================================================

CONDITIONS = [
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

STAGES = [
    "H_RAW",
    "ZC_GATE",
    "ZC_FINAL_ADVV2",
]

ATTACKER_SEED = 42
TRAIN_N = 30000
VAL_N = 10000


# ======================================================================
# HELPERS
# ======================================================================

def mean_sd(values):

    values = [
        float(v)
        for v in values
    ]

    return (
        statistics.mean(values),
        statistics.stdev(values)
        if len(values) > 1
        else 0.0,
    )


def write_csv(path, rows):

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


def metrics_path(
    stage,
    condition,
    seed,
    attacker,
):

    if stage == "H_RAW":

        # H_RAW is byte-identical across model seeds.
        # It was therefore evaluated only once at S42.
        return (
            RAW_GATE_ROOT
            / "H_RAW"
            / condition
            / "S42"
            / attacker
            / "metrics.csv"
        )

    if stage == "ZC_GATE":

        return (
            RAW_GATE_ROOT
            / "ZC_GATE"
            / condition
            / f"S{seed}"
            / attacker
            / "metrics.csv"
        )

    if stage == "ZC_FINAL_ADVV2":

        return (
            FINAL_ROOT
            / condition
            / f"S{seed}"
            / attacker
            / "metrics.csv"
        )

    raise RuntimeError(
        f"Unknown stage: {stage}"
    )


def expected_dimension(stage):

    if stage == "H_RAW":
        return 768

    return 128


def read_metric(
    stage,
    condition,
    seed,
    attacker,
):

    p = metrics_path(
        stage,
        condition,
        seed,
        attacker,
    )

    if not p.exists():

        raise FileNotFoundError(p)

    with p.open(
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
        ) == stage
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{p}: expected exactly one "
            f"{stage} row; found {len(matches)}"
        )

    row = matches[0]

    # --------------------------------------------------------------
    # Protocol audits
    # --------------------------------------------------------------

    if int(
        row["seed"]
    ) != ATTACKER_SEED:

        raise RuntimeError(
            f"{p}: attacker seed != 42"
        )

    if int(
        row["train_samples"]
    ) != TRAIN_N:

        raise RuntimeError(
            f"{p}: train size mismatch"
        )

    if int(
        row["val_samples"]
    ) != VAL_N:

        raise RuntimeError(
            f"{p}: val size mismatch"
        )

    if int(
        row["dimension"]
    ) != expected_dimension(stage):

        raise RuntimeError(
            f"{p}: dimension mismatch"
        )

    persona = float(
        row["persona_accuracy"]
    )

    content = float(
        row["content_accuracy"]
    )

    if not (
        0.0 <= persona <= 1.0
    ):

        raise RuntimeError(
            f"{p}: invalid persona accuracy"
        )

    if not (
        0.0 <= content <= 1.0
    ):

        raise RuntimeError(
            f"{p}: invalid content accuracy"
        )

    return {

        "stage":
            stage,

        "condition":
            condition,

        "model_seed":
            seed,

        "attacker":
            attacker,

        "persona_pct":
            100.0 * persona,

        "content_pct":
            100.0 * content,

        "persona_balanced_pct":
            100.0 * float(
                row[
                    "persona_balanced_accuracy"
                ]
            ),

        "content_balanced_pct":
            100.0 * float(
                row[
                    "content_balanced_accuracy"
                ]
            ),

        "metrics_path":
            str(p),
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 180)
    print(
        "E9_24 — FINAL THREE-STAGE "
        "ARCHITECTURE-GENERALIZATION AGGREGATION"
    )
    print("=" * 180)

    print(
        "Stages        : "
        "H_RAW -> ZC_GATE -> ZC_FINAL_ADVV2"
    )

    print(
        "Attackers     : "
        "RIDGE / LOGREG / MLP2 / MLP3 / KNN5"
    )

    print(
        "Attacker seed : 42 FIXED"
    )

    print(
        "Probe train   : 30000 FIXED"
    )

    print(
        "Probe val     : 10000 FIXED"
    )

    print(
        "Legacy test   : FALSE"
    )

    print("=" * 180)

    # ==============================================================
    # ATTACKER-LEVEL RESULTS
    # ==============================================================

    attacker_rows = []

    for condition in CONDITIONS:

        for seed in SEEDS:

            for stage in STAGES:

                for attacker in ATTACKERS:

                    attacker_rows.append(
                        read_metric(
                            stage,
                            condition,
                            seed,
                            attacker,
                        )
                    )

    expected = (
        3
        * 3
        * 3
        * 5
    )

    if len(
        attacker_rows
    ) != expected:

        raise RuntimeError(
            f"Expected {expected} logical "
            f"attacker rows; got "
            f"{len(attacker_rows)}"
        )

    # ==============================================================
    # PER-SEED / PER-STAGE SUMMARIES
    # ==============================================================

    stage_rows = []

    for condition in CONDITIONS:

        for seed in SEEDS:

            for stage in STAGES:

                subset = [
                    r
                    for r in attacker_rows
                    if (
                        r["condition"]
                        == condition
                        and
                        r["model_seed"]
                        == seed
                        and
                        r["stage"]
                        == stage
                    )
                ]

                if len(subset) != 5:

                    raise RuntimeError(
                        f"{condition} S{seed} "
                        f"{stage}: expected "
                        f"5 attackers"
                    )

                p_row = max(
                    subset,
                    key=lambda x:
                        x["persona_pct"],
                )

                c_row = max(
                    subset,
                    key=lambda x:
                        x["content_pct"],
                )

                stage_rows.append({

                    "condition":
                        condition,

                    "model_seed":
                        seed,

                    "stage":
                        stage,

                    "P_worst_pct":
                        p_row[
                            "persona_pct"
                        ],

                    "P_worst_attacker":
                        p_row[
                            "attacker"
                        ],

                    "C_best_pct":
                        c_row[
                            "content_pct"
                        ],

                    "C_best_attacker":
                        c_row[
                            "attacker"
                        ],
                })

    # ==============================================================
    # THREE-STAGE PER-SEED COMPARISON
    # ==============================================================

    comparison_rows = []

    print()
    print("=" * 180)
    print(
        "PER-SEED THREE-STAGE RESULTS"
    )
    print("=" * 180)

    for condition in CONDITIONS:

        print()
        print("#" * 180)
        print(condition)
        print("#" * 180)

        for seed in SEEDS:

            srows = {
                row["stage"]:
                    row
                for row in stage_rows
                if (
                    row["condition"]
                    == condition
                    and
                    row["model_seed"]
                    == seed
                )
            }

            raw = srows[
                "H_RAW"
            ]

            gate = srows[
                "ZC_GATE"
            ]

            final = srows[
                "ZC_FINAL_ADVV2"
            ]

            row = {

                "condition":
                    condition,

                "model_seed":
                    seed,

                # --------------------------------------------------
                # Absolute stage results
                # --------------------------------------------------

                "P_raw_pct":
                    raw[
                        "P_worst_pct"
                    ],

                "P_raw_attacker":
                    raw[
                        "P_worst_attacker"
                    ],

                "P_gate_pct":
                    gate[
                        "P_worst_pct"
                    ],

                "P_gate_attacker":
                    gate[
                        "P_worst_attacker"
                    ],

                "P_final_pct":
                    final[
                        "P_worst_pct"
                    ],

                "P_final_attacker":
                    final[
                        "P_worst_attacker"
                    ],

                "C_raw_pct":
                    raw[
                        "C_best_pct"
                    ],

                "C_raw_attacker":
                    raw[
                        "C_best_attacker"
                    ],

                "C_gate_pct":
                    gate[
                        "C_best_pct"
                    ],

                "C_gate_attacker":
                    gate[
                        "C_best_attacker"
                    ],

                "C_final_pct":
                    final[
                        "C_best_pct"
                    ],

                "C_final_attacker":
                    final[
                        "C_best_attacker"
                    ],

                # --------------------------------------------------
                # Privacy reductions:
                # positive = better persona suppression
                # --------------------------------------------------

                "P_reduction_raw_to_gate_pp":
                    (
                        raw[
                            "P_worst_pct"
                        ]
                        -
                        gate[
                            "P_worst_pct"
                        ]
                    ),

                "P_reduction_gate_to_final_pp":
                    (
                        gate[
                            "P_worst_pct"
                        ]
                        -
                        final[
                            "P_worst_pct"
                        ]
                    ),

                "P_reduction_raw_to_final_pp":
                    (
                        raw[
                            "P_worst_pct"
                        ]
                        -
                        final[
                            "P_worst_pct"
                        ]
                    ),

                # --------------------------------------------------
                # Utility changes:
                # positive = better content recovery
                # --------------------------------------------------

                "C_change_raw_to_gate_pp":
                    (
                        gate[
                            "C_best_pct"
                        ]
                        -
                        raw[
                            "C_best_pct"
                        ]
                    ),

                "C_change_gate_to_final_pp":
                    (
                        final[
                            "C_best_pct"
                        ]
                        -
                        gate[
                            "C_best_pct"
                        ]
                    ),

                "C_change_raw_to_final_pp":
                    (
                        final[
                            "C_best_pct"
                        ]
                        -
                        raw[
                            "C_best_pct"
                        ]
                    ),
            }

            comparison_rows.append(row)

            print(
                f"S{seed} | "
                f"P: "
                f"{row['P_raw_pct']:.4f}% "
                f"-> "
                f"{row['P_gate_pct']:.4f}% "
                f"-> "
                f"{row['P_final_pct']:.4f}% "
                f"| Raw->Final "
                f"reduction="
                f"{row['P_reduction_raw_to_final_pp']:+.4f} pp "
                f"| Gate->Final "
                f"reduction="
                f"{row['P_reduction_gate_to_final_pp']:+.4f} pp"
            )

            print(
                f"    | "
                f"C: "
                f"{row['C_raw_pct']:.4f}% "
                f"-> "
                f"{row['C_gate_pct']:.4f}% "
                f"-> "
                f"{row['C_final_pct']:.4f}% "
                f"| Raw->Final "
                f"change="
                f"{row['C_change_raw_to_final_pp']:+.4f} pp "
                f"| Gate->Final "
                f"change="
                f"{row['C_change_gate_to_final_pp']:+.4f} pp"
            )

    # ==============================================================
    # ARCHITECTURE SUMMARY
    # ==============================================================

    architecture_rows = []

    print()
    print("=" * 180)
    print(
        "ARCHITECTURE SUMMARY — "
        "MEAN ± SAMPLE SD ACROSS MODEL SEEDS"
    )
    print("=" * 180)

    for condition in CONDITIONS:

        subset = [
            r
            for r in comparison_rows
            if r["condition"]
            == condition
        ]

        def collect(key):

            return [
                r[key]
                for r in subset
            ]

        p_raw_m, p_raw_sd = (
            mean_sd(
                collect(
                    "P_raw_pct"
                )
            )
        )

        p_gate_m, p_gate_sd = (
            mean_sd(
                collect(
                    "P_gate_pct"
                )
            )
        )

        p_final_m, p_final_sd = (
            mean_sd(
                collect(
                    "P_final_pct"
                )
            )
        )

        c_raw_m, c_raw_sd = (
            mean_sd(
                collect(
                    "C_raw_pct"
                )
            )
        )

        c_gate_m, c_gate_sd = (
            mean_sd(
                collect(
                    "C_gate_pct"
                )
            )
        )

        c_final_m, c_final_sd = (
            mean_sd(
                collect(
                    "C_final_pct"
                )
            )
        )

        p_rg_m, p_rg_sd = (
            mean_sd(
                collect(
                    "P_reduction_raw_to_gate_pp"
                )
            )
        )

        p_gf_m, p_gf_sd = (
            mean_sd(
                collect(
                    "P_reduction_gate_to_final_pp"
                )
            )
        )

        p_rf_m, p_rf_sd = (
            mean_sd(
                collect(
                    "P_reduction_raw_to_final_pp"
                )
            )
        )

        c_rg_m, c_rg_sd = (
            mean_sd(
                collect(
                    "C_change_raw_to_gate_pp"
                )
            )
        )

        c_gf_m, c_gf_sd = (
            mean_sd(
                collect(
                    "C_change_gate_to_final_pp"
                )
            )
        )

        c_rf_m, c_rf_sd = (
            mean_sd(
                collect(
                    "C_change_raw_to_final_pp"
                )
            )
        )

        arch = {

            "condition":
                condition,

            "P_raw_mean_pct":
                p_raw_m,

            "P_raw_sd_pct":
                p_raw_sd,

            "P_gate_mean_pct":
                p_gate_m,

            "P_gate_sd_pct":
                p_gate_sd,

            "P_final_mean_pct":
                p_final_m,

            "P_final_sd_pct":
                p_final_sd,

            "C_raw_mean_pct":
                c_raw_m,

            "C_raw_sd_pct":
                c_raw_sd,

            "C_gate_mean_pct":
                c_gate_m,

            "C_gate_sd_pct":
                c_gate_sd,

            "C_final_mean_pct":
                c_final_m,

            "C_final_sd_pct":
                c_final_sd,

            "P_reduction_raw_to_gate_mean_pp":
                p_rg_m,

            "P_reduction_raw_to_gate_sd_pp":
                p_rg_sd,

            "P_reduction_gate_to_final_mean_pp":
                p_gf_m,

            "P_reduction_gate_to_final_sd_pp":
                p_gf_sd,

            "P_reduction_raw_to_final_mean_pp":
                p_rf_m,

            "P_reduction_raw_to_final_sd_pp":
                p_rf_sd,

            "C_change_raw_to_gate_mean_pp":
                c_rg_m,

            "C_change_raw_to_gate_sd_pp":
                c_rg_sd,

            "C_change_gate_to_final_mean_pp":
                c_gf_m,

            "C_change_gate_to_final_sd_pp":
                c_gf_sd,

            "C_change_raw_to_final_mean_pp":
                c_rf_m,

            "C_change_raw_to_final_sd_pp":
                c_rf_sd,

            # Useful direct consistency checks
            "gate_to_final_privacy_improved_all_seeds":
                all(
                    r[
                        "P_reduction_gate_to_final_pp"
                    ] > 0
                    for r in subset
                ),

            "raw_to_final_privacy_improved_all_seeds":
                all(
                    r[
                        "P_reduction_raw_to_final_pp"
                    ] > 0
                    for r in subset
                ),
        }

        architecture_rows.append(
            arch
        )

        print()
        print(condition)

        print(
            f"  P_worst : "
            f"RAW "
            f"{p_raw_m:.4f}% ± {p_raw_sd:.4f} "
            f"-> GATE "
            f"{p_gate_m:.4f}% ± {p_gate_sd:.4f} "
            f"-> FINAL "
            f"{p_final_m:.4f}% ± {p_final_sd:.4f}"
        )

        print(
            f"  C_best  : "
            f"RAW "
            f"{c_raw_m:.4f}% ± {c_raw_sd:.4f} "
            f"-> GATE "
            f"{c_gate_m:.4f}% ± {c_gate_sd:.4f} "
            f"-> FINAL "
            f"{c_final_m:.4f}% ± {c_final_sd:.4f}"
        )

        print(
            f"  Privacy Raw->Final  : "
            f"{p_rf_m:+.4f} ± "
            f"{p_rf_sd:.4f} pp"
        )

        print(
            f"  Privacy Gate->Final : "
            f"{p_gf_m:+.4f} ± "
            f"{p_gf_sd:.4f} pp"
        )

        print(
            f"  Content Raw->Final  : "
            f"{c_rf_m:+.4f} ± "
            f"{c_rf_sd:.4f} pp"
        )

        print(
            f"  Content Gate->Final : "
            f"{c_gf_m:+.4f} ± "
            f"{c_gf_sd:.4f} pp"
        )

    # ==============================================================
    # CROSS-ARCHITECTURE CONSISTENCY
    # ==============================================================

    privacy_raw_final_all_arch = all(
        r[
            "P_reduction_raw_to_final_mean_pp"
        ] > 0
        for r in architecture_rows
    )

    privacy_gate_final_all_arch = all(
        r[
            "P_reduction_gate_to_final_mean_pp"
        ] > 0
        for r in architecture_rows
    )

    privacy_gate_final_all_9 = all(
        r[
            "P_reduction_gate_to_final_pp"
        ] > 0
        for r in comparison_rows
    )

    privacy_raw_final_all_9 = all(
        r[
            "P_reduction_raw_to_final_pp"
        ] > 0
        for r in comparison_rows
    )

    # ==============================================================
    # SAVE
    # ==============================================================

    write_csv(
        OUT
        / "attacker_level_all_stages.csv",
        attacker_rows,
    )

    write_csv(
        OUT
        / "stage_level_per_seed.csv",
        stage_rows,
    )

    write_csv(
        OUT
        / "three_stage_per_seed.csv",
        comparison_rows,
    )

    write_csv(
        OUT
        / "architecture_summary.csv",
        architecture_rows,
    )

    summary = {

        "experiment":
            "E9_24_FINAL_THREE_STAGE_AGGREGATE",

        "version":
            "V001",

        "stages": STAGES,

        "architectures":
            CONDITIONS,

        "model_seeds":
            SEEDS,

        "attackers":
            ATTACKERS,

        "attacker_seed":
            42,

        "probe_train_size":
            30000,

        "probe_val_size":
            10000,

        "persona_chance_pct":
            0.5,

        "architecture_results":
            architecture_rows,

        "cross_architecture_consistency": {

            "raw_to_final_privacy_improved_all_architectures":
                privacy_raw_final_all_arch,

            "raw_to_final_privacy_improved_all_9_model_instances":
                privacy_raw_final_all_9,

            "gate_to_final_privacy_improved_all_architectures":
                privacy_gate_final_all_arch,

            "gate_to_final_privacy_improved_all_9_model_instances":
                privacy_gate_final_all_9,
        },

        "claim_scope":
            (
                "Empirical post-hoc persona "
                "recoverability under five fixed "
                "attackers; not formal privacy."
            ),

        "attacker_hyperparameter_retuning":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "validation_used_for_new_model_selection":
            False,

        "legacy_test_used":
            False,
    }

    (
        OUT
        / "E9_24_final_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    # ==============================================================
    # FINAL TABLE
    # ==============================================================

    print()
    print("=" * 180)
    print(
        "E9_24 FINAL THREE-STAGE RESULTS"
    )
    print("=" * 180)

    print(
        f"{'Architecture':28s} | "
        f"{'P raw':>9s} | "
        f"{'P gate':>9s} | "
        f"{'P final':>9s} | "
        f"{'ΔP G->F':>10s} | "
        f"{'C raw':>9s} | "
        f"{'C gate':>9s} | "
        f"{'C final':>9s} | "
        f"{'ΔC G->F':>10s}"
    )

    print(
        "-" * 135
    )

    for a in architecture_rows:

        print(
            f"{a['condition']:28s} | "
            f"{a['P_raw_mean_pct']:8.4f}% | "
            f"{a['P_gate_mean_pct']:8.4f}% | "
            f"{a['P_final_mean_pct']:8.4f}% | "
            f"{a['P_reduction_gate_to_final_mean_pp']:+9.4f} | "
            f"{a['C_raw_mean_pct']:8.4f}% | "
            f"{a['C_gate_mean_pct']:8.4f}% | "
            f"{a['C_final_mean_pct']:8.4f}% | "
            f"{a['C_change_gate_to_final_mean_pp']:+9.4f}"
        )

    print()
    print(
        "RAW -> FINAL PRIVACY IMPROVED "
        "ALL ARCHITECTURES:",
        privacy_raw_final_all_arch,
    )

    print(
        "RAW -> FINAL PRIVACY IMPROVED "
        "ALL 9 MODEL INSTANCES:",
        privacy_raw_final_all_9,
    )

    print(
        "GATE -> FINAL PRIVACY IMPROVED "
        "ALL ARCHITECTURES:",
        privacy_gate_final_all_arch,
    )

    print(
        "GATE -> FINAL PRIVACY IMPROVED "
        "ALL 9 MODEL INSTANCES:",
        privacy_gate_final_all_9,
    )

    print()
    print(
        "PERSONA CHANCE LEVEL: "
        "0.5000% (Kp=200)"
    )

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
        "VALIDATION USED FOR NEW MODEL SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print()
    print("RESULT DIRECTORY:")
    print(OUT)

    print("=" * 180)


if __name__ == "__main__":
    main()
