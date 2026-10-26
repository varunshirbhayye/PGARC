#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

# Historical untouched FULL.
FULL_ROOT = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

# All new controls.
CONTROL_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_ATTACKERS"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "AGGREGATE_ALL_CONTROLS_V003"
)

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

CONTROLS = [
    "FULL",
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
    "RANDOM_BOTTLENECK",
]

ATTACKER_SEED = 42
TRAIN_N = 30000
VAL_N = 10000
DIM = 128

REPRESENTATION = (
    "ZC_FINAL_ADVV2"
)


def pct(x):
    return 100.0 * float(x)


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


def metric_path(
    control,
    arch,
    seed,
    attacker,
):

    if control == "FULL":

        return (
            FULL_ROOT
            / arch
            / f"S{seed}"
            / attacker
            / "metrics.csv"
        )

    return (
        CONTROL_ROOT
        / control
        / arch
        / f"S{seed}"
        / attacker
        / "metrics.csv"
    )


def validate_control_manifest(
    control,
    arch,
    seed,
):

    if control == "FULL":
        return

    p = (
        CONTROL_ROOT
        / control
        / arch
        / f"S{seed}"
        / "run_manifest.json"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    x = json.loads(
        p.read_text()
    )

    required = [
        x.get("status") == "PASS",

        # Earlier mechanism-control manifests store the
        # five attackers as an explicit list, whereas the
        # RANDOM_BOTTLENECK manifest additionally stores
        # num_attackers=5. Accept either provenance-equivalent
        # schema without modifying completed experiment outputs.
        (
            x.get("num_attackers") == 5
            or
            (
                isinstance(
                    x.get("attackers"),
                    list,
                )
                and
                len(
                    x.get("attackers")
                ) == 5
            )
        ),

        x.get("attacker_seed") == 42,
        x.get("fixed_train_size") == 30000,
        x.get("fixed_val_size") == 10000,
        x.get("attacker_algorithm_changed") is False,
        x.get("attacker_hyperparameters_changed") is False,
        x.get("architecture_specific_retuning") is False,
        x.get("model_seed_specific_retuning") is False,
        x.get("validation_used_for_model_selection") is False,
        x.get("legacy_test_used") is False,
        x.get("post_test_retuning") is False,
    ]

    if not all(required):

        raise RuntimeError(
            f"Bad control manifest: {p}"
        )


def read_one(
    control,
    arch,
    seed,
    attacker,
):

    p = metric_path(
        control,
        arch,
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
        if (
            row.get("representation")
            == REPRESENTATION
        )
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{p}: expected exactly one "
            f"{REPRESENTATION} row; "
            f"found {len(matches)}"
        )

    row = matches[0]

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
    ) != DIM:

        raise RuntimeError(
            f"{p}: dimension mismatch"
        )

    persona_accuracy = float(
        row["persona_accuracy"]
    )

    content_accuracy = float(
        row["content_accuracy"]
    )

    if not (
        0.0 <= persona_accuracy <= 1.0
    ):
        raise RuntimeError(
            f"{p}: invalid persona accuracy"
        )

    if not (
        0.0 <= content_accuracy <= 1.0
    ):
        raise RuntimeError(
            f"{p}: invalid content accuracy"
        )

    return {
        "control":
            control,

        "architecture":
            arch,

        "model_seed":
            seed,

        "attacker":
            attacker,

        "attacker_seed":
            ATTACKER_SEED,

        "representation":
            REPRESENTATION,

        "train_samples":
            TRAIN_N,

        "val_samples":
            VAL_N,

        "dimension":
            DIM,

        "persona_accuracy":
            persona_accuracy,

        "persona_accuracy_pct":
            pct(
                persona_accuracy
            ),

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
            content_accuracy,

        "content_accuracy_pct":
            pct(
                content_accuracy
            ),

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
            str(p),
    }


def main():

    print("=" * 165)

    print(
        "TCSS-14 FINAL FACULTY-CONTROL "
        "AGGREGATION V003"
    )

    print("=" * 165)

    print(
        "Controls      : "
        "FULL / RANDOM_WP / "
        "SCALAR_ALPHA / ALPHA1 / "
        "RANDOM_BOTTLENECK"
    )

    print(
        "Architectures : 3"
    )

    print(
        "Model seeds   : 42 / 43 / 44"
    )

    print(
        "Attackers     : "
        "RIDGE / LOGREG / "
        "MLP2 / MLP3 / KNN5"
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

    print("=" * 165)

    # ==============================================================
    # ATTACKER LEVEL — 225 rows
    # ==============================================================

    attacker_rows = []

    for control in CONTROLS:

        for arch in ARCHES:

            for seed in SEEDS:

                validate_control_manifest(
                    control,
                    arch,
                    seed,
                )

                for attacker in ATTACKERS:

                    attacker_rows.append(
                        read_one(
                            control,
                            arch,
                            seed,
                            attacker,
                        )
                    )

    expected_attacker_rows = (
        5 * 3 * 3 * 5
    )

    if len(
        attacker_rows
    ) != expected_attacker_rows:

        raise RuntimeError(
            f"Expected "
            f"{expected_attacker_rows} "
            f"attacker rows; found "
            f"{len(attacker_rows)}"
        )

    # ==============================================================
    # PER-SEED ENDPOINTS — 45 rows
    # ==============================================================

    seed_rows = []

    for control in CONTROLS:

        for arch in ARCHES:

            for seed in SEEDS:

                subset = [
                    row
                    for row in attacker_rows
                    if (
                        row["control"]
                        == control
                        and
                        row["architecture"]
                        == arch
                        and
                        row["model_seed"]
                        == seed
                    )
                ]

                if len(subset) != 5:

                    raise RuntimeError(
                        f"{control} {arch} "
                        f"S{seed}: expected "
                        f"5 attackers"
                    )

                by_attacker = {
                    row["attacker"]:
                        row
                    for row in subset
                }

                # Exact historical definition.
                p_worst = max(
                    subset,
                    key=lambda x:
                        x[
                            "persona_accuracy"
                        ],
                )

                # Exact historical definition.
                c_best = max(
                    subset,
                    key=lambda x:
                        x[
                            "content_accuracy"
                        ],
                )

                seed_rows.append({

                    "control":
                        control,

                    "architecture":
                        arch,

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
                        p_worst[
                            "persona_accuracy_pct"
                        ],

                    "P_worst_attacker":
                        p_worst[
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
                        c_best[
                            "content_accuracy_pct"
                        ],

                    "C_best_attacker":
                        c_best[
                            "attacker"
                        ],
                })

    if len(seed_rows) != 45:

        raise RuntimeError(
            f"Expected 45 per-seed rows; "
            f"found {len(seed_rows)}"
        )

    # ==============================================================
    # ARCHITECTURE × CONTROL — 15 rows
    # ==============================================================

    architecture_rows = []

    for arch in ARCHES:

        full_rows = [
            row
            for row in seed_rows
            if (
                row["control"]
                == "FULL"
                and
                row["architecture"]
                == arch
            )
        ]

        if len(full_rows) != 3:

            raise RuntimeError(
                f"{arch}: FULL missing seeds"
            )

        full_p_mean, _ = mean_sd(
            [
                row[
                    "P_worst_pct"
                ]
                for row in full_rows
            ]
        )

        full_c_mean, _ = mean_sd(
            [
                row[
                    "C_best_pct"
                ]
                for row in full_rows
            ]
        )

        for control in CONTROLS:

            subset = [
                row
                for row in seed_rows
                if (
                    row["control"]
                    == control
                    and
                    row["architecture"]
                    == arch
                )
            ]

            if len(subset) != 3:

                raise RuntimeError(
                    f"{control} {arch}: "
                    f"expected 3 seeds"
                )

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

            p_mean, p_sd = mean_sd(
                p_values
            )

            c_mean, c_sd = mean_sd(
                c_values
            )

            row = {
                "control":
                    control,

                "architecture":
                    arch,

                "P_worst_mean_pct":
                    p_mean,

                "P_worst_sd_pct":
                    p_sd,

                "P_worst_min_pct":
                    min(p_values),

                "P_worst_max_pct":
                    max(p_values),

                "C_best_mean_pct":
                    c_mean,

                "C_best_sd_pct":
                    c_sd,

                "C_best_min_pct":
                    min(c_values),

                "C_best_max_pct":
                    max(c_values),

                # Descriptive only.
                "delta_P_vs_FULL_pp":
                    p_mean
                    - full_p_mean,

                # Descriptive only.
                "delta_C_vs_FULL_pp":
                    c_mean
                    - full_c_mean,
            }

            # Per-attacker architecture means.
            for attacker in ATTACKERS:

                rows_a = [
                    x
                    for x in attacker_rows
                    if (
                        x["control"]
                        == control
                        and
                        x["architecture"]
                        == arch
                        and
                        x["attacker"]
                        == attacker
                    )
                ]

                if len(rows_a) != 3:

                    raise RuntimeError(
                        f"{control} {arch} "
                        f"{attacker}: expected "
                        f"3 rows"
                    )

                row[
                    attacker.lower()
                    + "_persona_mean_pct"
                ] = statistics.mean(
                    x[
                        "persona_accuracy_pct"
                    ]
                    for x in rows_a
                )

                row[
                    attacker.lower()
                    + "_content_mean_pct"
                ] = statistics.mean(
                    x[
                        "content_accuracy_pct"
                    ]
                    for x in rows_a
                )

            architecture_rows.append(
                row
            )

    if len(
        architecture_rows
    ) != 15:

        raise RuntimeError(
            f"Expected 15 architecture "
            f"rows; found "
            f"{len(architecture_rows)}"
        )

    # ==============================================================
    # DESCRIPTIVE CROSS-ARCHITECTURE DELTAS
    #
    # These are NOT inferential statistics.
    # ==============================================================

    cross_arch_rows = []

    for control in CONTROLS:

        subset = [
            row
            for row in architecture_rows
            if row[
                "control"
            ] == control
        ]

        if len(subset) != 3:

            raise RuntimeError(
                f"{control}: expected "
                f"3 architecture rows"
            )

        cross_arch_rows.append({

            "control":
                control,

            "mean_architecture_P_worst_pct":
                statistics.mean(
                    row[
                        "P_worst_mean_pct"
                    ]
                    for row in subset
                ),

            "mean_architecture_C_best_pct":
                statistics.mean(
                    row[
                        "C_best_mean_pct"
                    ]
                    for row in subset
                ),

            "mean_delta_P_vs_FULL_pp":
                statistics.mean(
                    row[
                        "delta_P_vs_FULL_pp"
                    ]
                    for row in subset
                ),

            "mean_delta_C_vs_FULL_pp":
                statistics.mean(
                    row[
                        "delta_C_vs_FULL_pp"
                    ]
                    for row in subset
                ),
        })

    # ==============================================================
    # SAVE
    # ==============================================================

    write_csv(
        RESULT_ROOT
        / "attacker_results.csv",
        attacker_rows,
    )

    write_csv(
        RESULT_ROOT
        / "per_seed_summary.csv",
        seed_rows,
    )

    write_csv(
        RESULT_ROOT
        / "architecture_summary.csv",
        architecture_rows,
    )

    write_csv(
        RESULT_ROOT
        / "cross_architecture_descriptive.csv",
        cross_arch_rows,
    )

    # Paper-facing compact table.
    paper_rows = []

    for row in architecture_rows:

        paper_rows.append({

            "architecture":
                row[
                    "architecture"
                ],

            "control":
                row[
                    "control"
                ],

            "P_worst_mean_pct":
                row[
                    "P_worst_mean_pct"
                ],

            "P_worst_sd_pct":
                row[
                    "P_worst_sd_pct"
                ],

            "C_best_mean_pct":
                row[
                    "C_best_mean_pct"
                ],

            "C_best_sd_pct":
                row[
                    "C_best_sd_pct"
                ],

            "delta_P_vs_FULL_pp":
                row[
                    "delta_P_vs_FULL_pp"
                ],

            "delta_C_vs_FULL_pp":
                row[
                    "delta_C_vs_FULL_pp"
                ],
        })

    write_csv(
        RESULT_ROOT
        / "faculty_control_table.csv",
        paper_rows,
    )

    manifest = {

        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "FINAL_ALL_CONTROL_AGGREGATION",

        "version":
            "V003",

        "controls":
            CONTROLS,

        "architectures":
            ARCHES,

        "model_seeds":
            SEEDS,

        "attackers":
            ATTACKERS,

        "attacker_seed":
            42,

        "fixed_train_size":
            30000,

        "fixed_val_size":
            10000,

        "representation":
            REPRESENTATION,

        "P_worst_definition":
            (
                "maximum persona accuracy "
                "across RIDGE, LOGREG, "
                "MLP2, MLP3, KNN5"
            ),

        "C_best_definition":
            (
                "maximum content accuracy "
                "across RIDGE, LOGREG, "
                "MLP2, MLP3, KNN5"
            ),

        "seed_summary":
            (
                "mean and sample standard "
                "deviation across model seeds "
                "42, 43, 44"
            ),

        "historical_full_retrained":
            False,

        "historical_full_attacker_rows":
            45,

        "new_mechanism_control_attacker_rows":
            135,

        "random_bottleneck_attacker_rows":
            45,

        "total_attacker_rows":
            225,

        "total_seed_rows":
            45,

        "total_architecture_rows":
            15,

        "random_bottleneck_role":
            "structural compression baseline",

        "random_bottleneck_is_component_ablation":
            False,

        "cross_architecture_summary_is_descriptive_only":
            True,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,
    }

    (
        RESULT_ROOT
        / "aggregate_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    # ==============================================================
    # CONSOLE
    # ==============================================================

    print()
    print("=" * 165)

    print(
        "FINAL TASK-14 FACULTY-CONTROL TABLE"
    )

    print(
        "MEAN ± SAMPLE SD ACROSS "
        "MODEL SEEDS 42/43/44"
    )

    print("=" * 165)

    for arch in ARCHES:

        print()
        print(arch)

        for control in CONTROLS:

            row = next(
                x
                for x
                in architecture_rows
                if (
                    x["architecture"]
                    == arch
                    and
                    x["control"]
                    == control
                )
            )

            print(
                f"  {control:20s} | "
                f"P_worst="
                f"{row['P_worst_mean_pct']:.4f}% "
                f"± "
                f"{row['P_worst_sd_pct']:.4f} pp | "
                f"C_best="
                f"{row['C_best_mean_pct']:.4f}% "
                f"± "
                f"{row['C_best_sd_pct']:.4f} pp | "
                f"dP="
                f"{row['delta_P_vs_FULL_pp']:+.4f} pp | "
                f"dC="
                f"{row['delta_C_vs_FULL_pp']:+.4f} pp"
            )

    print()
    print("=" * 165)

    print(
        "DESCRIPTIVE CROSS-ARCHITECTURE DELTAS"
    )

    print(
        "(NOT inferential statistics)"
    )

    print("=" * 165)

    for row in cross_arch_rows:

        print(
            f"{row['control']:20s} | "
            f"mean dP="
            f"{row['mean_delta_P_vs_FULL_pp']:+.4f} pp | "
            f"mean dC="
            f"{row['mean_delta_C_vs_FULL_pp']:+.4f} pp"
        )

    print()
    print("=" * 165)

    print(
        "ATTACKER ROWS :",
        len(attacker_rows),
    )

    print(
        "SEED ROWS     :",
        len(seed_rows),
    )

    print(
        "ARCH ROWS     :",
        len(architecture_rows),
    )

    print(
        "FULL RETRAINED: FALSE"
    )

    print(
        "LEGACY TEST   : FALSE"
    )

    print(
        "FINAL: PASS"
    )

    print("=" * 165)


if __name__ == "__main__":
    main()
