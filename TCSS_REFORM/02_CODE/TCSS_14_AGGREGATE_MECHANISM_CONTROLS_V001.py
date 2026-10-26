#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

# Historical FULL results — do not retrain.
FULL_ROOT = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

# New canonical controls.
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
    / "AGGREGATE_MECHANISM_CONTROLS_V001"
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
]

ATTACKER_SEED = 42
TRAIN_N = 30000
VAL_N = 10000
DIM = 128
REPRESENTATION = "ZC_FINAL_ADVV2"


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


def metrics_path(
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


def validate_new_control_manifest(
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

    checks = [
        x.get("status") == "PASS",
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

    if not all(checks):

        raise RuntimeError(
            f"Bad fixed-attacker manifest: {p}"
        )


def read_one(
    control,
    arch,
    seed,
    attacker,
):

    p = metrics_path(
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
            f"{REPRESENTATION} row, "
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

    p_acc = float(
        row["persona_accuracy"]
    )

    c_acc = float(
        row["content_accuracy"]
    )

    if not (
        0.0 <= p_acc <= 1.0
    ):
        raise RuntimeError(
            f"{p}: invalid persona accuracy"
        )

    if not (
        0.0 <= c_acc <= 1.0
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
            str(p),
    }


def main():

    print("=" * 150)

    print(
        "TCSS-14 MECHANISM-CONTROL "
        "FIXED-PROBE AGGREGATION V001"
    )

    print("=" * 150)

    print(
        "Controls      : "
        "FULL / RANDOM_WP / "
        "SCALAR_ALPHA / ALPHA1"
    )

    print(
        "Architectures : 3"
    )

    print(
        "Model seeds   : 42 / 43 / 44"
    )

    print(
        "Attackers     : "
        "RIDGE / LOGREG / MLP2 / "
        "MLP3 / KNN5"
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

    print("=" * 150)

    # ============================================================
    # 180 attacker rows
    # ============================================================

    attacker_rows = []

    for control in CONTROLS:

        for arch in ARCHES:

            for seed in SEEDS:

                validate_new_control_manifest(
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

    expected = (
        len(CONTROLS)
        * len(ARCHES)
        * len(SEEDS)
        * len(ATTACKERS)
    )

    if len(
        attacker_rows
    ) != expected:

        raise RuntimeError(
            f"Expected {expected} attacker "
            f"rows; got {len(attacker_rows)}"
        )

    if expected != 180:

        raise RuntimeError(
            "Internal expected-row count "
            "is not 180."
        )

    # ============================================================
    # Per-seed summaries
    # ============================================================

    seed_rows = []

    for control in CONTROLS:

        for arch in ARCHES:

            for seed in SEEDS:

                subset = [
                    x
                    for x in attacker_rows
                    if (
                        x["control"]
                        == control
                        and
                        x["architecture"]
                        == arch
                        and
                        x["model_seed"]
                        == seed
                    )
                ]

                if len(subset) != 5:

                    raise RuntimeError(
                        f"{control} {arch} "
                        f"S{seed}: expected "
                        f"5 attacker rows."
                    )

                by = {
                    x["attacker"]: x
                    for x in subset
                }

                # Historical E9 definitions.
                p_worst = max(
                    subset,
                    key=lambda x:
                        x[
                            "persona_accuracy"
                        ],
                )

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
                        by["RIDGE"][
                            "persona_accuracy_pct"
                        ],

                    "logreg_persona_pct":
                        by["LOGREG"][
                            "persona_accuracy_pct"
                        ],

                    "mlp2_persona_pct":
                        by["MLP2"][
                            "persona_accuracy_pct"
                        ],

                    "mlp3_persona_pct":
                        by["MLP3"][
                            "persona_accuracy_pct"
                        ],

                    "knn5_persona_pct":
                        by["KNN5"][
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
                        by["RIDGE"][
                            "content_accuracy_pct"
                        ],

                    "logreg_content_pct":
                        by["LOGREG"][
                            "content_accuracy_pct"
                        ],

                    "mlp2_content_pct":
                        by["MLP2"][
                            "content_accuracy_pct"
                        ],

                    "mlp3_content_pct":
                        by["MLP3"][
                            "content_accuracy_pct"
                        ],

                    "knn5_content_pct":
                        by["KNN5"][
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

    if len(
        seed_rows
    ) != 36:

        raise RuntimeError(
            f"Expected 36 seed summaries, "
            f"got {len(seed_rows)}"
        )

    # ============================================================
    # Architecture × control summaries
    # ============================================================

    architecture_rows = []

    for arch in ARCHES:

        # FULL means required for descriptive deltas.
        full_seed_rows = [
            x
            for x in seed_rows
            if (
                x["control"]
                == "FULL"
                and
                x["architecture"]
                == arch
            )
        ]

        full_p_mean, _ = mean_sd(
            [
                x["P_worst_pct"]
                for x in full_seed_rows
            ]
        )

        full_c_mean, _ = mean_sd(
            [
                x["C_best_pct"]
                for x in full_seed_rows
            ]
        )

        for control in CONTROLS:

            subset = [
                x
                for x in seed_rows
                if (
                    x["control"]
                    == control
                    and
                    x["architecture"]
                    == arch
                )
            ]

            if len(subset) != 3:

                raise RuntimeError(
                    f"{control} {arch}: "
                    f"expected 3 seeds."
                )

            p_values = [
                x["P_worst_pct"]
                for x in subset
            ]

            c_values = [
                x["C_best_pct"]
                for x in subset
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

                # Positive means control has
                # higher recoverability than FULL.
                "delta_P_vs_FULL_pp":
                    p_mean
                    - full_p_mean,

                # Positive means control has
                # higher content recoverability than FULL.
                "delta_C_vs_FULL_pp":
                    c_mean
                    - full_c_mean,
            }

            # Per-attacker means.
            for attacker in ATTACKERS:

                attacker_subset = [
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

                row[
                    attacker.lower()
                    + "_persona_mean_pct"
                ] = statistics.mean(
                    x[
                        "persona_accuracy_pct"
                    ]
                    for x
                    in attacker_subset
                )

                row[
                    attacker.lower()
                    + "_content_mean_pct"
                ] = statistics.mean(
                    x[
                        "content_accuracy_pct"
                    ]
                    for x
                    in attacker_subset
                )

            architecture_rows.append(
                row
            )

    if len(
        architecture_rows
    ) != 12:

        raise RuntimeError(
            f"Expected 12 architecture "
            f"summary rows; "
            f"got {len(architecture_rows)}"
        )

    # ============================================================
    # Save
    # ============================================================

    attacker_path = (
        RESULT_ROOT
        / "attacker_results.csv"
    )

    seed_path = (
        RESULT_ROOT
        / "per_seed_summary.csv"
    )

    architecture_path = (
        RESULT_ROOT
        / "architecture_summary.csv"
    )

    write_csv(
        attacker_path,
        attacker_rows,
    )

    write_csv(
        seed_path,
        seed_rows,
    )

    write_csv(
        architecture_path,
        architecture_rows,
    )

    # Compact paper-oriented table.
    paper_rows = []

    for row in architecture_rows:

        paper_rows.append({
            "architecture":
                row["architecture"],

            "control":
                row["control"],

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

    paper_path = (
        RESULT_ROOT
        / "mechanism_control_table.csv"
    )

    write_csv(
        paper_path,
        paper_rows,
    )

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "MECHANISM_CONTROL_AGGREGATION",

        "version":
            "V001",

        "controls": CONTROLS,

        "architectures": ARCHES,

        "model_seeds": SEEDS,

        "attackers": ATTACKERS,

        "attacker_seed":
            ATTACKER_SEED,

        "fixed_train_size":
            TRAIN_N,

        "fixed_val_size":
            VAL_N,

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

        "sd_definition":
            (
                "sample standard deviation "
                "across model seeds "
                "42, 43, 44"
            ),

        "historical_full_retrained":
            False,

        "new_attacker_rows":
            135,

        "historical_full_rows":
            45,

        "total_attacker_rows":
            180,

        "total_seed_summaries":
            36,

        "total_architecture_summaries":
            12,

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,

        "random_bottleneck_included":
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

    # ============================================================
    # Console result
    # ============================================================

    print()
    print("=" * 150)

    print(
        "ARCHITECTURE × CONTROL SUMMARY"
    )

    print(
        "MEAN ± SAMPLE SD ACROSS "
        "SEEDS 42/43/44"
    )

    print("=" * 150)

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
                f"  {control:14s} | "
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
    print("=" * 150)

    print(
        "ATTACKER ROWS     :",
        len(attacker_rows),
    )

    print(
        "PER-SEED SUMMARIES:",
        len(seed_rows),
    )

    print(
        "ARCH SUMMARIES    :",
        len(architecture_rows),
    )

    print(
        "LEGACY TEST USED  : FALSE"
    )

    print(
        "RANDOM_BOTTLENECK : NOT YET INCLUDED"
    )

    print(
        "FINAL: PASS"
    )

    print("=" * 150)


if __name__ == "__main__":
    main()
