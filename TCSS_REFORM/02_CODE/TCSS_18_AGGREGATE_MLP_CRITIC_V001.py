#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

# Historical canonical FULL = linear training-time critic.
FULL_ROOT = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

# Task-18 = nonlinear MLP training-time critic.
MLP_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "FIXED_ATTACKERS"
    / "MLP_CRITIC"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "AGGREGATE_V001"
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

CONDITIONS = [
    "FULL_LINEAR_CRITIC",
    "MLP_CRITIC",
]


def mean_sd(values):
    values = [float(x) for x in values]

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


def metric_path(
    condition,
    arch,
    seed,
    attacker,
):

    if condition == "FULL_LINEAR_CRITIC":

        return (
            FULL_ROOT
            / arch
            / f"S{seed}"
            / attacker
            / "metrics.csv"
        )

    return (
        MLP_ROOT
        / arch
        / f"S{seed}"
        / attacker
        / "metrics.csv"
    )


def validate_mlp_manifest(
    arch,
    seed,
):

    p = (
        MLP_ROOT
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
        x.get("legacy_test_used") is False,
        x.get("post_test_retuning") is False,
        x.get("attacker_algorithm_changed") is False,
        x.get("attacker_hyperparameters_changed") is False,
        x.get("architecture_specific_retuning") is False,
        x.get("model_seed_specific_retuning") is False,
        x.get("validation_used_for_model_selection") is False,
    ]

    if not all(checks):
        raise RuntimeError(
            f"Bad Task18 manifest: {p}"
        )


def read_metric(
    condition,
    arch,
    seed,
    attacker,
):

    p = metric_path(
        condition,
        arch,
        seed,
        attacker,
    )

    if not p.exists():
        raise FileNotFoundError(p)

    with p.open(
        newline=""
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    if not rows:
        raise RuntimeError(
            f"No rows in {p}"
        )

    r = rows[-1]

    if (
        "persona_accuracy" not in r
        or
        "content_accuracy" not in r
    ):
        raise RuntimeError(
            f"Expected metric columns missing: {p}"
        )

    pa = float(
        r["persona_accuracy"]
    )

    ca = float(
        r["content_accuracy"]
    )

    return {
        "condition":
            condition,

        "architecture":
            arch,

        "model_seed":
            seed,

        "attacker":
            attacker,

        "persona_accuracy":
            pa,

        "content_accuracy":
            ca,

        "persona_accuracy_pct":
            100.0 * pa,

        "content_accuracy_pct":
            100.0 * ca,

        "metrics_file":
            str(p),
    }


# ==============================================================
# VALIDATE TASK18 MANIFESTS
# ==============================================================

for arch in ARCHES:
    for seed in SEEDS:
        validate_mlp_manifest(
            arch,
            seed,
        )


# ==============================================================
# ALL ATTACKER ROWS
# 2 conditions × 3 arch × 3 seeds × 5 attackers = 90
# ==============================================================

attacker_rows = []

for condition in CONDITIONS:

    for arch in ARCHES:

        for seed in SEEDS:

            for attacker in ATTACKERS:

                attacker_rows.append(
                    read_metric(
                        condition,
                        arch,
                        seed,
                        attacker,
                    )
                )


if len(attacker_rows) != 90:
    raise RuntimeError(
        f"Expected 90 attacker rows, "
        f"got {len(attacker_rows)}"
    )


# ==============================================================
# PER-SEED ENDPOINTS
# ==============================================================

seed_rows = []

for condition in CONDITIONS:

    for arch in ARCHES:

        for seed in SEEDS:

            subset = [
                x
                for x in attacker_rows
                if (
                    x["condition"]
                    == condition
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
                    f"{condition} {arch} S{seed}: "
                    f"expected five attackers."
                )

            by = {
                x["attacker"]:
                    x
                for x in subset
            }

            p_worst = max(
                subset,
                key=lambda x:
                    x["persona_accuracy"],
            )

            c_best = max(
                subset,
                key=lambda x:
                    x["content_accuracy"],
            )

            seed_rows.append({
                "condition":
                    condition,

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


if len(seed_rows) != 18:
    raise RuntimeError(
        f"Expected 18 seed rows, "
        f"got {len(seed_rows)}"
    )


# ==============================================================
# ARCHITECTURE SUMMARY
# ==============================================================

architecture_rows = []

for arch in ARCHES:

    for condition in CONDITIONS:

        subset = [
            x
            for x in seed_rows
            if (
                x["architecture"] == arch
                and
                x["condition"] == condition
            )
        ]

        if len(subset) != 3:
            raise RuntimeError(
                f"{condition} {arch}: "
                f"expected three seeds."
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

        architecture_rows.append({
            "condition":
                condition,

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
        })


if len(architecture_rows) != 6:
    raise RuntimeError(
        f"Expected six architecture rows, "
        f"got {len(architecture_rows)}"
    )


# ==============================================================
# PAIRED DESCRIPTIVE DIFFERENCE:
# MLP - canonical FULL linear critic
# ==============================================================

comparison_rows = []

for arch in ARCHES:

    linear = next(
        x
        for x in architecture_rows
        if (
            x["architecture"] == arch
            and
            x["condition"]
            == "FULL_LINEAR_CRITIC"
        )
    )

    mlp = next(
        x
        for x in architecture_rows
        if (
            x["architecture"] == arch
            and
            x["condition"]
            == "MLP_CRITIC"
        )
    )

    paired_p = []
    paired_c = []

    for seed in SEEDS:

        a = next(
            x
            for x in seed_rows
            if (
                x["architecture"] == arch
                and
                x["model_seed"] == seed
                and
                x["condition"]
                == "FULL_LINEAR_CRITIC"
            )
        )

        b = next(
            x
            for x in seed_rows
            if (
                x["architecture"] == arch
                and
                x["model_seed"] == seed
                and
                x["condition"]
                == "MLP_CRITIC"
            )
        )

        paired_p.append(
            b["P_worst_pct"]
            -
            a["P_worst_pct"]
        )

        paired_c.append(
            b["C_best_pct"]
            -
            a["C_best_pct"]
        )

    dp_mean, dp_sd = mean_sd(
        paired_p
    )

    dc_mean, dc_sd = mean_sd(
        paired_c
    )

    comparison_rows.append({
        "architecture":
            arch,

        "linear_P_worst_mean_pct":
            linear[
                "P_worst_mean_pct"
            ],

        "linear_P_worst_sd_pct":
            linear[
                "P_worst_sd_pct"
            ],

        "mlp_P_worst_mean_pct":
            mlp[
                "P_worst_mean_pct"
            ],

        "mlp_P_worst_sd_pct":
            mlp[
                "P_worst_sd_pct"
            ],

        "delta_P_mlp_minus_linear_pp":
            mlp[
                "P_worst_mean_pct"
            ]
            -
            linear[
                "P_worst_mean_pct"
            ],

        "paired_delta_P_mean_pp":
            dp_mean,

        "paired_delta_P_sd_pp":
            dp_sd,

        "linear_C_best_mean_pct":
            linear[
                "C_best_mean_pct"
            ],

        "linear_C_best_sd_pct":
            linear[
                "C_best_sd_pct"
            ],

        "mlp_C_best_mean_pct":
            mlp[
                "C_best_mean_pct"
            ],

        "mlp_C_best_sd_pct":
            mlp[
                "C_best_sd_pct"
            ],

        "delta_C_mlp_minus_linear_pp":
            mlp[
                "C_best_mean_pct"
            ]
            -
            linear[
                "C_best_mean_pct"
            ],

        "paired_delta_C_mean_pp":
            dc_mean,

        "paired_delta_C_sd_pp":
            dc_sd,
    })


# ==============================================================
# SAVE
# ==============================================================

write_csv(
    RESULT_ROOT
    / "all_attacker_metrics.csv",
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
    / "linear_vs_mlp_comparison.csv",
    comparison_rows,
)


manifest = {
    "status":
        "PASS",

    "experiment":
        "TCSS_18_MLP_TRAINING_CRITIC",

    "version":
        "V001",

    "comparison":
        "canonical FULL linear critic vs MLP training-time critic",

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

    "P_worst_definition":
        "maximum persona accuracy across RIDGE, LOGREG, MLP2, MLP3, KNN5",

    "C_best_definition":
        "maximum content accuracy across RIDGE, LOGREG, MLP2, MLP3, KNN5",

    "num_attacker_rows":
        len(attacker_rows),

    "num_seed_rows":
        len(seed_rows),

    "num_architecture_rows":
        len(architecture_rows),

    "legacy_test_used":
        False,

    "post_test_retuning":
        False,

    "inferential_test_performed":
        False,

    "note":
        "Differences are descriptive over three matched model seeds; no significance claim."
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
# PRINT PAPER-READY TABLE
# ==============================================================

print("=" * 130)
print("TASK18 — CANONICAL LINEAR CRITIC vs NONLINEAR MLP CRITIC")
print("=" * 130)

for x in comparison_rows:

    print(
        f"{x['architecture']:28s} | "
        f"LINEAR P="
        f"{x['linear_P_worst_mean_pct']:.4f}"
        f"±{x['linear_P_worst_sd_pct']:.4f} | "
        f"MLP P="
        f"{x['mlp_P_worst_mean_pct']:.4f}"
        f"±{x['mlp_P_worst_sd_pct']:.4f} | "
        f"dP="
        f"{x['delta_P_mlp_minus_linear_pp']:+.4f} pp | "
        f"LINEAR C="
        f"{x['linear_C_best_mean_pct']:.4f}"
        f"±{x['linear_C_best_sd_pct']:.4f} | "
        f"MLP C="
        f"{x['mlp_C_best_mean_pct']:.4f}"
        f"±{x['mlp_C_best_sd_pct']:.4f} | "
        f"dC="
        f"{x['delta_C_mlp_minus_linear_pp']:+.4f} pp"
    )

print("=" * 130)
print("ATTACKER ROWS :", len(attacker_rows), "/ 90")
print("SEED ROWS     :", len(seed_rows), "/ 18")
print("ARCH ROWS     :", len(architecture_rows), "/ 6")
print("LEGACY TEST   : FALSE")
print("RETUNING      : FALSE")
print("TASK18 AGGREGATION: PASS")
print("=" * 130)
