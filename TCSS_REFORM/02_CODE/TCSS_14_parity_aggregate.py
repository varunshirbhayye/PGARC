#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

RUN_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_FIXED_PROBE"
    / "runs"
)

OLD_AGG = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_AGGREGATE"
)

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_PARITY"
)

OUT.mkdir(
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

MATCHED_VARIANTS = [
    "RANDOM_BOTTLENECK",
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
    "FULL_REPLICA",
]

ALL_VARIANTS = MATCHED_VARIANTS + [
    "PGARC"
]

EXPECTED_TRAIN = 30000
EXPECTED_VAL = 10000
EXPECTED_DIM = 128
EXPECTED_ATTACKER_SEED = 42
EXPECTED_REP = "ZC_FINAL_ADVV2"


def mean_sd(values):
    values = [float(v) for v in values]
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


def load_old_per_seed():

    path = (
        OLD_AGG
        / "per_seed_summary.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        newline="",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    if len(rows) != 45:
        raise RuntimeError(
            f"Expected 45 existing rows; "
            f"found {len(rows)}"
        )

    converted = []

    for row in rows:

        converted.append({
            "architecture":
                row["architecture"],

            "variant":
                row["variant"],

            "model_seed":
                int(
                    row["model_seed"]
                ),

            "P_worst_pct":
                float(
                    row["P_worst_pct"]
                ),

            "P_worst_attacker":
                row[
                    "P_worst_attacker"
                ],

            "C_best_pct":
                float(
                    row["C_best_pct"]
                ),

            "C_best_attacker":
                row[
                    "C_best_attacker"
                ],
        })

    return converted


def read_full_replica_attacker(
    architecture,
    seed,
    attacker,
):

    path = (
        RUN_ROOT
        / "FULL_REPLICA"
        / f"PROCESS_S{seed}"
        / architecture
        / f"S{seed}"
        / attacker
        / "metrics.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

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
            f"{path}: expected exactly "
            f"one representation row; "
            f"found {len(matches)}"
        )

    row = matches[0]

    if int(row["seed"]) != EXPECTED_ATTACKER_SEED:
        raise RuntimeError(
            f"{path}: attacker seed mismatch"
        )

    if int(row["train_samples"]) != EXPECTED_TRAIN:
        raise RuntimeError(
            f"{path}: train N mismatch"
        )

    if int(row["val_samples"]) != EXPECTED_VAL:
        raise RuntimeError(
            f"{path}: val N mismatch"
        )

    if int(row["dimension"]) != EXPECTED_DIM:
        raise RuntimeError(
            f"{path}: dimension mismatch"
        )

    p = float(
        row["persona_accuracy"]
    )

    c = float(
        row["content_accuracy"]
    )

    return {
        "architecture":
            architecture,

        "model_seed":
            seed,

        "attacker":
            attacker,

        "persona_accuracy_pct":
            100.0 * p,

        "content_accuracy_pct":
            100.0 * c,

        "metrics_path":
            str(path),
    }


def build_full_replica():

    attacker_rows = []
    seed_rows = []

    for architecture in ARCHES:

        for seed in SEEDS:

            subset = []

            for attacker in ATTACKERS:

                result = (
                    read_full_replica_attacker(
                        architecture,
                        seed,
                        attacker,
                    )
                )

                attacker_rows.append(
                    result
                )

                subset.append(
                    result
                )

            if len(subset) != 5:
                raise RuntimeError(
                    "Expected 5 attackers"
                )

            p_row = max(
                subset,
                key=lambda x:
                    x[
                        "persona_accuracy_pct"
                    ],
            )

            c_row = max(
                subset,
                key=lambda x:
                    x[
                        "content_accuracy_pct"
                    ],
            )

            seed_rows.append({
                "architecture":
                    architecture,

                "variant":
                    "FULL_REPLICA",

                "model_seed":
                    seed,

                "P_worst_pct":
                    p_row[
                        "persona_accuracy_pct"
                    ],

                "P_worst_attacker":
                    p_row[
                        "attacker"
                    ],

                "C_best_pct":
                    c_row[
                        "content_accuracy_pct"
                    ],

                "C_best_attacker":
                    c_row[
                        "attacker"
                    ],
            })

    if len(attacker_rows) != 45:
        raise RuntimeError(
            f"Expected 45 FULL_REPLICA "
            f"attacker rows; "
            f"found {len(attacker_rows)}"
        )

    if len(seed_rows) != 9:
        raise RuntimeError(
            f"Expected 9 FULL_REPLICA "
            f"seed rows; "
            f"found {len(seed_rows)}"
        )

    return attacker_rows, seed_rows


def build_summary(all_seed_rows):

    rows = []

    for architecture in ARCHES:

        for variant in ALL_VARIANTS:

            subset = [
                x
                for x in all_seed_rows
                if (
                    x["architecture"]
                    == architecture
                    and
                    x["variant"]
                    == variant
                )
            ]

            if len(subset) != 3:
                raise RuntimeError(
                    f"{architecture}/"
                    f"{variant}: "
                    f"expected 3 seeds, "
                    f"found {len(subset)}"
                )

            subset = sorted(
                subset,
                key=lambda x:
                    x["model_seed"],
            )

            p = [
                x["P_worst_pct"]
                for x in subset
            ]

            c = [
                x["C_best_pct"]
                for x in subset
            ]

            pm, ps = mean_sd(p)
            cm, cs = mean_sd(c)

            rows.append({
                "architecture":
                    architecture,

                "variant":
                    variant,

                "P_worst_mean_pct":
                    pm,

                "P_worst_sd_pct":
                    ps,

                "P_S42_pct":
                    p[0],

                "P_S43_pct":
                    p[1],

                "P_S44_pct":
                    p[2],

                "C_best_mean_pct":
                    cm,

                "C_best_sd_pct":
                    cs,

                "C_S42_pct":
                    c[0],

                "C_S43_pct":
                    c[1],

                "C_S44_pct":
                    c[2],
            })

    return rows


def compare_variant(
    all_seed_rows,
    architecture,
    lhs,
    rhs,
):

    left = {
        x["model_seed"]: x
        for x in all_seed_rows
        if (
            x["architecture"]
            == architecture
            and
            x["variant"]
            == lhs
        )
    }

    right = {
        x["model_seed"]: x
        for x in all_seed_rows
        if (
            x["architecture"]
            == architecture
            and
            x["variant"]
            == rhs
        )
    }

    if (
        set(left.keys())
        != set(SEEDS)
        or
        set(right.keys())
        != set(SEEDS)
    ):
        raise RuntimeError(
            f"Incomplete comparison: "
            f"{architecture} {lhs} {rhs}"
        )

    dp = [
        left[s]["P_worst_pct"]
        -
        right[s]["P_worst_pct"]
        for s in SEEDS
    ]

    dc = [
        left[s]["C_best_pct"]
        -
        right[s]["C_best_pct"]
        for s in SEEDS
    ]

    dpm, dps = mean_sd(dp)
    dcm, dcs = mean_sd(dc)

    return {
        "architecture":
            architecture,

        "lhs":
            lhs,

        "rhs":
            rhs,

        "delta_P_lhs_minus_rhs_mean_pct":
            dpm,

        "delta_P_lhs_minus_rhs_sd_pct":
            dps,

        "delta_P_S42_pct":
            dp[0],

        "delta_P_S43_pct":
            dp[1],

        "delta_P_S44_pct":
            dp[2],

        "delta_C_lhs_minus_rhs_mean_pct":
            dcm,

        "delta_C_lhs_minus_rhs_sd_pct":
            dcs,

        "delta_C_S42_pct":
            dc[0],

        "delta_C_S43_pct":
            dc[1],

        "delta_C_S44_pct":
            dc[2],
    }


def main():

    audit = []

    def log(x=""):
        print(x)
        audit.append(x)

    log("=" * 120)
    log("TCSS-14 IMPLEMENTATION-PARITY AGGREGATION")
    log("=" * 120)
    log(
        "FULL_REPLICA attacker files expected: 45"
    )
    log(
        "Fixed probe: 30k train / 10k val / "
        "attacker seed 42"
    )
    log(
        "Legacy test used: FALSE"
    )

    old_rows = load_old_per_seed()

    full_attacker_rows, full_seed_rows = (
        build_full_replica()
    )

    log(
        "FULL_REPLICA ATTACKERS PASS: 45/45"
    )

    write_csv(
        OUT
        / "full_replica_attacker_results.csv",
        full_attacker_rows,
    )

    write_csv(
        OUT
        / "full_replica_per_seed.csv",
        full_seed_rows,
    )

    all_seed_rows = (
        old_rows
        + full_seed_rows
    )

    if len(all_seed_rows) != 54:
        raise RuntimeError(
            f"Expected 54 total seed rows; "
            f"found {len(all_seed_rows)}"
        )

    summary = build_summary(
        all_seed_rows
    )

    if len(summary) != 18:
        raise RuntimeError(
            f"Expected 18 summary rows; "
            f"found {len(summary)}"
        )

    write_csv(
        OUT
        / "all_variant_summary.csv",
        summary,
    )

    # ========================================================
    # Historical PGARC vs matched FULL_REPLICA
    # ========================================================

    parity = []

    for arch in ARCHES:

        parity.append(
            compare_variant(
                all_seed_rows,
                arch,
                "FULL_REPLICA",
                "PGARC",
            )
        )

    write_csv(
        OUT
        / "full_replica_vs_historical_pgarc.csv",
        parity,
    )

    # ========================================================
    # Mechanism controls vs matched FULL_REPLICA
    # ========================================================

    control_comparisons = []

    for arch in ARCHES:

        for control in [
            "RANDOM_BOTTLENECK",
            "RANDOM_WP",
            "SCALAR_ALPHA",
            "ALPHA1",
        ]:

            control_comparisons.append(
                compare_variant(
                    all_seed_rows,
                    arch,
                    control,
                    "FULL_REPLICA",
                )
            )

    write_csv(
        OUT
        / "controls_vs_full_replica.csv",
        control_comparisons,
    )

    # ========================================================
    # Audit output
    # ========================================================

    log()
    log("=" * 120)
    log(
        "FULL_REPLICA VS HISTORICAL PGARC"
    )
    log(
        "Δ = FULL_REPLICA - historical PGARC"
    )
    log("=" * 120)

    for arch in ARCHES:

        fr = next(
            x for x in summary
            if (
                x["architecture"] == arch
                and
                x["variant"]
                == "FULL_REPLICA"
            )
        )

        pg = next(
            x for x in summary
            if (
                x["architecture"] == arch
                and
                x["variant"]
                == "PGARC"
            )
        )

        cp = next(
            x for x in parity
            if x["architecture"] == arch
        )

        log()
        log(arch)

        log(
            "  FULL_REPLICA : "
            f"P={fr['P_worst_mean_pct']:.4f}"
            f" ± {fr['P_worst_sd_pct']:.4f}%"
            f" | "
            f"C={fr['C_best_mean_pct']:.4f}"
            f" ± {fr['C_best_sd_pct']:.4f}%"
        )

        log(
            "  HIST. PGARC  : "
            f"P={pg['P_worst_mean_pct']:.4f}"
            f" ± {pg['P_worst_sd_pct']:.4f}%"
            f" | "
            f"C={pg['C_best_mean_pct']:.4f}"
            f" ± {pg['C_best_sd_pct']:.4f}%"
        )

        log(
            "  DELTA        : "
            f"ΔP="
            f"{cp['delta_P_lhs_minus_rhs_mean_pct']:+.4f}%"
            f" | "
            f"ΔC="
            f"{cp['delta_C_lhs_minus_rhs_mean_pct']:+.4f}%"
        )

    log()
    log("=" * 120)
    log(
        "MATCHED MECHANISM COMPARISONS"
    )
    log(
        "Δ = CONTROL - FULL_REPLICA"
    )
    log(
        "Negative ΔP => control has lower "
        "persona recoverability."
    )
    log(
        "Positive ΔC => control has higher "
        "content recoverability."
    )
    log("=" * 120)

    for row in control_comparisons:

        log(
            f"{row['architecture']:30s} | "
            f"{row['lhs']:20s} | "
            f"ΔP="
            f"{row['delta_P_lhs_minus_rhs_mean_pct']:+.4f}% "
            f"| ΔC="
            f"{row['delta_C_lhs_minus_rhs_mean_pct']:+.4f}%"
        )

    final = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_IMPLEMENTATION_PARITY",

        "full_replica_attacker_runs":
            45,

        "full_replica_model_runs":
            9,

        "architectures":
            ARCHES,

        "model_seeds":
            SEEDS,

        "attackers":
            ATTACKERS,

        "attacker_seed":
            42,

        "probe_train":
            30000,

        "probe_val":
            10000,

        "legacy_test_used":
            False,

        "summary":
            summary,

        "full_replica_vs_historical_pgarc":
            parity,

        "controls_vs_full_replica":
            control_comparisons,
    }

    (
        OUT
        / "TCSS_14_parity_summary.json"
    ).write_text(
        json.dumps(
            final,
            indent=2,
        )
    )

    log()
    log("=" * 120)
    log("FINAL: PASS")
    log("FULL_REPLICA fixed probes: 45/45")
    log("Matched parity aggregation complete")
    log("Legacy test used: FALSE")
    log("=" * 120)

    (
        OUT
        / "audit.txt"
    ).write_text(
        "\n".join(audit)
        + "\n"
    )


if __name__ == "__main__":
    main()
