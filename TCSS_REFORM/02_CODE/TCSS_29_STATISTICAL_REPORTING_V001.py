#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import math
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

ATTACK_ROOT = (
    ROOT
    / "tai_experiments"
    / "E2_baselines"
    / "fixed_probe_attacks_v002"
)

PGARC_FILE = (
    ROOT
    / "tai_experiments"
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
    / "06_TABLES"
    / "E12_12A_DISTILBERT_PER_SEED_V001.csv"
)

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_29_STATISTICAL_REPORTING"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDS = [42, 43, 44]

# Student-t 97.5th percentile, df=2.
T975_DF2 = 4.302652729911275


def mean_sd_ci(values):
    values = list(values)

    n = len(values)

    mean = statistics.mean(values)

    sd = statistics.stdev(values)

    se = sd / math.sqrt(n)

    half = T975_DF2 * se

    return {
        "n": n,
        "mean": mean,
        "sample_sd": sd,
        "min": min(values),
        "max": max(values),
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def find_numeric(d, candidates):

    for key in candidates:
        if key in d:
            try:
                return float(d[key])
            except Exception:
                pass

    return None


def load_attack_csv(path):

    with path.open(
        newline=""
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one row in {path}, "
            f"found {len(rows)}"
        )

    row = rows[0]

    p = find_numeric(
        row,
        [
            "persona_accuracy",
            "persona_acc",
            "p_accuracy",
            "p_acc",
        ],
    )

    c = find_numeric(
        row,
        [
            "content_accuracy",
            "content_acc",
            "c_accuracy",
            "c_acc",
        ],
    )

    if p is None or c is None:
        raise RuntimeError(
            f"Could not locate persona/content "
            f"accuracy columns in {path}\n"
            f"Columns: {list(row.keys())}"
        )

    return p, c



def load_seed42_original(method):

    if method == "GRL":
        path = (
            ROOT
            / "tai_experiments"
            / "E2_baselines"
            / "results"
            / "E2_05_GRL_ALL_ATTACKERS_SEEDWISE.csv"
        )

    elif method == "HSIC":
        path = (
            ROOT
            / "tai_experiments"
            / "E2_baselines"
            / "results"
            / "E2_06_HSIC_ALL_ATTACKERS_SEEDWISE.csv"
        )

    else:
        raise ValueError(method)

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        newline=""
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    matched = []

    for row in rows:

        # Robustly identify seed column.
        seed_value = None

        for key in (
            "seed",
            "model_seed",
            "Seed",
        ):
            if key in row:
                seed_value = row[key]
                break

        if seed_value is None:
            raise RuntimeError(
                f"No seed column in {path}: "
                f"{list(row.keys())}"
            )

        if int(seed_value) != 42:
            continue

        pval = find_numeric(
            row,
            [
                "persona_accuracy",
                "persona_acc",
                "p_worst",
                "p_accuracy",
                "p_acc",
            ],
        )

        cval = find_numeric(
            row,
            [
                "content_accuracy",
                "content_acc",
                "c_best",
                "c_accuracy",
                "c_acc",
            ],
        )

        attacker = (
            row.get("attacker")
            or row.get("Attacker")
            or row.get("classifier")
            or row.get("model")
            or "UNKNOWN"
        )

        if pval is None or cval is None:
            raise RuntimeError(
                f"Could not parse seed-42 "
                f"{method} row:\n{row}"
            )

        matched.append({
            "attacker":
                attacker,

            "persona_accuracy":
                pval,

            "content_accuracy":
                cval,
        })

    if len(matched) != 5:
        raise RuntimeError(
            f"{method} seed42: expected "
            f"5 attacker rows in {path}, "
            f"found {len(matched)}"
        )

    return matched


def collect_method(method):

    result = {}

    for seed in SEEDS:

        # Seed 42 is already the canonical fixed-probe
        # population and therefore was not re-run in V002.
        if seed == 42:

            attacker_rows = (
                load_seed42_original(
                    method
                )
            )

        else:

            pattern = (
                f"{method}_MODEL_S{seed}_"
                f"ATTACKER_S42_*_V002"
            )

            run_dirs = sorted(
                ATTACK_ROOT.glob(
                    pattern
                )
            )

            if len(run_dirs) != 5:
                raise RuntimeError(
                    f"{method} seed {seed}: "
                    f"expected 5 corrected "
                    f"V002 attacker dirs, "
                    f"found {len(run_dirs)}"
                )

            attacker_rows = []

            for run_dir in run_dirs:

                metrics = (
                    run_dir
                    / "metrics.csv"
                )

                if not metrics.exists():
                    raise FileNotFoundError(
                        metrics
                    )

                pval, cval = (
                    load_attack_csv(
                        metrics
                    )
                )

                attacker = (
                    run_dir.name
                    .split(
                        "ATTACKER_S42_",
                        1
                    )[1]
                    .rsplit(
                        "_V002",
                        1
                    )[0]
                )

                attacker_rows.append({
                    "attacker":
                        attacker,

                    "persona_accuracy":
                        pval,

                    "content_accuracy":
                        cval,
                })

        p_row = max(
            attacker_rows,
            key=lambda x:
                x[
                    "persona_accuracy"
                ],
        )

        c_row = max(
            attacker_rows,
            key=lambda x:
                x[
                    "content_accuracy"
                ],
        )

        result[seed] = {
            "p_worst_pct":
                100.0
                * p_row[
                    "persona_accuracy"
                ],

            "p_worst_attacker":
                p_row[
                    "attacker"
                ],

            "c_best_pct":
                100.0
                * c_row[
                    "content_accuracy"
                ],

            "c_best_attacker":
                c_row[
                    "attacker"
                ],

            "all_attackers":
                attacker_rows,

            "source":
                (
                    "original_seed42_fixed_probe"
                    if seed == 42
                    else
                    "corrected_v002_fixed_probe"
                ),
        }

    return result

def collect_pgarc():

    result = {}

    with PGARC_FILE.open(
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["variant"] != "FULL":
                continue

            seed = int(
                row["model_seed"]
            )

            result[seed] = {
                "p_worst_pct":
                    float(
                        row[
                            "p_worst_pct"
                        ]
                    ),

                "p_worst_attacker":
                    row[
                        "p_worst_attacker"
                    ],

                "c_best_pct":
                    float(
                        row[
                            "c_best_pct"
                        ]
                    ),

                "c_best_attacker":
                    row[
                        "c_best_attacker"
                    ],
            }

    if sorted(result) != SEEDS:
        raise RuntimeError(
            "PGARC seeds incomplete: "
            f"{sorted(result)}"
        )

    return result


data = {
    "PGARC":
        collect_pgarc(),

    "GRL":
        collect_method(
            "GRL"
        ),

    "HSIC":
        collect_method(
            "HSIC"
        ),
}


# ------------------------------------------------------------
# Per-method descriptive statistics
# ------------------------------------------------------------

summary = {}

for method, seed_data in data.items():

    p = [
        seed_data[s][
            "p_worst_pct"
        ]
        for s in SEEDS
    ]

    c = [
        seed_data[s][
            "c_best_pct"
        ]
        for s in SEEDS
    ]

    summary[method] = {
        "P_worst":
            mean_sd_ci(p),

        "C_best":
            mean_sd_ci(c),
    }


# ------------------------------------------------------------
# Paired differences
#
# Negative delta_P means PGARC has lower recoverability.
# Positive delta_C means PGARC has higher content accuracy.
# ------------------------------------------------------------

comparisons = {}

for baseline in [
    "GRL",
    "HSIC",
]:

    delta_p = []

    delta_c = []

    per_seed = []

    for seed in SEEDS:

        dp = (
            data["PGARC"][seed][
                "p_worst_pct"
            ]
            -
            data[baseline][seed][
                "p_worst_pct"
            ]
        )

        dc = (
            data["PGARC"][seed][
                "c_best_pct"
            ]
            -
            data[baseline][seed][
                "c_best_pct"
            ]
        )

        delta_p.append(dp)
        delta_c.append(dc)

        per_seed.append({
            "seed":
                seed,

            "delta_p_pgarc_minus_baseline_pp":
                dp,

            "delta_c_pgarc_minus_baseline_pp":
                dc,
        })

    comparisons[
        f"PGARC_MINUS_{baseline}"
    ] = {
        "per_seed":
            per_seed,

        "delta_P_worst_pp":
            mean_sd_ci(
                delta_p
            ),

        "delta_C_best_pp":
            mean_sd_ci(
                delta_c
            ),
    }


# ------------------------------------------------------------
# Save seedwise CSV
# ------------------------------------------------------------

seed_csv = (
    OUT
    / "method_seedwise.csv"
)

with seed_csv.open(
    "w",
    newline="",
) as f:

    fieldnames = [
        "method",
        "seed",
        "p_worst_pct",
        "p_worst_attacker",
        "c_best_pct",
        "c_best_attacker",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()

    for method in [
        "PGARC",
        "GRL",
        "HSIC",
    ]:

        for seed in SEEDS:

            x = data[
                method
            ][seed]

            writer.writerow({
                "method":
                    method,

                "seed":
                    seed,

                "p_worst_pct":
                    x[
                        "p_worst_pct"
                    ],

                "p_worst_attacker":
                    x[
                        "p_worst_attacker"
                    ],

                "c_best_pct":
                    x[
                        "c_best_pct"
                    ],

                "c_best_attacker":
                    x[
                        "c_best_attacker"
                    ],
            })


# ------------------------------------------------------------
# Save descriptive summary CSV
# ------------------------------------------------------------

summary_csv = (
    OUT
    / "method_descriptive_summary.csv"
)

with summary_csv.open(
    "w",
    newline="",
) as f:

    fields = [
        "method",
        "metric",
        "n",
        "mean",
        "sample_sd",
        "min",
        "max",
        "ci95_low",
        "ci95_high",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields,
    )

    writer.writeheader()

    for method, metrics in (
        summary.items()
    ):

        for metric, stats in (
            metrics.items()
        ):

            writer.writerow({
                "method":
                    method,
                "metric":
                    metric,
                **stats,
            })


# ------------------------------------------------------------
# Save paired comparison CSV
# ------------------------------------------------------------

paired_csv = (
    OUT
    / "paired_seed_differences.csv"
)

with paired_csv.open(
    "w",
    newline="",
) as f:

    fields = [
        "comparison",
        "seed",
        "delta_p_pgarc_minus_baseline_pp",
        "delta_c_pgarc_minus_baseline_pp",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields,
    )

    writer.writeheader()

    for comparison, x in (
        comparisons.items()
    ):

        for row in x[
            "per_seed"
        ]:

            writer.writerow({
                "comparison":
                    comparison,
                **row,
            })


# ------------------------------------------------------------
# JSON audit
# ------------------------------------------------------------

audit = {
    "experiment":
        "TCSS_29_STATISTICAL_REPORTING",

    "version":
        "V001",

    "status":
        "PASS",

    "analysis_only":
        True,

    "model_training":
        False,

    "attacker_training":
        False,

    "legacy_test_used":
        False,

    "model_seeds":
        SEEDS,

    "attacker_seed":
        42,

    "n_model_seeds":
        3,

    "sd_definition":
        "sample_standard_deviation_ddof_1",

    "ci_definition":
        (
            "descriptive Student-t interval "
            "using df=2; not inferential evidence "
            "of population-level significance"
        ),

    "significance_testing_performed":
        False,

    "p_values_reported":
        False,

    "methods":
        summary,

    "paired_comparisons":
        comparisons,
}

(
    OUT
    / "statistical_reporting_audit.json"
).write_text(
    json.dumps(
        audit,
        indent=2,
    )
    + "\n"
)


# ------------------------------------------------------------
# Human-readable report
# ------------------------------------------------------------

lines = []

lines.append(
    "TCSS-29 STATISTICAL REPORTING V001"
)

lines.append(
    "=" * 88
)

lines.append("")

lines.append(
    "IMPORTANT: n=3 model seeds. "
    "Intervals below are descriptive, "
    "not evidence of statistical significance."
)

lines.append("")

for method in [
    "PGARC",
    "GRL",
    "HSIC",
]:

    lines.append(method)

    for seed in SEEDS:

        x = data[
            method
        ][seed]

        lines.append(
            f"  S{seed}: "
            f"P_worst="
            f"{x['p_worst_pct']:.4f}% "
            f"({x['p_worst_attacker']}), "
            f"C_best="
            f"{x['c_best_pct']:.4f}% "
            f"({x['c_best_attacker']})"
        )

    p = summary[
        method
    ]["P_worst"]

    c = summary[
        method
    ]["C_best"]

    lines.append(
        f"  P_worst mean±SD = "
        f"{p['mean']:.4f} ± "
        f"{p['sample_sd']:.4f}%"
    )

    lines.append(
        f"  P_worst range = "
        f"[{p['min']:.4f}, "
        f"{p['max']:.4f}]%"
    )

    lines.append(
        f"  descriptive 95% t interval = "
        f"[{p['ci95_low']:.4f}, "
        f"{p['ci95_high']:.4f}]%"
    )

    lines.append(
        f"  C_best mean±SD = "
        f"{c['mean']:.4f} ± "
        f"{c['sample_sd']:.4f}%"
    )

    lines.append(
        f"  C_best range = "
        f"[{c['min']:.4f}, "
        f"{c['max']:.4f}]%"
    )

    lines.append(
        f"  descriptive 95% t interval = "
        f"[{c['ci95_low']:.4f}, "
        f"{c['ci95_high']:.4f}]%"
    )

    lines.append("")


for comparison in [
    "PGARC_MINUS_GRL",
    "PGARC_MINUS_HSIC",
]:

    x = comparisons[
        comparison
    ]

    dp = x[
        "delta_P_worst_pp"
    ]

    dc = x[
        "delta_C_best_pp"
    ]

    lines.append(
        comparison
    )

    for row in x[
        "per_seed"
    ]:

        lines.append(
            f"  S{row['seed']}: "
            f"deltaP="
            f"{row['delta_p_pgarc_minus_baseline_pp']:+.4f} pp, "
            f"deltaC="
            f"{row['delta_c_pgarc_minus_baseline_pp']:+.4f} pp"
        )

    lines.append(
        f"  mean deltaP = "
        f"{dp['mean']:+.4f} ± "
        f"{dp['sample_sd']:.4f} pp"
    )

    lines.append(
        f"  descriptive 95% t interval = "
        f"[{dp['ci95_low']:+.4f}, "
        f"{dp['ci95_high']:+.4f}] pp"
    )

    lines.append(
        f"  mean deltaC = "
        f"{dc['mean']:+.4f} ± "
        f"{dc['sample_sd']:.4f} pp"
    )

    lines.append(
        f"  descriptive 95% t interval = "
        f"[{dc['ci95_low']:+.4f}, "
        f"{dc['ci95_high']:+.4f}] pp"
    )

    lines.append("")


lines.append(
    "No p-values or statistical-significance "
    "claims are supported by this n=3 analysis."
)

report = (
    OUT
    / "summary.txt"
)

report.write_text(
    "\n".join(lines)
    + "\n"
)


print(
    report.read_text()
)

print(
    "Saved:",
    seed_csv,
)

print(
    "Saved:",
    summary_csv,
)

print(
    "Saved:",
    paired_csv,
)

print(
    "Saved:",
    OUT
    / "statistical_reporting_audit.json",
)
