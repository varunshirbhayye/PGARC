#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

RUNS = E6 / "runs"
TABLES = E6 / "tables"
SUMMARY = E6 / "summary"

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


BACKBONES = [
    "BERT",
    "DEBERTA",
]

SEEDS = [
    42,
    43,
    44,
]

CONFIGS = [
    "FULL",
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]


# ============================================================
# Verify external-attack phase first
# ============================================================

status_path = (
    SUMMARY
    / "E6_05_EXTERNAL_ATTACK_PHASE_STATUS_V001.json"
)

if not status_path.exists():
    raise FileNotFoundError(
        status_path
    )

status = json.loads(
    status_path.read_text()
)

assert (
    status["completed_verified_runs"]
    == 150
)

assert (
    status["failed_runs"]
    == 0
)

assert (
    status["test_split_used"]
    is False
)


# ============================================================
# Metric-column discovery
# ============================================================

def find_accuracy_column(
    df,
    target,
):

    target = target.lower()

    preferred = {
        "persona": [
            "persona_accuracy",
            "persona_acc",
            "persona_probe_accuracy",
            "persona_val_accuracy",
        ],

        "content": [
            "content_accuracy",
            "content_acc",
            "content_probe_accuracy",
            "content_val_accuracy",
        ],
    }

    lower_to_original = {
        c.lower(): c
        for c in df.columns
    }

    for candidate in preferred[
        target
    ]:

        if candidate in lower_to_original:

            return lower_to_original[
                candidate
            ]

    matches = [
        c
        for c in df.columns
        if target in c.lower()
        and (
            "acc" in c.lower()
            or "accuracy" in c.lower()
        )
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Could not uniquely identify "
            f"{target} accuracy column.\n"
            f"Columns: {list(df.columns)}\n"
            f"Matches: {matches}"
        )

    return matches[0]


def to_fraction(value):

    x = float(value)

    if 0.0 <= x <= 1.0:
        return x

    if 0.0 <= x <= 100.0:
        return x / 100.0

    raise RuntimeError(
        f"Unexpected accuracy value: {x}"
    )


# ============================================================
# Load one external-probe result
# ============================================================

def load_result(
    backbone,
    seed,
    config,
    attacker,
):

    if config == "FULL":

        run = (
            RUNS
            / (
                f"RUN_E6_01_{backbone}_"
                f"S{seed}_{attacker}_V001"
            )
        )

        source = "E6_01_FULL"

    else:

        run = (
            RUNS
            / (
                f"RUN_E6_05_{backbone}_"
                f"S{seed}_{config}_"
                f"{attacker}_V001"
            )
        )

        source = "E6_05_ABLATION"

    metrics = (
        run / "metrics.csv"
    )

    if not metrics.exists():
        raise FileNotFoundError(
            metrics
        )

    df = pd.read_csv(
        metrics
    )

    if "representation" not in df.columns:
        raise RuntimeError(
            f"No representation column: {metrics}"
        )

    row = df[
        df["representation"]
        == "ZC_FINAL_ADVV2"
    ]

    if len(row) != 1:

        raise RuntimeError(
            f"{metrics}: expected one "
            f"ZC_FINAL_ADVV2 row, "
            f"found {len(row)}"
        )

    persona_col = (
        find_accuracy_column(
            df,
            "persona",
        )
    )

    content_col = (
        find_accuracy_column(
            df,
            "content",
        )
    )

    r = row.iloc[0]

    persona = to_fraction(
        r[persona_col]
    )

    content = to_fraction(
        r[content_col]
    )

    return {
        "backbone":
            backbone,

        "seed":
            seed,

        "configuration":
            config,

        "attacker":
            attacker,

        "persona_accuracy":
            persona,

        "content_accuracy":
            content,

        "persona_metric_column":
            persona_col,

        "content_metric_column":
            content_col,

        "source":
            source,

        "run_dir":
            str(run),
    }


# ============================================================
# Load all BERT + DeBERTa results
#
# 2 backbones x 6 configs x 3 seeds x 5 attackers
# = 180 rows
# ============================================================

records = []

for backbone in BACKBONES:

    for config in CONFIGS:

        for seed in SEEDS:

            for attacker in ATTACKERS:

                records.append(
                    load_result(
                        backbone,
                        seed,
                        config,
                        attacker,
                    )
                )


all_df = pd.DataFrame(
    records
)

assert len(all_df) == 180


all_path = (
    TABLES
    / "E6_05_BERT_DEBERTA_ALL180_V001.csv"
)

all_df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Per-seed P_worst and C_best
# ============================================================

per_seed_rows = []


for (
    backbone,
    config,
    seed,
), g in all_df.groupby(
    [
        "backbone",
        "configuration",
        "seed",
    ],
    sort=False,
):

    assert len(g) == 5

    p_idx = (
        g[
            "persona_accuracy"
        ].idxmax()
    )

    c_idx = (
        g[
            "content_accuracy"
        ].idxmax()
    )

    p_row = g.loc[
        p_idx
    ]

    c_row = g.loc[
        c_idx
    ]

    per_seed_rows.append(
        {
            "backbone":
                backbone,

            "configuration":
                config,

            "seed":
                int(seed),

            "P_worst":
                float(
                    p_row[
                        "persona_accuracy"
                    ]
                ),

            "P_worst_attacker":
                str(
                    p_row[
                        "attacker"
                    ]
                ),

            "C_best":
                float(
                    c_row[
                        "content_accuracy"
                    ]
                ),

            "C_best_attacker":
                str(
                    c_row[
                        "attacker"
                    ]
                ),
        }
    )


per_seed = pd.DataFrame(
    per_seed_rows
)

assert len(per_seed) == 36


per_seed_path = (
    TABLES
    / "E6_05_BERT_DEBERTA_PER_SEED_V001.csv"
)

per_seed.to_csv(
    per_seed_path,
    index=False,
)


# ============================================================
# Three-seed summary
# ============================================================

summary_rows = []


for (
    backbone,
    config,
), g in per_seed.groupby(
    [
        "backbone",
        "configuration",
    ],
    sort=False,
):

    assert len(g) == 3

    summary_rows.append(
        {
            "backbone":
                backbone,

            "configuration":
                config,

            "P_worst_mean":
                float(
                    g[
                        "P_worst"
                    ].mean()
                ),

            "P_worst_sd":
                float(
                    g[
                        "P_worst"
                    ].std(
                        ddof=1
                    )
                ),

            "P_worst_min":
                float(
                    g[
                        "P_worst"
                    ].min()
                ),

            "P_worst_max":
                float(
                    g[
                        "P_worst"
                    ].max()
                ),

            "C_best_mean":
                float(
                    g[
                        "C_best"
                    ].mean()
                ),

            "C_best_sd":
                float(
                    g[
                        "C_best"
                    ].std(
                        ddof=1
                    )
                ),

            "C_best_min":
                float(
                    g[
                        "C_best"
                    ].min()
                ),

            "C_best_max":
                float(
                    g[
                        "C_best"
                    ].max()
                ),
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)

assert len(summary_df) == 12


# ============================================================
# Reproduce locked FULL backbone results
# ============================================================

expected_full = {
    "BERT": {
        "P": 0.028833,
        "C": 0.708800,
    },

    "DEBERTA": {
        "P": 0.036967,
        "C": 0.560267,
    },
}


for backbone, expected in (
    expected_full.items()
):

    row = summary_df[
        (
            summary_df[
                "backbone"
            ]
            == backbone
        )
        &
        (
            summary_df[
                "configuration"
            ]
            == "FULL"
        )
    ].iloc[0]

    p_diff = abs(
        float(
            row["P_worst_mean"]
        )
        - expected["P"]
    )

    c_diff = abs(
        float(
            row["C_best_mean"]
        )
        - expected["C"]
    )

    # 0.005 percentage-point tolerance.
    assert p_diff < 0.00005, (
        backbone,
        "FULL P mismatch",
        row["P_worst_mean"],
        expected["P"],
    )

    assert c_diff < 0.00005, (
        backbone,
        "FULL C mismatch",
        row["C_best_mean"],
        expected["C"],
    )


# ============================================================
# Delta against backbone-specific FULL
# ============================================================

delta_rows = []

for _, row in (
    summary_df.iterrows()
):

    backbone = row[
        "backbone"
    ]

    full = summary_df[
        (
            summary_df[
                "backbone"
            ]
            == backbone
        )
        &
        (
            summary_df[
                "configuration"
            ]
            == "FULL"
        )
    ].iloc[0]

    d = dict(
        row
    )

    d[
        "delta_P_vs_FULL"
    ] = (
        row[
            "P_worst_mean"
        ]
        - full[
            "P_worst_mean"
        ]
    )

    d[
        "delta_C_vs_FULL"
    ] = (
        row[
            "C_best_mean"
        ]
        - full[
            "C_best_mean"
        ]
    )

    delta_rows.append(
        d
    )


summary_df = pd.DataFrame(
    delta_rows
)


summary_path = (
    TABLES
    / "E6_05_BERT_DEBERTA_ABLATION_SUMMARY_V001.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# DistilBERT verified E3 reference
#
# Raw E3 run artifacts are not reconstructed here.
# These are the previously verified E3 aggregate results.
# ============================================================

distilbert_rows = [
    {
        "backbone": "DISTILBERT",
        "configuration": "FULL",
        "P_worst_mean": 0.035633,
        "C_best_mean": 0.768967,
    },
    {
        "backbone": "DISTILBERT",
        "configuration": "NOADV",
        "P_worst_mean": 0.038500,
        "C_best_mean": 0.771133,
    },
    {
        "backbone": "DISTILBERT",
        "configuration": "FIXEDCRITIC",
        "P_worst_mean": 0.042800,
        "C_best_mean": 0.769100,
    },
    {
        "backbone": "DISTILBERT",
        "configuration": "NOREF",
        "P_worst_mean": 0.038200,
        "C_best_mean": 0.769733,
    },
    {
        "backbone": "DISTILBERT",
        "configuration": "FROZENGATE",
        "P_worst_mean": 0.038400,
        "C_best_mean": 0.768933,
    },
    {
        "backbone": "DISTILBERT",
        "configuration": "NONORM",
        "P_worst_mean": 0.035967,
        "C_best_mean": 0.768967,
    },
]

distil = pd.DataFrame(
    distilbert_rows
)

full_distil = distil[
    distil[
        "configuration"
    ] == "FULL"
].iloc[0]

distil[
    "delta_P_vs_FULL"
] = (
    distil[
        "P_worst_mean"
    ]
    - full_distil[
        "P_worst_mean"
    ]
)

distil[
    "delta_C_vs_FULL"
] = (
    distil[
        "C_best_mean"
    ]
    - full_distil[
        "C_best_mean"
    ]
)

distil[
    "P_worst_sd"
] = np.nan

distil[
    "C_best_sd"
] = np.nan

distil[
    "source"
] = (
    "Previously verified DistilBERT E3 aggregate"
)


# ============================================================
# Cross-backbone final table
# ============================================================

new_summary = summary_df[
    [
        "backbone",
        "configuration",
        "P_worst_mean",
        "P_worst_sd",
        "C_best_mean",
        "C_best_sd",
        "delta_P_vs_FULL",
        "delta_C_vs_FULL",
    ]
].copy()

new_summary[
    "source"
] = (
    "E6_05 external-probe aggregation"
)


final = pd.concat(
    [
        distil[
            new_summary.columns
        ],
        new_summary,
    ],
    ignore_index=True,
)


order_backbone = {
    "DISTILBERT": 0,
    "BERT": 1,
    "DEBERTA": 2,
}

order_config = {
    "FULL": 0,
    "NOADV": 1,
    "FIXEDCRITIC": 2,
    "NOREF": 3,
    "FROZENGATE": 4,
    "NONORM": 5,
}

final[
    "_bo"
] = final[
    "backbone"
].map(
    order_backbone
)

final[
    "_co"
] = final[
    "configuration"
].map(
    order_config
)

final = (
    final
    .sort_values(
        [
            "_bo",
            "_co",
        ]
    )
    .drop(
        columns=[
            "_bo",
            "_co",
        ]
    )
    .reset_index(
        drop=True
    )
)


final_path = (
    TABLES
    / "E6_05_FINAL_THREE_BACKBONE_ABLATION_V001.csv"
)

final.to_csv(
    final_path,
    index=False,
)


# ============================================================
# Percentage presentation table
# ============================================================

display = final.copy()

for c in [
    "P_worst_mean",
    "P_worst_sd",
    "C_best_mean",
    "C_best_sd",
    "delta_P_vs_FULL",
    "delta_C_vs_FULL",
]:

    display[c] = (
        display[c]
        * 100.0
    )


display_path = (
    TABLES
    / "E6_05_FINAL_THREE_BACKBONE_ABLATION_PERCENT_V001.csv"
)

display.to_csv(
    display_path,
    index=False,
)


# ============================================================
# Component consistency across BERT/DeBERTa
# ============================================================

consistency_rows = []

for config in CONFIGS[1:]:

    x = summary_df[
        summary_df[
            "configuration"
        ] == config
    ]

    assert len(x) == 2

    consistency_rows.append(
        {
            "configuration":
                config,

            "backbones_evaluated":
                2,

            "backbones_with_increased_leakage_vs_full":
                int(
                    (
                        x[
                            "delta_P_vs_FULL"
                        ]
                        > 0
                    ).sum()
                ),

            "backbones_with_decreased_leakage_vs_full":
                int(
                    (
                        x[
                            "delta_P_vs_FULL"
                        ]
                        < 0
                    ).sum()
                ),

            "mean_delta_P_pp":
                float(
                    x[
                        "delta_P_vs_FULL"
                    ].mean()
                    * 100.0
                ),

            "mean_delta_C_pp":
                float(
                    x[
                        "delta_C_vs_FULL"
                    ].mean()
                    * 100.0
                ),
        }
    )


consistency = pd.DataFrame(
    consistency_rows
)

consistency.to_csv(
    TABLES
    / "E6_05_COMPONENT_CONSISTENCY_V001.csv",
    index=False,
)


# ============================================================
# Final numerical-analysis status
# ============================================================

status_obj = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_05",

    "name":
        "cross_backbone_component_ablation",

    "status":
        "NUMERICAL_ANALYSIS_DONE",

    "new_backbones":
        [
            "BERT",
            "DEBERTA",
        ],

    "configurations":
        CONFIGS,

    "new_external_probe_results":
        150,

    "full_external_probe_results_reused":
        30,

    "total_BERT_DEBERTA_probe_rows":
        180,

    "per_seed_summary_rows":
        36,

    "three_seed_summary_rows":
        12,

    "distilbert_reference":
        "Previously verified E3 aggregate results",

    "primary_privacy_metric":
        "P_worst = maximum external persona probe accuracy",

    "primary_utility_metric":
        "C_best = maximum external content probe accuracy",

    "full_result_reproduction":
        {
            "BERT": True,
            "DEBERTA": True,
        },

    "retuned":
        False,

    "p_values":
        False,

    "test_split_used":
        False,

    "final_table":
        str(
            final_path
        ),
}

(
    SUMMARY
    / "E6_05_FINAL_SUMMARY_V001.json"
).write_text(
    json.dumps(
        status_obj,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 118)
print("E6_05 — CROSS-BACKBONE COMPONENT ABLATION")
print("=" * 118)

print()
print(
    "BERT + DEBERTA PER-SEED RESULTS (%)"
)

show_seed = per_seed.copy()

show_seed[
    "P_worst"
] *= 100.0

show_seed[
    "C_best"
] *= 100.0

print(
    show_seed.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 118)
print("FINAL THREE-BACKBONE ABLATION TABLE (%)")
print("=" * 118)

show = display[
    [
        "backbone",
        "configuration",
        "P_worst_mean",
        "P_worst_sd",
        "C_best_mean",
        "C_best_sd",
        "delta_P_vs_FULL",
        "delta_C_vs_FULL",
    ]
].copy()

print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 118)
print("COMPONENT CONSISTENCY — NEW BACKBONES")
print("=" * 118)

print(
    consistency.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 118)
print("AUDIT")
print("=" * 118)
print("NEW PROBE RUNS           : 150 / 150")
print("FULL BERT REPRODUCTION   : PASS")
print("FULL DEBERTA REPRODUCTION: PASS")
print("RETUNING                 : FALSE")
print("P-VALUES                 : FALSE")
print("TEST USED                : FALSE")
print("=" * 118)
