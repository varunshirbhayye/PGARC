#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"
FINAL = MASTER / "final_test"

RUN_ROOT = (
    FINAL
    / "runs"
    / "PT_05_V001"
)

TABLES = (
    FINAL
    / "tables"
)

SUMMARY = (
    FINAL
    / "summary"
)

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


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


def sha256_file(path, block=16 * 1024 * 1024):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def verify_digest(
    json_path,
    digest_path,
):

    expected = (
        Path(digest_path)
        .read_text()
        .strip()
        .split()[0]
    )

    actual = sha256_file(
        json_path
    )

    if actual != expected:

        raise RuntimeError(
            f"SHA256 verification failed: "
            f"{json_path}"
        )

    return actual


# ============================================================
# Verify frozen 15-run lock
# ============================================================

RUN_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.json"
)

RUN_LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.sha256"
)


run_lock_sha = verify_digest(
    RUN_LOCK,
    RUN_LOCK_SHA,
)


run_lock = json.loads(
    RUN_LOCK.read_text()
)


if (
    run_lock.get("status")
    != "FROZEN"
):

    raise RuntimeError(
        "PT_05B run lock is not FROZEN."
    )


if int(
    run_lock[
        "completed_runs"
    ]
) != 15:

    raise RuntimeError(
        "Frozen run lock does not contain "
        "15 completed runs."
    )


# ============================================================
# Reverify each metrics artifact against PT_05B
# ============================================================

rows = []


for seed in SEEDS:

    for attacker in ATTACKERS:

        run_name = (
            f"RUN_PT_05_MODEL_S{seed}_"
            f"ATTACKER_{attacker}_V001"
        )

        frozen_record = (
            run_lock[
                "run_records"
            ][
                run_name
            ]
        )

        metrics_record = (
            frozen_record[
                "files"
            ][
                "metrics.json"
            ]
        )


        metrics_path = Path(
            metrics_record[
                "path"
            ]
        )


        if (
            sha256_file(
                metrics_path
            )
            !=
            metrics_record[
                "sha256"
            ]
        ):

            raise RuntimeError(
                f"Frozen metric changed: "
                f"{metrics_path}"
            )


        m = json.loads(
            metrics_path.read_text()
        )


        rows.append(
            {
                "model_seed":
                    seed,

                "attacker":
                    attacker,

                "attacker_seed":
                    int(
                        m[
                            "attacker_seed"
                        ]
                    ),

                "persona_accuracy":
                    float(
                        m[
                            "persona_accuracy"
                        ]
                    ),

                "persona_balanced_accuracy":
                    float(
                        m[
                            "persona_balanced_accuracy"
                        ]
                    ),

                "persona_macro_f1":
                    float(
                        m[
                            "persona_macro_f1"
                        ]
                    ),

                "content_accuracy":
                    float(
                        m[
                            "content_accuracy"
                        ]
                    ),

                "content_balanced_accuracy":
                    float(
                        m[
                            "content_balanced_accuracy"
                        ]
                    ),

                "content_macro_f1":
                    float(
                        m[
                            "content_macro_f1"
                        ]
                    ),

                "persona_selected_epochs":
                    m.get(
                        "persona_selected_epochs"
                    ),

                "content_selected_epochs":
                    m.get(
                        "content_selected_epochs"
                    ),
            }
        )


if len(rows) != 15:

    raise RuntimeError(
        f"Expected 15 metric rows, "
        f"got {len(rows)}"
    )


df = pd.DataFrame(
    rows
)


# ============================================================
# Per-seed mechanical aggregation
# ============================================================

seed_rows = []


for seed in SEEDS:

    sdf = (
        df[
            df[
                "model_seed"
            ]
            == seed
        ]
        .copy()
    )


    if len(sdf) != 5:

        raise RuntimeError(
            f"S{seed}: expected 5 attackers"
        )


    worst_persona_idx = (
        sdf[
            "persona_accuracy"
        ].idxmax()
    )

    best_content_idx = (
        sdf[
            "content_accuracy"
        ].idxmax()
    )


    worst_persona_row = (
        sdf.loc[
            worst_persona_idx
        ]
    )

    best_content_row = (
        sdf.loc[
            best_content_idx
        ]
    )


    seed_rows.append(
        {
            "model_seed":
                seed,

            "Pworst":
                float(
                    worst_persona_row[
                        "persona_accuracy"
                    ]
                ),

            "Pworst_attacker":
                str(
                    worst_persona_row[
                        "attacker"
                    ]
                ),

            "Cbest":
                float(
                    best_content_row[
                        "content_accuracy"
                    ]
                ),

            "Cbest_attacker":
                str(
                    best_content_row[
                        "attacker"
                    ]
                ),
        }
    )


seed_df = pd.DataFrame(
    seed_rows
)


# ============================================================
# Three-seed summary
# ============================================================

p_values = (
    seed_df[
        "Pworst"
    ].to_numpy(
        dtype=np.float64
    )
)

c_values = (
    seed_df[
        "Cbest"
    ].to_numpy(
        dtype=np.float64
    )
)


P_MEAN = float(
    np.mean(
        p_values
    )
)

P_SD = float(
    np.std(
        p_values,
        ddof=1,
    )
)

C_MEAN = float(
    np.mean(
        c_values
    )
)

C_SD = float(
    np.std(
        c_values,
        ddof=1,
    )
)


# ============================================================
# Per-attacker three-seed descriptive summary
# ============================================================

attacker_rows = []


for attacker in ATTACKERS:

    adf = (
        df[
            df[
                "attacker"
            ]
            == attacker
        ]
    )


    if len(adf) != 3:

        raise RuntimeError(
            f"{attacker}: expected 3 seeds"
        )


    attacker_rows.append(
        {
            "attacker":
                attacker,

            "persona_accuracy_mean":
                float(
                    adf[
                        "persona_accuracy"
                    ].mean()
                ),

            "persona_accuracy_sd":
                float(
                    adf[
                        "persona_accuracy"
                    ].std(
                        ddof=1
                    )
                ),

            "content_accuracy_mean":
                float(
                    adf[
                        "content_accuracy"
                    ].mean()
                ),

            "content_accuracy_sd":
                float(
                    adf[
                        "content_accuracy"
                    ].std(
                        ddof=1
                    )
                ),
        }
    )


attacker_df = pd.DataFrame(
    attacker_rows
)


# ============================================================
# Convert reporting tables to percentages
# ============================================================

all_results_pct = df.copy()

for col in [
    "persona_accuracy",
    "persona_balanced_accuracy",
    "persona_macro_f1",
    "content_accuracy",
    "content_balanced_accuracy",
    "content_macro_f1",
]:

    all_results_pct[col] = (
        100.0
        * all_results_pct[col]
    )


seed_pct = seed_df.copy()

seed_pct["Pworst_pct"] = (
    100.0
    * seed_pct["Pworst"]
)

seed_pct["Cbest_pct"] = (
    100.0
    * seed_pct["Cbest"]
)


attacker_pct = attacker_df.copy()

for col in [
    "persona_accuracy_mean",
    "persona_accuracy_sd",
    "content_accuracy_mean",
    "content_accuracy_sd",
]:

    attacker_pct[col] = (
        100.0
        * attacker_pct[col]
    )


# ============================================================
# Save tables
# ============================================================

ALL_TABLE = (
    TABLES
    / "PT_06_ALL_15_ATTACKER_RESULTS_V001.csv"
)

SEED_TABLE = (
    TABLES
    / "PT_06_PRIMARY_PER_SEED_V001.csv"
)

ATTACKER_TABLE = (
    TABLES
    / "PT_06_PER_ATTACKER_SUMMARY_V001.csv"
)


all_results_pct.to_csv(
    ALL_TABLE,
    index=False,
)

seed_pct.to_csv(
    SEED_TABLE,
    index=False,
)

attacker_pct.to_csv(
    ATTACKER_TABLE,
    index=False,
)


# ============================================================
# Final summary JSON
# ============================================================

summary = {

    "artifact":
        "PT_06_FINAL_LEGACY_TEST_AGGREGATION",

    "version":
        "V001",

    "status":
        "FINAL",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "evaluation_role":
        "LEGACY_BENCHMARK_TEST",

    "frozen_attacker_run_lock": {
        "path":
            str(
                RUN_LOCK.resolve()
            ),

        "sha256":
            run_lock_sha,
    },

    "model_seeds":
        SEEDS,

    "attackers":
        ATTACKERS,

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "train_examples":
        30000,

    "test_examples":
        14633,

    "test_subsampling":
        False,

    "per_seed":
        [
            {
                "model_seed":
                    int(row[
                        "model_seed"
                    ]),

                "Pworst_fraction":
                    float(
                        row[
                            "Pworst"
                        ]
                    ),

                "Pworst_percent":
                    float(
                        100.0
                        * row[
                            "Pworst"
                        ]
                    ),

                "Pworst_attacker":
                    row[
                        "Pworst_attacker"
                    ],

                "Cbest_fraction":
                    float(
                        row[
                            "Cbest"
                        ]
                    ),

                "Cbest_percent":
                    float(
                        100.0
                        * row[
                            "Cbest"
                        ]
                    ),

                "Cbest_attacker":
                    row[
                        "Cbest_attacker"
                    ],
            }

            for row in seed_rows
        ],

    "three_seed_primary_summary": {

        "Pworst_mean_fraction":
            P_MEAN,

        "Pworst_sd_fraction":
            P_SD,

        "Pworst_mean_percent":
            100.0 * P_MEAN,

        "Pworst_sd_percentage_points":
            100.0 * P_SD,

        "Cbest_mean_fraction":
            C_MEAN,

        "Cbest_sd_fraction":
            C_SD,

        "Cbest_mean_percent":
            100.0 * C_MEAN,

        "Cbest_sd_percentage_points":
            100.0 * C_SD,

        "sd_definition":
            "sample standard deviation across the three frozen model seeds; ddof=1",
    },

    "primary_privacy_definition":
        (
            "Pworst = maximum persona accuracy "
            "across the five frozen external attackers "
            "for each frozen model seed."
        ),

    "primary_utility_definition":
        (
            "Cbest = maximum content accuracy "
            "across the five frozen external attackers "
            "for each frozen model seed."
        ),

    "aggregation_only":
        True,

    "model_selection":
        False,

    "attacker_selection_for_training":
        False,

    "protocol_retuning":
        False,

    "model_retraining":
        False,

    "test_driven_changes":
        False,

    "tables": {
        "all_15_results":
            {
                "path":
                    str(
                        ALL_TABLE.resolve()
                    ),

                "sha256":
                    sha256_file(
                        ALL_TABLE
                    ),
            },

        "per_seed_primary":
            {
                "path":
                    str(
                        SEED_TABLE.resolve()
                    ),

                "sha256":
                    sha256_file(
                        SEED_TABLE
                    ),
            },

        "per_attacker_summary":
            {
                "path":
                    str(
                        ATTACKER_TABLE.resolve()
                    ),

                "sha256":
                    sha256_file(
                        ATTACKER_TABLE
                    ),
            },
    },
}


SUMMARY_JSON = (
    SUMMARY
    / "PT_06_FINAL_LEGACY_TEST_SUMMARY_V001.json"
)

SUMMARY_JSON.write_text(
    json.dumps(
        summary,
        indent=2
    ) + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 116)
print("PT_06 — FINAL LEGACY BENCHMARK AGGREGATION")
print("=" * 116)

print(
    "FROZEN ATTACKER RUN LOCK   : PASS"
)

print(
    "RUNS AGGREGATED            : 15"
)

print(
    "MODEL SEEDS                : 42,43,44"
)

print(
    "ATTACKERS                  : RIDGE,LOGREG,MLP2,MLP3,KNN5"
)

print()


for row in seed_rows:

    print(
        f"S{row['model_seed']} "
        f"Pworst = "
        f"{100.0 * row['Pworst']:.4f}% "
        f"[{row['Pworst_attacker']}]"
    )

    print(
        f"S{row['model_seed']} "
        f"Cbest  = "
        f"{100.0 * row['Cbest']:.4f}% "
        f"[{row['Cbest_attacker']}]"
    )

    print()


print("-" * 116)

print(
    "FINAL PWORST               : "
    f"{100.0 * P_MEAN:.4f}% "
    f"± "
    f"{100.0 * P_SD:.4f} pp"
)

print(
    "FINAL CBEST                : "
    f"{100.0 * C_MEAN:.4f}% "
    f"± "
    f"{100.0 * C_SD:.4f} pp"
)

print("-" * 116)

print(
    "SD                         : sample SD across 3 frozen seeds"
)

print(
    "MODEL SELECTION            : FALSE"
)

print(
    "PROTOCOL RETUNING          : FALSE"
)

print(
    "MODEL RETRAINING           : FALSE"
)

print(
    "TEST-DRIVEN CHANGES        : FALSE"
)

print(
    "PT_06 STATUS               : FINAL"
)

print("=" * 116)

print()
print(
    "SUMMARY:",
    SUMMARY_JSON
)

print(
    "TABLE 1:",
    ALL_TABLE
)

print(
    "TABLE 2:",
    SEED_TABLE
)

print(
    "TABLE 3:",
    ATTACKER_TABLE
)
