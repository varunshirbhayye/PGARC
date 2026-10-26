#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# =====================================================================
# Paths
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)


FULL_LOCK = (
    E12
    / "00_PROTOCOL"
    / "E12_10B_FULL15_ATTACK_REUSE_LOCK_V001.json"
)

NEW75_LOCK = (
    E12
    / "00_PROTOCOL"
    / "E12_11D_NEW75_ATTACK_INTEGRITY_LOCK_V001.json"
)

NEW75_TABLE = (
    E12
    / "06_TABLES"
    / "E12_11D_NEW75_CELL_METRICS_V001.csv"
)


OUT_ALL90 = (
    E12
    / "06_TABLES"
    / "E12_12A_ALL90_CELL_METRICS_V001.csv"
)

OUT_PER_SEED = (
    E12
    / "06_TABLES"
    / "E12_12A_DISTILBERT_PER_SEED_V001.csv"
)

OUT_SUMMARY = (
    E12
    / "06_TABLES"
    / "E12_12A_DISTILBERT_SUMMARY_V001.csv"
)

OUT_DELTA_SEED = (
    E12
    / "06_TABLES"
    / "E12_12A_DISTILBERT_PAIRED_DELTAS_PER_SEED_V001.csv"
)

OUT_JSON = (
    E12
    / "07_SUMMARY"
    / "E12_12A_DISTILBERT_CORRECTED_AGGREGATION_V001.json"
)


# =====================================================================
# Frozen input identities
# =====================================================================

EXPECTED_FULL_LOCK_SHA = (
    "b327c0d78e7049cd2d382644f81959211cc7ef4cfbf09cbbe645fcc9efd8976c"
)

EXPECTED_NEW75_LOCK_SHA = (
    "de417a16a10e944a7c315525c454d2c8de13d2d07d5a957ea0b8adb590df26ed"
)

EXPECTED_NEW75_TABLE_SHA = (
    "f2ed3ba1b998d7bb6e0753fe7071462030a6837fd54c195b03ae18a71daddb83"
)


VARIANTS = [
    "FULL",
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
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


# =====================================================================
# Utilities
# =====================================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def mean_sd(values):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    require(
        x.shape == (3,),
        f"Expected 3 seeds, got {x.shape}.",
    )

    return (
        float(np.mean(x)),
        float(np.std(x, ddof=1)),
    )


def tied_attackers(df, column, target):

    names = sorted(
        df.loc[
            np.isclose(
                df[column].astype(float),
                float(target),
                rtol=0.0,
                atol=1e-15,
            ),
            "attacker",
        ]
        .astype(str)
        .tolist()
    )

    require(
        len(names) >= 1,
        (
            f"No attacker matched "
            f"{column}={target}"
        ),
    )

    return ",".join(
        names
    )


# =====================================================================
# Input identity
# =====================================================================

print("=" * 130)
print(
    "E12_12A — CORRECTED DISTILBERT "
    "CURRENT ADVV2 COMPONENT ABLATION AGGREGATION"
)
print("=" * 130)


for path, expected, label in [
    (
        FULL_LOCK,
        EXPECTED_FULL_LOCK_SHA,
        "E12_10B FULL15 LOCK",
    ),
    (
        NEW75_LOCK,
        EXPECTED_NEW75_LOCK_SHA,
        "E12_11D NEW75 LOCK",
    ),
    (
        NEW75_TABLE,
        EXPECTED_NEW75_TABLE_SHA,
        "E12_11D NEW75 TABLE",
    ),
]:

    require(
        path.exists(),
        f"{label} missing: {path}",
    )

    require(
        sha(path) == expected,
        f"{label} SHA mismatch.",
    )

    print(
        f"{label:32s}: PASS"
    )


full_lock = json.loads(
    FULL_LOCK.read_text()
)

new75_lock = json.loads(
    NEW75_LOCK.read_text()
)


require(
    full_lock["status"] == "PASS",
    "E12_10B status != PASS.",
)

require(
    full_lock["full_cells_reused"] == 15,
    "FULL cell count != 15.",
)

require(
    new75_lock["status"] == "PASS",
    "E12_11D status != PASS.",
)

require(
    new75_lock["new_attack_cells"] == 75,
    "New attack count != 75.",
)

require(
    new75_lock[
        "total_final_evaluation_cells"
    ] == 90,
    "Total evaluation cell count != 90.",
)

require(
    full_lock["attacker_seed"] == 42,
    "FULL attacker RNG != 42.",
)

require(
    new75_lock["attacker_seed"] == 42,
    "Ablation attacker RNG != 42.",
)

require(
    full_lock["representation"]
    == "ZC_FINAL_ADVV2",
    "FULL representation mismatch.",
)

require(
    new75_lock["representation"]
    == "ZC_FINAL_ADVV2",
    "Ablation representation mismatch.",
)


print("GLOBAL PROTOCOL CONTRACT        : PASS")


# =====================================================================
# FULL 15 cells
# =====================================================================

full_rows = []


for row in full_lock["rows"]:

    full_rows.append({

        "variant":
            "FULL",

        "model_seed":
            int(
                row["model_seed"]
            ),

        "attacker":
            row["attacker"],

        "attacker_seed":
            int(
                row["attacker_seed"]
            ),

        "persona_accuracy":
            float(
                row[
                    "persona_accuracy"
                ]
            ),

        "content_accuracy":
            float(
                row[
                    "content_accuracy"
                ]
            ),

        "train_samples":
            int(
                row[
                    "train_samples"
                ]
            ),

        "val_samples":
            int(
                row[
                    "val_samples"
                ]
            ),

        "dimension":
            int(
                row[
                    "dimension"
                ]
            ),

        "source":
            "E12_10B_REUSED_FULL",
    })


full_df = pd.DataFrame(
    full_rows
)


require(
    len(full_df) == 15,
    f"FULL rows != 15: {len(full_df)}",
)


# =====================================================================
# New 75 cells
# =====================================================================

new_df = pd.read_csv(
    NEW75_TABLE
)


required_columns = [
    "variant",
    "model_seed",
    "attacker",
    "attacker_seed",
    "persona_accuracy",
    "content_accuracy",
    "train_samples",
    "val_samples",
    "dimension",
]


for col in required_columns:

    require(
        col in new_df.columns,
        f"New75 table missing {col}.",
    )


require(
    len(new_df) == 75,
    f"New table rows != 75: {len(new_df)}",
)


new_small = new_df[
    required_columns
].copy()

new_small["source"] = (
    "E12_11D_NEW_ATTACK"
)


# =====================================================================
# Combined exact 90-cell matrix
# =====================================================================

all_df = pd.concat(
    [
        full_df,
        new_small,
    ],
    ignore_index=True,
)


require(
    len(all_df) == 90,
    f"Combined row count != 90: {len(all_df)}",
)


all_df["model_seed"] = (
    all_df["model_seed"]
    .astype(int)
)

all_df["attacker_seed"] = (
    all_df["attacker_seed"]
    .astype(int)
)

all_df["train_samples"] = (
    all_df["train_samples"]
    .astype(int)
)

all_df["val_samples"] = (
    all_df["val_samples"]
    .astype(int)
)

all_df["dimension"] = (
    all_df["dimension"]
    .astype(int)
)


# No duplicate variant × seed × attacker.
require(
    not all_df.duplicated(
        [
            "variant",
            "model_seed",
            "attacker",
        ]
    ).any(),
    "Duplicate final attack cells detected.",
)


expected_cells = {
    (
        variant,
        seed,
        attacker,
    )
    for variant in VARIANTS
    for seed in SEEDS
    for attacker in ATTACKERS
}


actual_cells = set(
    zip(
        all_df["variant"],
        all_df["model_seed"],
        all_df["attacker"],
    )
)


require(
    actual_cells == expected_cells,
    (
        "Final 90-cell matrix mismatch.\n"
        f"Missing: "
        f"{sorted(expected_cells-actual_cells)}\n"
        f"Extra: "
        f"{sorted(actual_cells-expected_cells)}"
    ),
)


require(
    set(
        all_df["attacker_seed"]
    )
    == {42},
    "Attacker RNG is not uniformly 42.",
)

require(
    set(
        all_df["train_samples"]
    )
    == {30000},
    "Train sample count changed.",
)

require(
    set(
        all_df["val_samples"]
    )
    == {10000},
    "Val sample count changed.",
)

require(
    set(
        all_df["dimension"]
    )
    == {128},
    "Representation dimension changed.",
)


print("FINAL ATTACK CELL MATRIX        : 90/90 PASS")
print("ATTACKER RNG                    : 42 PASS")
print("TRAIN/VAL/DIM                   : PASS")


# Save complete 90-cell table.
OUT_ALL90.parent.mkdir(
    parents=True,
    exist_ok=True,
)

all_df = all_df.sort_values(
    [
        "variant",
        "model_seed",
        "attacker",
    ]
)

all_df.to_csv(
    OUT_ALL90,
    index=False,
)


# =====================================================================
# Per-seed aggregation
# =====================================================================

per_seed_rows = []


for variant in VARIANTS:

    for seed in SEEDS:

        subset = all_df[
            (
                all_df["variant"]
                == variant
            )
            &
            (
                all_df["model_seed"]
                == seed
            )
        ].copy()


        require(
            len(subset) == 5,
            (
                f"{variant} S{seed}: "
                f"expected 5 attackers, "
                f"found {len(subset)}."
            ),
        )


        require(
            set(
                subset[
                    "attacker"
                ]
            )
            == set(ATTACKERS),
            (
                f"{variant} S{seed}: "
                "attacker set mismatch."
            ),
        )


        p_worst = float(
            subset[
                "persona_accuracy"
            ].max()
        )

        c_best = float(
            subset[
                "content_accuracy"
            ].max()
        )


        p_attackers = tied_attackers(
            subset,
            "persona_accuracy",
            p_worst,
        )

        c_attackers = tied_attackers(
            subset,
            "content_accuracy",
            c_best,
        )


        per_seed_rows.append({

            "variant":
                variant,

            "model_seed":
                seed,

            "p_worst":
                p_worst,

            "p_worst_pct":
                100.0 * p_worst,

            "p_worst_attacker":
                p_attackers,

            "c_best":
                c_best,

            "c_best_pct":
                100.0 * c_best,

            "c_best_attacker":
                c_attackers,
        })


per_seed = pd.DataFrame(
    per_seed_rows
)


require(
    len(per_seed) == 18,
    "Per-seed endpoint count != 18.",
)


# =====================================================================
# Paired deltas against FULL
# =====================================================================

full_seed = (
    per_seed[
        per_seed["variant"]
        == "FULL"
    ]
    .set_index(
        "model_seed"
    )
)


require(
    set(
        full_seed.index
    )
    == set(SEEDS),
    "FULL seed matrix mismatch.",
)


delta_rows = []


for variant in VARIANTS:

    for seed in SEEDS:

        r = per_seed[
            (
                per_seed["variant"]
                == variant
            )
            &
            (
                per_seed["model_seed"]
                == seed
            )
        ]


        require(
            len(r) == 1,
            (
                f"{variant} S{seed}: "
                "per-seed row resolution failed."
            ),
        )


        r = r.iloc[0]
        full = full_seed.loc[
            seed
        ]


        delta_p_pp = (
            float(
                r["p_worst_pct"]
            )
            -
            float(
                full[
                    "p_worst_pct"
                ]
            )
        )

        delta_c_pp = (
            float(
                r["c_best_pct"]
            )
            -
            float(
                full[
                    "c_best_pct"
                ]
            )
        )


        delta_rows.append({

            "variant":
                variant,

            "model_seed":
                seed,

            "p_worst_pct":
                float(
                    r["p_worst_pct"]
                ),

            "full_p_worst_pct":
                float(
                    full[
                        "p_worst_pct"
                    ]
                ),

            "delta_p_worst_pp":
                delta_p_pp,

            "c_best_pct":
                float(
                    r["c_best_pct"]
                ),

            "full_c_best_pct":
                float(
                    full[
                        "c_best_pct"
                    ]
                ),

            "delta_c_best_pp":
                delta_c_pp,
        })


delta_df = pd.DataFrame(
    delta_rows
)


# =====================================================================
# Across-seed summary: mean ± sample SD (ddof=1)
# =====================================================================

summary_rows = []


for variant in VARIANTS:

    ps = per_seed[
        per_seed["variant"]
        == variant
    ].sort_values(
        "model_seed"
    )


    ds = delta_df[
        delta_df["variant"]
        == variant
    ].sort_values(
        "model_seed"
    )


    require(
        len(ps) == 3
        and len(ds) == 3,
        f"{variant}: seed count != 3.",
    )


    p_mean, p_sd = mean_sd(
        ps[
            "p_worst_pct"
        ].to_numpy()
    )

    c_mean, c_sd = mean_sd(
        ps[
            "c_best_pct"
        ].to_numpy()
    )

    dp_mean, dp_sd = mean_sd(
        ds[
            "delta_p_worst_pp"
        ].to_numpy()
    )

    dc_mean, dc_sd = mean_sd(
        ds[
            "delta_c_best_pp"
        ].to_numpy()
    )


    summary_rows.append({

        "variant":
            variant,

        "p_worst_mean_pct":
            p_mean,

        "p_worst_sd_pct":
            p_sd,

        "c_best_mean_pct":
            c_mean,

        "c_best_sd_pct":
            c_sd,

        "delta_p_vs_full_mean_pp":
            dp_mean,

        "delta_p_vs_full_sd_pp":
            dp_sd,

        "delta_c_vs_full_mean_pp":
            dc_mean,

        "delta_c_vs_full_sd_pp":
            dc_sd,

        "seeds":
            "42,43,44",

        "n_seeds":
            3,

        "sd_definition":
            "sample_sd_ddof_1",
    })


summary = pd.DataFrame(
    summary_rows
)


# =====================================================================
# Save tables
# =====================================================================

per_seed.to_csv(
    OUT_PER_SEED,
    index=False,
)

delta_df.to_csv(
    OUT_DELTA_SEED,
    index=False,
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# =====================================================================
# Audit internal consistency
# =====================================================================

# FULL paired deltas must be mathematically zero.
full_delta = delta_df[
    delta_df["variant"]
    == "FULL"
]

require(
    np.allclose(
        full_delta[
            "delta_p_worst_pp"
        ].to_numpy(),
        0.0,
        rtol=0.0,
        atol=1e-15,
    ),
    "FULL P paired delta != 0.",
)

require(
    np.allclose(
        full_delta[
            "delta_c_best_pp"
        ].to_numpy(),
        0.0,
        rtol=0.0,
        atol=1e-15,
    ),
    "FULL C paired delta != 0.",
)


# =====================================================================
# Final JSON
# =====================================================================

json_rows = []


for _, r in summary.iterrows():

    json_rows.append({
        key:
            (
                int(value)
                if isinstance(
                    value,
                    np.integer,
                )
                else
                float(value)
                if isinstance(
                    value,
                    np.floating,
                )
                else value
            )
        for key, value in r.to_dict().items()
    })


final = {

    "experiment":
        "E12",

    "stage":
        "E12_12A",

    "version":
        "V001",

    "status":
        "PASS",

    "decision":
        "CORRECTED_DISTILBERT_COMPONENT_ABLATION_AGGREGATED",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "variants":
        VARIANTS,

    "model_seeds":
        SEEDS,

    "attackers":
        ATTACKERS,

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "p_worst_definition":
        "maximum persona accuracy across five fixed external attackers",

    "c_best_definition":
        "maximum content accuracy across five fixed external attackers",

    "aggregation":
        {
            "seed_summary":
                "mean_and_sample_standard_deviation",

            "sample_standard_deviation_ddof":
                1,

            "paired_delta_definition":
                "ablation_minus_FULL_within_same_model_seed",

            "delta_p_interpretation":
                (
                    "positive means higher persona "
                    "recoverability than FULL"
                ),

            "delta_c_interpretation":
                (
                    "positive means higher content "
                    "recoverability than FULL"
                ),
        },

    "full_cells_reused":
        15,

    "new_ablation_cells":
        75,

    "total_cells":
        90,

    "input_provenance":
        {
            "e12_10b_full_lock":
                {
                    "path":
                        str(
                            FULL_LOCK
                        ),

                    "sha256":
                        EXPECTED_FULL_LOCK_SHA,
                },

            "e12_11d_new75_lock":
                {
                    "path":
                        str(
                            NEW75_LOCK
                        ),

                    "sha256":
                        EXPECTED_NEW75_LOCK_SHA,
                },

            "e12_11d_new75_table":
                {
                    "path":
                        str(
                            NEW75_TABLE
                        ),

                    "sha256":
                        EXPECTED_NEW75_TABLE_SHA,
                },
        },

    "outputs":
        {
            "all90_cells":
                str(
                    OUT_ALL90
                ),

            "per_seed":
                str(
                    OUT_PER_SEED
                ),

            "paired_deltas_per_seed":
                str(
                    OUT_DELTA_SEED
                ),

            "summary":
                str(
                    OUT_SUMMARY
                ),
        },

    "model_training":
        False,

    "model_retraining":
        False,

    "hyperparameter_retuning":
        False,

    "validation_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "e10_used":
        False,

    "summary_rows":
        json_rows,
}


OUT_JSON.parent.mkdir(
    parents=True,
    exist_ok=True,
)


OUT_JSON.write_text(
    json.dumps(
        final,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


# =====================================================================
# Output SHA
# =====================================================================

output_shas = {
    "all90":
        sha(
            OUT_ALL90
        ),

    "per_seed":
        sha(
            OUT_PER_SEED
        ),

    "paired_delta":
        sha(
            OUT_DELTA_SEED
        ),

    "summary":
        sha(
            OUT_SUMMARY
        ),

    "json":
        sha(
            OUT_JSON
        ),
}


OUT_JSON.with_suffix(
    ".sha256"
).write_text(
    f"{output_shas['json']}  {OUT_JSON.name}\n"
)


# =====================================================================
# Print per-seed
# =====================================================================

print()
print("=" * 130)
print("CORRECTED DISTILBERT — PER-SEED ENDPOINTS")
print("=" * 130)


for variant in VARIANTS:

    print()
    print(variant)

    sub = per_seed[
        per_seed["variant"]
        == variant
    ].sort_values(
        "model_seed"
    )

    for _, r in sub.iterrows():

        print(
            f"  S{int(r['model_seed'])} | "
            f"P_worst={r['p_worst_pct']:.4f}% "
            f"({r['p_worst_attacker']}) | "
            f"C_best={r['c_best_pct']:.4f}% "
            f"({r['c_best_attacker']})"
        )


# =====================================================================
# Print final summary
# =====================================================================

print()
print("=" * 130)
print("E12_12A FINAL DISTILBERT SUMMARY")
print("=" * 130)

print(
    f"{'VARIANT':12s} | "
    f"{'P_worst %':20s} | "
    f"{'C_best %':20s} | "
    f"{'ΔP vs FULL pp':20s} | "
    f"{'ΔC vs FULL pp':20s}"
)

print("-" * 105)


for _, r in summary.iterrows():

    print(
        f"{r['variant']:12s} | "
        f"{r['p_worst_mean_pct']:.4f}"
        f" ± {r['p_worst_sd_pct']:.4f} | "
        f"{r['c_best_mean_pct']:.4f}"
        f" ± {r['c_best_sd_pct']:.4f} | "
        f"{r['delta_p_vs_full_mean_pp']:+.4f}"
        f" ± {r['delta_p_vs_full_sd_pp']:.4f} | "
        f"{r['delta_c_vs_full_mean_pp']:+.4f}"
        f" ± {r['delta_c_vs_full_sd_pp']:.4f}"
    )


print()
print("ALL90 TABLE:")
print(OUT_ALL90)
print("SHA256:", output_shas["all90"])

print()
print("PER-SEED TABLE:")
print(OUT_PER_SEED)
print("SHA256:", output_shas["per_seed"])

print()
print("PAIRED-DELTA TABLE:")
print(OUT_DELTA_SEED)
print("SHA256:", output_shas["paired_delta"])

print()
print("SUMMARY TABLE:")
print(OUT_SUMMARY)
print("SHA256:", output_shas["summary"])

print()
print("FINAL JSON:")
print(OUT_JSON)
print("SHA256:", output_shas["json"])

print()
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("VALIDATION SELECTION         : FALSE")
print("LEGACY TEST                  : FALSE")
print("PROJECT2 / E10               : FALSE")

print()
print("=" * 130)
print(
    "FINAL: E12_12A CORRECTED DISTILBERT "
    "ABLATION AGGREGATION PASS"
)
print("=" * 130)
