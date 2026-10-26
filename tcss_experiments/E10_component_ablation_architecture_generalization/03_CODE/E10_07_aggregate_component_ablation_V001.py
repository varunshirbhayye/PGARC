#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import pandas as pd


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E10 = (
    ROOT
    / "tai_experiments"
    / "E10_component_ablation_architecture_generalization"
)

LOCK = (
    E10
    / "00_PROTOCOL"
    / "E10_00_COMPONENT_ABLATION_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "4aaf98d4ed0c148ab67c935db5f981fb"
    "ff2657c51c305753f50bf7bc39bc28a5"
)

RUN_ROOT = (
    E10
    / "04_RUNS"
    / "E10_06_FIXED_EXTERNAL_ATTACKERS_V001"
)

OUT_ROOT = (
    E10
    / "06_RESULTS"
    / "E10_07_COMPONENT_ABLATION_AGGREGATE_V001"
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "full",
    "no_adv",
    "no_orth",
    "no_hsic",
    "no_content",
    "no_zc_norm",
]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]


# ======================================================================
# HELPERS
# ======================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def read_metric_row(path):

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
        ) == "ZC_E10"
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{path}: expected exactly one "
            f"ZC_E10 row; got {len(matches)}"
        )

    return matches[0]


def as_float(
    row,
    key,
):

    if key not in row:
        raise RuntimeError(
            f"Missing metric column: {key}"
        )

    value = float(
        row[key]
    )

    if not np.isfinite(value):
        raise RuntimeError(
            f"Non-finite {key}: {value}"
        )

    return value


def sample_std(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) <= 1:
        return 0.0

    return float(
        values.std(
            ddof=1
        )
    )


# ======================================================================
# LOCK CHECK
# ======================================================================

if not LOCK.exists():
    raise FileNotFoundError(LOCK)

if (
    sha256_file(LOCK)
    != EXPECTED_LOCK_SHA
):

    raise RuntimeError(
        "E10 protocol lock SHA mismatch."
    )


# ======================================================================
# READ ALL 180 ATTACKER RESULTS
# ======================================================================

rows = []

for architecture in ARCHITECTURES:

    for seed in SEEDS:

        for variant in VARIANTS:

            for attacker in ATTACKERS:

                run_dir = (
                    RUN_ROOT
                    / architecture
                    / f"S{seed}"
                    / variant
                    / attacker
                )

                metrics_path = (
                    run_dir
                    / "metrics.csv"
                )

                provenance_path = (
                    run_dir
                    / "E10_06_provenance.json"
                )

                if not provenance_path.exists():

                    raise FileNotFoundError(
                        provenance_path
                    )

                provenance = json.loads(
                    provenance_path.read_text()
                )

                # ------------------------------------------------------
                # Provenance audit
                # ------------------------------------------------------

                if (
                    provenance.get(
                        "architecture"
                    )
                    != architecture
                ):
                    raise RuntimeError(
                        "Architecture provenance mismatch."
                    )

                if int(
                    provenance.get(
                        "model_seed"
                    )
                ) != seed:
                    raise RuntimeError(
                        "Model seed provenance mismatch."
                    )

                if (
                    provenance.get(
                        "variant"
                    )
                    != variant
                ):
                    raise RuntimeError(
                        "Variant provenance mismatch."
                    )

                if (
                    provenance.get(
                        "attacker"
                    )
                    != attacker
                ):
                    raise RuntimeError(
                        "Attacker provenance mismatch."
                    )

                if int(
                    provenance.get(
                        "attacker_rng_seed"
                    )
                ) != 42:
                    raise RuntimeError(
                        "Attacker RNG seed != 42."
                    )

                if (
                    provenance.get(
                        "attacker_hyperparameters_modified"
                    )
                    is not False
                ):
                    raise RuntimeError(
                        "Attacker hyperparameters changed."
                    )

                if (
                    provenance.get(
                        "architecture_specific_retuning"
                    )
                    is not False
                ):
                    raise RuntimeError(
                        "Architecture retuning detected."
                    )

                if (
                    provenance.get(
                        "seed_specific_retuning"
                    )
                    is not False
                ):
                    raise RuntimeError(
                        "Seed retuning detected."
                    )

                if (
                    provenance.get(
                        "legacy_test_used"
                    )
                    is not False
                ):
                    raise RuntimeError(
                        "Legacy test provenance violation."
                    )

                metric = read_metric_row(
                    metrics_path
                )

                # ------------------------------------------------------
                # Metric protocol audit
                # ------------------------------------------------------

                if int(
                    metric[
                        "seed"
                    ]
                ) != 42:
                    raise RuntimeError(
                        "Metric attacker seed != 42."
                    )

                if int(
                    metric[
                        "train_samples"
                    ]
                ) != 30000:
                    raise RuntimeError(
                        "Metric train N != 30000."
                    )

                if int(
                    metric[
                        "val_samples"
                    ]
                ) != 10000:
                    raise RuntimeError(
                        "Metric val N != 10000."
                    )

                if int(
                    metric[
                        "dimension"
                    ]
                ) != 128:
                    raise RuntimeError(
                        "Metric dimension != 128."
                    )

                persona_acc = as_float(
                    metric,
                    "persona_accuracy",
                )

                content_acc = as_float(
                    metric,
                    "content_accuracy",
                )

                if not (
                    0.0
                    <= persona_acc
                    <= 1.0
                ):
                    raise RuntimeError(
                        f"Invalid persona accuracy: "
                        f"{persona_acc}"
                    )

                if not (
                    0.0
                    <= content_acc
                    <= 1.0
                ):
                    raise RuntimeError(
                        f"Invalid content accuracy: "
                        f"{content_acc}"
                    )

                rows.append({

                    "architecture":
                        architecture,

                    "model_seed":
                        seed,

                    "variant":
                        variant,

                    "attacker":
                        attacker,

                    "representation":
                        "ZC_E10",

                    "attacker_seed":
                        42,

                    "train_n":
                        30000,

                    "val_n":
                        10000,

                    "persona_accuracy":
                        persona_acc,

                    "content_accuracy":
                        content_acc,

                    "persona_accuracy_pp":
                        100.0
                        * persona_acc,

                    "content_accuracy_pp":
                        100.0
                        * content_acc,

                    "metrics_path":
                        str(
                            metrics_path
                        ),
                })


all_df = pd.DataFrame(
    rows
)

if len(all_df) != 180:

    raise RuntimeError(
        f"Expected 180 attacker rows, "
        f"found {len(all_df)}."
    )

all_df.to_csv(
    OUT_ROOT
    / "E10_07_all_180_attacker_metrics.csv",
    index=False,
)


# ======================================================================
# PER-ENDPOINT P_WORST / C_BEST
# ======================================================================

endpoint_rows = []

for architecture in ARCHITECTURES:

    for seed in SEEDS:

        for variant in VARIANTS:

            subset = all_df[
                (
                    all_df[
                        "architecture"
                    ]
                    == architecture
                )
                &
                (
                    all_df[
                        "model_seed"
                    ]
                    == seed
                )
                &
                (
                    all_df[
                        "variant"
                    ]
                    == variant
                )
            ].copy()

            if len(subset) != 5:

                raise RuntimeError(
                    f"{architecture} S{seed} "
                    f"{variant}: expected 5 "
                    f"attackers, found "
                    f"{len(subset)}."
                )

            if set(
                subset[
                    "attacker"
                ]
            ) != set(ATTACKERS):

                raise RuntimeError(
                    f"{architecture} S{seed} "
                    f"{variant}: attacker set mismatch."
                )

            p_idx = (
                subset[
                    "persona_accuracy"
                ]
                .idxmax()
            )

            c_idx = (
                subset[
                    "content_accuracy"
                ]
                .idxmax()
            )

            p_row = subset.loc[
                p_idx
            ]

            c_row = subset.loc[
                c_idx
            ]

            endpoint_rows.append({

                "architecture":
                    architecture,

                "model_seed":
                    seed,

                "variant":
                    variant,

                "P_worst":
                    float(
                        p_row[
                            "persona_accuracy"
                        ]
                    ),

                "P_worst_pp":
                    float(
                        p_row[
                            "persona_accuracy_pp"
                        ]
                    ),

                "P_worst_attacker":
                    p_row[
                        "attacker"
                    ],

                "C_best":
                    float(
                        c_row[
                            "content_accuracy"
                        ]
                    ),

                "C_best_pp":
                    float(
                        c_row[
                            "content_accuracy_pp"
                        ]
                    ),

                "C_best_attacker":
                    c_row[
                        "attacker"
                    ],
            })


endpoint_df = pd.DataFrame(
    endpoint_rows
)

if len(endpoint_df) != 36:

    raise RuntimeError(
        "Expected 36 endpoint summaries."
    )


# ======================================================================
# ADD PER-SEED DELTAS RELATIVE TO FULL
# ======================================================================

endpoint_delta_rows = []

for architecture in ARCHITECTURES:

    for seed in SEEDS:

        seed_df = endpoint_df[
            (
                endpoint_df[
                    "architecture"
                ]
                == architecture
            )
            &
            (
                endpoint_df[
                    "model_seed"
                ]
                == seed
            )
        ]

        full_rows = seed_df[
            seed_df[
                "variant"
            ]
            == "full"
        ]

        if len(full_rows) != 1:
            raise RuntimeError(
                "Expected one FULL row."
            )

        full = (
            full_rows.iloc[0]
        )

        for _, row in (
            seed_df.iterrows()
        ):

            endpoint_delta_rows.append({

                **row.to_dict(),

                # Positive means MORE leakage
                # after removing component.
                "delta_P_vs_full_pp":
                    float(
                        row[
                            "P_worst_pp"
                        ]
                        - full[
                            "P_worst_pp"
                        ]
                    ),

                # Positive means higher content
                # than FULL; negative means loss.
                "delta_C_vs_full_pp":
                    float(
                        row[
                            "C_best_pp"
                        ]
                        - full[
                            "C_best_pp"
                        ]
                    ),
            })


endpoint_delta_df = pd.DataFrame(
    endpoint_delta_rows
)

endpoint_delta_df.to_csv(
    OUT_ROOT
    / "E10_07_per_seed_ablation_results.csv",
    index=False,
)


# ======================================================================
# ARCHITECTURE × VARIANT MEAN ± SD
# ======================================================================

summary_rows = []

for architecture in ARCHITECTURES:

    for variant in VARIANTS:

        subset = endpoint_delta_df[
            (
                endpoint_delta_df[
                    "architecture"
                ]
                == architecture
            )
            &
            (
                endpoint_delta_df[
                    "variant"
                ]
                == variant
            )
        ]

        if len(subset) != 3:

            raise RuntimeError(
                f"{architecture} {variant}: "
                f"expected 3 seeds."
            )

        p = subset[
            "P_worst_pp"
        ].to_numpy(
            dtype=float
        )

        c = subset[
            "C_best_pp"
        ].to_numpy(
            dtype=float
        )

        dp = subset[
            "delta_P_vs_full_pp"
        ].to_numpy(
            dtype=float
        )

        dc = subset[
            "delta_C_vs_full_pp"
        ].to_numpy(
            dtype=float
        )

        p_attackers = (
            subset[
                "P_worst_attacker"
            ]
            .value_counts()
            .to_dict()
        )

        c_attackers = (
            subset[
                "C_best_attacker"
            ]
            .value_counts()
            .to_dict()
        )

        summary_rows.append({

            "architecture":
                architecture,

            "variant":
                variant,

            "P_worst_mean_pp":
                float(
                    p.mean()
                ),

            "P_worst_sd_pp":
                sample_std(p),

            "C_best_mean_pp":
                float(
                    c.mean()
                ),

            "C_best_sd_pp":
                sample_std(c),

            "delta_P_vs_full_mean_pp":
                float(
                    dp.mean()
                ),

            "delta_P_vs_full_sd_pp":
                sample_std(dp),

            "delta_C_vs_full_mean_pp":
                float(
                    dc.mean()
                ),

            "delta_C_vs_full_sd_pp":
                sample_std(dc),

            "P_worst_attackers":
                json.dumps(
                    p_attackers,
                    sort_keys=True,
                ),

            "C_best_attackers":
                json.dumps(
                    c_attackers,
                    sort_keys=True,
                ),
        })


summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    OUT_ROOT
    / "E10_07_architecture_variant_summary.csv",
    index=False,
)


# ======================================================================
# COMPONENT-CONTRIBUTION INTERPRETATION TABLE
# ======================================================================

component_rows = []

for architecture in ARCHITECTURES:

    arch = summary_df[
        summary_df[
            "architecture"
        ]
        == architecture
    ]

    full = arch[
        arch[
            "variant"
        ]
        == "full"
    ].iloc[0]

    for variant in VARIANTS:

        row = arch[
            arch[
                "variant"
            ]
            == variant
        ].iloc[0]

        dp = float(
            row[
                "delta_P_vs_full_mean_pp"
            ]
        )

        dc = float(
            row[
                "delta_C_vs_full_mean_pp"
            ]
        )

        if variant == "full":

            privacy_effect = (
                "REFERENCE"
            )

            content_effect = (
                "REFERENCE"
            )

        else:

            if dp > 0:
                privacy_effect = (
                    "REMOVAL_WORSENS_PRIVACY"
                )

            elif dp < 0:
                privacy_effect = (
                    "REMOVAL_IMPROVES_PRIVACY"
                )

            else:
                privacy_effect = (
                    "NO_MEAN_CHANGE"
                )

            if dc < 0:
                content_effect = (
                    "REMOVAL_HURTS_CONTENT"
                )

            elif dc > 0:
                content_effect = (
                    "REMOVAL_IMPROVES_CONTENT"
                )

            else:
                content_effect = (
                    "NO_MEAN_CHANGE"
                )

        component_rows.append({

            "architecture":
                architecture,

            "variant":
                variant,

            "full_P_worst_mean_pp":
                float(
                    full[
                        "P_worst_mean_pp"
                    ]
                ),

            "variant_P_worst_mean_pp":
                float(
                    row[
                        "P_worst_mean_pp"
                    ]
                ),

            "delta_P_vs_full_mean_pp":
                dp,

            "privacy_effect":
                privacy_effect,

            "full_C_best_mean_pp":
                float(
                    full[
                        "C_best_mean_pp"
                    ]
                ),

            "variant_C_best_mean_pp":
                float(
                    row[
                        "C_best_mean_pp"
                    ]
                ),

            "delta_C_vs_full_mean_pp":
                dc,

            "content_effect":
                content_effect,
        })


component_df = pd.DataFrame(
    component_rows
)

component_df.to_csv(
    OUT_ROOT
    / "E10_07_component_contribution_vs_full.csv",
    index=False,
)


# ======================================================================
# ATTACKER-WISE ABLATION TABLE
# ======================================================================

attacker_summary = (

    all_df
    .groupby(
        [
            "architecture",
            "variant",
            "attacker",
        ],
        as_index=False,
    )
    .agg(
        persona_mean_pp=(
            "persona_accuracy_pp",
            "mean",
        ),

        persona_sd_pp=(
            "persona_accuracy_pp",
            lambda x:
                float(
                    np.std(
                        x,
                        ddof=1,
                    )
                ),
        ),

        content_mean_pp=(
            "content_accuracy_pp",
            "mean",
        ),

        content_sd_pp=(
            "content_accuracy_pp",
            lambda x:
                float(
                    np.std(
                        x,
                        ddof=1,
                    )
                ),
        ),
    )
)

attacker_summary.to_csv(
    OUT_ROOT
    / "E10_07_attackerwise_summary.csv",
    index=False,
)


# ======================================================================
# MACHINE-READABLE SUMMARY
# ======================================================================

machine_summary = {

    "experiment":
        "E10",

    "stage":
        "E10_07_COMPONENT_ABLATION_AGGREGATE",

    "version":
        "V001",

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants":
        VARIANTS,

    "attackers":
        ATTACKERS,

    "attacker_evaluations":
        180,

    "model_endpoints":
        36,

    "P_worst_definition":
        (
            "maximum persona accuracy "
            "across RIDGE, LOGREG, MLP2, "
            "MLP3, KNN5"
        ),

    "C_best_definition":
        (
            "maximum content accuracy "
            "across RIDGE, LOGREG, MLP2, "
            "MLP3, KNN5"
        ),

    "delta_P_definition":
        (
            "variant P_worst - FULL P_worst; "
            "positive means removal worsens privacy"
        ),

    "delta_C_definition":
        (
            "variant C_best - FULL C_best; "
            "negative means removal hurts content"
        ),

    "standard_deviation":
        "sample SD across seeds, ddof=1",

    "attacker_rng_seed":
        42,

    "probe_train_n":
        30000,

    "probe_val_n":
        10000,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "validation_used_for_new_selection":
        False,

    "legacy_test_used":
        False,

    "protocol_lock_sha256":
        EXPECTED_LOCK_SHA,

    "architecture_variant_results":
        summary_df.to_dict(
            orient="records"
        ),
}

summary_json = (
    OUT_ROOT
    / "E10_07_summary.json"
)

summary_json.write_text(
    json.dumps(
        machine_summary,
        indent=2,
    )
    + "\n"
)


# ======================================================================
# HUMAN-READABLE FINAL TABLE
# ======================================================================

print("=" * 150)
print(
    "E10_07 — COMPONENT ABLATION FINAL RESULTS"
)
print("=" * 150)

for architecture in ARCHITECTURES:

    print()
    print(architecture)
    print("-" * 150)

    arch = summary_df[
        summary_df[
            "architecture"
        ]
        == architecture
    ]

    for variant in VARIANTS:

        row = arch[
            arch[
                "variant"
            ]
            == variant
        ].iloc[0]

        print(
            f"{variant:10s} | "
            f"P_worst="
            f"{row['P_worst_mean_pp']:.4f}"
            f" ± "
            f"{row['P_worst_sd_pp']:.4f}% | "
            f"C_best="
            f"{row['C_best_mean_pp']:.4f}"
            f" ± "
            f"{row['C_best_sd_pp']:.4f}% | "
            f"ΔP="
            f"{row['delta_P_vs_full_mean_pp']:+.4f}"
            f" ± "
            f"{row['delta_P_vs_full_sd_pp']:.4f} pp | "
            f"ΔC="
            f"{row['delta_C_vs_full_mean_pp']:+.4f}"
            f" ± "
            f"{row['delta_C_vs_full_sd_pp']:.4f} pp"
        )

print()
print("=" * 150)
print(
    "P_worst attacker counts"
)
print("=" * 150)

for architecture in ARCHITECTURES:

    print()
    print(architecture)

    arch = summary_df[
        summary_df[
            "architecture"
        ]
        == architecture
    ]

    for variant in VARIANTS:

        row = arch[
            arch[
                "variant"
            ]
            == variant
        ].iloc[0]

        print(
            f"{variant:10s}: "
            f"{row['P_worst_attackers']}"
        )

print()
print("=" * 150)
print(
    "E10_07 FINAL AUDIT"
)
print("=" * 150)

print(
    "ATTACKER ROWS              :",
    len(all_df),
    "/ 180"
)

print(
    "MODEL ENDPOINTS            :",
    len(endpoint_df),
    "/ 36"
)

print(
    "ARCH×VARIANT SUMMARIES     :",
    len(summary_df),
    "/ 12"
)

print(
    "SEEDS PER CONDITION        : 3"
)

print(
    "P_WORST ATTACKERS/ENDPOINT : 5"
)

print(
    "C_BEST ATTACKERS/ENDPOINT  : 5"
)

print(
    "SD                         : SAMPLE SD (ddof=1)"
)

print(
    "ATTACKER RNG SEED          : 42 FIXED"
)

print(
    "PROBE TRAIN                : 30000 FIXED"
)

print(
    "PROBE VAL                  : 10000 FIXED"
)

print(
    "ARCH-SPECIFIC RETUNING     : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING     : FALSE"
)

print(
    "VALIDATION NEW SELECTION   : FALSE"
)

print(
    "LEGACY TEST USED           : FALSE"
)

print()
print(
    "RESULT DIRECTORY:"
)

print(
    OUT_ROOT
)

print()
print(
    "SUMMARY JSON SHA256:"
)

print(
    sha256_file(
        summary_json
    )
)

print()
print("=" * 150)
print(
    "FINAL: E10 COMPONENT ABLATION "
    "AGGREGATION PASS"
)
print("=" * 150)
