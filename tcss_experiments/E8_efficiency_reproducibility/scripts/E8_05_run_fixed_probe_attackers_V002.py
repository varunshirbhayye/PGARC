#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shlex
import subprocess

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = (
    ROOT / "tai_experiments"
    / "E1_external_leakage"
)

E8 = (
    ROOT / "tai_experiments"
    / "E8_efficiency_reproducibility"
)

RUNS = E8 / "runs"
TABLES = E8 / "tables"
SUMMARY = E8 / "summary"

for p in [RUNS, TABLES, SUMMARY]:
    p.mkdir(parents=True, exist_ok=True)


MODEL_SEEDS = [42, 43, 44]
NEW_MODEL_SEEDS = [43, 44]

ATTACKER_SEED = 42

ATTACKERS = {
    "RIDGE": "RUN_E1_01_S42_RIDGE_V001",
    "LOGREG": "RUN_E1_02_S42_LOGREG_V001",
    "MLP2": "RUN_E1_03_S42_MLP2_V001",
    "MLP3": "RUN_E1_04_S42_MLP3_V001",
    "KNN5": "RUN_E1_05_S42_KNN5_V001",
}


# ============================================================
# Cache paths
# ============================================================

def cache_for_seed(seed):

    if seed == 42:
        return E1 / "cache" / "seed42"

    return (
        E8
        / "cache"
        / "E8_05_FIXED_S42_V002"
        / f"seed{seed}"
    )


# ============================================================
# Exact fixed-cache identity audit
# ============================================================

def verify_cache(seed):

    ref = E1 / "cache" / "seed42"
    cache = cache_for_seed(seed)

    if not cache.exists():
        raise FileNotFoundError(cache)

    for filename in [
        "train_indices.npy",
        "val_indices.npy",
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
    ]:

        a = np.load(ref / filename)
        b = np.load(cache / filename)

        if not np.array_equal(a, b):
            raise RuntimeError(
                f"S{seed}: fixed-cache mismatch: {filename}"
            )

    for filename, shape in [
        ("ZC_FINAL_ADVV2_train.npy", (30000, 128)),
        ("ZC_FINAL_ADVV2_val.npy", (10000, 128)),
    ]:

        x = np.load(
            cache / filename,
            mmap_mode="r",
        )

        if tuple(x.shape) != shape:
            raise RuntimeError(
                f"S{seed} {filename}: {x.shape} != {shape}"
            )


# ============================================================
# Reference command
# ============================================================

def reference_command(attacker):

    p = (
        E1
        / "runs"
        / ATTACKERS[attacker]
        / "command.txt"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    tokens = shlex.split(
        p.read_text().strip()
    )

    if not tokens:
        raise RuntimeError(
            f"Empty reference command: {p}"
        )

    return tokens


def replace_option(tokens, candidates, value):

    found = []

    for option in candidates:

        if option in tokens:

            i = tokens.index(option)

            if i + 1 >= len(tokens):
                raise RuntimeError(
                    f"No value after {option}"
                )

            tokens[i + 1] = str(value)
            found.append(option)

    if len(found) != 1:

        raise RuntimeError(
            f"Expected one of {candidates}; found {found}"
        )


# ============================================================
# Metrics audit
# ============================================================

def locate_accuracy_column(df, target):

    target = target.lower()

    preferred = {
        "persona": [
            "persona_accuracy",
            "persona_acc",
            "persona_probe_accuracy",
        ],
        "content": [
            "content_accuracy",
            "content_acc",
            "content_probe_accuracy",
        ],
    }

    lookup = {
        c.lower(): c
        for c in df.columns
    }

    for candidate in preferred[target]:

        if candidate in lookup:
            return lookup[candidate]

    matches = [
        c for c in df.columns
        if target in c.lower()
        and "acc" in c.lower()
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"Cannot identify {target} metric. "
            f"Columns={list(df.columns)} "
            f"matches={matches}"
        )

    return matches[0]


def to_fraction(x):

    x = float(x)

    if 0 <= x <= 1:
        return x

    if 0 <= x <= 100:
        return x / 100.0

    raise RuntimeError(
        f"Unexpected accuracy value {x}"
    )


def read_final_metrics(metrics_path):

    if not metrics_path.exists():
        raise FileNotFoundError(
            metrics_path
        )

    df = pd.read_csv(
        metrics_path
    )

    if "representation" not in df.columns:
        raise RuntimeError(
            f"No representation column: {metrics_path}"
        )

    row = df[
        df["representation"]
        == "ZC_FINAL_ADVV2"
    ]

    if len(row) != 1:

        raise RuntimeError(
            f"{metrics_path}: expected exactly one "
            f"ZC_FINAL_ADVV2 row, found {len(row)}"
        )

    pcol = locate_accuracy_column(
        df,
        "persona",
    )

    ccol = locate_accuracy_column(
        df,
        "content",
    )

    r = row.iloc[0]

    return (
        to_fraction(r[pcol]),
        to_fraction(r[ccol]),
        pcol,
        ccol,
    )


# ============================================================
# One new attacker run
# ============================================================

def run_one(model_seed, attacker):

    verify_cache(
        model_seed
    )

    cache = cache_for_seed(
        model_seed
    )

    run_dir = (
        RUNS
        / (
            f"RUN_E8_05_MODEL_S{model_seed}_"
            f"ATTACKER_S42_{attacker}_V002"
        )
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = (
        run_dir / "metrics.csv"
    )

    # Resume if valid.
    if metrics.exists():

        try:

            read_final_metrics(
                metrics
            )

            return {
                "model_seed": model_seed,
                "attacker": attacker,
                "status": "DONE_REUSED",
                "run_dir": str(run_dir),
            }

        except Exception:
            pass


    cmd = reference_command(
        attacker
    )

    # Force same attacker RNG seed for every model seed.
    if "--seed" in cmd:

        i = cmd.index("--seed")

        if i + 1 >= len(cmd):
            raise RuntimeError(
                "Reference --seed has no value."
            )

        cmd[i + 1] = str(
            ATTACKER_SEED
        )


    replace_option(
        cmd,
        ["--cache-dir", "--cache_dir"],
        cache,
    )

    replace_option(
        cmd,
        [
            "--run-dir",
            "--run_dir",
            "--output-dir",
            "--output_dir",
        ],
        run_dir,
    )


    command_string = shlex.join(
        cmd
    )

    (
        run_dir / "command.txt"
    ).write_text(
        command_string + "\n"
    )


    provenance = {
        "experiment": "E8",
        "subexperiment": "E8_05",
        "version": "V002",

        "model_seed": model_seed,
        "attacker_seed": ATTACKER_SEED,
        "attacker": attacker,

        "fixed_probe_reference_seed": 42,
        "cache_dir": str(cache),

        "model_retrained": False,
        "test_split_used": False,
    }

    (
        run_dir
        / "E8_05_provenance.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
        ) + "\n"
    )


    with (
        run_dir / "run.log"
    ).open("w") as log:

        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )


    if result.returncode != 0:

        return {
            "model_seed": model_seed,
            "attacker": attacker,
            "status": "FAILED",
            "returncode": result.returncode,
            "run_dir": str(run_dir),
        }


    read_final_metrics(
        metrics
    )


    return {
        "model_seed": model_seed,
        "attacker": attacker,
        "status": "DONE",
        "returncode": 0,
        "run_dir": str(run_dir),
    }


# ============================================================
# Preflight
# ============================================================

for seed in MODEL_SEEDS:
    verify_cache(seed)


jobs = [
    (seed, attacker)
    for seed in NEW_MODEL_SEEDS
    for attacker in ATTACKERS
]


print("=" * 100)
print("E8_05 — FIXED-PROBE MODEL-SEED ROBUSTNESS")
print("=" * 100)
print("REFERENCE PROBE INDICES : SEED42")
print("MODEL SEEDS             : 42 / 43 / 44")
print("ATTACKER RNG SEED       : 42 FIXED")
print("SEED42 ATTACKERS        : REUSE EXISTING E1")
print("NEW ATTACKER JOBS       : 10")
print("MAX PARALLEL            : 3")
print("TEST USED               : FALSE")
print("=" * 100)


results = []


with ThreadPoolExecutor(
    max_workers=3
) as executor:

    fmap = {
        executor.submit(
            run_one,
            seed,
            attacker,
        ): (
            seed,
            attacker,
        )
        for seed, attacker in jobs
    }

    for future in as_completed(fmap):

        seed, attacker = fmap[future]

        try:
            result = future.result()

        except Exception as e:

            result = {
                "model_seed": seed,
                "attacker": attacker,
                "status": "EXCEPTION",
                "error": repr(e),
            }

        results.append(
            result
        )

        print(
            f"S{seed} "
            f"{attacker:7s} "
            f"{result['status']}"
        )


new_done = sum(
    r["status"] in {
        "DONE",
        "DONE_REUSED",
    }
    for r in results
)

failed = len(results) - new_done


# ============================================================
# Aggregate all 15 results:
# seed42 canonical + 10 new fixed-index results
# ============================================================

all_rows = []


for seed in MODEL_SEEDS:

    for attacker, reference_run in ATTACKERS.items():

        if seed == 42:

            run_dir = (
                E1
                / "runs"
                / reference_run
            )

            source = (
                "E1_CANONICAL_S42"
            )

        else:

            run_dir = (
                RUNS
                / (
                    f"RUN_E8_05_MODEL_S{seed}_"
                    f"ATTACKER_S42_{attacker}_V002"
                )
            )

            source = (
                "E8_05_FIXED_PROBE_V002"
            )


        (
            persona,
            content,
            pcol,
            ccol,
        ) = read_final_metrics(
            run_dir / "metrics.csv"
        )


        all_rows.append(
            {
                "model_seed":
                    seed,

                "attacker_seed":
                    42,

                "attacker":
                    attacker,

                "persona_accuracy":
                    persona,

                "content_accuracy":
                    content,

                "source":
                    source,

                "run_dir":
                    str(run_dir),

                "persona_metric_column":
                    pcol,

                "content_metric_column":
                    ccol,
            }
        )


all_df = pd.DataFrame(
    all_rows
)

assert len(all_df) == 15


all_path = (
    TABLES
    / "E8_05_FIXED_PROBE_EXTERNAL_ALL15_V002.csv"
)

all_df.to_csv(
    all_path,
    index=False,
)


# ============================================================
# Per-model-seed Pworst / Cbest
# ============================================================

per_seed_rows = []


for seed, g in all_df.groupby(
    "model_seed"
):

    assert len(g) == 5

    p_idx = (
        g["persona_accuracy"]
        .idxmax()
    )

    c_idx = (
        g["content_accuracy"]
        .idxmax()
    )

    p = g.loc[p_idx]
    c = g.loc[c_idx]

    per_seed_rows.append(
        {
            "model_seed":
                int(seed),

            "P_worst":
                float(
                    p["persona_accuracy"]
                ),

            "P_worst_attacker":
                p["attacker"],

            "C_best":
                float(
                    c["content_accuracy"]
                ),

            "C_best_attacker":
                c["attacker"],
        }
    )


per_seed = pd.DataFrame(
    per_seed_rows
).sort_values(
    "model_seed"
)

per_seed_path = (
    TABLES
    / "E8_05_FIXED_PROBE_PER_SEED_V002.csv"
)

per_seed.to_csv(
    per_seed_path,
    index=False,
)


# ============================================================
# Corrected model-seed summary
# ============================================================

P_mean = float(
    per_seed["P_worst"].mean()
)

P_sd = float(
    per_seed["P_worst"].std(
        ddof=1
    )
)

C_mean = float(
    per_seed["C_best"].mean()
)

C_sd = float(
    per_seed["C_best"].std(
        ddof=1
    )
)


# Original E5 combined-variability reference.
original_P_mean = 0.035633
original_P_sd = 0.000569

original_C_mean = 0.769500
original_C_sd = 0.002252


comparison = {
    "fixed_probe_P_mean":
        P_mean,

    "fixed_probe_P_sd":
        P_sd,

    "original_E5_P_mean":
        original_P_mean,

    "original_E5_P_sd":
        original_P_sd,

    "fixed_probe_C_mean":
        C_mean,

    "fixed_probe_C_sd":
        C_sd,

    "original_E5_C_mean":
        original_C_mean,

    "original_E5_C_sd":
        original_C_sd,
}


summary_df = pd.DataFrame(
    [
        {
            "metric":
                "P_worst",

            "fixed_probe_mean":
                P_mean,

            "fixed_probe_sd":
                P_sd,

            "original_E5_mean":
                original_P_mean,

            "original_E5_sd":
                original_P_sd,

            "sd_change":
                P_sd
                - original_P_sd,
        },

        {
            "metric":
                "C_best",

            "fixed_probe_mean":
                C_mean,

            "fixed_probe_sd":
                C_sd,

            "original_E5_mean":
                original_C_mean,

            "original_E5_sd":
                original_C_sd,

            "sd_change":
                C_sd
                - original_C_sd,
        },
    ]
)


summary_path = (
    TABLES
    / "E8_05_FIXED_PROBE_ROBUSTNESS_SUMMARY_V002.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Status
# ============================================================

status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_05",

    "version":
        "V002",

    "status":
        (
            "DONE"
            if failed == 0
            else "FAILED"
        ),

    "fixed_probe_reference_seed":
        42,

    "model_seeds":
        MODEL_SEEDS,

    "attacker_seed":
        42,

    "new_attacker_jobs_target":
        10,

    "new_attacker_jobs_done":
        new_done,

    "new_attacker_jobs_failed":
        failed,

    "seed42_attacker_results_reused":
        5,

    "total_results_aggregated":
        15,

    "P_worst_mean":
        P_mean,

    "P_worst_sd":
        P_sd,

    "C_best_mean":
        C_mean,

    "C_best_sd":
        C_sd,

    "model_retrained":
        False,

    "retuning":
        False,

    "test_split_used":
        False,

    "all15_table":
        str(all_path),

    "per_seed_table":
        str(per_seed_path),

    "summary_table":
        str(summary_path),
}


(
    SUMMARY
    / "E8_05_FINAL_STATUS_V002.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    ) + "\n"
)


print()
print("=" * 105)
print("E8_05 — FIXED-PROBE PER-SEED RESULTS (%)")
print("=" * 105)

show = per_seed.copy()

show["P_worst"] *= 100.0
show["C_best"] *= 100.0

print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 105)
print("E8_05 — FIXED-PROBE MODEL-SEED SUMMARY")
print("=" * 105)

print(
    f"P_worst mean ± SD : "
    f"{P_mean*100:.4f}% ± "
    f"{P_sd*100:.4f}%"
)

print(
    f"C_best  mean ± SD : "
    f"{C_mean*100:.4f}% ± "
    f"{C_sd*100:.4f}%"
)

print()
print(
    "Original E5 combined variability:"
)

print(
    f"P_worst mean ± SD : "
    f"{original_P_mean*100:.4f}% ± "
    f"{original_P_sd*100:.4f}%"
)

print(
    f"C_best  mean ± SD : "
    f"{original_C_mean*100:.4f}% ± "
    f"{original_C_sd*100:.4f}%"
)


print()
print("=" * 105)
print("E8_05 FINAL AUDIT")
print("=" * 105)
print("FIXED PROBE INDICES        : PASS")
print("FIXED ATTACKER RNG SEED    : 42")
print("NEW ATTACKER JOBS          :", f"{new_done}/10")
print("TOTAL AGGREGATED RESULTS   : 15/15")
print("MODEL RETRAINED            : FALSE")
print("RETUNING                   : FALSE")
print("TEST USED                  : FALSE")
print("=" * 105)


if failed != 0:
    raise SystemExit(1)
