#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_32_33_PROBE_REPORTING"
)

OUT.mkdir(parents=True, exist_ok=True)

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

SEEDS = [42, 43, 44]

E12 = (
    ROOT
    / "tai_experiments"
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
    / "06_TABLES"
    / "E12_12A_ALL90_CELL_METRICS_V001.csv"
)

E2_RESULTS = (
    ROOT
    / "tai_experiments"
    / "E2_baselines"
    / "results"
)

V002 = (
    ROOT
    / "tai_experiments"
    / "E2_baselines"
    / "fixed_probe_attacks_v002"
)


def normalize_attacker(x):
    x = x.upper()

    if "RIDGE" in x:
        return "RIDGE"

    if "LOGISTIC" in x or "LOGREG" in x:
        return "LOGREG"

    if "MLP2" in x:
        return "MLP2"

    if "MLP3" in x:
        return "MLP3"

    if "KNN" in x:
        return "KNN5"

    raise ValueError(f"Unknown attacker: {x}")


def read_one_csv(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one row in {path}, found {len(rows)}"
        )

    return rows[0]


rows = []


# ============================================================
# PGARC: authoritative E12 FULL rows
# ============================================================

with E12.open(newline="") as f:
    for r in csv.DictReader(f):

        if r["variant"] != "FULL":
            continue

        rows.append({
            "method": "PGARC",
            "model_seed": int(r["model_seed"]),
            "attacker": normalize_attacker(r["attacker"]),
            "attacker_seed": int(r["attacker_seed"]),
            "persona_accuracy": float(r["persona_accuracy"]),
            "content_accuracy": float(r["content_accuracy"]),
            "train_samples": int(r["train_samples"]),
            "val_samples": int(r["val_samples"]),
            "dimension": int(r["dimension"]),
            "source": r["source"],
        })


# ============================================================
# GRL / HSIC seed 42:
# original canonical seed-42 fixed-probe rows
# ============================================================

original_files = {
    "GRL":
        E2_RESULTS
        / "E2_05_GRL_ALL_ATTACKERS_SEEDWISE.csv",

    "HSIC":
        E2_RESULTS
        / "E2_06_HSIC_ALL_ATTACKERS_SEEDWISE.csv",
}

for method, path in original_files.items():

    with path.open(newline="") as f:

        for r in csv.DictReader(f):

            if int(r["seed"]) != 42:
                continue

            rows.append({
                "method": method,
                "model_seed": 42,
                "attacker": normalize_attacker(r["attacker"]),
                "attacker_seed": 42,
                "persona_accuracy": float(r["persona_accuracy"]),
                "content_accuracy": float(r["content_accuracy"]),
                "train_samples": 30000,
                "val_samples": 10000,
                "dimension": 128,
                "source": "ORIGINAL_CANONICAL_S42_FIXED_PROBE",
            })


# ============================================================
# GRL / HSIC seeds 43/44:
# corrected V002 fixed seed-42 probe reruns
# ============================================================

for method in ["GRL", "HSIC"]:

    for seed in [43, 44]:

        pattern = (
            f"{method}_MODEL_S{seed}_"
            f"ATTACKER_S42_*_V002"
        )

        run_dirs = sorted(V002.glob(pattern))

        if len(run_dirs) != 5:
            raise RuntimeError(
                f"{method} S{seed}: expected 5 V002 runs, "
                f"found {len(run_dirs)}"
            )

        for run_dir in run_dirs:

            r = read_one_csv(run_dir / "metrics.csv")

            rows.append({
                "method": method,
                "model_seed": seed,
                "attacker": normalize_attacker(r["attacker"]),
                "attacker_seed": int(r["seed"]),
                "persona_accuracy": float(r["persona_accuracy"]),
                "content_accuracy": float(r["content_accuracy"]),
                "train_samples": int(r["train_samples"]),
                "val_samples": int(r["val_samples"]),
                "dimension": int(r["dimension"]),
                "source": "CORRECTED_V002_FIXED_S42_PROBE",
            })


# ============================================================
# Integrity checks
# ============================================================

assert len(rows) == 45, len(rows)

for method in ["PGARC", "GRL", "HSIC"]:
    for seed in SEEDS:

        cell = [
            r for r in rows
            if r["method"] == method
            and r["model_seed"] == seed
        ]

        if len(cell) != 5:
            raise RuntimeError(
                f"{method} S{seed}: expected 5 rows, "
                f"found {len(cell)}"
            )

        observed = sorted(r["attacker"] for r in cell)

        if observed != sorted(ATTACKERS):
            raise RuntimeError(
                f"{method} S{seed}: attacker mismatch "
                f"{observed}"
            )

        for r in cell:
            assert r["attacker_seed"] == 42
            assert r["train_samples"] == 30000
            assert r["val_samples"] == 10000
            assert r["dimension"] == 128


# ============================================================
# Save attackerwise seed-level table
# ============================================================

seed_file = OUT / "attackerwise_seed_results.csv"

with seed_file.open("w", newline="") as f:

    fields = [
        "method",
        "model_seed",
        "attacker",
        "attacker_seed",
        "persona_accuracy",
        "persona_accuracy_pct",
        "content_accuracy",
        "content_accuracy_pct",
        "train_samples",
        "val_samples",
        "dimension",
        "source",
    ]

    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()

    for r in sorted(
        rows,
        key=lambda x: (
            x["method"],
            x["model_seed"],
            ATTACKERS.index(x["attacker"]),
        ),
    ):

        w.writerow({
            **r,
            "persona_accuracy_pct":
                100 * r["persona_accuracy"],
            "content_accuracy_pct":
                100 * r["content_accuracy"],
        })


# ============================================================
# Attackerwise mean ± sample SD over seeds
# ============================================================

attacker_summary = []

for method in ["PGARC", "GRL", "HSIC"]:

    for attacker in ATTACKERS:

        x = [
            r for r in rows
            if r["method"] == method
            and r["attacker"] == attacker
        ]

        p = [
            100 * r["persona_accuracy"]
            for r in x
        ]

        c = [
            100 * r["content_accuracy"]
            for r in x
        ]

        attacker_summary.append({
            "method": method,
            "attacker": attacker,
            "n_seeds": len(x),
            "persona_mean_pct": statistics.mean(p),
            "persona_sd_pct": statistics.stdev(p),
            "persona_min_pct": min(p),
            "persona_max_pct": max(p),
            "content_mean_pct": statistics.mean(c),
            "content_sd_pct": statistics.stdev(c),
            "content_min_pct": min(c),
            "content_max_pct": max(c),
        })


attacker_file = OUT / "attackerwise_summary.csv"

with attacker_file.open("w", newline="") as f:

    fields = list(attacker_summary[0].keys())

    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(attacker_summary)


# ============================================================
# Per-seed endpoint and attacker-average metrics
# ============================================================

per_seed = []

for method in ["PGARC", "GRL", "HSIC"]:

    for seed in SEEDS:

        x = [
            r for r in rows
            if r["method"] == method
            and r["model_seed"] == seed
        ]

        p = {
            r["attacker"]:
                100 * r["persona_accuracy"]
            for r in x
        }

        c = {
            r["attacker"]:
                100 * r["content_accuracy"]
            for r in x
        }

        p_worst_attacker = max(
            p,
            key=p.get,
        )

        c_best_attacker = max(
            c,
            key=c.get,
        )

        per_seed.append({
            "method": method,
            "model_seed": seed,
            "P_worst_pct": p[p_worst_attacker],
            "P_worst_attacker": p_worst_attacker,
            "P_mean_pct": statistics.mean(p.values()),
            "P_median_pct": statistics.median(p.values()),
            "C_best_pct": c[c_best_attacker],
            "C_best_attacker": c_best_attacker,
            "C_mean_pct": statistics.mean(c.values()),
            "C_median_pct": statistics.median(c.values()),
        })


per_seed_file = OUT / "endpoint_and_mean_per_seed.csv"

with per_seed_file.open("w", newline="") as f:

    fields = list(per_seed[0].keys())

    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(per_seed)


# ============================================================
# Aggregate endpoint + complementary metrics over seeds
# ============================================================

method_summary = []

for method in ["PGARC", "GRL", "HSIC"]:

    x = [
        r for r in per_seed
        if r["method"] == method
    ]

    out = {
        "method": method,
        "n_seeds": 3,
    }

    for metric in [
        "P_worst_pct",
        "P_mean_pct",
        "P_median_pct",
        "C_best_pct",
        "C_mean_pct",
        "C_median_pct",
    ]:

        vals = [
            r[metric]
            for r in x
        ]

        out[f"{metric}_mean"] = statistics.mean(vals)
        out[f"{metric}_sd"] = statistics.stdev(vals)
        out[f"{metric}_min"] = min(vals)
        out[f"{metric}_max"] = max(vals)

    method_summary.append(out)


summary_file = OUT / "method_summary.csv"

with summary_file.open("w", newline="") as f:

    fields = list(method_summary[0].keys())

    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(method_summary)


# ============================================================
# Validation against locked headline values
# ============================================================

expected = {
    "PGARC": {
        "P_worst": 3.6600,
        "C_best": 76.9400,
    },
    "GRL": {
        "P_worst": 4.0600,
        "C_best": 77.0100,
    },
    "HSIC": {
        "P_worst": 3.2333333333333334,
        "C_best": 76.84333333333333,
    },
}

for r in method_summary:

    method = r["method"]

    got_p = r["P_worst_pct_mean"]
    got_c = r["C_best_pct_mean"]

    if abs(got_p - expected[method]["P_worst"]) > 1e-9:
        raise RuntimeError(
            f"{method}: P_worst mismatch "
            f"{got_p} vs {expected[method]['P_worst']}"
        )

    if abs(got_c - expected[method]["C_best"]) > 1e-9:
        raise RuntimeError(
            f"{method}: C_best mismatch "
            f"{got_c} vs {expected[method]['C_best']}"
        )


# ============================================================
# Human-readable summary
# ============================================================

lines = []

lines.append(
    "TCSS-32/33 — COMPLEMENTARY UTILITY + "
    "ATTACKERWISE REPORTING V001"
)

lines.append("=" * 92)
lines.append("")

for method in ["PGARC", "GRL", "HSIC"]:

    ms = next(
        r for r in method_summary
        if r["method"] == method
    )

    lines.append(method)

    lines.append(
        f"  P_worst = "
        f"{ms['P_worst_pct_mean']:.4f} ± "
        f"{ms['P_worst_pct_sd']:.4f}%"
    )

    lines.append(
        f"  P_mean  = "
        f"{ms['P_mean_pct_mean']:.4f} ± "
        f"{ms['P_mean_pct_sd']:.4f}%"
    )

    lines.append(
        f"  C_best  = "
        f"{ms['C_best_pct_mean']:.4f} ± "
        f"{ms['C_best_pct_sd']:.4f}%"
    )

    lines.append(
        f"  C_mean  = "
        f"{ms['C_mean_pct_mean']:.4f} ± "
        f"{ms['C_mean_pct_sd']:.4f}%"
    )

    lines.append("")

    for attacker in ATTACKERS:

        a = next(
            r for r in attacker_summary
            if r["method"] == method
            and r["attacker"] == attacker
        )

        lines.append(
            f"    {attacker:6s} | "
            f"P={a['persona_mean_pct']:.4f} ± "
            f"{a['persona_sd_pct']:.4f}% | "
            f"C={a['content_mean_pct']:.4f} ± "
            f"{a['content_sd_pct']:.4f}%"
        )

    lines.append("")


lines.append(
    "Interpretation: P_mean and C_mean are "
    "attacker-family averages used only as complementary "
    "descriptive summaries. P_worst remains the headline "
    "persona-recoverability metric and C_best remains the "
    "headline strongest-observed content-recoverability metric."
)

lines.append(
    "No model retraining, attacker retraining, "
    "legacy-test access, or hyperparameter selection "
    "was performed."
)

report = OUT / "summary.txt"

report.write_text(
    "\n".join(lines) + "\n"
)


audit = {
    "experiment":
        "TCSS_32_33_PROBE_REPORTING",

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

    "attackers":
        ATTACKERS,

    "fixed_probe_train_size":
        30000,

    "fixed_probe_val_size":
        10000,

    "representation_dimension":
        128,

    "headline_metrics": {
        "privacy":
            "P_worst = maximum persona accuracy "
            "across fixed attacker suite",

        "utility":
            "C_best = maximum content accuracy "
            "across fixed probe suite",
    },

    "complementary_metrics": {
        "P_mean":
            "mean persona accuracy across the "
            "five fixed attacker families",

        "C_mean":
            "mean content accuracy across the "
            "five fixed probe families",

        "role":
            "descriptive transparency only; "
            "does not replace P_worst/C_best",
    },

    "headline_validation":
        expected,

    "outputs": {
        "seed_results":
            str(seed_file),

        "attacker_summary":
            str(attacker_file),

        "per_seed_endpoint_mean":
            str(per_seed_file),

        "method_summary":
            str(summary_file),

        "human_summary":
            str(report),
    },
}

(
    OUT
    / "audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n"
)

print(report.read_text())

print("Saved:", seed_file)
print("Saved:", attacker_file)
print("Saved:", per_seed_file)
print("Saved:", summary_file)
print("Saved:", OUT / "audit.json")
