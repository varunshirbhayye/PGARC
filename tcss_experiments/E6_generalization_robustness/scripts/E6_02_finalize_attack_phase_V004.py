#!/usr/bin/env python3

from pathlib import Path
import json
import pandas as pd

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

SIZES = [5000, 10000, 20000]
SEEDS = [42, 43, 44]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

records = []

for n in SIZES:
    for seed in SEEDS:
        for attacker in ATTACKERS:

            run = (
                E6 / "runs"
                / f"RUN_E6_02_N{n}_S{seed}_{attacker}_V004"
            )

            status_path = (
                run / "E6_02_STATUS.json"
            )

            metrics_path = (
                run / "metrics.csv"
            )

            assert status_path.exists(), status_path
            assert metrics_path.exists(), metrics_path

            status = json.loads(
                status_path.read_text()
            )

            assert status["status"] == "DONE", status
            assert status["results_verified"] is True
            assert status["test_split_used"] is False
            assert int(
                status["attacker_train_samples"]
            ) == n

            df = pd.read_csv(
                metrics_path
            )

            assert "representation" in df.columns

            row = df[
                df["representation"].astype(str)
                == "ZC_FINAL_ADVV2"
            ]

            assert len(row) == 1, (
                run,
                len(row),
            )

            if "train_samples" in row.columns:
                assert int(
                    row.iloc[0]["train_samples"]
                ) == n

            if "val_samples" in row.columns:
                assert int(
                    row.iloc[0]["val_samples"]
                ) == 10000

            records.append({
                "train_samples": n,
                "seed": seed,
                "attacker": attacker,
                "status": "DONE",
                "run_dir": str(run),
                "metrics_csv": str(metrics_path),
            })


assert len(records) == 45


# Per-size counts
counts = {}

for n in SIZES:
    counts[str(n)] = sum(
        r["train_samples"] == n
        for r in records
    )

assert counts == {
    "5000": 15,
    "10000": 15,
    "20000": 15,
}


summary = {
    "experiment": "E6",
    "subexperiment": "E6_02",
    "version": "V004",

    "phase": "attacker_training_size_runs",
    "status": "DONE",

    "new_runs_verified": 45,
    "expected_new_runs": 45,

    "runs_by_train_size": counts,

    "train_sizes_new": [
        5000,
        10000,
        20000,
    ],

    "reference_train_size": 30000,
    "reference_30000_source":
        "Existing validated E1 external-attacker results",

    "seeds": SEEDS,
    "attackers": ATTACKERS,

    "representation":
        "ZC_FINAL_ADVV2",

    "validation_samples": 10000,

    "subset_protocol":
        "MIN2_PARENT_SUPPORT_PRESERVING_V004",

    "max_parallel_processes": 3,

    "model_retrained": False,
    "model_retuned": False,
    "p_values": False,
    "test_split_used": False,

    "launcher_final_audit_note":
        "The V004 launcher completed all experimental jobs "
        "but its terminal verification block retained a stale "
        "V002 run-directory reference. This standalone verifier "
        "checks the actual V004 artifacts; no attacker job was rerun.",

    "runs": records,
}

out = (
    E6 / "summary"
    / "E6_02_ATTACK_PHASE_STATUS_V004.json"
)

out.write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

print()
print("=" * 84)
print("E6_02 V004 ATTACK PHASE VERIFIED")
print("=" * 84)
print("5k RUNS             : 15 / 15")
print("10k RUNS            : 15 / 15")
print("20k RUNS            : 15 / 15")
print("NEW RUNS            : 45 / 45")
print("30k REFERENCE       : REUSE E1")
print("REPRESENTATION      : ZC_FINAL_ADVV2")
print("MAX PARALLEL        : 3")
print("MODEL RETRAINED     : FALSE")
print("MODEL RETUNED       : FALSE")
print("TEST USED           : FALSE")
print("=" * 84)
