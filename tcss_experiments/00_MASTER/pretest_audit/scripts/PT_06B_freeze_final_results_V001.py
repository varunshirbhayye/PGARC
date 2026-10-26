#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"
FINAL = MASTER / "final_test"

SUMMARY = (
    FINAL
    / "summary"
    / "PT_06_FINAL_LEGACY_TEST_SUMMARY_V001.json"
)

TABLES = [
    FINAL
    / "tables"
    / "PT_06_ALL_15_ATTACKER_RESULTS_V001.csv",

    FINAL
    / "tables"
    / "PT_06_PRIMARY_PER_SEED_V001.csv",

    FINAL
    / "tables"
    / "PT_06_PER_ATTACKER_SUMMARY_V001.csv",
]

AGGREGATOR = (
    PT
    / "scripts"
    / "PT_06_aggregate_final_legacy_test_V001.py"
)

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

OUT = (
    MASTER
    / "final_protocol"
    / "PT_06B_FINAL_LEGACY_TEST_RESULTS_LOCK_V001.json"
)

OUT_SHA = (
    MASTER
    / "final_protocol"
    / "PT_06B_FINAL_LEGACY_TEST_RESULTS_LOCK_V001.sha256"
)


def sha256_file(path, block=16 * 1024 * 1024):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:
            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def verify_digest(json_path, digest_path):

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
            f"SHA256 verification failed: {json_path}"
        )

    return actual


# ============================================================
# Verify frozen 15-run input
# ============================================================

run_lock_sha = verify_digest(
    RUN_LOCK,
    RUN_LOCK_SHA,
)

run_lock = json.loads(
    RUN_LOCK.read_text()
)

if run_lock.get("status") != "FROZEN":
    raise RuntimeError(
        "PT_05B run lock is not FROZEN."
    )


# ============================================================
# Verify final aggregation
# ============================================================

if not SUMMARY.exists():
    raise FileNotFoundError(SUMMARY)

for p in TABLES:
    if not p.exists():
        raise FileNotFoundError(p)

if not AGGREGATOR.exists():
    raise FileNotFoundError(AGGREGATOR)


summary = json.loads(
    SUMMARY.read_text()
)

if summary.get("status") != "FINAL":
    raise RuntimeError(
        "PT_06 summary is not FINAL."
    )


primary = summary[
    "three_seed_primary_summary"
]


# ============================================================
# Hard numerical verification
# ============================================================

expected = {
    "Pworst_mean_percent":
        3.6379,

    "Pworst_sd_percentage_points":
        0.1388,

    "Cbest_mean_percent":
        78.0838,

    "Cbest_sd_percentage_points":
        0.3315,
}


for key, expected_value in expected.items():

    actual = float(
        primary[key]
    )

    if abs(
        actual - expected_value
    ) > 5e-5:

        raise RuntimeError(
            f"{key}: expected approximately "
            f"{expected_value}, got {actual}"
        )


expected_per_seed = {
    42: {
        "Pworst_percent": 3.7313,
        "Pworst_attacker": "RIDGE",
        "Cbest_percent": 78.2683,
        "Cbest_attacker": "LOGREG",
    },

    43: {
        "Pworst_percent": 3.4784,
        "Pworst_attacker": "RIDGE",
        "Cbest_percent": 78.2820,
        "Cbest_attacker": "LOGREG",
    },

    44: {
        "Pworst_percent": 3.7040,
        "Pworst_attacker": "RIDGE",
        "Cbest_percent": 77.7011,
        "Cbest_attacker": "LOGREG",
    },
}


for row in summary["per_seed"]:

    seed = int(
        row["model_seed"]
    )

    e = expected_per_seed[
        seed
    ]

    if abs(
        float(
            row["Pworst_percent"]
        )
        - e["Pworst_percent"]
    ) > 5e-5:
        raise RuntimeError(
            f"S{seed} Pworst mismatch"
        )

    if row["Pworst_attacker"] != e[
        "Pworst_attacker"
    ]:
        raise RuntimeError(
            f"S{seed} Pworst attacker mismatch"
        )

    if abs(
        float(
            row["Cbest_percent"]
        )
        - e["Cbest_percent"]
    ) > 5e-5:
        raise RuntimeError(
            f"S{seed} Cbest mismatch"
        )

    if row["Cbest_attacker"] != e[
        "Cbest_attacker"
    ]:
        raise RuntimeError(
            f"S{seed} Cbest attacker mismatch"
        )


# ============================================================
# Artifact records
# ============================================================

artifacts = {
    "summary": {
        "path":
            str(
                SUMMARY.resolve()
            ),

        "sha256":
            sha256_file(
                SUMMARY
            ),
    },

    "aggregator": {
        "path":
            str(
                AGGREGATOR.resolve()
            ),

        "sha256":
            sha256_file(
                AGGREGATOR
            ),
    },

    "tables": [
        {
            "path":
                str(
                    p.resolve()
                ),

            "sha256":
                sha256_file(p),
        }

        for p in TABLES
    ],
}


# ============================================================
# Final result lock
# ============================================================

lock = {

    "artifact":
        "PT_06B_FINAL_LEGACY_TEST_RESULTS_LOCK",

    "version":
        "V001",

    "status":
        "FROZEN",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "evaluation_role":
        "LEGACY_BENCHMARK_TEST",

    "input_attacker_run_lock": {
        "path":
            str(
                RUN_LOCK.resolve()
            ),

        "sha256":
            run_lock_sha,
    },

    "model_seeds":
        [42, 43, 44],

    "attacker_seed":
        42,

    "attackers": [
        "RIDGE",
        "LOGREG",
        "MLP2",
        "MLP3",
        "KNN5",
    ],

    "representation":
        "ZC_FINAL_ADVV2",

    "train_examples":
        30000,

    "legacy_test_examples":
        14633,

    "test_subsampling":
        False,

    "primary_final_results": {
        "Pworst_mean_percent":
            float(
                primary[
                    "Pworst_mean_percent"
                ]
            ),

        "Pworst_sd_percentage_points":
            float(
                primary[
                    "Pworst_sd_percentage_points"
                ]
            ),

        "Cbest_mean_percent":
            float(
                primary[
                    "Cbest_mean_percent"
                ]
            ),

        "Cbest_sd_percentage_points":
            float(
                primary[
                    "Cbest_sd_percentage_points"
                ]
            ),

        "sd_definition":
            (
                "sample standard deviation "
                "across three frozen model seeds"
            ),
    },

    "per_seed":
        summary[
            "per_seed"
        ],

    "artifacts":
        artifacts,

    "aggregation_only":
        True,

    "model_selection":
        False,

    "attacker_selection_for_training":
        False,

    "test_driven_changes":
        False,

    "model_retraining":
        False,

    "adv_v2_parameter_updates":
        False,

    "protocol_retuning":
        False,
}


OUT.write_text(
    json.dumps(
        lock,
        indent=2
    ) + "\n"
)


out_hash = sha256_file(
    OUT
)


OUT_SHA.write_text(
    f"{out_hash}  {OUT.name}\n"
)


print()
print("=" * 112)
print("PT_06B — FINAL LEGACY-TEST RESULT LOCK")
print("=" * 112)

print(
    "FROZEN 15-RUN INPUT        : PASS"
)

print(
    "FINAL SUMMARY STATUS       : FINAL"
)

print(
    "MODEL SEEDS                : 42,43,44"
)

print(
    "FINAL PWORST               : "
    f"{primary['Pworst_mean_percent']:.4f}% "
    f"± "
    f"{primary['Pworst_sd_percentage_points']:.4f} pp"
)

print(
    "FINAL CBEST                : "
    f"{primary['Cbest_mean_percent']:.4f}% "
    f"± "
    f"{primary['Cbest_sd_percentage_points']:.4f} pp"
)

print(
    "MODEL SELECTION            : FALSE"
)

print(
    "TEST-DRIVEN CHANGES        : FALSE"
)

print(
    "MODEL RETRAINING           : FALSE"
)

print(
    "PROTOCOL RETUNING          : FALSE"
)

print(
    "PT_06B LOCK SHA256         :",
    out_hash
)

print(
    "PT_06B STATUS              : FROZEN"
)

print("=" * 112)

print()
print("LOCK  :", OUT)
print("DIGEST:", OUT_SHA)
