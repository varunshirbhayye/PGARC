#!/usr/bin/env python3

from pathlib import Path
import json
import hashlib
import re

import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"

TABLES = MASTER / "tables"
SUMMARY = MASTER / "summary"
MANIFESTS = MASTER / "manifests"

for p in [TABLES, SUMMARY, MANIFESTS]:
    p.mkdir(parents=True, exist_ok=True)


# ============================================================
# Expected experiment blocks
# ============================================================

EXPERIMENTS = {
    "E1": "E1_external_leakage",
    "E2": "E2_baselines",
    "E3": "E3_component_ablation",
    "E4": "E4_hyperparameter_sensitivity",
    "E5": "E5_seed_robustness",
    "E6": "E6_generalization_robustness",
    "E7": "E7_geometry_orthogonality",
    "E8": "E8_efficiency_reproducibility",
}


# ============================================================
# Helpers
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            b = f.read(
                16 * 1024 * 1024
            )

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def safe_json(path):

    try:
        return json.loads(
            Path(path).read_text()
        )
    except Exception:
        return None


def find_files(root, patterns):

    results = []

    if not root.exists():
        return results

    for pattern in patterns:

        results.extend(
            root.rglob(pattern)
        )

    # deduplicate
    unique = {}

    for p in results:
        unique[str(p)] = p

    return sorted(
        unique.values(),
        key=lambda x: str(x)
    )


def newest_version(paths):

    if not paths:
        return None

    def version_number(path):

        m = re.search(
            r"_V(\d+)",
            path.name
        )

        return int(
            m.group(1)
        ) if m else -1

    return sorted(
        paths,
        key=lambda p: (
            version_number(p),
            str(p)
        )
    )[-1]


# ============================================================
# Experiment-level inventory
# ============================================================

experiment_rows = []
status_manifest = {}


for exp, dirname in EXPERIMENTS.items():

    root = TAI / dirname

    final_statuses = find_files(
        root,
        [
            "*FINAL_STATUS*.json",
            "*FINAL*STATUS*.json",
        ]
    )

    protocol_locks = find_files(
        root,
        [
            "*PROTOCOL_LOCK*.json",
        ]
    )

    csv_tables = find_files(
        root,
        [
            "*.csv",
        ]
    )

    figures = find_files(
        root,
        [
            "*.png",
            "*.svg",
            "*.jpg",
            "*.jpeg",
        ]
    )

    scripts = find_files(
        root,
        [
            "*.py",
            "*.sh",
        ]
    )


    canonical_status = newest_version(
        final_statuses
    )

    status_json = (
        safe_json(
            canonical_status
        )
        if canonical_status
        else None
    )

    status_value = None

    if status_json:

        status_value = (
            status_json.get(
                "status"
            )
        )


    experiment_rows.append(
        {
            "experiment":
                exp,

            "directory":
                str(root),

            "directory_exists":
                root.exists(),

            "final_status_files":
                len(
                    final_statuses
                ),

            "canonical_status":
                (
                    str(
                        canonical_status
                    )
                    if canonical_status
                    else None
                ),

            "canonical_status_value":
                status_value,

            "protocol_lock_files":
                len(
                    protocol_locks
                ),

            "csv_tables":
                len(
                    csv_tables
                ),

            "figures":
                len(
                    figures
                ),

            "scripts":
                len(
                    scripts
                ),
        }
    )


    status_manifest[
        exp
    ] = {
        "directory":
            str(root),

        "directory_exists":
            root.exists(),

        "canonical_status":
            (
                str(
                    canonical_status
                )
                if canonical_status
                else None
            ),

        "canonical_status_sha256":
            (
                sha256_file(
                    canonical_status
                )
                if canonical_status
                else None
            ),

        "canonical_status_value":
            status_value,

        "all_status_files":
            [
                str(p)
                for p in final_statuses
            ],
    }


experiment_df = pd.DataFrame(
    experiment_rows
)

experiment_df.to_csv(
    TABLES
    / "MASTER_E1_E8_EXPERIMENT_INVENTORY_V001.csv",
    index=False,
)


# ============================================================
# Search for TEST references inside TAI commands/status/configs
#
# This is not equivalent to proving test use.
# It is a conservative provenance search for manual inspection.
# ============================================================

test_reference_rows = []


text_suffixes = {
    ".txt",
    ".json",
    ".sh",
    ".py",
    ".log",
}


for p in TAI.rglob("*"):

    if not p.is_file():
        continue

    if p.suffix.lower() not in text_suffixes:
        continue

    try:

        # Avoid giant logs.
        if p.stat().st_size > 10 * 1024 * 1024:
            continue

        text = p.read_text(
            errors="ignore"
        )

    except Exception:
        continue


    hits = []

    for lineno, line in enumerate(
        text.splitlines(),
        start=1
    ):

        if re.search(
            r"\btest\b|test_split|--split[ =]test",
            line,
            flags=re.IGNORECASE,
        ):

            hits.append(
                {
                    "path":
                        str(p),

                    "line":
                        lineno,

                    "text":
                        line[:500],
                }
            )


    test_reference_rows.extend(
        hits
    )


test_df = pd.DataFrame(
    test_reference_rows
)

test_df.to_csv(
    TABLES
    / "MASTER_TEST_REFERENCE_AUDIT_V001.csv",
    index=False,
)


# ============================================================
# E8 canonical correction checks
# ============================================================

E8 = TAI / EXPERIMENTS["E8"]


required_e8 = {
    "E8_FINAL_STATUS":
        E8
        / "summary"
        / "E8_FINAL_STATUS_V001.json",

    "E8_04_V002":
        E8
        / "summary"
        / "E8_04_FINAL_STATUS_V002.json",

    "E8_05_V002":
        E8
        / "summary"
        / "E8_05_FINAL_STATUS_V002.json",

    "E8_04_MANIFEST_V002":
        E8
        / "manifests"
        / "E8_04_REPRODUCIBILITY_MANIFEST_V002.json",

    "E8_05_ALL15":
        E8
        / "tables"
        / "E8_05_FIXED_PROBE_EXTERNAL_ALL15_V002.csv",

    "E8_05_PER_SEED":
        E8
        / "tables"
        / "E8_05_FIXED_PROBE_PER_SEED_V002.csv",

    "E8_05_SUMMARY":
        E8
        / "tables"
        / "E8_05_FIXED_PROBE_ROBUSTNESS_SUMMARY_V002.csv",
}


required_rows = []


for name, path in required_e8.items():

    required_rows.append(
        {
            "artifact":
                name,

            "path":
                str(path),

            "exists":
                path.exists(),

            "size_bytes":
                (
                    path.stat().st_size
                    if path.exists()
                    else None
                ),

            "sha256":
                (
                    sha256_file(path)
                    if path.exists()
                    else None
                ),
        }
    )


required_df = pd.DataFrame(
    required_rows
)

required_df.to_csv(
    TABLES
    / "MASTER_REQUIRED_CANONICAL_ARTIFACTS_V001.csv",
    index=False,
)


# ============================================================
# Validate E8_05 final numerical values
# ============================================================

e8_05_check = {
    "available": False,
    "P_worst_mean_percent": None,
    "P_worst_sd_percentage_points": None,
    "C_best_mean_percent": None,
    "C_best_sd_percentage_points": None,
}


e8_05_status_path = (
    E8
    / "summary"
    / "E8_05_FINAL_STATUS_V002.json"
)


if e8_05_status_path.exists():

    obj = safe_json(
        e8_05_status_path
    )

    if obj:

        e8_05_check[
            "available"
        ] = True

        e8_05_check[
            "P_worst_mean_percent"
        ] = (
            obj.get(
                "P_worst_mean",
                obj.get(
                    "P_worst_mean_percent"
                )
            )
        )

        e8_05_check[
            "P_worst_sd_percentage_points"
        ] = (
            obj.get(
                "P_worst_sd",
                obj.get(
                    "P_worst_sd_percentage_points"
                )
            )
        )

        e8_05_check[
            "C_best_mean_percent"
        ] = (
            obj.get(
                "C_best_mean",
                obj.get(
                    "C_best_mean_percent"
                )
            )
        )

        e8_05_check[
            "C_best_sd_percentage_points"
        ] = (
            obj.get(
                "C_best_sd",
                obj.get(
                    "C_best_sd_percentage_points"
                )
            )
        )


# ============================================================
# Known reporting constraints
# ============================================================

claim_constraints = {
    "primary_privacy_measure":
        "post-hoc persona recoverability using external attackers",

    "allowed_privacy_wording":
        "substantially reduces persona leakage/recoverability",

    "forbidden_privacy_wording": [
        "eliminates persona information",
        "perfect privacy",
        "formal privacy guarantee",
        "zero persona leakage",
    ],

    "orthogonality_claim":
        (
            "Wp rows are orthonormal due to hard retraction; "
            "Adv-v2 does not enforce z_p orthogonal to z_c."
        ),

    "independence_claim":
        (
            "Measured dependence decreases, but strong CCA "
            "directions remain; do not claim independence."
        ),

    "adversarial_training_claim":
        (
            "Alternating adaptive linear critic with negative "
            "adversarial cross-entropy; not literal GRL."
        ),

    "seed_robustness_canonical_source":
        "E8_05 fixed-probe V002",

    "E5_old_SD_interpretation":
        (
            "Do not interpret old E5 SD as pure model-seed "
            "variance because probe subsets differed by seed."
        ),
}


# ============================================================
# Readiness logic
# ============================================================

directory_pass = bool(
    experiment_df[
        "directory_exists"
    ].all()
)


status_presence_pass = bool(
    (
        experiment_df[
            "final_status_files"
        ]
        > 0
    ).all()
)


status_done_values = []

for _, row in experiment_df.iterrows():

    value = row[
        "canonical_status_value"
    ]

    if value is None:
        status_done_values.append(
            False
        )

    else:

        status_done_values.append(
            str(value).upper()
            in {
                "DONE",
                "COMPLETE",
                "COMPLETED",
                "PASS",
                "SUCCESS",
            }
        )


status_done_pass = all(
    status_done_values
)


required_e8_pass = bool(
    required_df[
        "exists"
    ].all()
)


# Test-reference findings require manual interpretation.
# They do NOT automatically imply test data was used.
test_reference_count = len(
    test_df
)


ready_for_protocol_freeze = bool(
    directory_pass
    and
    status_presence_pass
    and
    status_done_pass
    and
    required_e8_pass
)


audit = {
    "audit":
        "MASTER_E1_E8_CONSISTENCY",

    "version":
        "V001",

    "directory_pass":
        directory_pass,

    "all_experiments_have_final_status":
        status_presence_pass,

    "all_canonical_statuses_done":
        status_done_pass,

    "required_E8_corrected_artifacts_pass":
        required_e8_pass,

    "test_reference_count":
        test_reference_count,

    "test_reference_interpretation":
        (
            "Manual inspection required. String matches "
            "do not prove test-set use."
        ),

    "E8_05_canonical_result":
        e8_05_check,

    "claim_constraints":
        claim_constraints,

    "ready_for_final_protocol_freeze":
        ready_for_protocol_freeze,

    "test_opened_by_this_audit":
        False,

    "model_retrained":
        False,
}


audit_path = (
    SUMMARY
    / "MASTER_CONSISTENCY_AUDIT_V001.json"
)

audit_path.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


manifest = {
    "status_manifest":
        status_manifest,

    "required_canonical_artifacts":
        required_rows,

    "claim_constraints":
        claim_constraints,
}


manifest_path = (
    MANIFESTS
    / "MASTER_CANONICAL_MANIFEST_V001.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


print()
print("=" * 118)
print("MASTER CONSISTENCY AUDIT — E1 TO E8")
print("=" * 118)

display_cols = [
    "experiment",
    "directory_exists",
    "final_status_files",
    "canonical_status_value",
    "protocol_lock_files",
    "csv_tables",
    "figures",
    "scripts",
]

print(
    experiment_df[
        display_cols
    ].to_string(
        index=False
    )
)


print()
print("=" * 118)
print("REQUIRED CORRECTED / CANONICAL ARTIFACTS")
print("=" * 118)

print(
    required_df[
        [
            "artifact",
            "exists",
            "size_bytes",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 118)
print("E8_05 CANONICAL SEED ROBUSTNESS")
print("=" * 118)

print(
    json.dumps(
        e8_05_check,
        indent=2
    )
)


print()
print("=" * 118)
print("MASTER READINESS")
print("=" * 118)

print(
    "ALL E1-E8 DIRECTORIES EXIST     :",
    directory_pass
)

print(
    "ALL HAVE FINAL STATUS           :",
    status_presence_pass
)

print(
    "ALL CANONICAL STATUSES DONE     :",
    status_done_pass
)

print(
    "E8 CORRECTED ARTIFACTS COMPLETE :",
    required_e8_pass
)

print(
    "TEST STRING REFERENCES FOUND    :",
    test_reference_count
)

print(
    "TEST OPENED BY THIS AUDIT        : FALSE"
)

print(
    "MODEL RETRAINED                  : FALSE"
)

print(
    "READY FOR FINAL PROTOCOL FREEZE  :",
    ready_for_protocol_freeze
)

print("=" * 118)

print()
print("SAVED:")
print(audit_path)
print(manifest_path)
