#!/usr/bin/env python3

from pathlib import Path
import json
import csv


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TCSS = (
    ROOT
    / "TCSS_REFORM"
)

OUT = (
    TCSS
    / "03_RESULTS"
    / "TCSS_11_TEST_PROVENANCE_AUDIT"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 1. Audit TCSS JSON manifests
# ============================================================

json_files = list(
    (TCSS / "03_RESULTS").rglob("*.json")
)

rows = []

test_flag_keys = [
    "legacy_test_used",
    "test_split_used",
]

selection_keys = [
    "validation_used_for_selection",
    "validation_used_for_model_selection",
]

for p in sorted(json_files):

    # Do not recursively audit our own future output.
    if (
        "TCSS_11_TEST_PROVENANCE_AUDIT"
        in str(p)
    ):
        continue

    try:
        x = json.loads(
            p.read_text()
        )
    except Exception:
        continue

    if not isinstance(x, dict):
        continue

    found_test_flags = {
        k: x[k]
        for k in test_flag_keys
        if k in x
    }

    found_selection_flags = {
        k: x[k]
        for k in selection_keys
        if k in x
    }

    # Only retain provenance-relevant manifests.
    if (
        not found_test_flags
        and
        not found_selection_flags
        and
        "post_test_retuning" not in x
    ):
        continue

    rows.append({
        "file":
            str(p.relative_to(ROOT)),

        "experiment":
            x.get(
                "experiment",
                ""
            ),

        "stage":
            x.get(
                "stage",
                ""
            ),

        "condition":
            x.get(
                "condition",
                ""
            ),

        "model_seed":
            x.get(
                "model_seed",
                x.get(
                    "seed",
                    ""
                )
            ),

        "legacy_test_used":
            x.get(
                "legacy_test_used",
                ""
            ),

        "test_split_used":
            x.get(
                "test_split_used",
                ""
            ),

        "validation_used_for_selection":
            x.get(
                "validation_used_for_selection",
                ""
            ),

        "validation_used_for_model_selection":
            x.get(
                "validation_used_for_model_selection",
                ""
            ),

        "post_test_retuning":
            x.get(
                "post_test_retuning",
                ""
            ),
    })


# ============================================================
# 2. Check for any explicit TRUE test-use flag
# ============================================================

violations = []

for r in rows:

    for key in (
        "legacy_test_used",
        "test_split_used",
        "post_test_retuning",
    ):

        value = r[key]

        if value is True:
            violations.append({
                "file":
                    r["file"],
                "field":
                    key,
                "value":
                    value,
            })


# ============================================================
# 3. Audit important current source scripts for test.json access
# ============================================================

source_files = [
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_02_build_frozen_backbone_representations_V001.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_03_lock_training_inputs_V004.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_04_train_stage1_from_frozen_rep_V005.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_08_train_content_baseline_from_frozen_rep_V001.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_11_train_gate_only_from_frozen_rep_V002.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_14_train_linear_critic_from_frozen_rep_V001.py",

    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py",
]

source_rows = []

for p in source_files:

    if not p.exists():
        source_rows.append({
            "file":
                str(
                    p.relative_to(ROOT)
                ),
            "exists":
                False,
            "contains_test_json":
                "",
            "contains_no_test_comment":
                "",
        })
        continue

    text = p.read_text(
        errors="replace"
    )

    contains_test_json = (
        "test.json" in text
    )

    # Some scripts explicitly say no test access.
    contains_no_test_comment = any(
        phrase in text.lower()
        for phrase in [
            "no test.json access",
            "legacy test used: false",
            "legacy_test_used",
            "test split used",
        ]
    )

    source_rows.append({
        "file":
            str(
                p.relative_to(ROOT)
            ),
        "exists":
            True,
        "contains_test_json":
            contains_test_json,
        "contains_no_test_comment":
            contains_no_test_comment,
    })


# ============================================================
# 4. Save CSVs
# ============================================================

manifest_csv = (
    OUT
    / "manifest_provenance.csv"
)

if rows:

    with manifest_csv.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


source_csv = (
    OUT
    / "source_access_audit.csv"
)

with source_csv.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            source_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        source_rows
    )


# ============================================================
# 5. Summary
# ============================================================

num_false_legacy = sum(
    r["legacy_test_used"] is False
    for r in rows
)

num_false_test = sum(
    r["test_split_used"] is False
    for r in rows
)

num_false_postretune = sum(
    r["post_test_retuning"] is False
    for r in rows
)

audit = {
    "status":
        "PASS"
        if not violations
        else "FAIL",

    "experiment":
        "TCSS_11_TEST_PROVENANCE_AUDIT",

    "version":
        "V001",

    "analysis_only":
        True,

    "model_training_performed":
        False,

    "num_provenance_manifests":
        len(rows),

    "explicit_legacy_test_false_count":
        num_false_legacy,

    "explicit_test_split_false_count":
        num_false_test,

    "explicit_post_test_retuning_false_count":
        num_false_postretune,

    "explicit_true_test_use_violations":
        violations,

    "historical_boundary":
        (
            "Legacy test had historical project exposure; "
            "audit concerns current revision experiments only."
        ),

    "conclusion":
        (
            "No explicit current-revision manifest indicates "
            "legacy-test use or post-test retuning."
            if not violations
            else
            "At least one current manifest indicates test use."
        ),
}

(
    OUT
    / "test_provenance_audit.json"
).write_text(
    json.dumps(
        audit,
        indent=2,
    )
    + "\n"
)


lines = [
    "TCSS-11 TEST PROVENANCE AUDIT V001",
    "=" * 80,
    "",
    f"Provenance manifests audited : {len(rows)}",
    f"legacy_test_used=False       : {num_false_legacy}",
    f"test_split_used=False        : {num_false_test}",
    f"post_test_retuning=False     : {num_false_postretune}",
    f"Explicit TRUE violations     : {len(violations)}",
    "",
    "Historical boundary:",
    "  The legacy test set had earlier project exposure.",
    "  Therefore it is not described as a globally untouched holdout.",
    "",
    "Current-revision conclusion:",
    "  "
    + (
        "No explicit manifest reports test use or post-test retuning."
        if not violations
        else
        "TEST-USE VIOLATION DETECTED."
    ),
]

(
    OUT
    / "summary.txt"
).write_text(
    "\n".join(lines)
    + "\n"
)


print("=" * 100)
print("TCSS-11 TEST PROVENANCE AUDIT")
print("=" * 100)

print(
    "Provenance manifests audited :",
    len(rows),
)

print(
    "legacy_test_used=False       :",
    num_false_legacy,
)

print(
    "test_split_used=False        :",
    num_false_test,
)

print(
    "post_test_retuning=False     :",
    num_false_postretune,
)

print(
    "Explicit TRUE violations     :",
    len(violations),
)

if violations:
    for v in violations:
        print(
            "VIOLATION:",
            v,
        )

print()
print(
    "Historical legacy test globally untouched: FALSE"
)

print(
    "Current revision explicit test use detected:",
    bool(violations),
)

print()
print(
    "STATUS:",
    audit["status"],
)

print("=" * 100)
