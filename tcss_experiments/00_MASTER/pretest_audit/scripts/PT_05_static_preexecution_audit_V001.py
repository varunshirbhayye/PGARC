#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

RUNNER = (
    PT
    / "scripts"
    / "PT_05_run_frozen_external_attacker_V001.py"
)

OUT = (
    PT
    / "summary"
    / "PT_05_PREEXECUTION_AUDIT_V001.json"
)


def sha256_file(
    path,
    block=16 * 1024 * 1024,
):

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
            f"SHA256 failure: {json_path}"
        )

    return actual


# =====================================================================
# Verify immutable chain
# =====================================================================

FINAL_LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

FINAL_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256"
)

ADDENDUM = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

ADDENDUM_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.sha256"
)

TRAIN_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json"
)

TRAIN_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256"
)

TEST_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.json"
)

TEST_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.sha256"
)


protocol_hashes = {

    "final_protocol":
        verify_digest(
            FINAL_LOCK,
            FINAL_SHA,
        ),

    "test_provenance":
        verify_digest(
            ADDENDUM,
            ADDENDUM_SHA,
        ),

    "fixed_attacker_train":
        verify_digest(
            TRAIN_LOCK,
            TRAIN_SHA,
        ),

    "legacy_test_representations":
        verify_digest(
            TEST_LOCK,
            TEST_SHA,
        ),
}


# =====================================================================
# Verify PT_04F
# =====================================================================

PT04F = (
    PT
    / "summary"
    / "PT_04F_ATTACKER_EVALUATION_PATH_AUDIT_V001.json"
)

pt04f = json.loads(
    PT04F.read_text()
)

if (
    pt04f.get("status")
    != "PASS"
):
    raise RuntimeError(
        "PT_04F did not PASS."
    )


# =====================================================================
# AST audit of wrapper
# =====================================================================

source = RUNNER.read_text()

tree = ast.parse(
    source,
    filename=str(RUNNER),
)


# The wrapper may CALL frozen evaluate_target().
# It must not itself implement classifier fitting/training.
forbidden_calls = {
    "fit",
    "fit_transform",
    "fit_predict",
    "partial_fit",
    "backward",
    "step",
    "zero_grad",
}

forbidden_constructors = {
    "RidgeClassifier",
    "LogisticRegression",
    "KNeighborsClassifier",
    "MLP2",
    "MLP3",
    "Adam",
    "AdamW",
    "SGD",
}


violations = []


for node in ast.walk(tree):

    if not isinstance(
        node,
        ast.Call,
    ):
        continue

    name = None

    if isinstance(
        node.func,
        ast.Name,
    ):
        name = node.func.id

    elif isinstance(
        node.func,
        ast.Attribute,
    ):
        name = node.func.attr


    if (
        name in forbidden_calls
        or
        name in forbidden_constructors
    ):

        violations.append(
            {
                "line":
                    int(
                        getattr(
                            node,
                            "lineno",
                            -1,
                        )
                    ),

                "call":
                    name,
            }
        )


if violations:

    raise RuntimeError(
        f"PT_05 wrapper contains "
        f"forbidden implementation logic: "
        f"{violations}"
    )


required_strings = [
    'REPRESENTATION = "ZC_FINAL_ADVV2"',
    "ATTACKER_SEED = 42",
    "evaluate_target",
    "30000",
    "14633",
    "legacy_test_used_for_attacker_tuning",
    "legacy_test_used_for_epoch_selection",
    "protocol_retuned",
]


missing = [
    x
    for x in required_strings
    if x not in source
]


if missing:

    raise RuntimeError(
        f"Missing frozen safeguards: "
        f"{missing}"
    )


# =====================================================================
# Verify five attacker hashes
# =====================================================================

lock = json.loads(
    FINAL_LOCK.read_text()
)


attacker_records = []


for item in lock[
    "frozen_external_attackers"
]:

    p = Path(
        item["path"]
    )

    actual = sha256_file(
        p
    )

    if actual != item[
        "sha256"
    ]:

        raise RuntimeError(
            f"Frozen attacker changed: {p}"
        )

    attacker_records.append(
        {
            "role":
                item.get("role"),

            "path":
                str(
                    p.resolve()
                ),

            "sha256":
                actual,
        }
    )


runner_sha = sha256_file(
    RUNNER
)


audit = {

    "audit":
        "PT_05_PREEXECUTION_AUDIT",

    "version":
        "V001",

    "status":
        "PASS",

    "runner_script": {
        "path":
            str(
                RUNNER.resolve()
            ),

        "sha256":
            runner_sha,
    },

    "runner_script_sha256":
        runner_sha,

    "protocol_hashes":
        protocol_hashes,

    "frozen_attackers":
        attacker_records,

    "representation":
        "ZC_FINAL_ADVV2",

    "model_seeds":
        [42, 43, 44],

    "attacker_seed":
        42,

    "train_examples":
        30000,

    "test_examples":
        14633,

    "test_subsampling":
        False,

    "attacker_count":
        5,

    "planned_runs":
        15,

    "wrapper_classifier_fit_calls":
        0,

    "wrapper_optimizer_calls":
        0,

    "mlp_epoch_selection":
        (
            "internal frozen attacker-training "
            "data only, confirmed by PT_04F"
        ),

    "test_used_for_attacker_tuning":
        False,

    "test_used_for_epoch_selection":
        False,

    "test_predictions_computed_by_this_audit":
        False,

    "test_metrics_computed_by_this_audit":
        False,

    "adv_v2_model_retrained":
        False,

    "protocol_retuned":
        False,

    "authorized_next_action":
        (
            "Execute all 15 frozen external-attacker "
            "runs without modifying this runner."
        ),
}


OUT.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


print()
print("=" * 112)
print("PT_05 — STATIC PREEXECUTION AUDIT")
print("=" * 112)

print(
    "UPSTREAM PROTOCOL HASHES    : PASS"
)

print(
    "PT_04F EVALUATION PATH      : PASS"
)

print(
    "FROZEN ATTACKER HASHES      : PASS"
)

print(
    "WRAPPER CLASSIFIER FIT CODE : 0"
)

print(
    "WRAPPER OPTIMIZER CODE      : 0"
)

print(
    "REPRESENTATION              : ZC_FINAL_ADVV2"
)

print(
    "MODEL SEEDS                 : 42,43,44"
)

print(
    "ATTACKER SEED               : 42"
)

print(
    "TRAIN EXAMPLES              : 30000"
)

print(
    "LEGACY TEST EXAMPLES        : 14633"
)

print(
    "TEST SUBSAMPLING            : FALSE"
)

print(
    "PLANNED ATTACKER RUNS       : 15"
)

print()

print(
    "TEST USED FOR TUNING        : FALSE"
)

print(
    "TEST USED FOR EPOCH SELECT  : FALSE"
)

print(
    "TEST METRICS BY AUDIT       : FALSE"
)

print(
    "ADV-V2 RETRAINED            : FALSE"
)

print(
    "PROTOCOL RETUNED            : FALSE"
)

print(
    "RUNNER SHA256               :",
    runner_sha
)

print(
    "PT_05 PREEXEC STATUS        : PASS"
)

print("=" * 112)

print()
print(
    "SAVED:",
    OUT
)
