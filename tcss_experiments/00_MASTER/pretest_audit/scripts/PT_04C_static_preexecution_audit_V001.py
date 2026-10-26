#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import inspect
import importlib.util
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

BUILDER = (
    PT
    / "scripts"
    / "PT_04C_build_legacy_test_cache_V001.py"
)

E1_SOURCE = (
    TAI
    / "E1_external_leakage"
    / "scripts"
    / "E1_00_build_representation_cache.py"
)

OUT = (
    PT
    / "summary"
    / "PT_04C_PREEXECUTION_AUDIT_V001.json"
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

    if expected != actual:

        raise RuntimeError(
            f"SHA256 verification failed: "
            f"{json_path}"
        )

    return actual


# =====================================================================
# Immutable locks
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

ATTACK_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json"
)

ATTACK_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256"
)


lock_sha = verify_digest(
    FINAL_LOCK,
    FINAL_SHA,
)

addendum_sha = verify_digest(
    ADDENDUM,
    ADDENDUM_SHA,
)

attack_sha = verify_digest(
    ATTACK_LOCK,
    ATTACK_SHA,
)


# =====================================================================
# Builder AST audit
# =====================================================================

source = BUILDER.read_text()

tree = ast.parse(
    source,
    filename=str(BUILDER),
)


forbidden_calls = {
    "fit",
    "fit_transform",
    "fit_predict",
    "partial_fit",
    "backward",
    "step",
    "zero_grad",
    "train",
}

forbidden_names = {
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
    "Adagrad",
    "Optimizer",
    "train_test_split",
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
        ast.Attribute,
    ):

        name = node.func.attr

    elif isinstance(
        node.func,
        ast.Name,
    ):

        name = node.func.id


    if name in forbidden_calls:

        violations.append(
            {
                "line":
                    int(
                        getattr(
                            node,
                            "lineno",
                            -1
                        )
                    ),

                "call":
                    name,
            }
        )


    if name in forbidden_names:

        violations.append(
            {
                "line":
                    int(
                        getattr(
                            node,
                            "lineno",
                            -1
                        )
                    ),

                "call":
                    name,
            }
        )


if violations:

    raise RuntimeError(
        f"Builder contains forbidden "
        f"training calls: {violations}"
    )


# =====================================================================
# Required safeguards in builder source
# =====================================================================

required_strings = [
    "PREEXEC_AUDIT",
    "extract_split",
    "ZC_FINAL_ADVV2_test.npy",
    "test_model_inference",
    "model_retrained",
    "protocol_retuned",
    "14633",
    "expected_test_sha",
    "expected_content_sha",
]


missing = [
    x
    for x in required_strings
    if x not in source
]


if missing:

    raise RuntimeError(
        f"Builder missing required safeguards: "
        f"{missing}"
    )


# =====================================================================
# Import exact E1 module and inspect extract_split
# =====================================================================

training_dir = str(
    ROOT / "training"
)

if training_dir not in sys.path:

    sys.path.insert(
        0,
        training_dir,
    )


spec = importlib.util.spec_from_file_location(
    "pt04c_static_e1",
    E1_SOURCE,
)

if (
    spec is None
    or spec.loader is None
):

    raise RuntimeError(
        "Cannot import E1 extraction source."
    )


e1 = importlib.util.module_from_spec(
    spec
)

sys.modules[
    "pt04c_static_e1"
] = e1

spec.loader.exec_module(
    e1
)


extract_source = inspect.getsource(
    e1.extract_split
)


e1_required = [
    "torch.no_grad",
    "teacher.encode",
    "compute_representations",
    "shuffle=False",
]


e1_missing = [
    x
    for x in e1_required
    if x not in extract_source
]


if e1_missing:

    raise RuntimeError(
        f"E1 extract_split missing expected "
        f"inference safeguards: {e1_missing}"
    )


e1_forbidden = [
    ".backward(",
    ".step(",
    ".fit(",
    ".train(",
]


e1_bad = [
    x
    for x in e1_forbidden
    if x in extract_source
]


if e1_bad:

    raise RuntimeError(
        f"E1 extract_split unexpectedly "
        f"contains training operation: "
        f"{e1_bad}"
    )


# =====================================================================
# Frozen implementation hash
# =====================================================================

EXPECTED_E1_SHA = (
    "5a43185a0e07d29d3c2e84b8e00f227"
    "f9169ffb08f450ec7bbcff44927fe08ef"
)

actual_e1_sha = sha256_file(
    E1_SOURCE
)


if actual_e1_sha != EXPECTED_E1_SHA:

    raise RuntimeError(
        "E1 implementation changed after PT_03."
    )


builder_sha = sha256_file(
    BUILDER
)


# =====================================================================
# Save preexecution audit
# =====================================================================

audit = {

    "audit":
        "PT_04C_PREEXECUTION_AUDIT",

    "version":
        "V001",

    "status":
        "PASS",

    "builder_script": {
        "path":
            str(
                BUILDER.resolve()
            ),

        "sha256":
            builder_sha,
    },

    "builder_script_sha256":
        builder_sha,

    "e1_source": {
        "path":
            str(
                E1_SOURCE.resolve()
            ),

        "sha256":
            actual_e1_sha,
    },

    "protocol_hashes": {
        "final_protocol":
            lock_sha,

        "test_provenance_addendum":
            addendum_sha,

        "fixed_attacker_train_lock":
            attack_sha,
    },

    "builder_ast_training_calls":
        [],

    "e1_extract_split_uses_torch_no_grad":
        True,

    "e1_extract_split_shuffle":
        False,

    "e1_extract_split_training_operations":
        [],

    "test_model_inference_performed":
        False,

    "test_representations_computed":
        False,

    "test_predictions_computed":
        False,

    "test_metrics_computed":
        False,

    "model_retrained":
        False,

    "protocol_retuned":
        False,

    "authorized_next_action":
        (
            "Run PT_04C representation extraction "
            "for frozen seeds 42, 43, and 44 "
            "without changing the script."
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
print("PT_04C — STATIC PREEXECUTION AUDIT")
print("=" * 112)

print(
    "FINAL PROTOCOL LOCK          : PASS"
)

print(
    "TEST PROVENANCE ADDENDUM     : PASS"
)

print(
    "ATTACKER TRAIN LOCK          : PASS"
)

print(
    "BUILDER AST TRAINING CALLS   : 0"
)

print(
    "E1 SOURCE HASH               : PASS"
)

print(
    "E1 torch.no_grad()           : PASS"
)

print(
    "E1 shuffle=False             : PASS"
)

print(
    "E1 TRAINING OPERATIONS       : 0"
)

print(
    "BUILDER SHA256               :",
    builder_sha
)

print()

print(
    "TEST MODEL INFERENCE         : FALSE"
)

print(
    "TEST REPRESENTATIONS         : FALSE"
)

print(
    "TEST METRICS                 : FALSE"
)

print(
    "MODEL RETRAINED              : FALSE"
)

print(
    "PROTOCOL RETUNED             : FALSE"
)

print(
    "PT_04C PREEXEC STATUS        : PASS"
)

print("=" * 112)

print()
print("SAVED:", OUT)
