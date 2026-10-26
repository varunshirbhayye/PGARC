#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import importlib.util
import inspect
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

OUT = (
    PT
    / "summary"
    / "PT_04E_ATTACKER_CALLABLE_INTERFACE_AUDIT_V001.json"
)


# ============================================================
# Helpers
# ============================================================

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
            f"SHA256 failure: {json_path}"
        )

    return actual


def import_file(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


def source_line(obj):

    try:
        return int(
            inspect.getsourcelines(obj)[1]
        )
    except Exception:
        return None


# ============================================================
# Verify immutable protocol chain
# ============================================================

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

TEST_ADDENDUM = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

TEST_ADDENDUM_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.sha256"
)

TRAIN_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json"
)

TRAIN_LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256"
)

TEST_REP_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.json"
)

TEST_REP_LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.sha256"
)


final_lock_sha = verify_digest(
    FINAL_LOCK,
    FINAL_SHA,
)

test_addendum_sha = verify_digest(
    TEST_ADDENDUM,
    TEST_ADDENDUM_SHA,
)

train_lock_sha = verify_digest(
    TRAIN_LOCK,
    TRAIN_LOCK_SHA,
)

test_rep_lock_sha = verify_digest(
    TEST_REP_LOCK,
    TEST_REP_LOCK_SHA,
)


lock = json.loads(
    FINAL_LOCK.read_text()
)


# ============================================================
# Frozen attacker records
# ============================================================

frozen = (
    lock[
        "frozen_external_attackers"
    ]
)


audit_records = {}


print()
print("=" * 118)
print("PT_04E — FROZEN ATTACKER CALLABLE INTERFACE AUDIT")
print("=" * 118)

print(
    "FINAL PROTOCOL LOCK        : PASS"
)

print(
    "TEST PROVENANCE ADDENDUM   : PASS"
)

print(
    "ATTACKER TRAIN LOCK        : PASS"
)

print(
    "TEST REPRESENTATION LOCK   : PASS"
)


for i, item in enumerate(
    frozen,
    start=1,
):

    path = Path(
        item[
            "path"
        ]
    )

    expected_hash = item[
        "sha256"
    ]

    actual_hash = sha256_file(
        path
    )

    if actual_hash != expected_hash:

        raise RuntimeError(
            f"Attacker SHA mismatch: {path}"
        )


    role = str(
        item.get(
            "role",
            path.stem,
        )
    )

    name = (
        role.split(":")[-1]
        .strip()
        .upper()
    )


    module = import_file(
        f"pt04e_attacker_{i}",
        path,
    )


    functions = []

    classes = []


    for symbol_name, obj in (
        vars(module).items()
    ):

        if (
            inspect.isfunction(obj)
            and
            getattr(
                obj,
                "__module__",
                None
            )
            == module.__name__
        ):

            try:
                signature = str(
                    inspect.signature(
                        obj
                    )
                )
            except Exception:
                signature = None

            functions.append(
                {
                    "name":
                        symbol_name,

                    "signature":
                        signature,

                    "source_line":
                        source_line(obj),
                }
            )


        if (
            inspect.isclass(obj)
            and
            getattr(
                obj,
                "__module__",
                None
            )
            == module.__name__
        ):

            try:
                signature = str(
                    inspect.signature(
                        obj
                    )
                )
            except Exception:
                signature = None

            classes.append(
                {
                    "name":
                        symbol_name,

                    "signature":
                        signature,

                    "source_line":
                        source_line(obj),
                }
            )


    # --------------------------------------------------------
    # Capture useful immutable module constants
    # --------------------------------------------------------

    constants = {}

    interesting_constant_names = [
        "REPRESENTATIONS",
        "REPRESENTATION_NAMES",
        "REP_NAMES",
        "PRIMARY_REPRESENTATIONS",
        "REPS",
        "DEVICE",
        "BATCH_SIZE",
        "MAX_EPOCHS",
        "MAX_ITER",
        "PATIENCE",
        "LEARNING_RATE",
        "LR",
        "WEIGHT_DECAY",
        "K",
        "N_NEIGHBORS",
    ]


    for constant_name in (
        interesting_constant_names
    ):

        if not hasattr(
            module,
            constant_name
        ):
            continue

        value = getattr(
            module,
            constant_name
        )

        if isinstance(
            value,
            (
                str,
                int,
                float,
                bool,
                list,
                tuple,
                dict,
                type(None),
            ),
        ):
            constants[
                constant_name
            ] = value


    # --------------------------------------------------------
    # Static string-literal audit
    # --------------------------------------------------------

    source = path.read_text()

    tree = ast.parse(
        source,
        filename=str(path),
    )

    string_literals = sorted(
        {
            node.value
            for node in ast.walk(tree)
            if (
                isinstance(
                    node,
                    ast.Constant,
                )
                and
                isinstance(
                    node.value,
                    str,
                )
            )
        }
    )


    relevant_strings = [
        x
        for x in string_literals
        if (
            "train" in x.lower()
            or
            "val" in x.lower()
            or
            "representation" in x.lower()
            or
            "metric" in x.lower()
            or
            "persona" in x.lower()
            or
            "content" in x.lower()
            or
            "zc_final" in x.lower()
        )
    ]


    # --------------------------------------------------------
    # Candidate callable functions for PT_05
    # --------------------------------------------------------

    candidate_functions = [
        x
        for x in functions
        if any(
            token in x[
                "name"
            ].lower()
            for token in [
                "evalu",
                "attack",
                "train",
                "target",
                "run",
                "fit",
            ]
        )
    ]


    audit_records[
        name
    ] = {
        "role":
            role,

        "path":
            str(
                path.resolve()
            ),

        "sha256":
            actual_hash,

        "functions":
            functions,

        "candidate_functions":
            candidate_functions,

        "classes":
            classes,

        "constants":
            constants,

        "relevant_string_literals":
            relevant_strings,
    }


    print()
    print("-" * 118)
    print(name)
    print("-" * 118)

    print(
        "PATH   :",
        path
    )

    print(
        "SHA256 :",
        actual_hash
    )


    print()
    print("MODULE CONSTANTS")

    if constants:

        for key, value in (
            constants.items()
        ):

            print(
                f"  {key:28s} = {value}"
            )

    else:

        print(
            "  <none from requested names>"
        )


    print()
    print("CANDIDATE CALLABLE FUNCTIONS")

    if candidate_functions:

        for f in sorted(
            candidate_functions,
            key=lambda x: (
                x[
                    "source_line"
                ]
                if x[
                    "source_line"
                ]
                is not None
                else 10**9
            ),
        ):

            print(
                f"  line="
                f"{str(f['source_line']):>5s}  "
                f"{f['name']}"
                f"{f['signature']}"
            )

    else:

        print(
            "  <none>"
        )


    print()
    print("CLASSES")

    if classes:

        for c in sorted(
            classes,
            key=lambda x: (
                x[
                    "source_line"
                ]
                if x[
                    "source_line"
                ]
                is not None
                else 10**9
            ),
        ):

            print(
                f"  line="
                f"{str(c['source_line']):>5s}  "
                f"{c['name']}"
                f"{c['signature']}"
            )

    else:

        print(
            "  <none>"
        )


# ============================================================
# Save
# ============================================================

audit = {

    "audit":
        "PT_04E_ATTACKER_CALLABLE_INTERFACE_AUDIT",

    "version":
        "V001",

    "status":
        "PASS",

    "protocol_hashes": {
        "final_protocol":
            final_lock_sha,

        "test_provenance_addendum":
            test_addendum_sha,

        "fixed_attacker_train_lock":
            train_lock_sha,

        "legacy_test_representation_lock":
            test_rep_lock_sha,
    },

    "attackers":
        audit_records,

    "attacker_training_performed":
        False,

    "test_attacker_evaluation_performed":
        False,

    "new_test_predictions_computed":
        False,

    "new_test_metrics_computed":
        False,

    "model_retrained":
        False,

    "protocol_retuned":
        False,
}


OUT.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


print()
print("=" * 118)

print(
    "ATTACKER HASHES            : PASS"
)

print(
    "ATTACKER FITTING           : FALSE"
)

print(
    "NEW TEST PREDICTIONS       : FALSE"
)

print(
    "NEW TEST METRICS           : FALSE"
)

print(
    "MODEL RETRAINED            : FALSE"
)

print(
    "PROTOCOL RETUNED           : FALSE"
)

print(
    "PT_04E STATUS              : PASS"
)

print("=" * 118)

print()
print(
    "SAVED:",
    OUT
)
