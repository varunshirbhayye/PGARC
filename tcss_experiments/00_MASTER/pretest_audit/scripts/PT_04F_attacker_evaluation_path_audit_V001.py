#!/usr/bin/env python3

from pathlib import Path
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
    / "PT_04F_ATTACKER_EVALUATION_PATH_AUDIT_V001.json"
)


ATTACKERS = {
    "RIDGE":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_01_ridge_attack.py",

    "LOGREG":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_02_logreg_attack.py",

    "MLP2":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_03_mlp2_attack.py",

    "MLP3":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_04_mlp3_attack.py",

    "KNN5":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_05_knn_attack.py",
}


def sha256_file(path, block=16 * 1024 * 1024):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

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


# ============================================================
# Verify immutable provenance chain
# ============================================================

FINAL_LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

FINAL_LOCK_SHA = (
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


protocol_hashes = {
    "final_protocol":
        verify_digest(
            FINAL_LOCK,
            FINAL_LOCK_SHA,
        ),

    "test_provenance":
        verify_digest(
            TEST_ADDENDUM,
            TEST_ADDENDUM_SHA,
        ),

    "attacker_train":
        verify_digest(
            TRAIN_LOCK,
            TRAIN_LOCK_SHA,
        ),

    "test_representations":
        verify_digest(
            TEST_REP_LOCK,
            TEST_REP_LOCK_SHA,
        ),
}


# ============================================================
# Verify attacker hashes against original final lock
# ============================================================

lock = json.loads(
    FINAL_LOCK.read_text()
)

locked_attackers = {
    str(
        Path(x["path"]).resolve()
    ):
        x["sha256"]

    for x in lock[
        "frozen_external_attackers"
    ]
}


records = {}


print()
print("=" * 118)
print("PT_04F — ATTACKER EVALUATION-PATH AUDIT")
print("=" * 118)

print("FINAL PROTOCOL LOCK        : PASS")
print("TEST PROVENANCE ADDENDUM   : PASS")
print("ATTACKER TRAIN LOCK        : PASS")
print("TEST REPRESENTATION LOCK   : PASS")


for idx, (
    attacker_name,
    path,
) in enumerate(
    ATTACKERS.items(),
    start=1,
):

    resolved = str(
        path.resolve()
    )

    actual_hash = sha256_file(
        path
    )

    expected_hash = locked_attackers.get(
        resolved
    )

    if expected_hash is None:

        raise RuntimeError(
            f"{attacker_name}: absent from frozen lock"
        )

    if actual_hash != expected_hash:

        raise RuntimeError(
            f"{attacker_name}: SHA256 mismatch"
        )


    module = import_file(
        f"pt04f_{idx}",
        path,
    )


    if not hasattr(
        module,
        "evaluate_target",
    ):
        raise RuntimeError(
            f"{attacker_name}: "
            f"evaluate_target missing"
        )


    evaluate_source = inspect.getsource(
        module.evaluate_target
    )


    record = {
        "path":
            resolved,

        "sha256":
            actual_hash,

        "evaluate_target_signature":
            str(
                inspect.signature(
                    module.evaluate_target
                )
            ),

        "evaluate_target_source":
            evaluate_source,
    }


    if attacker_name in {
        "MLP2",
        "MLP3",
    }:

        required = [
            "refit_and_evaluate",
            "make_internal_split",
        ]

        for symbol in required:

            if not hasattr(
                module,
                symbol,
            ):

                print(
                    f"WARNING: {attacker_name} "
                    f"does not export {symbol}"
                )

        for symbol in [
            "make_internal_split",
            "select_epochs",
            "refit_and_evaluate",
            "evaluate_model",
        ]:

            if hasattr(
                module,
                symbol,
            ):

                obj = getattr(
                    module,
                    symbol,
                )

                if inspect.isfunction(
                    obj
                ):

                    record[
                        f"{symbol}_signature"
                    ] = str(
                        inspect.signature(
                            obj
                        )
                    )

                    record[
                        f"{symbol}_source"
                    ] = inspect.getsource(
                        obj
                    )


    records[
        attacker_name
    ] = record


    print()
    print("-" * 118)
    print(attacker_name)
    print("-" * 118)

    print(
        "SHA256 :",
        actual_hash
    )

    print()
    print("evaluate_target SIGNATURE:")
    print(
        record[
            "evaluate_target_signature"
        ]
    )

    print()
    print("evaluate_target SOURCE:")
    print(
        evaluate_source
    )


    if attacker_name in {
        "MLP2",
        "MLP3",
    }:

        for symbol in [
            "make_internal_split",
            "select_epochs",
            "refit_and_evaluate",
            "evaluate_model",
        ]:

            key = (
                f"{symbol}_source"
            )

            if key in record:

                print()
                print(
                    f"{symbol} SIGNATURE:"
                )

                print(
                    record[
                        f"{symbol}_signature"
                    ]
                )

                print()
                print(
                    f"{symbol} SOURCE:"
                )

                print(
                    record[
                        key
                    ]
                )


# ============================================================
# Save
# ============================================================

audit = {

    "audit":
        "PT_04F_ATTACKER_EVALUATION_PATH_AUDIT",

    "version":
        "V001",

    "status":
        "PASS",

    "protocol_hashes":
        protocol_hashes,

    "attackers":
        records,

    "purpose":
        (
            "Determine whether legacy-test arrays "
            "can be passed directly to frozen attacker "
            "callables without test-driven model selection."
        ),

    "attacker_fitting_performed":
        False,

    "test_predictions_computed":
        False,

    "test_metrics_computed":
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
print("ATTACKER HASHES            : PASS")
print("ATTACKER FITTING           : FALSE")
print("TEST PREDICTIONS           : FALSE")
print("TEST METRICS               : FALSE")
print("MODEL RETRAINED            : FALSE")
print("PROTOCOL RETUNED           : FALSE")
print("PT_04F STATUS              : PASS")
print("=" * 118)

print()
print("SAVED:", OUT)
