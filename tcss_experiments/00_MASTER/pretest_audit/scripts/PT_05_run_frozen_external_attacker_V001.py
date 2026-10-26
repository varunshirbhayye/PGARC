#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"
FINAL = MASTER / "final_test"

SCRIPT_PATH = Path(__file__).resolve()

RUN_ROOT = (
    FINAL
    / "runs"
    / "PT_05_V001"
)

RUN_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# =====================================================================
# Frozen operational constants
# =====================================================================

REPRESENTATION = "ZC_FINAL_ADVV2"

ATTACKER_SEED = 42

MODEL_SEEDS = [
    42,
    43,
    44,
]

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


# =====================================================================
# Frozen provenance
# =====================================================================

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

PT04F = (
    PT
    / "summary"
    / "PT_04F_ATTACKER_EVALUATION_PATH_AUDIT_V001.json"
)

PREEXEC = (
    PT
    / "summary"
    / "PT_05_PREEXECUTION_AUDIT_V001.json"
)


# =====================================================================
# Helpers
# =====================================================================

def sha256_file(
    path,
    block=16 * 1024 * 1024,
):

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
            f"SHA256 verification failed: "
            f"{json_path}"
        )

    return actual


def import_file(
    name,
    path,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


def load_locked_array(
    record,
):

    path = Path(
        record["path"]
    )

    if sha256_file(
        path
    ) != record["sha256"]:

        raise RuntimeError(
            f"Array SHA256 mismatch: {path}"
        )

    return np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )


# =====================================================================
# Arguments
# =====================================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model-seed",
    type=int,
    required=True,
    choices=MODEL_SEEDS,
)

parser.add_argument(
    "--attacker",
    required=True,
    choices=list(
        ATTACKERS.keys()
    ),
)

args = parser.parse_args()

MODEL_SEED = int(
    args.model_seed
)

ATTACKER = str(
    args.attacker
).upper()


# =====================================================================
# Require frozen preexecution audit
# =====================================================================

if not PREEXEC.exists():

    raise RuntimeError(
        "PT_05 preexecution audit is missing. "
        "Attacker fitting is not authorized."
    )


preexec = json.loads(
    PREEXEC.read_text()
)


if (
    preexec.get("status")
    != "PASS"
):

    raise RuntimeError(
        "PT_05 preexecution audit "
        "did not PASS."
    )


runner_sha = sha256_file(
    SCRIPT_PATH
)


if (
    runner_sha
    != preexec[
        "runner_script_sha256"
    ]
):

    raise RuntimeError(
        "PT_05 runner changed after "
        "preexecution audit."
    )


# =====================================================================
# Verify immutable protocol chain
# =====================================================================

final_lock_sha = verify_digest(
    FINAL_LOCK,
    FINAL_LOCK_SHA,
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


final_lock = json.loads(
    FINAL_LOCK.read_text()
)

train_lock = json.loads(
    TRAIN_LOCK.read_text()
)

test_rep_lock = json.loads(
    TEST_REP_LOCK.read_text()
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


if (
    train_lock.get("status")
    != "FROZEN"
):

    raise RuntimeError(
        "PT_04B train lock is not FROZEN."
    )


if (
    test_rep_lock.get("status")
    != "FROZEN"
):

    raise RuntimeError(
        "PT_04D test-representation "
        "lock is not FROZEN."
    )


# =====================================================================
# Verify frozen attacker implementation
# =====================================================================

attacker_path = ATTACKERS[
    ATTACKER
].resolve()


locked_attackers = {
    Path(
        x["path"]
    ).resolve():
        x["sha256"]

    for x in final_lock[
        "frozen_external_attackers"
    ]
}


if (
    attacker_path
    not in locked_attackers
):

    raise RuntimeError(
        "Attacker absent from final protocol."
    )


attacker_sha = sha256_file(
    attacker_path
)


if (
    attacker_sha
    != locked_attackers[
        attacker_path
    ]
):

    raise RuntimeError(
        "Frozen attacker SHA256 mismatch."
    )


# =====================================================================
# Resolve frozen train arrays from PT_04B
# =====================================================================

train_record = (
    train_lock[
        "artifact_records"
    ][
        str(MODEL_SEED)
    ]
)


X_train_record = (
    train_record[
        "zc_final_advv2_train"
    ]
)

y_persona_train_record = (
    train_record[
        "train_persona_labels"
    ]
)

y_content_train_record = (
    train_record[
        "train_content_labels"
    ]
)


X_train = load_locked_array(
    X_train_record
)

y_persona_train = load_locked_array(
    y_persona_train_record
)

y_content_train = load_locked_array(
    y_content_train_record
)


if X_train.shape != (
    30000,
    128,
):
    raise RuntimeError(
        f"Bad train ZC shape: "
        f"{X_train.shape}"
    )


if y_persona_train.shape != (
    30000,
):
    raise RuntimeError(
        "Bad train persona-label shape."
    )


if y_content_train.shape != (
    30000,
):
    raise RuntimeError(
        "Bad train content-label shape."
    )


# =====================================================================
# Resolve frozen legacy-test arrays from PT_04D
# =====================================================================

test_record = (
    test_rep_lock[
        "seed_records"
    ][
        str(MODEL_SEED)
    ][
        "arrays"
    ]
)


X_test_record = (
    test_record[
        "ZC_FINAL_ADVV2_test.npy"
    ]
)

y_persona_test_record = (
    test_record[
        "test_persona_labels.npy"
    ]
)

y_content_test_record = (
    test_record[
        "test_content_labels.npy"
    ]
)


X_test = load_locked_array(
    X_test_record
)

y_persona_test = load_locked_array(
    y_persona_test_record
)

y_content_test = load_locked_array(
    y_content_test_record
)


if X_test.shape != (
    14633,
    128,
):
    raise RuntimeError(
        f"Bad test ZC shape: "
        f"{X_test.shape}"
    )


if y_persona_test.shape != (
    14633,
):
    raise RuntimeError(
        "Bad test persona-label shape."
    )


if y_content_test.shape != (
    14633,
):
    raise RuntimeError(
        "Bad test content-label shape."
    )


# =====================================================================
# Never overwrite a completed run
# =====================================================================

RUN_DIR = (
    RUN_ROOT
    / (
        f"RUN_PT_05_MODEL_S"
        f"{MODEL_SEED}_ATTACKER_"
        f"{ATTACKER}_V001"
    )
)


if RUN_DIR.exists():

    raise RuntimeError(
        f"Run already exists: {RUN_DIR}"
    )


RUN_DIR.mkdir(
    parents=True,
    exist_ok=False,
)


# =====================================================================
# Import exact frozen attacker
# =====================================================================

module = import_file(
    (
        f"pt05_"
        f"{ATTACKER.lower()}_"
        f"s{MODEL_SEED}"
    ),
    attacker_path,
)


if not hasattr(
    module,
    "evaluate_target",
):

    raise RuntimeError(
        "Frozen attacker lacks "
        "evaluate_target()."
    )


# =====================================================================
# Evaluate BOTH frozen targets
# =====================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print()
print("=" * 112)
print(
    f"PT_05 — MODEL S{MODEL_SEED} "
    f"— ATTACKER {ATTACKER}"
)
print("=" * 112)

print(
    "REPRESENTATION             :",
    REPRESENTATION
)

print(
    "ATTACKER SEED              :",
    ATTACKER_SEED
)

print(
    "TRAIN EXAMPLES             :",
    len(X_train)
)

print(
    "LEGACY TEST EXAMPLES       :",
    len(X_test)
)

print(
    "TEST SUBSAMPLING           : FALSE"
)

print(
    "DEVICE                     :",
    device
)

print("=" * 112)
print()


results = {}

history_rows = []


for target_name, (
    y_train,
    y_test,
    num_classes,
) in {

    "persona": (
        y_persona_train,
        y_persona_test,
        200,
    ),

    "content": (
        y_content_train,
        y_content_test,
        50,
    ),

}.items():

    print()
    print(
        f"TARGET: {target_name}"
    )


    if ATTACKER in {
        "RIDGE",
        "LOGREG",
        "KNN5",
    }:

        result = (
            module.evaluate_target(
                X_train,
                X_test,
                y_train,
                y_test,
                target_name,
            )
        )


    elif ATTACKER in {
        "MLP2",
        "MLP3",
    }:

        (
            result,
            target_history,
        ) = module.evaluate_target(
            representation=
                REPRESENTATION,

            target_name=
                target_name,

            X_train=
                X_train,

            X_val=
                X_test,

            y_train=
                y_train,

            y_val=
                y_test,

            num_classes=
                num_classes,

            seed=
                ATTACKER_SEED,

            device=
                device,
        )


        history_rows.extend(
            target_history
        )


    else:

        raise RuntimeError(
            f"Unsupported attacker: "
            f"{ATTACKER}"
        )


    results.update(
        result
    )


# =====================================================================
# Save run metrics
# =====================================================================

metrics = {

    "model_seed":
        MODEL_SEED,

    "attacker":
        ATTACKER,

    "attacker_seed":
        ATTACKER_SEED,

    "representation":
        REPRESENTATION,

    "train_examples":
        30000,

    "test_examples":
        14633,

    "test_subsampling":
        False,

    **results,
}


metrics_json = (
    RUN_DIR
    / "metrics.json"
)

metrics_json.write_text(
    json.dumps(
        metrics,
        indent=2
    ) + "\n"
)


pd.DataFrame(
    [metrics]
).to_csv(
    RUN_DIR
    / "metrics.csv",
    index=False,
)


if history_rows:

    pd.DataFrame(
        history_rows
    ).to_csv(
        RUN_DIR
        / "training_history.csv",
        index=False,
    )


# =====================================================================
# Provenance
# =====================================================================

provenance = {

    "artifact":
        "PT_05_FROZEN_EXTERNAL_ATTACKER_RUN",

    "version":
        "V001",

    "status":
        "PASS",

    "model_seed":
        MODEL_SEED,

    "attacker":
        ATTACKER,

    "attacker_seed":
        ATTACKER_SEED,

    "representation":
        REPRESENTATION,

    "runner_script": {
        "path":
            str(
                SCRIPT_PATH
            ),

        "sha256":
            runner_sha,
    },

    "attacker_script": {
        "path":
            str(
                attacker_path
            ),

        "sha256":
            attacker_sha,
    },

    "protocol_hashes": {
        "final_protocol":
            final_lock_sha,

        "test_provenance":
            test_addendum_sha,

        "fixed_attacker_train":
            train_lock_sha,

        "legacy_test_representations":
            test_rep_lock_sha,
    },

    "train_arrays": {
        "zc":
            X_train_record,

        "persona_labels":
            y_persona_train_record,

        "content_labels":
            y_content_train_record,
    },

    "test_arrays": {
        "zc":
            X_test_record,

        "persona_labels":
            y_persona_test_record,

        "content_labels":
            y_content_test_record,
    },

    "mlp_epoch_selection_source":
        (
            "internal split of frozen "
            "30k attacker-training data only"
            if ATTACKER in {
                "MLP2",
                "MLP3",
            }
            else None
        ),

    "legacy_test_used_for":
        "final attacker evaluation only",

    "legacy_test_used_for_attacker_tuning":
        False,

    "legacy_test_used_for_epoch_selection":
        False,

    "legacy_test_used_for_model_selection":
        False,

    "model_retrained":
        False,

    "adv_v2_parameters_updated":
        False,

    "protocol_retuned":
        False,
}


(
    RUN_DIR
    / "provenance.json"
).write_text(
    json.dumps(
        provenance,
        indent=2
    ) + "\n"
)


(
    RUN_DIR
    / "status.json"
).write_text(
    json.dumps(
        {
            "status":
                "PASS",

            "model_seed":
                MODEL_SEED,

            "attacker":
                ATTACKER,

            "persona_accuracy":
                results[
                    "persona_accuracy"
                ],

            "content_accuracy":
                results[
                    "content_accuracy"
                ],
        },
        indent=2
    ) + "\n"
)


print()
print("=" * 112)

print(
    "PERSONA ACCURACY           :",
    results[
        "persona_accuracy"
    ]
)

print(
    "CONTENT ACCURACY           :",
    results[
        "content_accuracy"
    ]
)

if (
    "persona_selected_epochs"
    in results
):

    print(
        "PERSONA SELECTED EPOCHS    :",
        results[
            "persona_selected_epochs"
        ]
    )

if (
    "content_selected_epochs"
    in results
):

    print(
        "CONTENT SELECTED EPOCHS    :",
        results[
            "content_selected_epochs"
        ]
    )

print()

print(
    "TEST USED FOR TUNING       : FALSE"
)

print(
    "TEST USED FOR SELECTION    : FALSE"
)

print(
    "ADV-V2 PARAMETERS UPDATED  : FALSE"
)

print(
    "PROTOCOL RETUNED           : FALSE"
)

print(
    "PT_05 RUN STATUS           : PASS"
)

print("=" * 112)

print()
print(
    "RUN DIR:",
    RUN_DIR
)
