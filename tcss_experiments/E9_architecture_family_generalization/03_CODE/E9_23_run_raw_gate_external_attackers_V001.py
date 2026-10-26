#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import json
import shlex
import subprocess
import sys

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = (
    ROOT
    / "tai_experiments"
    / "E1_external_leakage"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_22_RAW_GATE_FIXED_PROBE_V001"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_23_RAW_GATE_EXTERNAL_ATTACKERS_V001"
)

WRAPPER = (
    E9
    / "03_CODE"
    / "E9_23A_target_rep_attacker_wrapper_V001.py"
)

LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_23_RAW_GATE_EXTERNAL_PROBE_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "75b786e051530b3ab7228a9ebe40f760"
    "3c00a5722c11d54bd8e25fc744ca0e57"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


# ======================================================================
# LOCKED CONFIGURATION
# ======================================================================

CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

MODEL_SEEDS = [
    42,
    43,
    44,
]

ATTACKERS = {

    "RIDGE":
        "RUN_E1_01_S42_RIDGE_V001",

    "LOGREG":
        "RUN_E1_02_S42_LOGREG_V001",

    "MLP2":
        "RUN_E1_03_S42_MLP2_V001",

    "MLP3":
        "RUN_E1_04_S42_MLP3_V001",

    "KNN5":
        "RUN_E1_05_S42_KNN5_V001",
}

ATTACKER_SEED = 42


RAW_HASHES = {

    "DISTILBERT_ENCODER_ONLY": {
        "train":
            (
                "ce05430920c2b9cf560964899ac38eaff"
                "2136a0f2e19acc27f545bfaff74c86a"
            ),
        "val":
            (
                "d07aefabb578e98c01265b617b8de601"
                "4bc720e3441d95fb51f68cf825235413"
            ),
    },

    "GPT2_DECODER_ONLY": {
        "train":
            (
                "7ecaf724a8675a33b8f0cb9f6c68fa84"
                "82be24ddec8c65033c41369d427a6b35"
            ),
        "val":
            (
                "be184618f85debf2b92039dd16d78baed"
                "09b4835cfb6f1bdaa35e927631cf31c"
            ),
    },

    "BART_ENCODER_SIDE": {
        "train":
            (
                "fac667acbe177ce4cc525c1d5f8533b24"
                "d116a4a1a3804a3c5d2fb40ce42cb1d"
            ),
        "val":
            (
                "8209d0031546ed348b2b9b7a19e80fb0"
                "9cdfbdd73780d477c1fbaa6a84a7d0e5"
            ),
    },
}


# ======================================================================
# UTILITIES
# ======================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def reference_command(
    attacker,
):

    p = (
        E1
        / "runs"
        / ATTACKERS[attacker]
        / "command.txt"
    )

    if not p.exists():

        raise FileNotFoundError(p)

    tokens = shlex.split(
        p.read_text().strip()
    )

    if not tokens:

        raise RuntimeError(
            f"Empty command: {p}"
        )

    return tokens, p


def replace_option(
    tokens,
    candidates,
    value,
):

    found = []

    for option in candidates:

        if option in tokens:

            i = tokens.index(option)

            if i + 1 >= len(tokens):

                raise RuntimeError(
                    f"No value after {option}"
                )

            tokens[i + 1] = str(
                value
            )

            found.append(option)

    if len(found) != 1:

        raise RuntimeError(
            f"Expected one of {candidates}; "
            f"found {found}"
        )


# ======================================================================
# CACHE AUDIT
# ======================================================================

def verify_common_cache(
    cache,
):

    required = {

        "train_indices.npy":
            (30000,),

        "val_indices.npy":
            (10000,),

        "train_persona_labels.npy":
            (30000,),

        "val_persona_labels.npy":
            (10000,),

        "train_content_labels.npy":
            (30000,),

        "val_content_labels.npy":
            (10000,),
    }

    for name, expected in required.items():

        p = cache / name

        if not p.exists():

            raise FileNotFoundError(p)

        arr = np.load(
            p,
            mmap_mode="r",
        )

        if tuple(
            arr.shape
        ) != expected:

            raise RuntimeError(
                f"{p}: "
                f"{arr.shape} != {expected}"
            )

    if (
        sha256_file(
            cache
            / "train_indices.npy"
        )
        != TRAIN_INDEX_SHA
    ):

        raise RuntimeError(
            "Fixed train-index SHA mismatch."
        )

    if (
        sha256_file(
            cache
            / "val_indices.npy"
        )
        != VAL_INDEX_SHA
    ):

        raise RuntimeError(
            "Fixed val-index SHA mismatch."
        )


def verify_representation(
    cache,
    representation,
):

    verify_common_cache(
        cache
    )

    if representation == "H_RAW":

        expected = (
            (30000, 768),
            (10000, 768),
        )

    elif representation == "ZC_GATE":

        expected = (
            (30000, 128),
            (10000, 128),
        )

    else:

        raise RuntimeError(
            representation
        )

    tr = (
        cache
        / f"{representation}_train.npy"
    )

    va = (
        cache
        / f"{representation}_val.npy"
    )

    for p in [tr, va]:

        if not p.exists():

            raise FileNotFoundError(p)

    tr_arr = np.load(
        tr,
        mmap_mode="r",
    )

    va_arr = np.load(
        va,
        mmap_mode="r",
    )

    if tuple(
        tr_arr.shape
    ) != expected[0]:

        raise RuntimeError(
            f"{tr}: unexpected shape "
            f"{tr_arr.shape}"
        )

    if tuple(
        va_arr.shape
    ) != expected[1]:

        raise RuntimeError(
            f"{va}: unexpected shape "
            f"{va_arr.shape}"
        )


def verify_raw_seed_identity():

    for condition in CONDITIONS:

        train_hashes = []
        val_hashes = []

        for seed in MODEL_SEEDS:

            cache = (
                CACHE_ROOT
                / condition
                / f"S{seed}"
            )

            verify_representation(
                cache,
                "H_RAW",
            )

            train_hashes.append(
                sha256_file(
                    cache
                    / "H_RAW_train.npy"
                )
            )

            val_hashes.append(
                sha256_file(
                    cache
                    / "H_RAW_val.npy"
                )
            )

        if len(
            set(train_hashes)
        ) != 1:

            raise RuntimeError(
                f"{condition}: "
                "H_RAW train differs across seeds."
            )

        if len(
            set(val_hashes)
        ) != 1:

            raise RuntimeError(
                f"{condition}: "
                "H_RAW val differs across seeds."
            )

        if (
            train_hashes[0]
            != RAW_HASHES[
                condition
            ]["train"]
        ):

            raise RuntimeError(
                f"{condition}: "
                "locked H_RAW train SHA mismatch."
            )

        if (
            val_hashes[0]
            != RAW_HASHES[
                condition
            ]["val"]
        ):

            raise RuntimeError(
                f"{condition}: "
                "locked H_RAW val SHA mismatch."
            )


# ======================================================================
# METRIC AUDIT
# ======================================================================

def validate_metrics(
    metrics_path,
    representation,
):

    if not metrics_path.exists():

        raise FileNotFoundError(
            metrics_path
        )

    with metrics_path.open(
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    matches = [
        row
        for row in rows
        if row.get(
            "representation"
        ) == representation
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{metrics_path}: expected one "
            f"{representation} row; "
            f"found {len(matches)}"
        )

    row = matches[0]

    if int(
        row["seed"]
    ) != 42:

        raise RuntimeError(
            "Attacker seed is not 42."
        )

    if int(
        row["train_samples"]
    ) != 30000:

        raise RuntimeError(
            "Unexpected train size."
        )

    if int(
        row["val_samples"]
    ) != 10000:

        raise RuntimeError(
            "Unexpected validation size."
        )

    expected_dim = (
        768
        if representation == "H_RAW"
        else 128
    )

    if int(
        row["dimension"]
    ) != expected_dim:

        raise RuntimeError(
            "Unexpected representation dimension."
        )


# ======================================================================
# COMMAND BUILDING
# ======================================================================

def build_command(
    attacker,
    representation,
    cache,
    run_dir,
):

    original_cmd, ref_path = (
        reference_command(
            attacker
        )
    )

    cmd = list(
        original_cmd
    )

    # Fixed attacker RNG.
    if "--seed" in cmd:

        i = cmd.index(
            "--seed"
        )

        if i + 1 >= len(cmd):

            raise RuntimeError(
                "Reference --seed has no value."
            )

        cmd[i + 1] = str(
            ATTACKER_SEED
        )

    replace_option(
        cmd,
        [
            "--cache-dir",
            "--cache_dir",
        ],
        cache,
    )

    replace_option(
        cmd,
        [
            "--run-dir",
            "--run_dir",
            "--output-dir",
            "--output_dir",
        ],
        run_dir,
    )

    script_positions = [
        i
        for i, token in enumerate(cmd)
        if token.endswith(".py")
    ]

    if len(
        script_positions
    ) != 1:

        raise RuntimeError(
            "Could not uniquely locate "
            "attacker script."
        )

    script_i = (
        script_positions[0]
    )

    attacker_script = Path(
        cmd[script_i]
    )

    if not attacker_script.exists():

        raise FileNotFoundError(
            attacker_script
        )

    attacker_args = (
        cmd[
            script_i + 1:
        ]
    )

    wrapped = [

        sys.executable,

        str(WRAPPER),

        "--attacker-script",
        str(attacker_script),

        "--target-representation",
        representation,

        *attacker_args,
    ]

    return (
        wrapped,
        attacker_script,
        ref_path,
        original_cmd,
    )


# ======================================================================
# RUN ONE
# ======================================================================

def run_one(
    representation,
    condition,
    model_seed,
    attacker,
):

    cache = (
        CACHE_ROOT
        / condition
        / f"S{model_seed}"
    )

    verify_representation(
        cache,
        representation,
    )

    run_dir = (
        RUN_ROOT
        / representation
        / condition
        / f"S{model_seed}"
        / attacker
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = (
        run_dir
        / "metrics.csv"
    )

    # Resume valid completed run.
    if metrics.exists():

        try:

            validate_metrics(
                metrics,
                representation,
            )

            return {
                "representation":
                    representation,
                "condition":
                    condition,
                "model_seed":
                    model_seed,
                "attacker":
                    attacker,
                "status":
                    "DONE_REUSED",
                "run_dir":
                    str(run_dir),
            }

        except Exception:

            pass

    (
        cmd,
        attacker_script,
        ref_path,
        original_cmd,
    ) = build_command(
        attacker,
        representation,
        cache,
        run_dir,
    )

    (
        run_dir
        / "command.txt"
    ).write_text(
        shlex.join(cmd)
        + "\n"
    )

    provenance = {

        "experiment":
            "E9",

        "subexperiment":
            "E9_23_RAW_GATE_EXTERNAL_PROBES",

        "version":
            "V001",

        "representation":
            representation,

        "condition":
            condition,

        "model_seed":
            model_seed,

        "attacker":
            attacker,

        "attacker_seed":
            42,

        "cache_dir":
            str(cache),

        "original_attacker_script":
            str(attacker_script),

        "original_attacker_script_sha256":
            sha256_file(
                attacker_script
            ),

        "original_reference_command":
            shlex.join(
                original_cmd
            ),

        "reference_command_path":
            str(ref_path),

        "reference_command_sha256":
            sha256_file(
                ref_path
            ),

        "wrapper":
            str(WRAPPER),

        "wrapper_sha256":
            sha256_file(
                WRAPPER
            ),

        "representation_scope_adapter_only":
            True,

        "attacker_algorithm_changed":
            False,

        "attacker_hyperparameters_changed":
            False,

        "attacker_rng_seed":
            42,

        "probe_train_size":
            30000,

        "probe_val_size":
            10000,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,
    }

    (
        run_dir
        / "E9_23_provenance.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n"
    )

    print(
        f"RUN  | "
        f"{representation:7s} | "
        f"{condition:28s} | "
        f"S{model_seed} | "
        f"{attacker}"
    )

    with (
        run_dir
        / "run.log"
    ).open("w") as log:

        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    if result.returncode != 0:

        return {
            "representation":
                representation,
            "condition":
                condition,
            "model_seed":
                model_seed,
            "attacker":
                attacker,
            "status":
                "FAILED",
            "returncode":
                result.returncode,
            "run_dir":
                str(run_dir),
        }

    validate_metrics(
        metrics,
        representation,
    )

    return {
        "representation":
            representation,
        "condition":
            condition,
        "model_seed":
            model_seed,
        "attacker":
            attacker,
        "status":
            "DONE",
        "returncode":
            0,
        "run_dir":
            str(run_dir),
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 145)
    print(
        "E9_23 — RAW + GATE FIXED EXTERNAL ATTACKERS"
    )
    print("=" * 145)

    if not LOCK.exists():

        raise FileNotFoundError(
            LOCK
        )

    actual_lock_sha = (
        sha256_file(
            LOCK
        )
    )

    if (
        actual_lock_sha
        != EXPECTED_LOCK_SHA
    ):

        raise RuntimeError(
            "E9_23 protocol lock SHA mismatch."
        )

    if not WRAPPER.exists():

        raise FileNotFoundError(
            WRAPPER
        )

    # Critical prerequisite:
    # H_RAW must truly be seed invariant.
    verify_raw_seed_identity()

    print(
        "H_RAW seed identity : PASS"
    )
    print(
        "H_RAW jobs          : "
        "3 architectures x 5 = 15"
    )
    print(
        "ZC_GATE jobs         : "
        "3 architectures x 3 seeds x 5 = 45"
    )
    print(
        "TOTAL NEW JOBS       : 60"
    )
    print(
        "Attacker seed        : 42 FIXED"
    )
    print(
        "Probe train          : 30000 FIXED"
    )
    print(
        "Probe val            : 10000 FIXED"
    )
    print(
        "Retuning             : FALSE"
    )
    print(
        "Legacy test          : FALSE"
    )
    print("=" * 145)

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    statuses = []

    # ==============================================================
    # H_RAW
    #
    # Only S42 is executed because raw H is byte-identical
    # across S42/S43/S44 within each architecture.
    # ==============================================================

    print()
    print("#" * 145)
    print("H_RAW — SEED-INVARIANT BASELINE")
    print("#" * 145)

    for condition in CONDITIONS:

        for attacker in ATTACKERS:

            result = run_one(
                "H_RAW",
                condition,
                42,
                attacker,
            )

            statuses.append(result)

            print(
                f"{result['status']:11s} | "
                f"H_RAW   | "
                f"{condition:28s} | "
                f"S42 | "
                f"{attacker}"
            )

            if (
                result["status"]
                == "FAILED"
            ):

                print(
                    "FAILED RUN LOG:"
                )

                print(
                    Path(
                        result["run_dir"]
                    )
                    / "run.log"
                )

                raise RuntimeError(
                    f"H_RAW attacker failed: "
                    f"{condition} {attacker}"
                )

    # ==============================================================
    # ZC_GATE — all 9 model instances
    # ==============================================================

    print()
    print("#" * 145)
    print("ZC_GATE — ALL MODEL SEEDS")
    print("#" * 145)

    for condition in CONDITIONS:

        for seed in MODEL_SEEDS:

            for attacker in ATTACKERS:

                result = run_one(
                    "ZC_GATE",
                    condition,
                    seed,
                    attacker,
                )

                statuses.append(result)

                print(
                    f"{result['status']:11s} | "
                    f"ZC_GATE | "
                    f"{condition:28s} | "
                    f"S{seed} | "
                    f"{attacker}"
                )

                (
                    RUN_ROOT
                    / "run_status.json"
                ).write_text(
                    json.dumps(
                        statuses,
                        indent=2,
                    )
                    + "\n"
                )

                if (
                    result["status"]
                    == "FAILED"
                ):

                    print(
                        "FAILED RUN LOG:"
                    )

                    print(
                        Path(
                            result["run_dir"]
                        )
                        / "run.log"
                    )

                    raise RuntimeError(
                        f"ZC_GATE attacker failed: "
                        f"{condition} "
                        f"S{seed} "
                        f"{attacker}"
                    )

    okay = (
        len(statuses) == 60
        and all(
            row["status"]
            in {
                "DONE",
                "DONE_REUSED",
            }
            for row in statuses
        )
    )

    print()
    print("=" * 145)
    print(
        "E9_23 FINAL AUDIT"
    )
    print("=" * 145)

    for condition in CONDITIONS:

        raw_rows = [
            row
            for row in statuses
            if (
                row["representation"]
                == "H_RAW"
                and
                row["condition"]
                == condition
            )
        ]

        print(
            f"{condition:28s} "
            f"H_RAW | "
            f"{'PASS' if len(raw_rows) == 5 else 'FAIL'} "
            f"| attackers={len(raw_rows)}/5 "
            f"| evaluated once (seed invariant)"
        )

        for seed in MODEL_SEEDS:

            gate_rows = [
                row
                for row in statuses
                if (
                    row["representation"]
                    == "ZC_GATE"
                    and
                    row["condition"]
                    == condition
                    and
                    row["model_seed"]
                    == seed
                )
            ]

            print(
                f"{condition:28s} "
                f"ZC_GATE S{seed} | "
                f"{'PASS' if len(gate_rows) == 5 else 'FAIL'} "
                f"| attackers={len(gate_rows)}/5"
            )

    print("=" * 145)

    print(
        "FINAL:",
        (
            "ALL 60 RAW/GATE EXTERNAL "
            "ATTACKER RUNS PASS"
        )
        if okay
        else "FAILED"
    )

    print(
        "H_RAW CROSS-SEED DUPLICATE "
        "EVALUATIONS SKIPPED: TRUE"
    )

    print(
        "ATTACKER RNG SEED: 42 FIXED"
    )

    print(
        "ATTACKER HYPERPARAMETER RETUNING: FALSE"
    )

    print(
        "ARCHITECTURE-SPECIFIC RETUNING: FALSE"
    )

    print(
        "MODEL-SEED-SPECIFIC RETUNING: FALSE"
    )

    print(
        "VALIDATION USED FOR MODEL SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 145)


if __name__ == "__main__":
    main()
