#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import json
import shlex
import subprocess
import sys

import numpy as np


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

WRAPPER = (
    E9
    / "03_CODE"
    / "E9_20A_final_zc_only_attacker_wrapper_V002.py"
)

CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_19_FIXED_PROBE_FINAL_ZC_V001"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_18_EXTERNAL_FIXED_PROBE_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "9075c9fa0eff25ce617b1b8a6cf93f9c"
    "37485cc56ee766409a1156f64df8833c"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)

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

    path = (
        E1
        / "runs"
        / ATTACKERS[attacker]
        / "command.txt"
    )

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    tokens = shlex.split(
        path.read_text().strip()
    )

    if not tokens:

        raise RuntimeError(
            f"Empty command: {path}"
        )

    return (
        tokens,
        path,
    )


def replace_option(
    tokens,
    candidates,
    value,
):

    found = []

    for option in candidates:

        if option in tokens:

            i = tokens.index(
                option
            )

            if i + 1 >= len(tokens):

                raise RuntimeError(
                    f"No value after {option}"
                )

            tokens[i + 1] = str(
                value
            )

            found.append(
                option
            )

    if len(found) != 1:

        raise RuntimeError(
            f"Expected exactly one of "
            f"{candidates}; found {found}"
        )


def verify_cache(
    cache,
):

    expected = {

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

        "ZC_FINAL_ADVV2_train.npy":
            (30000, 128),

        "ZC_FINAL_ADVV2_val.npy":
            (10000, 128),
    }

    for name, shape in expected.items():

        path = cache / name

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        arr = np.load(
            path,
            mmap_mode="r",
        )

        if tuple(
            arr.shape
        ) != shape:

            raise RuntimeError(
                f"{path}: "
                f"{arr.shape} != {shape}"
            )

    if (
        sha256_file(
            cache
            / "train_indices.npy"
        )
        != TRAIN_INDEX_SHA
    ):

        raise RuntimeError(
            "Train-index SHA mismatch."
        )

    if (
        sha256_file(
            cache
            / "val_indices.npy"
        )
        != VAL_INDEX_SHA
    ):

        raise RuntimeError(
            "Val-index SHA mismatch."
        )


def validate_metrics(
    path,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    text = path.read_text(
        errors="replace"
    )

    if not text.strip():

        raise RuntimeError(
            "metrics.csv is empty."
        )

    if (
        "ZC_FINAL_ADVV2"
        not in text
    ):

        raise RuntimeError(
            "metrics.csv contains no "
            "ZC_FINAL_ADVV2 result."
        )


def build_wrapped_command(
    attacker,
    cache,
    run_dir,
):

    original_cmd, command_path = (
        reference_command(
            attacker
        )
    )

    cmd = list(
        original_cmd
    )

    if "--seed" in cmd:

        i = cmd.index(
            "--seed"
        )

        if i + 1 >= len(cmd):

            raise RuntimeError(
                "Reference --seed missing value."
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

    # Locate original attacker script.
    script_positions = [
        i
        for i, token in enumerate(
            cmd
        )
        if token.endswith(".py")
    ]

    if len(
        script_positions
    ) != 1:

        raise RuntimeError(
            f"Expected one attacker script "
            f"in command; found "
            f"{script_positions}"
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

        *attacker_args,
    ]

    return (
        wrapped,
        attacker_script,
        command_path,
        original_cmd,
    )


def run_one(
    condition,
    model_seed,
    attacker,
):

    cache = (
        CACHE_ROOT
        / condition
        / f"S{model_seed}"
    )

    verify_cache(
        cache
    )

    run_dir = (
        RUN_ROOT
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

    # Resume.
    if metrics.exists():

        try:

            validate_metrics(
                metrics
            )

            return {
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
        reference_command_path,
        original_cmd,
    ) = build_wrapped_command(
        attacker,
        cache,
        run_dir,
    )

    (
        run_dir
        / "command.txt"
    ).write_text(
        shlex.join(
            cmd
        )
        + "\n"
    )

    provenance = {

        "experiment":
            "E9",

        "subexperiment":
            "E9_20_FIXED_EXTERNAL_ATTACKERS",

        "version":
            "V002",

        "condition":
            condition,

        "model_seed":
            model_seed,

        "attacker":
            attacker,

        "attacker_seed":
            42,

        "representation":
            "ZC_FINAL_ADVV2",

        "representation_scope_adapter":
            (
                "AST restriction to "
                "ZC_FINAL_ADVV2 only"
            ),

        "attacker_algorithm_changed":
            False,

        "attacker_hyperparameters_changed":
            False,

        "original_attacker_script":
            str(
                attacker_script
            ),

        "original_attacker_script_sha256":
            sha256_file(
                attacker_script
            ),

        "original_reference_command":
            shlex.join(
                original_cmd
            ),

        "reference_command_file":
            str(
                reference_command_path
            ),

        "reference_command_file_sha256":
            sha256_file(
                reference_command_path
            ),

        "cache_dir":
            str(cache),

        "wrapper":
            str(WRAPPER),

        "wrapper_sha256":
            sha256_file(
                WRAPPER
            ),

        "fixed_train_size":
            30000,

        "fixed_val_size":
            10000,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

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
        / "E9_20_provenance.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n"
    )

    print(
        f"RUN  | "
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

    if (
        result.returncode
        != 0
    ):

        return {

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
        metrics
    )

    return {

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


def main():

    print(
        "=" * 135
    )

    print(
        "E9_20 V002 — FINAL-ZC-ONLY "
        "FIXED EXTERNAL ATTACKERS"
    )

    print(
        "=" * 135
    )

    if not LOCK.exists():

        raise FileNotFoundError(
            LOCK
        )

    if (
        sha256_file(
            LOCK
        )
        != EXPECTED_LOCK_SHA
    ):

        raise RuntimeError(
            "E9_18 protocol lock changed."
        )

    if not WRAPPER.exists():

        raise FileNotFoundError(
            WRAPPER
        )

    print(
        "Architectures : 3"
    )

    print(
        "Model seeds   : 42 / 43 / 44"
    )

    print(
        "Attackers     : "
        "RIDGE / LOGREG / MLP2 / MLP3 / KNN5"
    )

    print(
        "Evaluations   : 45"
    )

    print(
        "Representation: ZC_FINAL_ADVV2 ONLY"
    )

    print(
        "Attacker seed : 42 FIXED"
    )

    print(
        "Probe train   : 30000 FIXED"
    )

    print(
        "Probe val     : 10000 FIXED"
    )

    print(
        "Attacker hyperparameter retuning: FALSE"
    )

    print(
        "Legacy test   : FALSE"
    )

    print(
        "=" * 135
    )

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    statuses = []

    for condition in CONDITIONS:

        print()

        print(
            "#" * 135
        )

        print(
            condition
        )

        print(
            "#" * 135
        )

        for seed in MODEL_SEEDS:

            for attacker in ATTACKERS:

                result = run_one(
                    condition,
                    seed,
                    attacker,
                )

                statuses.append(
                    result
                )

                print(
                    f"{result['status']:11s} | "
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

                    print()
                    print(
                        "FAILED RUN LOG:"
                    )

                    print(
                        Path(
                            result[
                                "run_dir"
                            ]
                        )
                        / "run.log"
                    )

                    raise RuntimeError(
                        f"E9_20 failure: "
                        f"{condition} "
                        f"S{seed} "
                        f"{attacker}"
                    )

    okay = (
        len(statuses) == 45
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
    print(
        "=" * 135
    )

    print(
        "E9_20 V002 FIXED EXTERNAL "
        "ATTACKERS COMPLETE"
    )

    print(
        "=" * 135
    )

    for condition in CONDITIONS:

        for seed in MODEL_SEEDS:

            subset = [
                r
                for r in statuses
                if (
                    r["condition"]
                    == condition
                    and
                    r["model_seed"]
                    == seed
                )
            ]

            passed = (
                len(subset) == 5
                and all(
                    r["status"]
                    in {
                        "DONE",
                        "DONE_REUSED",
                    }
                    for r in subset
                )
            )

            print(
                f"{condition:28s} "
                f"S{seed} | "
                f"{'PASS' if passed else 'FAIL'} "
                f"| attackers={len(subset)}/5"
            )

    print(
        "=" * 135
    )

    print(
        "FINAL:",
        (
            "ALL 45 EXTERNAL "
            "ATTACKER RUNS PASS"
        )
        if okay
        else "FAILED"
    )

    print(
        "REPRESENTATION: "
        "ZC_FINAL_ADVV2 ONLY"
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

    print(
        "=" * 135
    )


if __name__ == "__main__":
    main()
