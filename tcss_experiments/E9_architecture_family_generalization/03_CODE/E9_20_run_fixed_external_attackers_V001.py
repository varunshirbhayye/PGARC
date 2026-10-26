#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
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

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

E8_RUNNER_PATH = (
    ROOT
    / "tai_experiments"
    / "E8_efficiency_reproducibility"
    / "scripts"
    / "E8_05_run_fixed_probe_attackers_V002.py"
)

CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_19_FIXED_PROBE_FINAL_ZC_V001"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V001"
)

LOCK_PATH = (
    E9
    / "00_PROTOCOL"
    / "E9_18_EXTERNAL_FIXED_PROBE_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "9075c9fa0eff25ce617b1b8a6cf93f9c"
    "37485cc56ee766409a1156f64df8833c"
)

EXPECTED_E8_RUNNER_SHA = (
    "b6f49a22a909e1fcb2e483dc8c62f59"
    "b37be549a624e7136713f70708d4cba48"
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

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

ATTACKER_SEED = 42


# ======================================================================
# UTILS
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


def load_e8_runner():

    spec = importlib.util.spec_from_file_location(
        "e8_fixed_probe_runner",
        E8_RUNNER_PATH,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ======================================================================
# CACHE VERIFICATION
# ======================================================================

def verify_cache(cache):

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

        "ZC_FINAL_ADVV2_train.npy":
            (30000, 128),

        "ZC_FINAL_ADVV2_val.npy":
            (10000, 128),
    }

    for name, shape in required.items():

        path = cache / name

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        arr = np.load(
            path,
            mmap_mode="r",
        )

        if tuple(arr.shape) != shape:

            raise RuntimeError(
                f"{path}: expected {shape}, "
                f"got {arr.shape}"
            )

    if (
        sha256_file(
            cache
            / "train_indices.npy"
        )
        != TRAIN_INDEX_SHA
    ):
        raise RuntimeError(
            f"{cache}: train index SHA mismatch"
        )

    if (
        sha256_file(
            cache
            / "val_indices.npy"
        )
        != VAL_INDEX_SHA
    ):
        raise RuntimeError(
            f"{cache}: val index SHA mismatch"
        )


# ======================================================================
# ONE ATTACKER
# ======================================================================

def run_one(
    e8,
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

    metrics_csv = (
        run_dir
        / "metrics.csv"
    )

    # --------------------------------------------------------------
    # Resume completed valid run
    # --------------------------------------------------------------

    if metrics_csv.exists():

        try:

            parsed = e8.read_final_metrics(
                metrics_csv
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

                "parsed_metrics":
                    parsed,
            }

        except Exception:

            pass

    # --------------------------------------------------------------
    # Exact frozen reference command
    # --------------------------------------------------------------

    cmd = e8.reference_command(
        attacker
    )

    cmd = list(
        cmd
    )

    # Force attacker RNG seed = 42.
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

    # Only substitute cache + output location.
    e8.replace_option(
        cmd,
        [
            "--cache-dir",
            "--cache_dir",
        ],
        cache,
    )

    e8.replace_option(
        cmd,
        [
            "--run-dir",
            "--run_dir",
            "--output-dir",
            "--output_dir",
        ],
        run_dir,
    )

    command_string = shlex.join(
        cmd
    )

    (
        run_dir
        / "command.txt"
    ).write_text(
        command_string + "\n"
    )

    provenance = {

        "experiment":
            "E9",

        "subexperiment":
            "E9_20_FIXED_EXTERNAL_ATTACKERS",

        "version":
            "V001",

        "condition":
            condition,

        "model_seed":
            model_seed,

        "attacker":
            attacker,

        "attacker_seed":
            ATTACKER_SEED,

        "cache_dir":
            str(cache),

        "fixed_probe_train_size":
            30000,

        "fixed_probe_val_size":
            10000,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

        "representation":
            "ZC_FINAL_ADVV2",

        "representation_normalized":
            True,

        "model_retrained":
            False,

        "attacker_retuned":
            False,

        "architecture_specific_retuning":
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
        f"RUN   | "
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

    if not metrics_csv.exists():

        raise RuntimeError(
            f"Attacker finished but metrics.csv "
            f"missing: {run_dir}"
        )

    parsed = e8.read_final_metrics(
        metrics_csv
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

        "parsed_metrics":
            parsed,
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 135)
    print(
        "E9_20 — FIXED EXTERNAL ATTACKERS"
    )
    print("=" * 135)

    # --------------------------------------------------------------
    # Protocol provenance
    # --------------------------------------------------------------

    if not LOCK_PATH.exists():

        raise FileNotFoundError(
            LOCK_PATH
        )

    lock_sha = sha256_file(
        LOCK_PATH
    )

    if (
        lock_sha
        != EXPECTED_LOCK_SHA
    ):

        raise RuntimeError(
            "E9_18 lock SHA mismatch."
        )

    if not E8_RUNNER_PATH.exists():

        raise FileNotFoundError(
            E8_RUNNER_PATH
        )

    runner_sha = sha256_file(
        E8_RUNNER_PATH
    )

    if (
        runner_sha
        != EXPECTED_E8_RUNNER_SHA
    ):

        raise RuntimeError(
            "Frozen E8 runner SHA mismatch."
        )

    e8 = load_e8_runner()

    if int(
        e8.ATTACKER_SEED
    ) != 42:

        raise RuntimeError(
            "E8 attacker seed is not 42."
        )

    if set(
        e8.ATTACKERS.keys()
    ) != set(
        ATTACKERS
    ):

        raise RuntimeError(
            "Frozen attacker family mismatch."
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
        "Total runs    : 45"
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
        "Legacy test   : FALSE"
    )

    print("=" * 135)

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

        for model_seed in MODEL_SEEDS:

            for attacker in ATTACKERS:

                result = run_one(
                    e8,
                    condition,
                    model_seed,
                    attacker,
                )

                statuses.append(
                    result
                )

                print(
                    f"{result['status']:11s} | "
                    f"{condition:28s} | "
                    f"S{model_seed} | "
                    f"{attacker}"
                )

                (
                    RUN_ROOT
                    / "run_status.json"
                ).write_text(
                    json.dumps(
                        statuses,
                        indent=2,
                        default=str,
                    )
                    + "\n"
                )

                if result[
                    "status"
                ] == "FAILED":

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
                        f"External attacker failed: "
                        f"{condition} "
                        f"S{model_seed} "
                        f"{attacker}"
                    )

    # --------------------------------------------------------------
    # Completion
    # --------------------------------------------------------------

    okay = all(
        row["status"]
        in {
            "DONE",
            "DONE_REUSED",
        }
        for row in statuses
    )

    print()
    print("=" * 135)
    print(
        "E9_20 FIXED EXTERNAL ATTACKERS COMPLETE"
    )
    print("=" * 135)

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

            complete = (
                len(subset) == 5
                and
                all(
                    x["status"]
                    in {
                        "DONE",
                        "DONE_REUSED",
                    }
                    for x in subset
                )
            )

            print(
                f"{condition:28s} "
                f"S{seed} | "
                f"{'PASS' if complete else 'FAIL'} "
                f"| attackers={len(subset)}/5"
            )

    print("=" * 135)

    print(
        "FINAL:",
        "ALL 45 EXTERNAL ATTACKER RUNS PASS"
        if okay
        else
        "FAILED"
    )

    print(
        "ATTACKER RNG SEED: 42 FIXED"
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

    print("=" * 135)


if __name__ == "__main__":
    main()
