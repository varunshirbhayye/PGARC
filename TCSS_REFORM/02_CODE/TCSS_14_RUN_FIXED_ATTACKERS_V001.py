#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9_ATTACKER_SCRIPT = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

CACHE_BASE = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_PROBE_CACHE"
)

RUN_BASE = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_ATTACKERS"
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

CONTROLS = [
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
]


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_historical_module():

    spec = importlib.util.spec_from_file_location(
        "e9_fixed_attackers_v002",
        E9_ATTACKER_SCRIPT,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not import historical "
            "E9 attacker runner."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control",
        required=True,
        choices=CONTROLS,
    )

    parser.add_argument(
        "--condition",
        required=True,
        choices=ARCHES,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=SEEDS,
    )

    args = parser.parse_args()

    e9 = load_historical_module()

    # ==========================================================
    # Verify the historical fixed-probe protocol lock exactly as
    # E9-20 V002 itself does.
    # ==========================================================

    if not e9.LOCK.exists():
        raise FileNotFoundError(
            e9.LOCK
        )

    lock_sha = e9.sha256_file(
        e9.LOCK
    )

    if (
        lock_sha
        != e9.EXPECTED_LOCK_SHA
    ):
        raise RuntimeError(
            "Historical E9-18 fixed-probe "
            "protocol lock changed."
        )

    if not e9.WRAPPER.exists():
        raise FileNotFoundError(
            e9.WRAPPER
        )

    # ==========================================================
    # REDIRECT ONLY THE CACHE AND OUTPUT ROOTS.
    #
    # All attacker algorithms, hyperparameters, E1 command files,
    # V002 wrapper behavior, seed=42, fixed index checks and
    # metrics validation remain historical E9 code.
    # ==========================================================

    control_cache_root = (
        CACHE_BASE
        / args.control
    )

    control_run_root = (
        RUN_BASE
        / args.control
    )

    e9.CACHE_ROOT = (
        control_cache_root
    )

    e9.RUN_ROOT = (
        control_run_root
    )

    cache = (
        control_cache_root
        / args.condition
        / f"S{args.seed}"
    )

    # Historical E9-20 validation:
    # shapes + frozen index hashes.
    e9.verify_cache(
        cache
    )

    print("=" * 135)
    print(
        "TCSS-14 FIXED EXTERNAL ATTACKERS V001"
    )
    print("=" * 135)

    print(
        "Historical runner :",
        E9_ATTACKER_SCRIPT,
    )

    print(
        "Historical SHA256 :",
        sha256(
            E9_ATTACKER_SCRIPT
        ),
    )

    print(
        "Historical wrapper:",
        e9.WRAPPER,
    )

    print(
        "Wrapper SHA256    :",
        sha256(
            e9.WRAPPER
        ),
    )

    print(
        "Control           :",
        args.control,
    )

    print(
        "Condition         :",
        args.condition,
    )

    print(
        "Model seed        :",
        args.seed,
    )

    print(
        "Attacker seed     :",
        e9.ATTACKER_SEED,
        "FIXED",
    )

    print(
        "Attackers         :",
        " / ".join(
            e9.ATTACKERS.keys()
        ),
    )

    print(
        "Probe train       : 30000 FIXED"
    )

    print(
        "Probe val         : 10000 FIXED"
    )

    print(
        "Retuning          : FALSE"
    )

    print(
        "Legacy test       : FALSE"
    )

    print("=" * 135)

    statuses = []

    for attacker in e9.ATTACKERS:

        result = e9.run_one(
            condition=
                args.condition,

            model_seed=
                args.seed,

            attacker=
                attacker,
        )

        result[
            "control"
        ] = args.control

        statuses.append(
            result
        )

        print(
            f"{attacker:8s} | "
            f"{result['status']}"
        )

        if result[
            "status"
        ] == "FAILED":

            raise RuntimeError(
                f"Attacker failed: "
                f"{attacker}"
            )

    # ==========================================================
    # Require exactly five successful/reused attackers.
    # ==========================================================

    if len(
        statuses
    ) != 5:

        raise RuntimeError(
            "Expected exactly five "
            "attacker evaluations."
        )

    allowed = {
        "DONE",
        "DONE_REUSED",
    }

    bad = [
        x
        for x in statuses
        if x["status"]
        not in allowed
    ]

    if bad:
        raise RuntimeError(
            f"Bad attacker states: {bad}"
        )

    run_root = (
        control_run_root
        / args.condition
        / f"S{args.seed}"
    )

    run_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==========================================================
    # Confirm all five historical metrics files are valid.
    # ==========================================================

    for attacker in e9.ATTACKERS:

        metrics = (
            run_root
            / attacker
            / "metrics.csv"
        )

        e9.validate_metrics(
            metrics
        )

    status_csv = (
        run_root
        / "attacker_status.csv"
    )

    with status_csv.open(
        "w",
        newline="",
    ) as f:

        fields = [
            "control",
            "condition",
            "model_seed",
            "attacker",
            "status",
            "run_dir",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        writer.writerows(
            statuses
        )

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "FIXED_EXTERNAL_ATTACKERS",

        "version":
            "V001",

        "control":
            args.control,

        "condition":
            args.condition,

        "model_seed":
            args.seed,

        "historical_runner":
            str(
                E9_ATTACKER_SCRIPT
            ),

        "historical_runner_sha256":
            sha256(
                E9_ATTACKER_SCRIPT
            ),

        "historical_wrapper":
            str(
                e9.WRAPPER
            ),

        "historical_wrapper_sha256":
            sha256(
                e9.WRAPPER
            ),

        "fixed_probe_lock":
            str(
                e9.LOCK
            ),

        "fixed_probe_lock_sha256":
            lock_sha,

        "cache":
            str(
                cache
            ),

        "attackers":
            list(
                e9.ATTACKERS.keys()
            ),

        "attacker_seed":
            int(
                e9.ATTACKER_SEED
            ),

        "fixed_train_size":
            30000,

        "fixed_val_size":
            10000,

        "train_indices_sha256":
            e9.TRAIN_INDEX_SHA,

        "val_indices_sha256":
            e9.VAL_INDEX_SHA,

        "attacker_algorithm_changed":
            False,

        "attacker_hyperparameters_changed":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,
    }

    (
        run_root
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    (
        run_root
        / "DONE.json"
    ).write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "control":
                    args.control,

                "condition":
                    args.condition,

                "model_seed":
                    args.seed,

                "num_attackers":
                    5,

                "attacker_seed":
                    42,

                "legacy_test_used":
                    False,
            },
            indent=2,
        )
        + "\n"
    )

    print("=" * 135)

    print(
        "FINAL: PASS |",
        args.control,
        "|",
        args.condition,
        "|",
        f"S{args.seed}",
        "| 5/5 attackers",
    )

    print(
        "ATTACKER RETUNING: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 135)


if __name__ == "__main__":
    main()
