#!/usr/bin/env python3

from pathlib import Path
import argparse
import importlib.util
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

HISTORICAL = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

CACHE_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_PROBE_CACHE"
    / "RANDOM_BOTTLENECK"
)

RUN_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_ATTACKERS"
    / "RANDOM_BOTTLENECK"
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]


def load_module():

    spec = importlib.util.spec_from_file_location(
        "e9_20_v002",
        HISTORICAL,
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

    e9 = load_module()

    e9.CACHE_ROOT = CACHE_ROOT
    e9.RUN_ROOT = RUN_ROOT

    cache = (
        CACHE_ROOT
        / args.condition
        / f"S{args.seed}"
    )

    e9.verify_cache(
        cache
    )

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
                f"{attacker} failed."
            )

    if len(statuses) != 5:
        raise RuntimeError(
            "Expected five attackers."
        )

    allowed = {
        "DONE",
        "DONE_REUSED",
    }

    if any(
        x["status"] not in allowed
        for x in statuses
    ):
        raise RuntimeError(
            "Incomplete attacker set."
        )

    out = (
        RUN_ROOT
        / args.condition
        / f"S{args.seed}"
    )

    manifest = {
        "status":
            "PASS",

        "control":
            "RANDOM_BOTTLENECK",

        "condition":
            args.condition,

        "model_seed":
            args.seed,

        "num_attackers":
            5,

        "attacker_seed":
            42,

        "fixed_train_size":
            30000,

        "fixed_val_size":
            10000,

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
            False
    }

    (
        out
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    (
        out
        / "DONE.json"
    ).write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "control":
                    "RANDOM_BOTTLENECK",

                "condition":
                    args.condition,

                "model_seed":
                    args.seed,

                "num_attackers":
                    5,

                "attacker_seed":
                    42,

                "legacy_test_used":
                    False
            },
            indent=2,
        )
        + "\n"
    )

    print(
        "FINAL: PASS | RANDOM_BOTTLENECK |",
        args.condition,
        "|",
        f"S{args.seed}",
        "| 5/5 attackers"
    )


if __name__ == "__main__":
    main()
