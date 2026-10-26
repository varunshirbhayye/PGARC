#!/usr/bin/env python3

from pathlib import Path
import csv
import hashlib
import json
import shlex
import subprocess
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = (
    ROOT
    / "tai_experiments"
    / "E1_external_leakage"
)

E10 = (
    ROOT
    / "tai_experiments"
    / "E10_component_ablation_architecture_generalization"
)

LOCK = (
    E10
    / "00_PROTOCOL"
    / "E10_00_COMPONENT_ABLATION_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "4aaf98d4ed0c148ab67c935db5f981fb"
    "ff2657c51c305753f50bf7bc39bc28a5"
)

CACHE_ROOT = (
    E10
    / "05_CACHE"
    / "E10_05_FIXED_PROBE_SELECTED_ZC_V001"
)

RUN_ROOT = (
    E10
    / "04_RUNS"
    / "E10_06_FIXED_EXTERNAL_ATTACKERS_V001"
)

WRAPPER = (
    E10
    / "03_CODE"
    / "E10_06A_selected_zc_attacker_wrapper_V002.py"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "full",
    "no_adv",
    "no_orth",
    "no_hsic",
    "no_content",
    "no_zc_norm",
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


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def reference_command(attacker):

    path = (
        E1
        / "runs"
        / ATTACKERS[attacker]
        / "command.txt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    tokens = shlex.split(
        path.read_text().strip()
    )

    if not tokens:
        raise RuntimeError(
            f"Empty reference command: {path}"
        )

    return tokens, path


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

            tokens[i + 1] = str(value)
            found.append(option)

    if len(found) != 1:

        raise RuntimeError(
            f"Expected exactly one of "
            f"{candidates}; found {found}"
        )


def validate_cache(cache):

    required = [
        "ZC_E10_train.npy",
        "ZC_E10_val.npy",
        "train_indices.npy",
        "val_indices.npy",
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
        "manifest.json",
    ]

    for name in required:

        if not (
            cache / name
        ).exists():

            raise FileNotFoundError(
                cache / name
            )

    manifest = json.loads(
        (
            cache
            / "manifest.json"
        ).read_text()
    )

    if (
        manifest.get(
            "representation"
        )
        != "ZC_E10"
    ):
        raise RuntimeError(
            "Unexpected representation."
        )

    if (
        manifest.get(
            "probe_train_n"
        )
        != 30000
    ):
        raise RuntimeError(
            "Probe train N mismatch."
        )

    if (
        manifest.get(
            "probe_val_n"
        )
        != 10000
    ):
        raise RuntimeError(
            "Probe val N mismatch."
        )

    if (
        manifest.get(
            "legacy_test_used"
        )
        is not False
    ):
        raise RuntimeError(
            "Legacy-test provenance violation."
        )


def validate_metrics(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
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
        ) == "ZC_E10"
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{path}: expected one "
            f"ZC_E10 metrics row; "
            f"found {len(matches)}"
        )

    row = matches[0]

    if int(row["seed"]) != 42:

        raise RuntimeError(
            "Attacker seed != 42."
        )

    if int(
        row["train_samples"]
    ) != 30000:

        raise RuntimeError(
            "Train samples != 30000."
        )

    if int(
        row["val_samples"]
    ) != 10000:

        raise RuntimeError(
            "Val samples != 10000."
        )

    if int(
        row["dimension"]
    ) != 128:

        raise RuntimeError(
            "Representation dimension != 128."
        )

    return row


def build_command(
    attacker,
    cache,
    run_dir,
):

    cmd, ref_path = (
        reference_command(attacker)
    )

    cmd = list(cmd)

    # ------------------------------------------------------------
    # Frozen attacker RNG
    # ------------------------------------------------------------

    if "--seed" not in cmd:

        raise RuntimeError(
            "Reference command has no --seed."
        )

    i = cmd.index("--seed")

    cmd[i + 1] = "42"

    # ------------------------------------------------------------
    # Only cache and output paths change
    # ------------------------------------------------------------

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

    if len(script_positions) != 1:

        raise RuntimeError(
            "Could not uniquely identify "
            "the attacker script."
        )

    script_i = script_positions[0]

    attacker_script = Path(
        cmd[script_i]
    )

    if not attacker_script.is_absolute():

        candidate = (
            ROOT
            / attacker_script
        )

        if candidate.exists():
            attacker_script = candidate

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
        ref_path,
        cmd,
    )


def run_one(
    architecture,
    seed,
    variant,
    attacker,
):

    cache = (
        CACHE_ROOT
        / architecture
        / f"S{seed}"
        / variant
    )

    validate_cache(cache)

    run_dir = (
        RUN_ROOT
        / architecture
        / f"S{seed}"
        / variant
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

    # ------------------------------------------------------------
    # Resume valid completed run
    # ------------------------------------------------------------

    if metrics.exists():

        try:

            validate_metrics(metrics)

            return {
                "architecture":
                    architecture,

                "seed":
                    seed,

                "variant":
                    variant,

                "attacker":
                    attacker,

                "status":
                    "REUSED",
            }

        except Exception:
            pass

    (
        cmd,
        attacker_script,
        ref_path,
        adapted_reference,
    ) = build_command(
        attacker,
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
            "E10",

        "stage":
            "E10_06_FIXED_EXTERNAL_ATTACKERS",

        "version":
            "V001",

        "architecture":
            architecture,

        "model_seed":
            seed,

        "variant":
            variant,

        "representation":
            "ZC_E10",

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

        "representation_adapter_only":
            True,

        "source_representation_slot":
            "ZC_FINAL_ADVV2",

        "reported_representation":
            "ZC_E10",

        "attacker_algorithm_modified":
            False,

        "attacker_hyperparameters_modified":
            False,

        "attacker_rng_seed":
            42,

        "probe_train_size":
            30000,

        "probe_val_size":
            10000,

        "architecture_specific_retuning":
            False,

        "seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "protocol_lock_sha256":
            EXPECTED_LOCK_SHA,
    }

    (
        run_dir
        / "E10_06_provenance.json"
    ).write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n"
    )

    with (
        run_dir
        / "run.log"
    ).open("w") as log:

        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    if proc.returncode != 0:

        return {
            "architecture":
                architecture,

            "seed":
                seed,

            "variant":
                variant,

            "attacker":
                attacker,

            "status":
                "FAILED",

            "returncode":
                proc.returncode,

            "run_dir":
                str(run_dir),
        }

    validate_metrics(metrics)

    return {
        "architecture":
            architecture,

        "seed":
            seed,

        "variant":
            variant,

        "attacker":
            attacker,

        "status":
            "DONE",
    }


def main():

    print("=" * 155)
    print(
        "E10_06 — FIXED EXTERNAL ATTACKERS "
        "FOR ALL COMPONENT ABLATIONS"
    )
    print("=" * 155)

    if (
        sha256_file(LOCK)
        != EXPECTED_LOCK_SHA
    ):
        raise RuntimeError(
            "E10 protocol lock SHA mismatch."
        )

    if not WRAPPER.exists():
        raise FileNotFoundError(
            WRAPPER
        )

    total = (
        len(ARCHITECTURES)
        * len(SEEDS)
        * len(VARIANTS)
        * len(ATTACKERS)
    )

    print(
        "Architectures : 2"
    )

    print(
        "Seeds         : 3"
    )

    print(
        "Variants      : 6"
    )

    print(
        "Attackers     : 5"
    )

    print(
        "Total jobs    :",
        total,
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
        "Retuning      : FALSE"
    )

    print(
        "Legacy test   : FALSE"
    )

    print("=" * 155)

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    statuses = []

    job = 0

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            for variant in VARIANTS:

                for attacker in ATTACKERS:

                    job += 1

                    print(
                        f"[{job:03d}/{total}] "
                        f"START | "
                        f"{architecture} | "
                        f"S{seed} | "
                        f"{variant:10s} | "
                        f"{attacker}",
                        flush=True,
                    )

                    result = run_one(
                        architecture,
                        seed,
                        variant,
                        attacker,
                    )

                    statuses.append(
                        result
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

                    print(
                        f"[{job:03d}/{total}] "
                        f"{result['status']:6s} | "
                        f"{architecture} | "
                        f"S{seed} | "
                        f"{variant:10s} | "
                        f"{attacker}",
                        flush=True,
                    )

                    if (
                        result[
                            "status"
                        ]
                        == "FAILED"
                    ):

                        print()
                        print(
                            "FAILED LOG:"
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
                            "External attacker failed."
                        )

    okay = (
        len(statuses)
        == total
        and
        all(
            row["status"]
            in {
                "DONE",
                "REUSED",
            }
            for row in statuses
        )
    )

    print()
    print("=" * 155)
    print(
        "E10_06 FINAL EXTERNAL-PROBE AUDIT"
    )
    print("=" * 155)

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            subset = [
                row
                for row in statuses
                if (
                    row[
                        "architecture"
                    ]
                    == architecture
                    and
                    row[
                        "seed"
                    ]
                    == seed
                )
            ]

            print(
                f"{architecture:26s} "
                f"S{seed} | "
                f"{'PASS' if len(subset)==30 else 'FAIL'} "
                f"| evaluations="
                f"{len(subset)}/30"
            )

    print("=" * 155)

    print(
        "FINAL:",
        (
            "ALL 180 FIXED EXTERNAL "
            "ATTACKER EVALUATIONS PASS"
            if okay
            else "FAILED"
        ),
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
        "SEED-SPECIFIC RETUNING: FALSE"
    )

    print(
        "VALIDATION USED FOR NEW SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 155)

    if not okay:
        raise RuntimeError(
            "E10_06 final audit failed."
        )


if __name__ == "__main__":
    main()
