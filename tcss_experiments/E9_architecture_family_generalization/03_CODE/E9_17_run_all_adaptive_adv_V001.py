#!/usr/bin/env python3

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

TRAINER = (
    E9
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_16_ADAPTIVE_ADV_V001"
)

CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]


def main():

    if not TRAINER.exists():
        raise FileNotFoundError(
            TRAINER
        )

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    statuses = []

    print("=" * 120)
    print("E9_17 — ALL ADAPTIVE ADV RUNS V001")
    print("=" * 120)
    print("Runs: 9")
    print("Epoch per run: 3 FIXED")
    print("Validation selection: FALSE")
    print("Legacy test used: FALSE")
    print("=" * 120)

    for condition in CONDITIONS:

        for seed in SEEDS:

            output_dir = (
                RUN_ROOT
                / condition
                / f"S{seed}"
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            final_ckpt = (
                output_dir
                / "selected_adaptive_epoch03.pt"
            )

            if final_ckpt.exists():

                print(
                    f"SKIP | "
                    f"{condition} | "
                    f"S{seed} | "
                    "already complete"
                )

                statuses.append({
                    "condition":
                        condition,
                    "seed":
                        seed,
                    "status":
                        "already_complete",
                })

                continue

            command = [
                sys.executable,
                str(TRAINER),

                "--condition",
                condition,

                "--seed",
                str(seed),

                "--output-dir",
                str(output_dir),
            ]

            (
                output_dir
                / "command.txt"
            ).write_text(
                " ".join(command)
                + "\n"
            )

            print()
            print(
                "-" * 120
            )

            print(
                f"START | "
                f"{condition} | "
                f"S{seed}"
            )

            print(
                "-" * 120
            )

            result = subprocess.run(
                command,
                check=False,
            )

            if result.returncode != 0:

                statuses.append({
                    "condition":
                        condition,
                    "seed":
                        seed,
                    "status":
                        "FAILED",
                    "returncode":
                        result.returncode,
                })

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

                raise RuntimeError(
                    f"E9 adaptive run failed: "
                    f"{condition} S{seed}"
                )

            if not final_ckpt.exists():

                raise RuntimeError(
                    f"Run returned success but "
                    f"final checkpoint missing: "
                    f"{condition} S{seed}"
                )

            statuses.append({
                "condition":
                    condition,
                "seed":
                    seed,
                "status":
                    "PASS",
            })

            print(
                f"PASS | "
                f"{condition} | "
                f"S{seed}"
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

    print()
    print("=" * 120)
    print("E9 ADAPTIVE ADV V001 COMPLETE")
    print("=" * 120)

    for row in statuses:

        print(
            f"{row['condition']:28s} "
            f"S{row['seed']} | "
            f"{row['status']}"
        )

    passed = all(
        row["status"]
        in {
            "PASS",
            "already_complete",
        }
        for row in statuses
    )

    print("=" * 120)

    print(
        "FINAL:",
        "ALL 9 RUNS PASS"
        if passed
        else "FAILED",
    )

    print(
        "FIXED SELECTED EPOCH: 3"
    )

    print(
        "VALIDATION USED FOR SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 120)


if __name__ == "__main__":
    main()
