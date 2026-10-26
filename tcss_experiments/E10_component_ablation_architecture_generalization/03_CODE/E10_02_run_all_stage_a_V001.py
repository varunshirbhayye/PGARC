#!/usr/bin/env python3

from pathlib import Path
import json
import subprocess
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E10 = (
    ROOT
    / "tai_experiments"
    / "E10_component_ablation_architecture_generalization"
)

TRAINER = (
    E10
    / "03_CODE"
    / "E10_01_train_stage_a_frozen_rep_V001.py"
)

RUN_ROOT = (
    E10
    / "04_RUNS"
    / "E10_01_STAGE_A_FROZEN_REP_V001"
)

LOG_ROOT = (
    E10
    / "logs"
    / "E10_01_STAGE_A_FROZEN_REP_V001"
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

RECIPES = [
    "common",
    "no_orth",
    "no_content",
    "no_zc_norm",
]


def is_complete(
    run_dir,
):

    summary = (
        run_dir
        / "summary.json"
    )

    checkpoint = (
        run_dir
        / "best_tradeoff_model.pt"
    )

    if not (
        summary.exists()
        and checkpoint.exists()
    ):

        return False

    try:

        data = json.loads(
            summary.read_text()
        )

        return (
            data.get(
                "legacy_test_used"
            ) is False
            and
            data.get(
                "best_epoch"
            ) is not None
        )

    except Exception:

        return False


def main():

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_jobs = (
        len(ARCHITECTURES)
        * len(SEEDS)
        * len(RECIPES)
    )

    print("=" * 130)
    print(
        "E10_02 — ALL STAGE-A RUNS"
    )
    print("=" * 130)

    print(
        "Architectures : 2"
    )

    print(
        "Seeds         : 3"
    )

    print(
        "Recipes       : 4"
    )

    print(
        "Total jobs    :",
        total_jobs,
    )

    print(
        "Backbone train: FALSE"
    )

    print(
        "Legacy test   : FALSE"
    )

    print("=" * 130)

    statuses = []

    job_number = 0

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            for recipe in RECIPES:

                job_number += 1

                run_dir = (
                    RUN_ROOT
                    / architecture
                    / f"S{seed}"
                    / recipe
                )

                log_path = (
                    LOG_ROOT
                    / (
                        f"{architecture}_"
                        f"S{seed}_"
                        f"{recipe}.log"
                    )
                )

                run_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if is_complete(
                    run_dir
                ):

                    print(
                        f"[{job_number:02d}/{total_jobs}] "
                        f"REUSE | "
                        f"{architecture} | "
                        f"S{seed} | "
                        f"{recipe}",
                        flush=True,
                    )

                    statuses.append({
                        "architecture":
                            architecture,

                        "seed":
                            seed,

                        "recipe":
                            recipe,

                        "status":
                            "REUSED",
                    })

                    continue

                cmd = [
                    sys.executable,

                    str(TRAINER),

                    "--architecture",
                    architecture,

                    "--seed",
                    str(seed),

                    "--recipe",
                    recipe,

                    "--output-dir",
                    str(run_dir),
                ]

                (
                    run_dir
                    / "command.txt"
                ).write_text(
                    " ".join(cmd)
                    + "\n"
                )

                print(
                    f"[{job_number:02d}/{total_jobs}] "
                    f"START | "
                    f"{architecture} | "
                    f"S{seed} | "
                    f"{recipe}",
                    flush=True,
                )

                with log_path.open(
                    "w"
                ) as log:

                    proc = subprocess.run(
                        cmd,
                        cwd=str(ROOT),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )

                if proc.returncode != 0:

                    print(
                        f"FAILED: "
                        f"{architecture} "
                        f"S{seed} "
                        f"{recipe}"
                    )

                    print(
                        "LOG:",
                        log_path,
                    )

                    raise RuntimeError(
                        "Stage-A run failed."
                    )

                if not is_complete(
                    run_dir
                ):

                    raise RuntimeError(
                        f"Run finished but audit "
                        f"failed: {run_dir}"
                    )

                summary = json.loads(
                    (
                        run_dir
                        / "summary.json"
                    ).read_text()
                )

                print(
                    f"[{job_number:02d}/{total_jobs}] "
                    f"DONE  | "
                    f"{architecture} | "
                    f"S{seed} | "
                    f"{recipe} | "
                    f"best_epoch="
                    f"{summary['best_epoch']} | "
                    f"score="
                    f"{summary['best_score']:.6f}",
                    flush=True,
                )

                statuses.append({
                    "architecture":
                        architecture,

                    "seed":
                        seed,

                    "recipe":
                        recipe,

                    "status":
                        "DONE",

                    "best_epoch":
                        summary[
                            "best_epoch"
                        ],

                    "best_score":
                        summary[
                            "best_score"
                        ],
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

    okay = (
        len(statuses)
        == total_jobs
        and
        all(
            row[
                "status"
            ]
            in {
                "DONE",
                "REUSED",
            }
            for row in statuses
        )
    )

    print()
    print("=" * 130)
    print(
        "E10_02 FINAL STAGE-A AUDIT"
    )
    print("=" * 130)

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            completed = [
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
                f"{'PASS' if len(completed)==4 else 'FAIL'} "
                f"| recipes="
                f"{len(completed)}/4"
            )

    print("=" * 130)

    print(
        "FINAL:",
        (
            "ALL 24 STAGE-A RUNS PASS"
            if okay
            else "FAILED"
        ),
    )

    print(
        "INPUT TRANSFORM: IDENTITY"
    )

    print(
        "BACKBONE TRAINING: FALSE"
    )

    print(
        "ARCHITECTURE-SPECIFIC RETUNING: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 130)


if __name__ == "__main__":
    main()
