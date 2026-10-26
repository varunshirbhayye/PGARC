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
    / "E10_03_train_stage_b_frozen_rep_V001.py"
)

RUN_ROOT = (
    E10
    / "04_RUNS"
    / "E10_03_STAGE_B_FROZEN_REP_V001"
)

LOG_ROOT = (
    E10
    / "logs"
    / "E10_03_STAGE_B_FROZEN_REP_V001"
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


def is_complete(run_dir):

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
            and
            data.get(
                "stage"
            ) == "B"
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
        * len(VARIANTS)
    )

    print("=" * 145)
    print(
        "E10_04 — ALL STAGE-B COMPONENT ABLATIONS"
    )
    print("=" * 145)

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
        "Total jobs    :",
        total_jobs,
    )

    print(
        "Backbone train: FALSE"
    )

    print(
        "Arch retuning : FALSE"
    )

    print(
        "Legacy test   : FALSE"
    )

    print("=" * 145)

    statuses = []

    job_number = 0

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            for variant in VARIANTS:

                job_number += 1

                run_dir = (
                    RUN_ROOT
                    / architecture
                    / f"S{seed}"
                    / variant
                )

                log_path = (
                    LOG_ROOT
                    / (
                        f"{architecture}_"
                        f"S{seed}_"
                        f"{variant}.log"
                    )
                )

                run_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if is_complete(
                    run_dir
                ):

                    data = json.loads(
                        (
                            run_dir
                            / "summary.json"
                        ).read_text()
                    )

                    print(
                        f"[{job_number:02d}/{total_jobs}] "
                        f"REUSE | "
                        f"{architecture} | "
                        f"S{seed} | "
                        f"{variant} | "
                        f"epoch="
                        f"{data['best_epoch']} | "
                        f"score="
                        f"{data['best_score']:.6f}",
                        flush=True,
                    )

                    statuses.append({
                        "architecture":
                            architecture,

                        "seed":
                            seed,

                        "variant":
                            variant,

                        "status":
                            "REUSED",

                        "best_epoch":
                            data[
                                "best_epoch"
                            ],

                        "best_score":
                            data[
                                "best_score"
                            ],
                    })

                    continue

                cmd = [
                    sys.executable,

                    str(TRAINER),

                    "--architecture",
                    architecture,

                    "--seed",
                    str(seed),

                    "--variant",
                    variant,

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
                    f"{variant}",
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

                    print()
                    print(
                        "FAILED:"
                    )

                    print(
                        architecture,
                        f"S{seed}",
                        variant,
                    )

                    print(
                        "LOG:",
                        log_path,
                    )

                    raise RuntimeError(
                        "Stage-B run failed."
                    )

                if not is_complete(
                    run_dir
                ):

                    raise RuntimeError(
                        f"Run finished but completion "
                        f"audit failed: {run_dir}"
                    )

                data = json.loads(
                    (
                        run_dir
                        / "summary.json"
                    ).read_text()
                )

                statuses.append({
                    "architecture":
                        architecture,

                    "seed":
                        seed,

                    "variant":
                        variant,

                    "status":
                        "DONE",

                    "best_epoch":
                        data[
                            "best_epoch"
                        ],

                    "best_score":
                        data[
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

                print(
                    f"[{job_number:02d}/{total_jobs}] "
                    f"DONE  | "
                    f"{architecture} | "
                    f"S{seed} | "
                    f"{variant} | "
                    f"best_epoch="
                    f"{data['best_epoch']} | "
                    f"score="
                    f"{data['best_score']:.6f}",
                    flush=True,
                )

    okay = (
        len(statuses)
        == total_jobs
        and
        all(
            r["status"]
            in {
                "DONE",
                "REUSED",
            }
            for r in statuses
        )
    )

    print()
    print("=" * 145)
    print(
        "E10_04 FINAL STAGE-B AUDIT"
    )
    print("=" * 145)

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            subset = [
                r
                for r in statuses
                if (
                    r[
                        "architecture"
                    ] == architecture
                    and
                    r[
                        "seed"
                    ] == seed
                )
            ]

            print(
                f"{architecture:26s} "
                f"S{seed} | "
                f"{'PASS' if len(subset)==6 else 'FAIL'} "
                f"| variants="
                f"{len(subset)}/6"
            )

    print("=" * 145)

    print(
        "FINAL:",
        (
            "ALL 36 STAGE-B ENDPOINTS PASS"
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
        "SEED-SPECIFIC RETUNING: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 145)


if __name__ == "__main__":
    main()
