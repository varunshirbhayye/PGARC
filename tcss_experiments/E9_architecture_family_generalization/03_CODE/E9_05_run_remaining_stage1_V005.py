#!/usr/bin/env python3

from pathlib import Path
import subprocess
import json
import os
import time
import hashlib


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
    / "E9_04_train_stage1_from_frozen_rep_V005.py"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_04_STAGE1_V005"
)

LOG_ROOT = E9 / "logs"

LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

MAX_PARALLEL = int(
    os.environ.get(
        "MAX_PARALLEL",
        "3",
    )
)


JOBS = [
    ("DISTILBERT_ENCODER_ONLY", 42),
    ("DISTILBERT_ENCODER_ONLY", 43),
    ("DISTILBERT_ENCODER_ONLY", 44),

    ("GPT2_DECODER_ONLY", 42),
    ("GPT2_DECODER_ONLY", 43),
    ("GPT2_DECODER_ONLY", 44),

    ("BART_ENCODER_SIDE", 42),
    ("BART_ENCODER_SIDE", 43),
    ("BART_ENCODER_SIDE", 44),
]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def run_paths(
    condition,
    seed,
):

    run_dir = (
        RUN_ROOT
        / condition
        / f"S{seed}"
    )

    manifest = (
        run_dir
        / "run_manifest.json"
    )

    checkpoint = (
        run_dir
        / "selected_stage1_epoch04.pt"
    )

    log = (
        LOG_ROOT
        / (
            f"E9_04_STAGE1_"
            f"{condition}_S{seed}_V005.log"
        )
    )

    return (
        run_dir,
        manifest,
        checkpoint,
        log,
    )


def validate_complete_run(
    condition,
    seed,
):

    (
        run_dir,
        manifest_path,
        checkpoint_path,
        log_path,
    ) = run_paths(
        condition,
        seed,
    )


    if not manifest_path.exists():
        return False


    if not checkpoint_path.exists():

        raise RuntimeError(
            f"Manifest exists but selected checkpoint is missing: "
            f"{checkpoint_path}"
        )


    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )


    if manifest.get("status") != "PASS":

        raise RuntimeError(
            f"Completed manifest is not PASS: "
            f"{manifest_path}"
        )


    if (
        manifest.get("condition")
        != condition
    ):

        raise RuntimeError(
            f"Condition mismatch: {manifest_path}"
        )


    if (
        int(manifest.get("seed"))
        != seed
    ):

        raise RuntimeError(
            f"Seed mismatch: {manifest_path}"
        )


    if (
        int(manifest.get("selected_epoch"))
        != 4
    ):

        raise RuntimeError(
            f"Selected epoch is not 4: "
            f"{manifest_path}"
        )


    recorded_sha = (
        manifest[
            "selected_checkpoint_sha256"
        ]
    )

    actual_sha = sha256(
        checkpoint_path
    )


    if recorded_sha != actual_sha:

        raise RuntimeError(
            f"Checkpoint SHA mismatch: "
            f"{checkpoint_path}"
        )


    return True


# ================================================================
# PREFLIGHT
# ================================================================

if MAX_PARALLEL < 1:

    raise RuntimeError(
        "MAX_PARALLEL must be >= 1"
    )


if MAX_PARALLEL > 3:

    raise RuntimeError(
        "E9 policy allows MAX_PARALLEL <= 3"
    )


if not TRAINER.exists():

    raise FileNotFoundError(
        TRAINER
    )


if not LOCK.exists():

    raise FileNotFoundError(
        LOCK
    )


protocol = json.loads(
    LOCK.read_text(
        encoding="utf-8"
    )
)


if (
    protocol.get("status")
    !=
    "LOCKED_FOR_TRAINING"
):

    raise RuntimeError(
        "E9 pretraining protocol is not locked."
    )


if (
    protocol.get("legacy_test_used")
    is not False
):

    raise RuntimeError(
        "Protocol indicates unexpected test use."
    )


# ================================================================
# DISCOVER COMPLETED / PENDING JOBS
# ================================================================

pending = []


print("=" * 100)
print("E9 STAGE1 V005 LAUNCHER")
print("=" * 100)

print(
    "MAX_PARALLEL:",
    MAX_PARALLEL
)


for condition, seed in JOBS:

    complete = validate_complete_run(
        condition,
        seed,
    )


    if complete:

        print(
            "ALREADY COMPLETE:",
            condition,
            f"S{seed}",
        )

        continue


    (
        run_dir,
        manifest_path,
        checkpoint_path,
        log_path,
    ) = run_paths(
        condition,
        seed,
    )


    if run_dir.exists():

        raise RuntimeError(
            "Incomplete V005 run directory exists; "
            "refusing automatic reuse:\n"
            f"{run_dir}"
        )


    if log_path.exists():

        raise RuntimeError(
            "V005 log exists without a complete run; "
            "refusing overwrite:\n"
            f"{log_path}"
        )


    pending.append(
        (
            condition,
            seed,
            log_path,
        )
    )


print()
print(
    "Pending jobs:",
    len(pending)
)

for condition, seed, _ in pending:

    print(
        "  ",
        condition,
        f"S{seed}",
    )


if not pending:

    print()
    print(
        "ALL NINE STAGE1 RUNS ALREADY COMPLETE"
    )

    raise SystemExit(0)


# ================================================================
# CONCURRENT EXECUTION
# ================================================================

running = []

failure_seen = False


def launch(
    condition,
    seed,
    log_path,
):

    log_handle = log_path.open(
        "x",
        encoding="utf-8",
    )


    command = [
        "python3",
        str(TRAINER),

        "--condition",
        condition,

        "--seed",
        str(seed),
    ]


    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )


    print(
        f"STARTED: "
        f"{condition} S{seed} "
        f"PID={process.pid}"
    )


    return {
        "condition":
            condition,

        "seed":
            seed,

        "process":
            process,

        "log_handle":
            log_handle,

        "log_path":
            log_path,
    }


queue = list(
    pending
)


while queue or running:

    while (
        queue
        and
        len(running)
        < MAX_PARALLEL
        and
        not failure_seen
    ):

        condition, seed, log_path = (
            queue.pop(0)
        )


        running.append(
            launch(
                condition,
                seed,
                log_path,
            )
        )


    time.sleep(
        2
    )


    still_running = []


    for item in running:

        rc = item[
            "process"
        ].poll()


        if rc is None:

            still_running.append(
                item
            )

            continue


        item[
            "log_handle"
        ].close()


        condition = item[
            "condition"
        ]

        seed = item[
            "seed"
        ]


        if rc != 0:

            print(
                f"FAIL: "
                f"{condition} S{seed} "
                f"return_code={rc}"
            )

            print(
                "LOG:",
                item["log_path"]
            )

            failure_seen = True

            continue


        if not validate_complete_run(
            condition,
            seed,
        ):

            print(
                f"FAIL: process exited 0 "
                f"but canonical manifest missing: "
                f"{condition} S{seed}"
            )

            failure_seen = True

            continue


        print(
            f"PASS: "
            f"{condition} S{seed}"
        )


    running = still_running


    if failure_seen and not running:

        break


if failure_seen:

    print()
    print("=" * 100)
    print(
        "STAGE1 V005 LAUNCHER ABORTED"
    )

    print(
        "No additional jobs will be launched."
    )

    print("=" * 100)

    raise SystemExit(1)


print()
print("=" * 100)
print(
    "ALL E9 STAGE1 V005 RUNS COMPLETE"
)
print("=" * 100)
