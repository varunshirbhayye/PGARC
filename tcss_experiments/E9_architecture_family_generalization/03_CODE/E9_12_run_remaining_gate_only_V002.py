#!/usr/bin/env python3

from pathlib import Path
import subprocess
import hashlib
import json
import os
import time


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
    / "E9_11_train_gate_only_from_frozen_rep_V002.py"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_11_GATE_ONLY_V002"
)

LOG_ROOT = (
    E9
    / "logs"
)

CONTENT_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.json"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

STAGE2_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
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


def paths_for(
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
        / "selected_gate_epoch04.pt"
    )

    history = (
        run_dir
        / "training_history.csv"
    )

    log = (
        LOG_ROOT
        /
        (
            f"E9_11_GATE_"
            f"{condition}_S{seed}_V002.log"
        )
    )

    return (
        run_dir,
        manifest,
        checkpoint,
        history,
        log,
    )


def verify_complete(
    condition,
    seed,
):

    (
        run_dir,
        manifest_path,
        checkpoint_path,
        history_path,
        log_path,
    ) = paths_for(
        condition,
        seed,
    )


    if not manifest_path.exists():

        return False


    for path in (
        checkpoint_path,
        history_path,
    ):

        if not path.exists():

            raise RuntimeError(
                "Manifest exists but required "
                f"artifact is missing:\n{path}"
            )


    m = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )


    if m.get("status") != "PASS":

        raise RuntimeError(
            f"Non-PASS manifest:\n"
            f"{manifest_path}"
        )


    if m.get("version") != "V002":

        raise RuntimeError(
            f"Not a V002 gate run:\n"
            f"{manifest_path}"
        )


    if m.get("condition") != condition:

        raise RuntimeError(
            f"Condition mismatch:\n"
            f"{manifest_path}"
        )


    if int(m.get("seed")) != seed:

        raise RuntimeError(
            f"Seed mismatch:\n"
            f"{manifest_path}"
        )


    if int(m.get("selected_epoch")) != 4:

        raise RuntimeError(
            f"Selected epoch is not 4:\n"
            f"{manifest_path}"
        )


    if (
        m.get(
            "validation_used_for_epoch_selection"
        )
        is not False
    ):

        raise RuntimeError(
            "Validation-driven checkpoint "
            f"selection detected:\n{manifest_path}"
        )


    if m.get("optimizer") != "Adam":

        raise RuntimeError(
            f"Unexpected gate optimizer:\n"
            f"{manifest_path}"
        )


    if m.get("legacy_test_used") is not False:

        raise RuntimeError(
            f"Unexpected test use:\n"
            f"{manifest_path}"
        )


    actual_sha = sha256(
        checkpoint_path
    )


    if (
        actual_sha
        !=
        m[
            "selected_checkpoint_sha256"
        ]
    ):

        raise RuntimeError(
            f"Checkpoint SHA mismatch:\n"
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
        "MAX_PARALLEL must be <= 3"
    )


for path in (
    TRAINER,
    CONTENT_LOCK,
    STAGE1_LOCK,
    STAGE2_LOCK,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


content_lock = json.loads(
    CONTENT_LOCK.read_text(
        encoding="utf-8"
    )
)

stage1_lock = json.loads(
    STAGE1_LOCK.read_text(
        encoding="utf-8"
    )
)

stage2_lock = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


if (
    content_lock["status"]
    !=
    "CONTENT_BASELINE_FROZEN"
):

    raise RuntimeError(
        "Content baseline is not frozen."
    )


if (
    stage1_lock["status"]
    !=
    "STAGE1_FROZEN"
):

    raise RuntimeError(
        "Stage1 is not frozen."
    )


if (
    stage2_lock["status"]
    !=
    "STAGE2_PROTOCOL_FROZEN"
):

    raise RuntimeError(
        "Stage2 protocol is not frozen."
    )


for name, obj in (

    (
        "content baseline",
        content_lock,
    ),

    (
        "stage1",
        stage1_lock,
    ),

    (
        "stage2",
        stage2_lock,
    ),

):

    if obj["legacy_test_used"] is not False:

        raise RuntimeError(
            f"Unexpected test use in {name} lock."
        )


# ================================================================
# DETERMINE PENDING RUNS
# ================================================================

pending = []


print("=" * 105)
print("E9 GATE-ONLY V002 LAUNCHER")
print("=" * 105)

print(
    "MAX_PARALLEL:",
    MAX_PARALLEL
)

print()


for condition, seed in JOBS:

    if verify_complete(
        condition,
        seed,
    ):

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
        history_path,
        log_path,
    ) = paths_for(
        condition,
        seed,
    )


    if run_dir.exists():

        raise RuntimeError(
            "Incomplete V002 gate run directory "
            "exists. Refusing reuse:\n"
            f"{run_dir}"
        )


    if log_path.exists():

        raise RuntimeError(
            "V002 log exists without a complete "
            "verified run. Refusing overwrite:\n"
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
    "PENDING JOBS:",
    len(pending)
)


for condition, seed, _ in pending:

    print(
        " ",
        condition,
        f"S{seed}",
    )


if not pending:

    print()
    print(
        "ALL NINE GATE V002 RUNS "
        "ALREADY COMPLETE"
    )

    raise SystemExit(0)


# ================================================================
# LAUNCHER
# ================================================================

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
        "-u",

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
        f"{condition} "
        f"S{seed} "
        f"PID={process.pid}",
        flush=True,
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

running = []

failure_seen = False


while queue or running:

    while (
        queue
        and
        len(running) < MAX_PARALLEL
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
                f"{condition} "
                f"S{seed} "
                f"return_code={rc}",
                flush=True,
            )

            print(
                "LOG:",
                item[
                    "log_path"
                ],
                flush=True,
            )

            failure_seen = True

            continue


        if not verify_complete(
            condition,
            seed,
        ):

            print(
                "FAIL: process returned 0 "
                "but canonical verification failed:",
                condition,
                f"S{seed}",
                flush=True,
            )

            failure_seen = True

            continue


        print(
            "PASS:",
            condition,
            f"S{seed}",
            flush=True,
        )


    running = still_running


    # No additional pending jobs after first failure.
    # Jobs already running are allowed to terminate normally.
    if failure_seen and not running:
        break


if failure_seen:

    print()
    print("=" * 105)
    print(
        "GATE V002 LAUNCHER ABORTED"
    )

    print(
        "No additional pending jobs were launched."
    )

    print("=" * 105)

    raise SystemExit(1)


print()
print("=" * 105)
print(
    "ALL E9 GATE-ONLY V002 RUNS COMPLETE"
)

print(
    "FIXED SELECTED EPOCH: 4"
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 105)
