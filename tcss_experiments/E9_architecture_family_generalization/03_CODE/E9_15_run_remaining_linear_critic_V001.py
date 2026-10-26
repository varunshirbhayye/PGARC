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
    / "E9_14_train_linear_critic_from_frozen_rep_V001.py"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_14_LINEAR_CRITIC_V001"
)

LOG_ROOT = (
    E9
    / "logs"
)

GATE_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_GATE_LOCK_V002.json"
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
        / "selected_critic_epoch10.pt"
    )

    history = (
        run_dir
        / "linear_critic_history.csv"
    )

    z_train = (
        run_dir
        / "ZC_NORMALIZED_train.npy"
    )

    z_val = (
        run_dir
        / "ZC_NORMALIZED_val.npy"
    )

    log = (
        LOG_ROOT
        /
        (
            f"E9_14_CRITIC_"
            f"{condition}_S{seed}_V001.log"
        )
    )

    return (
        run_dir,
        manifest,
        checkpoint,
        history,
        z_train,
        z_val,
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
        z_train_path,
        z_val_path,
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
        z_train_path,
        z_val_path,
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
            f"Non-PASS run:\n"
            f"{manifest_path}"
        )


    if (
        m.get("stage")
        !=
        "linear_critic_warmstart"
    ):

        raise RuntimeError(
            f"Unexpected stage:\n"
            f"{manifest_path}"
        )


    if m.get("version") != "V001":

        raise RuntimeError(
            f"Unexpected version:\n"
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


    if int(m.get("critic_epochs")) != 10:

        raise RuntimeError(
            f"Critic epochs are not 10:\n"
            f"{manifest_path}"
        )


    if int(m.get("selected_epoch")) != 10:

        raise RuntimeError(
            f"Selected epoch is not 10:\n"
            f"{manifest_path}"
        )


    if (
        m.get(
            "validation_used_for_epoch_selection"
        )
        is not False
    ):

        raise RuntimeError(
            "Validation-driven critic selection "
            f"detected:\n{manifest_path}"
        )


    if m.get("optimizer") != "AdamW":

        raise RuntimeError(
            f"Unexpected optimizer:\n"
            f"{manifest_path}"
        )


    if m.get("legacy_test_used") is not False:

        raise RuntimeError(
            f"Unexpected test use:\n"
            f"{manifest_path}"
        )


    if abs(
        float(
            m["train_zc_norm_mean"]
        )
        -
        1.0
    ) > 1e-4:

        raise RuntimeError(
            f"Train zc norm failure:\n"
            f"{manifest_path}"
        )


    if abs(
        float(
            m["val_zc_norm_mean"]
        )
        -
        1.0
    ) > 1e-4:

        raise RuntimeError(
            f"Val zc norm failure:\n"
            f"{manifest_path}"
        )


    actual_checkpoint_sha = sha256(
        checkpoint_path
    )


    if (
        actual_checkpoint_sha
        !=
        m[
            "selected_checkpoint_sha256"
        ]
    ):

        raise RuntimeError(
            f"Checkpoint SHA mismatch:\n"
            f"{checkpoint_path}"
        )


    if (
        sha256(
            z_train_path
        )
        !=
        m[
            "zc_normalized_train_sha256"
        ]
    ):

        raise RuntimeError(
            f"Train zc SHA mismatch:\n"
            f"{z_train_path}"
        )


    if (
        sha256(
            z_val_path
        )
        !=
        m[
            "zc_normalized_val_sha256"
        ]
    ):

        raise RuntimeError(
            f"Val zc SHA mismatch:\n"
            f"{z_val_path}"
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
    GATE_LOCK,
    STAGE2_LOCK,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


gate = json.loads(
    GATE_LOCK.read_text(
        encoding="utf-8"
    )
)


stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


if gate["status"] != "GATE_FROZEN":

    raise RuntimeError(
        "Canonical gate is not frozen."
    )


if (
    gate["canonical_gate_execution"]
    !=
    "E9_11_GATE_ONLY_V002"
):

    raise RuntimeError(
        "Unexpected canonical gate execution."
    )


if (
    stage2["status"]
    !=
    "STAGE2_PROTOCOL_FROZEN"
):

    raise RuntimeError(
        "Stage2 protocol is not frozen."
    )


if (
    gate["legacy_test_used"]
    is not False
    or
    stage2["legacy_test_used"]
    is not False
):

    raise RuntimeError(
        "Unexpected test use in dependency lock."
    )


# ================================================================
# IDENTIFY PENDING JOBS
# ================================================================

pending = []


print("=" * 110)
print("E9 LINEAR CRITIC V001 LAUNCHER")
print("=" * 110)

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
        z_train_path,
        z_val_path,
        log_path,
    ) = paths_for(
        condition,
        seed,
    )


    if run_dir.exists():

        raise RuntimeError(
            "Incomplete critic run directory "
            "exists. Refusing automatic reuse:\n"
            f"{run_dir}"
        )


    if log_path.exists():

        raise RuntimeError(
            "Critic log exists without a "
            "verified complete run. "
            "Refusing overwrite:\n"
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
        "ALL NINE LINEAR CRITIC RUNS "
        "ALREADY COMPLETE"
    )

    raise SystemExit(0)


# ================================================================
# LAUNCH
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
                "but run verification failed:",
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


    if failure_seen and not running:
        break


if failure_seen:

    print()
    print("=" * 110)
    print(
        "LINEAR CRITIC LAUNCHER ABORTED"
    )

    print(
        "No further pending runs were launched."
    )

    print("=" * 110)

    raise SystemExit(1)


print()
print("=" * 110)
print(
    "ALL E9 LINEAR CRITIC V001 RUNS COMPLETE"
)

print(
    "FIXED SELECTED EPOCH: 10"
)

print(
    "VALIDATION USED FOR SELECTION: FALSE"
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 110)
