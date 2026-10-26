#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import shlex
import json
import os
import sys
import traceback

import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

RUNS = E6 / "runs"
CACHE_ROOT = E6 / "cache" / "E6_05_V002"
SUMMARY = E6 / "summary"

CACHE_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)

BACKBONES = [
    "BERT",
    "DEBERTA",
]

SEEDS = [
    42,
    43,
    44,
]

ABLATIONS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

MAX_PARALLEL = int(
    os.environ.get(
        "MAX_PARALLEL",
        "3",
    )
)

if MAX_PARALLEL < 1 or MAX_PARALLEL > 3:
    raise RuntimeError(
        "MAX_PARALLEL must be between 1 and 3."
    )


def option_value(cmd, option):

    if option not in cmd:
        raise RuntimeError(
            f"Missing option {option}"
        )

    i = cmd.index(option)

    if i + 1 >= len(cmd):
        raise RuntimeError(
            f"No value after {option}"
        )

    return cmd[i + 1]


def replace_option(cmd, option, value):

    cmd = list(cmd)

    if option not in cmd:
        raise RuntimeError(
            f"Missing required option {option}"
        )

    i = cmd.index(option)

    cmd[i + 1] = str(value)

    return cmd


def load_manifest(path):

    return json.loads(
        path.read_text()
    )


def locate_rep(cache_dir, split):

    candidates = []

    for p in cache_dir.glob("*.npy"):

        name = p.name.upper()

        if split.upper() not in name:
            continue

        if "ZC_FINAL_ADVV2" not in name:
            continue

        if "RAW" in name:
            continue

        candidates.append(p)

    if len(candidates) != 1:

        raise RuntimeError(
            f"{cache_dir}: expected exactly one "
            f"{split} normalized ZC_FINAL_ADVV2 file; "
            f"found {[p.name for p in candidates]}"
        )

    return candidates[0]


def audit_cache(
    new_cache,
    reference_cache,
    final_checkpoint,
):

    required_identity = [
        "train_indices.npy",
        "val_indices.npy",
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
    ]

    for name in required_identity:

        new_path = (
            new_cache / name
        )

        ref_path = (
            reference_cache / name
        )

        if not new_path.exists():
            raise FileNotFoundError(
                new_path
            )

        if not ref_path.exists():
            raise FileNotFoundError(
                ref_path
            )

        new = np.load(
            new_path,
            allow_pickle=False,
        )

        ref = np.load(
            ref_path,
            allow_pickle=False,
        )

        if not np.array_equal(
            new,
            ref,
        ):
            raise RuntimeError(
                f"Identity mismatch: {name}"
            )

    train_rep_path = locate_rep(
        new_cache,
        "train",
    )

    val_rep_path = locate_rep(
        new_cache,
        "val",
    )

    train = np.load(
        train_rep_path,
        mmap_mode="r",
    )

    val = np.load(
        val_rep_path,
        mmap_mode="r",
    )

    if train.shape != (30000, 128):
        raise RuntimeError(
            f"Bad train shape: {train.shape}"
        )

    if val.shape != (10000, 128):
        raise RuntimeError(
            f"Bad val shape: {val.shape}"
        )

    if not np.isfinite(train).all():
        raise RuntimeError(
            "Non-finite train representation."
        )

    if not np.isfinite(val).all():
        raise RuntimeError(
            "Non-finite validation representation."
        )

    train_norm = np.linalg.norm(
        train,
        axis=1,
    )

    val_norm = np.linalg.norm(
        val,
        axis=1,
    )

    train_max_dev = float(
        np.max(
            np.abs(
                train_norm - 1.0
            )
        )
    )

    val_max_dev = float(
        np.max(
            np.abs(
                val_norm - 1.0
            )
        )
    )

    if train_max_dev > 1e-4:
        raise RuntimeError(
            f"Train zc not normalized: "
            f"max deviation {train_max_dev}"
        )

    if val_max_dev > 1e-4:
        raise RuntimeError(
            f"Val zc not normalized: "
            f"max deviation {val_max_dev}"
        )

    manifest_path = (
        new_cache
        / "cache_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    manifest = load_manifest(
        manifest_path
    )

    manifest_text = json.dumps(
        manifest,
        sort_keys=True,
    )

    if str(final_checkpoint) not in manifest_text:
        raise RuntimeError(
            "Ablation final checkpoint is not present "
            "in cache provenance manifest."
        )

    return {
        "train_representation":
            str(train_rep_path),

        "val_representation":
            str(val_rep_path),

        "train_shape":
            list(train.shape),

        "val_shape":
            list(val.shape),

        "train_norm_mean":
            float(
                train_norm.mean()
            ),

        "val_norm_mean":
            float(
                val_norm.mean()
            ),

        "train_norm_max_deviation":
            train_max_dev,

        "val_norm_max_deviation":
            val_max_dev,

        "sample_indices_identical":
            True,

        "persona_labels_identical":
            True,

        "content_labels_identical":
            True,

        "finite":
            True,

        "normalized":
            True,

        "checkpoint_provenance_verified":
            True,
    }


def run_one(
    backbone,
    seed,
    ablation,
):

    name = (
        f"{backbone}_S{seed}_{ablation}"
    )

    run_dir = (
        RUNS
        / (
            f"RUN_E6_05_{backbone}_"
            f"S{seed}_{ablation}_REPCACHE_V002"
        )
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        run_dir
        / "E6_05_REPCACHE_STATUS_V002.json"
    )

    new_cache = (
        CACHE_ROOT
        / backbone
        / f"S{seed}"
        / ablation
    )

    new_cache.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_checkpoint = (
        RUNS
        / (
            f"RUN_E6_05_{backbone}_"
            f"S{seed}_{ablation}_V001"
        )
        / "selected_linear_adv.pt"
    )

    if not final_checkpoint.exists():
        raise FileNotFoundError(
            final_checkpoint
        )

    # ========================================================
    # Exact validated E6_01 cache command for same
    # backbone and seed.
    # ========================================================

    reference_run = (
        RUNS
        / (
            f"RUN_E6_01_{backbone}_"
            f"S{seed}_REPCACHE_V002"
        )
    )

    reference_command_file = (
        reference_run
        / "command.txt"
    )

    if not reference_command_file.exists():
        raise FileNotFoundError(
            reference_command_file
        )

    command_text = (
        reference_command_file
        .read_text()
        .strip()
    )

    reference_cmd = shlex.split(
        command_text
    )

    # ========================================================
    # Extract leading shell-style environment assignments.
    #
    # Example E6_01 command:
    # CUDA_VISIBLE_DEVICES=0 python3 script.py ...
    #
    # subprocess.run(list) cannot execute an environment
    # assignment as argv[0], so move such assignments into env.
    # ========================================================

    reference_env = {}

    while reference_cmd:

        token = reference_cmd[0]

        if "=" not in token:
            break

        key, value = token.split(
            "=",
            1,
        )

        valid_key = (
            bool(key)
            and not key[0].isdigit()
            and all(
                c.isalnum() or c == "_"
                for c in key
            )
        )

        if not valid_key:
            break

        reference_env[key] = value

        reference_cmd = (
            reference_cmd[1:]
        )

    if not reference_cmd:
        raise RuntimeError(
            "Reference command contains no executable "
            "after environment assignments."
        )

    reference_cache = Path(
        option_value(
            reference_cmd,
            "--cache-dir",
        )
    )

    if not reference_cache.exists():
        raise FileNotFoundError(
            reference_cache
        )

    reference_final = Path(
        option_value(
            reference_cmd,
            "--final-checkpoint",
        )
    )

    # ========================================================
    # Modify ONLY final checkpoint + cache output.
    # ========================================================

    cmd = replace_option(
        reference_cmd,
        "--final-checkpoint",
        final_checkpoint,
    )

    cmd = replace_option(
        cmd,
        "--cache-dir",
        new_cache,
    )

    # Confirm seed stays untouched.
    if "--seed" in cmd:

        command_seed = int(
            option_value(
                cmd,
                "--seed",
            )
        )

        if command_seed != seed:
            raise RuntimeError(
                f"Seed mismatch: "
                f"{command_seed} != {seed}"
            )

    # Ensure test is not introduced.
    joined_lower = " ".join(
        cmd
    ).lower()

    if "--test" in joined_lower:
        raise RuntimeError(
            "Unexpected test argument."
        )

    # ========================================================
    # Resume verified completed cache.
    # ========================================================

    if status_path.exists():

        try:

            existing = json.loads(
                status_path.read_text()
            )

            if (
                existing.get("status")
                == "DONE"
                and existing.get(
                    "audit_passed"
                )
                is True
            ):

                audit_cache(
                    new_cache,
                    reference_cache,
                    final_checkpoint,
                )

                print(
                    f"[RESUME SKIP] {name}",
                    flush=True,
                )

                return {
                    "name": name,
                    "status": "DONE",
                    "resumed": True,
                }

        except Exception:
            pass

    running_status = {
        "experiment": "E6",
        "subexperiment": "E6_05",
        "phase": "representation_cache",
        "version": "V002",

        "backbone": backbone,
        "seed": seed,
        "ablation": ablation,

        "status": "RUNNING",

        "source_reference_command":
            str(reference_command_file),

        "reference_cache":
            str(reference_cache),

        "reference_full_checkpoint":
            str(reference_final),

        "ablation_final_checkpoint":
            str(final_checkpoint),

        "cache_dir":
            str(new_cache),

        "test_split_used": False,
    }

    status_path.write_text(
        json.dumps(
            running_status,
            indent=2,
        )
        + "\n"
    )

    provenance_cmd = (
        [
            f"{key}={value}"
            for key, value
            in reference_env.items()
        ]
        + cmd
    )

    quoted_command = (
        shlex.join(
            provenance_cmd
        )
    )

    (
        run_dir
        / "command.txt"
    ).write_text(
        quoted_command + "\n"
    )

    log_path = (
        run_dir
        / "run.log"
    )

    print(
        f"[START] {name}",
        flush=True,
    )

    env = os.environ.copy()

    env[
        "TOKENIZERS_PARALLELISM"
    ] = "false"

    # Restore environment assignments from the exact
    # validated E6_01 reference command.
    env.update(
        reference_env
    )

    with log_path.open(
        "w"
    ) as log:

        proc = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )

    if proc.returncode != 0:

        failed = dict(
            running_status
        )

        failed[
            "status"
        ] = "FAILED"

        failed[
            "returncode"
        ] = proc.returncode

        failed[
            "log"
        ] = str(log_path)

        status_path.write_text(
            json.dumps(
                failed,
                indent=2,
            )
            + "\n"
        )

        raise RuntimeError(
            f"{name} cache builder failed "
            f"with RC={proc.returncode}. "
            f"See {log_path}"
        )

    # ========================================================
    # Strict cache audit
    # ========================================================

    audit = audit_cache(
        new_cache,
        reference_cache,
        final_checkpoint,
    )

    done_status = dict(
        running_status
    )

    done_status.update(
        {
            "status":
                "DONE",

            "returncode":
                0,

            "audit_passed":
                True,

            "test_split_used":
                False,

            "audit":
                audit,
        }
    )

    status_path.write_text(
        json.dumps(
            done_status,
            indent=2,
        )
        + "\n"
    )

    print(
        f"[DONE]  {name}",
        flush=True,
    )

    return {
        "name": name,
        "status": "DONE",
        "resumed": False,
    }


jobs = [
    (
        backbone,
        seed,
        ablation,
    )
    for backbone in BACKBONES
    for ablation in ABLATIONS
    for seed in SEEDS
]

assert len(jobs) == 30


print("=" * 88)
print("E6_05 REPRESENTATION CACHE PHASE")
print("=" * 88)
print("NEW CACHES      :", len(jobs))
print("MAX PARALLEL    :", MAX_PARALLEL)
print("TRAIN SAMPLES   : 30000")
print("VAL SAMPLES     : 10000")
print("REPRESENTATION  : normalized ZC_FINAL_ADVV2")
print("TEST USED       : FALSE")
print("=" * 88)


results = []
errors = []


with ThreadPoolExecutor(
    max_workers=MAX_PARALLEL
) as executor:

    futures = {
        executor.submit(
            run_one,
            backbone,
            seed,
            ablation,
        ): (
            backbone,
            seed,
            ablation,
        )
        for (
            backbone,
            seed,
            ablation,
        )
        in jobs
    }

    for future in as_completed(
        futures
    ):

        job = futures[
            future
        ]

        try:

            results.append(
                future.result()
            )

        except Exception as exc:

            errors.append(
                {
                    "backbone":
                        job[0],

                    "seed":
                        job[1],

                    "ablation":
                        job[2],

                    "error":
                        repr(exc),

                    "traceback":
                        traceback.format_exc(),
                }
            )

            print(
                "[FAILED]",
                job,
                repr(exc),
                flush=True,
            )


done = sum(
    r["status"] == "DONE"
    for r in results
)


summary = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_05",

    "phase":
        "representation_cache",

    "version":
        "V001",

    "status":
        (
            "DONE"
            if done == 30
            and len(errors) == 0
            else "FAILED"
        ),

    "expected_caches":
        30,

    "completed_caches":
        done,

    "failed_caches":
        len(errors),

    "max_parallel_processes":
        MAX_PARALLEL,

    "representation":
        "ZC_FINAL_ADVV2",

    "normalized":
        True,

    "train_samples":
        30000,

    "val_samples":
        10000,

    "identity_verified_against_E6_01":
        done == 30
        and len(errors) == 0,

    "test_split_used":
        False,

    "errors":
        errors,
}

summary_path = (
    SUMMARY
    / "E6_05_REPCACHE_PHASE_STATUS_V002.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 88)
print("E6_05 REPCACHE FINAL STATUS")
print("=" * 88)
print(
    "DONE             :",
    done,
    "/ 30",
)
print(
    "FAILED           :",
    len(errors),
)
print(
    "MAX PARALLEL     :",
    MAX_PARALLEL,
)
print(
    "INDEX IDENTITY   :",
    "PASS" if done == 30 and not errors else "FAILED",
)
print(
    "LABEL IDENTITY   :",
    "PASS" if done == 30 and not errors else "FAILED",
)
print(
    "NORMALIZED ZC    :",
    "PASS" if done == 30 and not errors else "FAILED",
)
print("TEST USED        : FALSE")
print("=" * 88)


if errors:
    sys.exit(1)

if done != 30:
    sys.exit(1)
