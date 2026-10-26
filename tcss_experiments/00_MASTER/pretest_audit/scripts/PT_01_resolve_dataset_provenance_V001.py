#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

SUMMARY = PT / "summary"
SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Frozen protocol verification
# ============================================================

LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

DIGEST = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256"
)


def sha256_file(path, block=16 * 1024 * 1024):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


if not LOCK.exists():
    raise FileNotFoundError(LOCK)

if not DIGEST.exists():
    raise FileNotFoundError(DIGEST)


expected_hash = (
    DIGEST.read_text()
    .strip()
    .split()[0]
)

actual_hash = sha256_file(
    LOCK
)

if actual_hash != expected_hash:

    raise RuntimeError(
        "FINAL PROTOCOL LOCK SHA256 MISMATCH"
    )


# ============================================================
# Load production Stage-1 module
# ============================================================

STAGE1_SOURCE = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)

if not STAGE1_SOURCE.exists():
    raise FileNotFoundError(
        STAGE1_SOURCE
    )


spec = importlib.util.spec_from_file_location(
    "frozen_stage1",
    STAGE1_SOURCE,
)

if (
    spec is None
    or spec.loader is None
):
    raise RuntimeError(
        "Could not import Stage-1 source."
    )


stage1 = importlib.util.module_from_spec(
    spec
)

sys.modules[
    spec.name
] = stage1

spec.loader.exec_module(
    stage1
)


if not hasattr(
    stage1,
    "find_split_file"
):
    raise RuntimeError(
        "Production Stage-1 source lacks "
        "find_split_file()."
    )


# ============================================================
# Recover data_dir from each frozen Stage-1 checkpoint
# ============================================================

seed_records = []

data_dirs = []


for seed in [
    42,
    43,
    44,
]:

    checkpoint = (
        ROOT
        / "stage1_checkpoints"
        / f"selected_persona_teacher_seed{seed}.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            checkpoint
        )


    ckpt = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )


    if not isinstance(
        ckpt,
        dict
    ):
        raise RuntimeError(
            f"S{seed}: checkpoint is not a dict."
        )


    args = ckpt.get(
        "args"
    )

    if args is None:

        raise RuntimeError(
            f"S{seed}: checkpoint has no `args`."
        )


    if hasattr(
        args,
        "__dict__"
    ):
        args = vars(args)


    if not isinstance(
        args,
        dict
    ):
        raise RuntimeError(
            f"S{seed}: unsupported args type: "
            f"{type(args)}"
        )


    if "data_dir" not in args:

        raise RuntimeError(
            f"S{seed}: args has no data_dir."
        )


    data_dir = Path(
        args["data_dir"]
    ).expanduser()


    if not data_dir.exists():

        raise FileNotFoundError(
            f"S{seed} data_dir does not exist: "
            f"{data_dir}"
        )


    data_dir = data_dir.resolve()

    data_dirs.append(
        str(data_dir)
    )


    seed_records.append(
        {
            "seed":
                seed,

            "stage1_checkpoint":
                str(checkpoint),

            "data_dir":
                str(data_dir),
        }
    )


# All selected model seeds must refer to the same dataset.
unique_data_dirs = sorted(
    set(data_dirs)
)

if len(
    unique_data_dirs
) != 1:

    raise RuntimeError(
        "Frozen Stage-1 seeds refer to different "
        f"dataset directories: {unique_data_dirs}"
    )


DATA_DIR = Path(
    unique_data_dirs[0]
)


# ============================================================
# Resolve splits with EXACT production logic
# ============================================================

train_file = stage1.find_split_file(
    DATA_DIR,
    "train",
)

val_file = stage1.find_split_file(
    DATA_DIR,
    "val",
)


# Important:
# This resolves the filename only.
# It does NOT call load_records().
try:

    test_file = stage1.find_split_file(
        DATA_DIR,
        "test",
    )

    test_resolved = True

except Exception as e:

    test_file = None
    test_resolved = False
    test_resolution_error = repr(e)


# ============================================================
# File metadata ONLY — no record loading
# ============================================================

def metadata(path):

    path = Path(path)

    st = path.stat()

    return {
        "path":
            str(
                path.resolve()
            ),

        "exists":
            True,

        "size_bytes":
            int(
                st.st_size
            ),

        "suffix":
            path.suffix.lower(),
    }


split_metadata = {
    "train":
        metadata(
            train_file
        ),

    "validation":
        metadata(
            val_file
        ),

    "test":
        (
            metadata(
                test_file
            )
            if test_resolved
            else None
        ),
}


# ============================================================
# Dataset-directory inventory: names only
# ============================================================

directory_entries = []


for p in sorted(
    DATA_DIR.iterdir(),
    key=lambda x: x.name,
):

    directory_entries.append(
        {
            "name":
                p.name,

            "is_file":
                p.is_file(),

            "is_directory":
                p.is_dir(),

            "size_bytes":
                (
                    int(
                        p.stat().st_size
                    )
                    if p.is_file()
                    else None
                ),
        }
    )


# ============================================================
# Status
# ============================================================

status = {
    "audit":
        "PT_01_DATASET_PROVENANCE_RESOLUTION",

    "version":
        "V001",

    "status":
        (
            "PASS"
            if test_resolved
            else "BLOCKED_TEST_NOT_RESOLVED"
        ),

    "final_protocol_lock_sha256":
        actual_hash,

    "final_protocol_lock_verified":
        True,

    "stage1_seed_records":
        seed_records,

    "all_seeds_same_data_dir":
        True,

    "canonical_data_dir":
        str(DATA_DIR),

    "split_metadata":
        split_metadata,

    "test_split_resolved":
        test_resolved,

    "test_resolution_error":
        (
            None
            if test_resolved
            else test_resolution_error
        ),

    "directory_entries":
        directory_entries,

    "test_records_loaded":
        False,

    "test_labels_inspected":
        False,

    "model_loaded_for_inference":
        False,

    "representations_computed":
        False,

    "test_metrics_computed":
        False,

    "model_retrained":
        False,

    "protocol_modified":
        False,
}


out = (
    SUMMARY
    / "PT_01_DATASET_PROVENANCE_V001.json"
)

out.write_text(
    json.dumps(
        status,
        indent=2
    ) + "\n"
)


print()
print("=" * 108)
print("PT_01 — DATASET PROVENANCE RESOLUTION")
print("=" * 108)

print(
    "FINAL PROTOCOL SHA256       : PASS"
)

print(
    "S42 DATA DIR                :",
    data_dirs[0]
)

print(
    "S43 DATA DIR                :",
    data_dirs[1]
)

print(
    "S44 DATA DIR                :",
    data_dirs[2]
)

print(
    "ALL SEEDS SAME DATA DIR     : TRUE"
)

print()

print(
    "TRAIN FILE                  :",
    train_file
)

print(
    "VALIDATION FILE             :",
    val_file
)

print(
    "TEST FILE                   :",
    (
        test_file
        if test_resolved
        else "NOT RESOLVED"
    )
)

print(
    "TEST SPLIT RESOLVED         :",
    test_resolved
)

print()

print(
    "TEST RECORDS LOADED         : FALSE"
)

print(
    "TEST LABELS INSPECTED       : FALSE"
)

print(
    "MODEL INFERENCE             : FALSE"
)

print(
    "TEST METRICS                : FALSE"
)

print(
    "PROTOCOL MODIFIED           : FALSE"
)

print(
    "MODEL RETRAINED             : FALSE"
)

print("=" * 108)


print()
print("=" * 108)
print("DATASET DIRECTORY ENTRIES")
print("=" * 108)

for x in directory_entries:

    type_name = (
        "FILE"
        if x["is_file"]
        else "DIR "
    )

    size = (
        x["size_bytes"]
        if x["size_bytes"] is not None
        else "-"
    )

    print(
        f"{type_name} | "
        f"{str(size):>14s} | "
        f"{x['name']}"
    )

print("=" * 108)

print()
print("SAVED:", out)


if not test_resolved:
    raise SystemExit(2)
