#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

SUMMARY = PT / "summary"
TABLES = PT / "tables"

SUMMARY.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helpers
# ============================================================

def sha256_file(path, block=16 * 1024 * 1024):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def current_record(locked):

    path = Path(
        locked["path"]
    )

    exists = path.exists()

    current_hash = (
        sha256_file(path)
        if exists
        else None
    )

    locked_hash = locked[
        "sha256"
    ]

    return {
        "role":
            locked.get("role"),

        "path":
            str(path),

        "exists":
            exists,

        "locked_sha256":
            locked_hash,

        "current_sha256":
            current_hash,

        "sha256_match":
            (
                exists
                and
                current_hash
                == locked_hash
            ),
    }


def normalize_args(args):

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
            f"Unexpected checkpoint args type: "
            f"{type(args)}"
        )

    return args


def split_file_metadata(
    data_dir,
    filename,
):

    p = Path(
        data_dir
    ) / filename

    if not p.exists():

        return {
            "path":
                str(p),

            "exists":
                False,

            "size_bytes":
                None,

            "sha256":
                None,
        }

    return {
        "path":
            str(
                p.resolve()
            ),

        "exists":
            True,

        "size_bytes":
            int(
                p.stat().st_size
            ),

        "sha256":
            sha256_file(p),
    }


# ============================================================
# Verify immutable protocol file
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

if not LOCK.exists():
    raise FileNotFoundError(LOCK)

if not DIGEST.exists():
    raise FileNotFoundError(DIGEST)


expected_lock_sha = (
    DIGEST.read_text()
    .strip()
    .split()[0]
)

current_lock_sha = sha256_file(
    LOCK
)

if (
    current_lock_sha
    != expected_lock_sha
):

    raise RuntimeError(
        "FINAL PROTOCOL LOCK HASH FAILURE"
    )


lock = json.loads(
    LOCK.read_text()
)


# ============================================================
# PT_01 and PT_02 provenance
# ============================================================

PT01 = (
    SUMMARY
    / "PT_01_DATASET_PROVENANCE_V001.json"
)

PT02 = (
    SUMMARY
    / "PT_02_TEST_SCHEMA_HASH_AUDIT_V001.json"
)

for p in [PT01, PT02]:

    if not p.exists():
        raise FileNotFoundError(p)


pt01 = json.loads(
    PT01.read_text()
)

pt02 = json.loads(
    PT02.read_text()
)


if pt01.get("status") != "PASS":
    raise RuntimeError(
        "PT_01 was not PASS."
    )

if pt02.get("status") != "PASS":
    raise RuntimeError(
        "PT_02 was not PASS."
    )


pt01_data_dir = Path(
    pt01[
        "canonical_data_dir"
    ]
).resolve()


pt02_test_hash = (
    pt02[
        "files"
    ][
        "test"
    ][
        "sha256"
    ]
)


# ============================================================
# Re-hash ALL frozen checkpoints
# ============================================================

checkpoint_audit = [
    current_record(x)
    for x in lock[
        "selected_checkpoint_chain"
    ]
]


checkpoint_hash_pass = all(
    x[
        "sha256_match"
    ]
    for x in checkpoint_audit
)


# ============================================================
# Re-hash frozen production source
# ============================================================

source_audit = [
    current_record(x)
    for x in lock[
        "canonical_source_files"
    ]
]


source_hash_pass = all(
    x[
        "sha256_match"
    ]
    for x in source_audit
)


# ============================================================
# Re-hash frozen external attackers
# ============================================================

attacker_audit = [
    current_record(x)
    for x in lock[
        "frozen_external_attackers"
    ]
]


attacker_hash_pass = all(
    x[
        "sha256_match"
    ]
    for x in attacker_audit
)


# ============================================================
# Read CURRENT Stage-1 checkpoint metadata
# ============================================================

stage1_metadata = []


for seed in [42, 43, 44]:

    p = (
        ROOT
        / "stage1_checkpoints"
        / f"selected_persona_teacher_seed{seed}.pt"
    )

    if not p.exists():
        raise FileNotFoundError(p)


    ckpt = torch.load(
        p,
        map_location="cpu",
        weights_only=False,
    )


    args = normalize_args(
        ckpt.get(
            "args",
            {}
        )
    )


    data_dir = Path(
        args[
            "data_dir"
        ]
    ).resolve()

    labels_dir = Path(
        args[
            "labels_dir"
        ]
    ).resolve()


    stage1_metadata.append(
        {
            "seed":
                seed,

            "checkpoint":
                str(p),

            "checkpoint_sha256":
                sha256_file(p),

            "data_dir":
                str(data_dir),

            "labels_dir":
                str(labels_dir),

            "model_name":
                args.get(
                    "model_name"
                ),

            "max_length":
                args.get(
                    "max_length"
                ),

            "num_persona_classes":
                args.get(
                    "num_persona_classes"
                ),

            "num_content_classes":
                args.get(
                    "num_content_classes"
                ),
        }
    )


current_data_dirs = sorted(
    set(
        x[
            "data_dir"
        ]
        for x in stage1_metadata
    )
)

current_labels_dirs = sorted(
    set(
        x[
            "labels_dir"
        ]
        for x in stage1_metadata
    )
)


all_stage1_same_data_dir = (
    len(
        current_data_dirs
    )
    == 1
)

all_stage1_same_labels_dir = (
    len(
        current_labels_dirs
    )
    == 1
)


if not all_stage1_same_data_dir:

    raise RuntimeError(
        "Stage-1 seeds currently have "
        "different data_dir values."
    )


if not all_stage1_same_labels_dir:

    raise RuntimeError(
        "Stage-1 seeds currently have "
        "different labels_dir values."
    )


current_data_dir = Path(
    current_data_dirs[0]
)


# ============================================================
# Compare PT_01 data directory vs current checkpoint directory
# ============================================================

path_exact_match = (
    pt01_data_dir
    == current_data_dir
)


candidate_dirs = {
    "PT01_RECORDED":
        pt01_data_dir,

    "CURRENT_CHECKPOINT":
        current_data_dir,
}


dataset_copies = {}


for name, directory in (
    candidate_dirs.items()
):

    dataset_copies[
        name
    ] = {
        "data_dir":
            str(directory),

        "directory_exists":
            directory.exists(),

        "train":
            split_file_metadata(
                directory,
                "train.json",
            ),

        "validation":
            split_file_metadata(
                directory,
                "val.json",
            ),

        "test":
            split_file_metadata(
                directory,
                "test.json",
            ),
    }


# ============================================================
# Byte-level split identity across the two locations
# ============================================================

split_identity = {}


for split in [
    "train",
    "validation",
    "test",
]:

    a = dataset_copies[
        "PT01_RECORDED"
    ][
        split
    ]

    b = dataset_copies[
        "CURRENT_CHECKPOINT"
    ][
        split
    ]


    split_identity[
        split
    ] = {
        "both_exist":
            (
                a["exists"]
                and
                b["exists"]
            ),

        "sha256_identical":
            (
                a["exists"]
                and
                b["exists"]
                and
                a["sha256"]
                == b["sha256"]
            ),

        "pt01_sha256":
            a[
                "sha256"
            ],

        "current_checkpoint_sha256":
            b[
                "sha256"
            ],
    }


all_dataset_files_identical = all(
    split_identity[
        x
    ][
        "sha256_identical"
    ]
    for x in [
        "train",
        "validation",
        "test",
    ]
)


# PT_02 must correspond to the PT_01 test file.
pt02_test_hash_consistent = (
    dataset_copies[
        "PT01_RECORDED"
    ][
        "test"
    ][
        "sha256"
    ]
    == pt02_test_hash
)


# ============================================================
# Classification
# ============================================================

if not checkpoint_hash_pass:

    classification = (
        "BLOCKED_FROZEN_CHECKPOINT_HASH_MISMATCH"
    )

    status = "BLOCKED"


elif not source_hash_pass:

    classification = (
        "BLOCKED_FROZEN_SOURCE_HASH_MISMATCH"
    )

    status = "BLOCKED"


elif not attacker_hash_pass:

    classification = (
        "BLOCKED_FROZEN_ATTACKER_HASH_MISMATCH"
    )

    status = "BLOCKED"


elif path_exact_match:

    classification = (
        "PASS_EXACT_DATA_PATH_MATCH"
    )

    status = "PASS"


elif all_dataset_files_identical:

    classification = (
        "PASS_PATH_DIFFERS_BUT_DATA_BYTES_IDENTICAL"
    )

    status = "PASS"


else:

    classification = (
        "BLOCKED_DATA_PATH_AND_CONTENT_DIFFER"
    )

    status = "BLOCKED"


if not pt02_test_hash_consistent:

    classification = (
        "BLOCKED_PT02_TEST_HASH_INCONSISTENT"
    )

    status = "BLOCKED"


# ============================================================
# Save
# ============================================================

audit = {
    "audit":
        "PT_03C_FROZEN_ARTIFACT_INTEGRITY",

    "version":
        "V001",

    "status":
        status,

    "classification":
        classification,

    "final_protocol_lock_sha256":
        current_lock_sha,

    "final_protocol_lock_verified":
        True,

    "frozen_checkpoint_hash_pass":
        checkpoint_hash_pass,

    "frozen_source_hash_pass":
        source_hash_pass,

    "frozen_attacker_hash_pass":
        attacker_hash_pass,

    "checkpoint_audit":
        checkpoint_audit,

    "source_audit":
        source_audit,

    "attacker_audit":
        attacker_audit,

    "stage1_current_metadata":
        stage1_metadata,

    "all_stage1_same_data_dir":
        all_stage1_same_data_dir,

    "all_stage1_same_labels_dir":
        all_stage1_same_labels_dir,

    "pt01_recorded_data_dir":
        str(
            pt01_data_dir
        ),

    "current_checkpoint_data_dir":
        str(
            current_data_dir
        ),

    "path_exact_match":
        path_exact_match,

    "dataset_copies":
        dataset_copies,

    "cross_location_split_identity":
        split_identity,

    "all_dataset_files_byte_identical":
        all_dataset_files_identical,

    "PT02_test_hash_consistent":
        pt02_test_hash_consistent,

    "test_model_inference":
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
    / "PT_03C_FROZEN_ARTIFACT_INTEGRITY_V001.json"
)

out.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 116)
print("PT_03C — FROZEN ARTIFACT INTEGRITY")
print("=" * 116)

print(
    "FINAL PROTOCOL LOCK          : PASS"
)

print(
    "12 FROZEN CHECKPOINT HASHES  :",
    "PASS"
    if checkpoint_hash_pass
    else "FAIL"
)

print(
    "FROZEN SOURCE HASHES         :",
    "PASS"
    if source_hash_pass
    else "FAIL"
)

print(
    "FROZEN ATTACKER HASHES       :",
    "PASS"
    if attacker_hash_pass
    else "FAIL"
)

print()

for row in stage1_metadata:

    print(
        f"S{row['seed']} DATA DIR : "
        f"{row['data_dir']}"
    )

    print(
        f"S{row['seed']} LABELS   : "
        f"{row['labels_dir']}"
    )

print()

print(
    "PT_01 DATA DIR               :",
    pt01_data_dir
)

print(
    "CURRENT CHECKPOINT DATA DIR  :",
    current_data_dir
)

print(
    "PATH EXACT MATCH             :",
    path_exact_match
)

print()

for split in [
    "train",
    "validation",
    "test",
]:

    print(
        f"{split.upper():10s} "
        f"BYTE-IDENTICAL ACROSS PATHS : "
        f"{split_identity[split]['sha256_identical']}"
    )

print()

print(
    "ALL DATA FILES IDENTICAL     :",
    all_dataset_files_identical
)

print(
    "PT_02 TEST HASH CONSISTENT   :",
    pt02_test_hash_consistent
)

print()

print(
    "CLASSIFICATION               :",
    classification
)

print(
    "MODEL INFERENCE              : FALSE"
)

print(
    "TEST METRICS                 : FALSE"
)

print(
    "MODEL RETRAINED              : FALSE"
)

print(
    "PROTOCOL MODIFIED            : FALSE"
)

print(
    "PT_03C STATUS                :",
    status
)

print("=" * 116)

print()
print("SAVED:", out)


if status != "PASS":
    raise SystemExit(2)
