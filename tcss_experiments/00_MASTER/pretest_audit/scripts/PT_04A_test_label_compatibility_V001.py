#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd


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


def import_file(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# Frozen protocol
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


expected_lock_sha = (
    DIGEST.read_text()
    .strip()
    .split()[0]
)

actual_lock_sha = sha256_file(
    LOCK
)

if (
    expected_lock_sha
    != actual_lock_sha
):

    raise RuntimeError(
        "FINAL PROTOCOL LOCK HASH FAILURE"
    )


# ============================================================
# Required prior audits
# ============================================================

PT02 = (
    SUMMARY
    / "PT_02_TEST_SCHEMA_HASH_AUDIT_V001.json"
)

PT03C = (
    SUMMARY
    / "PT_03C_FROZEN_ARTIFACT_INTEGRITY_V001.json"
)


for p in [
    PT02,
    PT03C,
]:

    if not p.exists():
        raise FileNotFoundError(p)


pt02 = json.loads(
    PT02.read_text()
)

pt03c = json.loads(
    PT03C.read_text()
)


if (
    pt02.get("status")
    != "PASS"
):

    raise RuntimeError(
        "PT_02 did not PASS."
    )


if (
    pt03c.get("status")
    != "PASS"
):

    raise RuntimeError(
        "PT_03C did not PASS."
    )


# ============================================================
# Frozen paths
# ============================================================

stage1_metadata = (
    pt03c[
        "stage1_current_metadata"
    ]
)

labels_dirs = sorted(
    set(
        x[
            "labels_dir"
        ]
        for x in stage1_metadata
    )
)

if len(labels_dirs) != 1:

    raise RuntimeError(
        "Frozen seeds have different labels_dir."
    )


LABELS_DIR = Path(
    labels_dirs[0]
)

TEST_PATH = Path(
    pt02[
        "files"
    ][
        "test"
    ][
        "path"
    ]
)

EXPECTED_TEST_SHA = (
    pt02[
        "files"
    ][
        "test"
    ][
        "sha256"
    ]
)

EXPECTED_TEST_N = int(
    pt02[
        "schema"
    ][
        "test"
    ][
        "record_count"
    ]
)


if EXPECTED_TEST_N != 14633:

    raise RuntimeError(
        f"Unexpected frozen test count: "
        f"{EXPECTED_TEST_N}"
    )


if (
    sha256_file(TEST_PATH)
    != EXPECTED_TEST_SHA
):

    raise RuntimeError(
        "TEST FILE CHANGED AFTER PT_02"
    )


# ============================================================
# Import exact production data logic
# ============================================================

STAGE1_SOURCE = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)


stage1 = import_file(
    "pt04a_stage1",
    STAGE1_SOURCE,
)


# ============================================================
# Audit label files for all three splits
# ============================================================

split_expected_counts = {
    "train":
        int(
            pt02[
                "schema"
            ][
                "train"
            ][
                "record_count"
            ]
        ),

    "val":
        int(
            pt02[
                "schema"
            ][
                "validation"
            ][
                "record_count"
            ]
        ),

    "test":
        EXPECTED_TEST_N,
}


label_records = {}


for split, expected_n in (
    split_expected_counts.items()
):

    path = (
        LABELS_DIR
        / f"content_labels_{split}.csv"
    )

    if not path.exists():

        raise FileNotFoundError(
            path
        )


    frame = pd.read_csv(
        path
    )


    if len(frame) != expected_n:

        raise RuntimeError(
            f"{split}: content-label rows "
            f"{len(frame)} != records {expected_n}"
        )


    if "content_label" in frame.columns:

        label_column = (
            "content_label"
        )

    elif "label" in frame.columns:

        label_column = "label"

    else:

        raise RuntimeError(
            f"{split}: no recognized label "
            f"column. Columns={list(frame.columns)}"
        )


    index_present = (
        "index"
        in frame.columns
    )


    if index_present:

        if frame[
            "index"
        ].isna().any():

            raise RuntimeError(
                f"{split}: null index values."
            )


        if not frame[
            "index"
        ].is_unique:

            raise RuntimeError(
                f"{split}: duplicate index values."
            )


        expected_indices = np.arange(
            expected_n,
            dtype=np.int64,
        )

        actual_indices = (
            frame[
                "index"
            ]
            .sort_values()
            .to_numpy(
                dtype=np.int64
            )
        )


        if not np.array_equal(
            actual_indices,
            expected_indices,
        ):

            raise RuntimeError(
                f"{split}: index coverage is "
                f"not exactly 0..{expected_n-1}"
            )


    labels = (
        frame[
            label_column
        ]
        .to_numpy()
    )


    if pd.isna(
        labels
    ).any():

        raise RuntimeError(
            f"{split}: null content labels."
        )


    labels = labels.astype(
        np.int64
    )


    if (
        labels.min() < 0
        or labels.max() >= 50
    ):

        raise RuntimeError(
            f"{split}: content-label range "
            f"{labels.min()}..{labels.max()} "
            f"is outside 0..49"
        )


    # Exact production loader.
    production_labels = (
        stage1.load_content_labels(
            LABELS_DIR,
            split,
        )
    )


    if len(
        production_labels
    ) != expected_n:

        raise RuntimeError(
            f"{split}: production loader "
            f"returned {len(production_labels)} "
            f"labels, expected {expected_n}"
        )


    # Reproduce the production sorting rule.
    comparison_frame = frame.copy()

    if "index" in (
        comparison_frame.columns
    ):

        comparison_frame = (
            comparison_frame
            .sort_values(
                "index"
            )
        )


    expected_loaded = (
        comparison_frame[
            label_column
        ]
        .astype(int)
        .to_numpy()
    )


    if not np.array_equal(
        production_labels,
        expected_loaded,
    ):

        raise RuntimeError(
            f"{split}: production label "
            f"loader mismatch."
        )


    label_records[
        split
    ] = {
        "path":
            str(
                path.resolve()
            ),

        "sha256":
            sha256_file(
                path
            ),

        "rows":
            int(
                len(frame)
            ),

        "columns":
            list(
                frame.columns
            ),

        "label_column":
            label_column,

        "index_present":
            index_present,

        "index_unique":
            (
                bool(
                    frame[
                        "index"
                    ].is_unique
                )
                if index_present
                else None
            ),

        "label_min":
            int(
                production_labels.min()
            ),

        "label_max":
            int(
                production_labels.max()
            ),

        "unique_content_labels":
            int(
                len(
                    np.unique(
                        production_labels
                    )
                )
            ),

        "null_labels":
            0,

        "production_loader_match":
            True,
    }


# ============================================================
# Build exact test dataset WITHOUT tokenization/model inference
# ============================================================

test_records = stage1.load_records(
    TEST_PATH
)

test_content_labels = (
    stage1.load_content_labels(
        LABELS_DIR,
        "test",
    )
)


test_dataset = (
    stage1.PersonaContentDataset(
        test_records,
        test_content_labels,
    )
)


if len(test_dataset) != EXPECTED_TEST_N:

    raise RuntimeError(
        "Test dataset length mismatch."
    )


persona = (
    test_dataset.persona_labels
)


if (
    persona.min() < 0
    or persona.max() >= 200
):

    raise RuntimeError(
        f"Test persona label range "
        f"{persona.min()}..{persona.max()} "
        f"is outside 0..199"
    )


if (
    test_dataset.content_labels.min() < 0
    or test_dataset.content_labels.max() >= 50
):

    raise RuntimeError(
        "Test content label range invalid."
    )


empty_text_count = sum(
    not str(x).strip()
    for x in test_dataset.texts
)


if empty_text_count != 0:

    raise RuntimeError(
        f"Test contains {empty_text_count} "
        f"empty texts."
    )


# ============================================================
# Save audit
# ============================================================

audit = {

    "audit":
        "PT_04A_TEST_LABEL_COMPATIBILITY",

    "version":
        "V001",

    "status":
        "PASS",

    "final_protocol_lock_verified":
        True,

    "final_protocol_lock_sha256":
        actual_lock_sha,

    "labels_dir":
        str(
            LABELS_DIR
        ),

    "label_files":
        label_records,

    "test_dataset": {
        "records":
            int(
                len(test_dataset)
            ),

        "persona_label_min":
            int(
                persona.min()
            ),

        "persona_label_max":
            int(
                persona.max()
            ),

        "unique_persona_labels":
            int(
                len(
                    np.unique(
                        persona
                    )
                )
            ),

        "content_label_min":
            int(
                test_dataset
                .content_labels
                .min()
            ),

        "content_label_max":
            int(
                test_dataset
                .content_labels
                .max()
            ),

        "unique_content_labels":
            int(
                len(
                    np.unique(
                        test_dataset
                        .content_labels
                    )
                )
            ),

        "empty_text_count":
            int(
                empty_text_count
            ),
    },

    "duplicate_records_removed":
        False,

    "test_model_inference":
        False,

    "representations_computed":
        False,

    "predictions_computed":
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
    / "PT_04A_TEST_LABEL_COMPATIBILITY_V001.json"
)

out.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


print()
print("=" * 112)
print("PT_04A — TEST LABEL COMPATIBILITY")
print("=" * 112)

print(
    "FINAL PROTOCOL SHA256       : PASS"
)

print(
    "LABELS DIR                  :",
    LABELS_DIR
)

print()


for split in [
    "train",
    "val",
    "test",
]:

    x = label_records[
        split
    ]

    print(
        f"{split.upper():5s} LABEL FILE"
    )

    print(
        f"  rows                      : "
        f"{x['rows']}"
    )

    print(
        f"  label column              : "
        f"{x['label_column']}"
    )

    print(
        f"  index present             : "
        f"{x['index_present']}"
    )

    print(
        f"  content range             : "
        f"{x['label_min']}..{x['label_max']}"
    )

    print(
        f"  unique content labels     : "
        f"{x['unique_content_labels']}"
    )

    print(
        f"  production loader match   : "
        f"{x['production_loader_match']}"
    )

    print(
        f"  SHA256                    : "
        f"{x['sha256']}"
    )

    print()


print(
    "TEST DATASET RECORDS         :",
    len(test_dataset)
)

print(
    "TEST PERSONA RANGE           :",
    f"{persona.min()}..{persona.max()}"
)

print(
    "TEST UNIQUE PERSONAS         :",
    len(
        np.unique(
            persona
        )
    )
)

print(
    "TEST CONTENT RANGE           :",
    (
        f"{test_dataset.content_labels.min()}"
        f".."
        f"{test_dataset.content_labels.max()}"
    )
)

print(
    "TEST UNIQUE CONTENT LABELS   :",
    len(
        np.unique(
            test_dataset.content_labels
        )
    )
)

print(
    "TEST EMPTY TEXTS             :",
    empty_text_count
)

print()

print(
    "DUPLICATE RECORDS REMOVED    : FALSE"
)

print(
    "MODEL INFERENCE              : FALSE"
)

print(
    "REPRESENTATIONS COMPUTED     : FALSE"
)

print(
    "PREDICTIONS COMPUTED         : FALSE"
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
    "PT_04A STATUS                : PASS"
)

print("=" * 112)

print()
print("SAVED:", out)
