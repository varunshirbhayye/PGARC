#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import sys
from collections import Counter, defaultdict


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

SUMMARY = PT / "summary"
TABLES = PT / "tables"

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Frozen protocol integrity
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


expected_lock_hash = (
    DIGEST.read_text()
    .strip()
    .split()[0]
)

actual_lock_hash = sha256_file(
    LOCK
)

if actual_lock_hash != expected_lock_hash:

    raise RuntimeError(
        "FINAL PROTOCOL LOCK SHA256 MISMATCH"
    )


# ============================================================
# PT_01 provenance
# ============================================================

PT01 = (
    SUMMARY
    / "PT_01_DATASET_PROVENANCE_V001.json"
)

if not PT01.exists():
    raise FileNotFoundError(PT01)


pt01 = json.loads(
    PT01.read_text()
)


if (
    pt01.get("status")
    != "PASS"
):

    raise RuntimeError(
        f"PT_01 did not PASS: "
        f"{pt01.get('status')}"
    )


if not pt01.get(
    "test_split_resolved",
    False,
):

    raise RuntimeError(
        "PT_01 did not resolve test split."
    )


# ============================================================
# Import frozen production Stage-1 loading logic
# ============================================================

STAGE1_SOURCE = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)


spec = importlib.util.spec_from_file_location(
    "pt02_stage1",
    STAGE1_SOURCE,
)

if (
    spec is None
    or spec.loader is None
):

    raise RuntimeError(
        "Cannot import Stage-1 production source."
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
    "load_records"
):

    raise RuntimeError(
        "Production Stage-1 has no load_records()."
    )


# ============================================================
# Authoritative split paths from PT_01
# ============================================================

split_meta = pt01[
    "split_metadata"
]


FILES = {
    "train":
        Path(
            split_meta[
                "train"
            ][
                "path"
            ]
        ),

    "validation":
        Path(
            split_meta[
                "validation"
            ][
                "path"
            ]
        ),

    "test":
        Path(
            split_meta[
                "test"
            ][
                "path"
            ]
        ),
}


for split, path in FILES.items():

    if not path.exists():

        raise FileNotFoundError(
            f"{split}: {path}"
        )


# ============================================================
# File hashes BEFORE parsing
# ============================================================

file_records = {}


for split, path in FILES.items():

    file_records[
        split
    ] = {
        "path":
            str(
                path.resolve()
            ),

        "size_bytes":
            int(
                path.stat().st_size
            ),

        "sha256":
            sha256_file(
                path
            ),
    }


# ============================================================
# First controlled test read
#
# Uses the exact production load_records() implementation.
# ============================================================

records = {}


for split, path in FILES.items():

    x = stage1.load_records(
        path
    )

    if not isinstance(
        x,
        list
    ):

        raise RuntimeError(
            f"{split}: load_records did not "
            f"return a list."
        )

    if len(x) == 0:

        raise RuntimeError(
            f"{split}: zero records."
        )

    records[
        split
    ] = x


# ============================================================
# Schema audit
# ============================================================

def record_schema_summary(
    split_records
):

    type_counter = Counter(
        type(x).__name__
        for x in split_records
    )

    if set(
        type_counter
    ) != {
        "dict"
    }:

        raise RuntimeError(
            "All records must be dictionaries. "
            f"Observed={dict(type_counter)}"
        )


    key_sets = [
        frozenset(
            r.keys()
        )
        for r in split_records
    ]


    schema_counter = Counter(
        key_sets
    )


    union_keys = sorted(
        set().union(
            *key_sets
        )
    )

    intersection_keys = sorted(
        set.intersection(
            *[
                set(x)
                for x in key_sets
            ]
        )
    )


    field_types = defaultdict(
        Counter
    )

    null_counts = Counter()


    for r in split_records:

        for key in union_keys:

            if key not in r:

                field_types[
                    key
                ][
                    "<MISSING>"
                ] += 1

                continue


            value = r[
                key
            ]

            if value is None:

                null_counts[
                    key
                ] += 1

                field_types[
                    key
                ][
                    "NoneType"
                ] += 1

            else:

                field_types[
                    key
                ][
                    type(
                        value
                    ).__name__
                ] += 1


    return {
        "record_count":
            len(
                split_records
            ),

        "record_type_counts":
            dict(
                type_counter
            ),

        "unique_schema_count":
            len(
                schema_counter
            ),

        "schema_uniform":
            len(
                schema_counter
            ) == 1,

        "union_keys":
            union_keys,

        "intersection_keys":
            intersection_keys,

        "field_types":
            {
                k:
                    dict(v)
                for k, v
                in field_types.items()
            },

        "null_counts":
            {
                k:
                    int(
                        null_counts[
                            k
                        ]
                    )
                for k in union_keys
            },
    }


schema = {
    split:
        record_schema_summary(
            x
        )
    for split, x
    in records.items()
}


# ============================================================
# Cross-split schema compatibility
# ============================================================

train_keys = set(
    schema[
        "train"
    ][
        "union_keys"
    ]
)

val_keys = set(
    schema[
        "validation"
    ][
        "union_keys"
    ]
)

test_keys = set(
    schema[
        "test"
    ][
        "union_keys"
    ]
)


schema_compatible = (
    train_keys
    == val_keys
    == test_keys
)


# ============================================================
# Exact full-record overlap audit
#
# We hash canonicalized records but never print record values.
# ============================================================

def canonical_record_hash(
    record
):

    raw = json.dumps(
        record,
        sort_keys=True,
        ensure_ascii=False,
        separators=(
            ",",
            ":",
        ),
        default=str,
    ).encode(
        "utf-8"
    )

    return hashlib.sha256(
        raw
    ).hexdigest()


record_hashes = {}


for split, split_records in records.items():

    record_hashes[
        split
    ] = [
        canonical_record_hash(
            r
        )
        for r in split_records
    ]


hash_sets = {
    split:
        set(hashes)
    for split, hashes
    in record_hashes.items()
}


duplicate_within = {
    split:
        len(hashes)
        - len(
            set(hashes)
        )
    for split, hashes
    in record_hashes.items()
}


cross_overlap = {
    "train_validation":
        len(
            hash_sets[
                "train"
            ]
            &
            hash_sets[
                "validation"
            ]
        ),

    "train_test":
        len(
            hash_sets[
                "train"
            ]
            &
            hash_sets[
                "test"
            ]
        ),

    "validation_test":
        len(
            hash_sets[
                "validation"
            ]
            &
            hash_sets[
                "test"
            ]
        ),
}


# ============================================================
# Production loader provenance
# ============================================================

loader_provenance = {
    "module":
        str(
            STAGE1_SOURCE
        ),

    "function":
        "load_records",

    "signature":
        str(
            inspect.signature(
                stage1.load_records
            )
        ),

    "source_sha256":
        sha256_file(
            STAGE1_SOURCE
        ),
}


# ============================================================
# Hard compatibility checks
# ============================================================

all_uniform = all(
    schema[
        split
    ][
        "schema_uniform"
    ]
    for split in schema
)


if not all_uniform:

    raise RuntimeError(
        "At least one split has non-uniform record schema."
    )


if not schema_compatible:

    raise RuntimeError(
        "Train/validation/test schemas differ."
    )


# Exact-record leakage should not be silently accepted.
no_cross_split_exact_duplicates = (
    cross_overlap[
        "train_validation"
    ] == 0
    and
    cross_overlap[
        "train_test"
    ] == 0
    and
    cross_overlap[
        "validation_test"
    ] == 0
)


status_value = (
    "PASS"
    if (
        all_uniform
        and
        schema_compatible
        and
        no_cross_split_exact_duplicates
    )
    else
    "REVIEW_REQUIRED"
)


# ============================================================
# Save field summary table
# ============================================================

import pandas as pd


field_rows = []


for split in [
    "train",
    "validation",
    "test",
]:

    for key in schema[
        split
    ][
        "union_keys"
    ]:

        field_rows.append(
            {
                "split":
                    split,

                "field":
                    key,

                "types":
                    json.dumps(
                        schema[
                            split
                        ][
                            "field_types"
                        ][
                            key
                        ],
                        sort_keys=True,
                    ),

                "null_count":
                    schema[
                        split
                    ][
                        "null_counts"
                    ][
                        key
                    ],
            }
        )


pd.DataFrame(
    field_rows
).to_csv(
    TABLES
    / "PT_02_FIELD_SCHEMA_V001.csv",
    index=False,
)


# ============================================================
# Final audit
# ============================================================

audit = {
    "audit":
        "PT_02_TEST_SCHEMA_HASH_AUDIT",

    "version":
        "V001",

    "status":
        status_value,

    "final_protocol_lock_verified":
        True,

    "final_protocol_lock_sha256":
        actual_lock_hash,

    "production_loader":
        loader_provenance,

    "files":
        file_records,

    "schema":
        schema,

    "cross_split_schema_compatible":
        schema_compatible,

    "within_split_schema_uniform":
        all_uniform,

    "within_split_exact_duplicate_counts":
        duplicate_within,

    "cross_split_exact_record_overlap":
        cross_overlap,

    "no_cross_split_exact_record_duplicates":
        no_cross_split_exact_duplicates,

    "test_file_read":
        True,

    "test_records_loaded":
        True,

    "test_text_values_printed":
        False,

    "test_label_values_printed":
        False,

    "model_loaded_for_inference":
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
    / "PT_02_TEST_SCHEMA_HASH_AUDIT_V001.json"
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
print("=" * 112)
print("PT_02 — HELD-OUT TEST SCHEMA / HASH AUDIT")
print("=" * 112)

print(
    "FINAL PROTOCOL SHA256      : PASS"
)

print()

for split in [
    "train",
    "validation",
    "test",
]:

    print(
        f"{split.upper():10s} "
        f"RECORDS : "
        f"{schema[split]['record_count']}"
    )

    print(
        f"{split.upper():10s} "
        f"SHA256  : "
        f"{file_records[split]['sha256']}"
    )

    print(
        f"{split.upper():10s} "
        f"SCHEMA  : "
        f"{schema[split]['union_keys']}"
    )

    print(
        f"{split.upper():10s} "
        f"UNIFORM : "
        f"{schema[split]['schema_uniform']}"
    )

    print()


print(
    "CROSS-SPLIT SCHEMA MATCH   :",
    schema_compatible
)

print()

print(
    "TRAIN/VAL EXACT OVERLAP    :",
    cross_overlap[
        "train_validation"
    ]
)

print(
    "TRAIN/TEST EXACT OVERLAP   :",
    cross_overlap[
        "train_test"
    ]
)

print(
    "VAL/TEST EXACT OVERLAP     :",
    cross_overlap[
        "validation_test"
    ]
)

print()

print(
    "TRAIN INTERNAL DUPLICATES  :",
    duplicate_within[
        "train"
    ]
)

print(
    "VAL INTERNAL DUPLICATES    :",
    duplicate_within[
        "validation"
    ]
)

print(
    "TEST INTERNAL DUPLICATES   :",
    duplicate_within[
        "test"
    ]
)

print()

print(
    "TEST FILE READ             : TRUE"
)

print(
    "TEST TEXT VALUES PRINTED   : FALSE"
)

print(
    "TEST LABEL VALUES PRINTED  : FALSE"
)

print(
    "MODEL INFERENCE            : FALSE"
)

print(
    "REPRESENTATIONS COMPUTED   : FALSE"
)

print(
    "PREDICTIONS COMPUTED       : FALSE"
)

print(
    "TEST METRICS               : FALSE"
)

print(
    "MODEL RETRAINED            : FALSE"
)

print(
    "PROTOCOL MODIFIED          : FALSE"
)

print(
    "PT_02 STATUS               :",
    status_value
)

print("=" * 112)

print()
print("SAVED:", out)
