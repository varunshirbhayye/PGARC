#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import ast
import hashlib
import json
import os
import sys
import traceback

import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

TRAINING = ROOT / "training"
AUDIT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Canonical Stage1 source
# ============================================================

STAGE1 = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)


# ============================================================
# Canonical Stage1 teacher checkpoint, seed 42
#
# Only checkpoint metadata is inspected.
# No model is instantiated.
# ============================================================

TEACHER = (
    ROOT
    / "stage1_checkpoints"
    / "selected_persona_teacher_seed42.pt"
)

EXPECTED_TEACHER_SHA = (
    "fdab583d257605a8698770fff5dc3e3c39184b72cab6bbfc2708868d5d1030ab"
)


# ============================================================
# C3.01A3 authority
# ============================================================

A3_EXCERPT = (
    AUDIT
    / "C3_01A3_STAGE1_TEXT_SEMANTICS_EXCERPT_V001.txt"
)

EXPECTED_A3_EXCERPT_SHA = (
    "212f9f9547d9090699dd0a80a674806e869c9df7f95e2377c7c61af0032ba88e"
)


# ============================================================
# Frozen target topology authority
# ============================================================

C300R_LOCK = (
    CDPT
    / "00_PROTOCOL"
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

EXPECTED_C300R_LOCK_SHA = (
    "b61d101ff796969acf94aeb5dd8fd8b52c483349697651e214dafa62555bbc70"
)


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    AUDIT
    / "C3_01A4_CANONICAL_RECORD_TEXT_SEMANTICS_AUDIT_V001.json"
)

TXT_OUT = (
    AUDIT
    / "C3_01A4_CANONICAL_RECORD_TEXT_SEMANTICS_AUDIT_V001.txt"
)

EXCERPT_OUT = (
    AUDIT
    / "C3_01A4_GET_TEXT_AND_RECORD_SCHEMA_EXCERPT_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_01A4_CANONICAL_RECORD_TEXT_SEMANTICS_DECISION_V001.txt"
)

FINAL_OUTPUTS = [
    JSON_OUT,
    TXT_OUT,
    EXCERPT_OUT,
    DECISION,
]


# ============================================================
# Helpers
# ============================================================

def sha256_path(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def verify_file(
    path,
    expected_sha,
    label,
):

    if not path.exists():
        raise RuntimeError(
            f"Missing {label}: {path}"
        )

    actual = sha256_path(path)

    if actual != expected_sha:
        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected_sha}\n"
            f"actual={actual}"
        )

    return actual


def atomic_write_text(
    path,
    text,
):

    temp = Path(
        str(path) + ".tmp"
    )

    if temp.exists():
        raise RuntimeError(
            f"Unexpected temporary file: {temp}"
        )

    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())

    temp.replace(path)


def atomic_write_json(
    path,
    obj,
):

    atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
    )


def load_checkpoint(path):

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def args_to_dict(value):

    if isinstance(value, dict):
        return dict(value)

    if hasattr(value, "__dict__"):
        return dict(vars(value))

    raise RuntimeError(
        f"Unsupported checkpoint args type: "
        f"{type(value).__name__}"
    )


def find_split_file(
    data_dir,
    split,
):
    """
    Exact logic copied from verified Stage1 source.
    """

    data_dir = Path(data_dir)

    for name in [
        f"{split}.json",
        f"{split}.jsonl",
        f"{split}_data.json",
        f"{split}_data.jsonl",
    ]:
        path = data_dir / name

        if path.exists():
            return path

    matches = (
        sorted(
            data_dir.glob(
                f"*{split}*.json"
            )
        )
        +
        sorted(
            data_dir.glob(
                f"*{split}*.jsonl"
            )
        )
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {split} "
        f"split in {data_dir}"
    )


def load_records(path):
    """
    Exact logic copied from verified Stage1 source.
    """

    raw = Path(path).read_text(
        encoding="utf-8",
        errors="ignore",
    ).strip()

    if not raw:
        return []

    if raw[0] == "[":
        return json.loads(raw)

    return [
        json.loads(line)
        for line in raw.splitlines()
        if line.strip()
    ]


def inspect_records(
    records,
    split_name,
):

    if not isinstance(records, list):
        raise RuntimeError(
            f"{split_name}: records "
            "are not a list"
        )

    if not records:
        raise RuntimeError(
            f"{split_name}: records empty"
        )

    type_counts = Counter(
        type(record).__name__
        for record in records
    )

    if set(type_counts) != {
        "dict"
    }:
        raise RuntimeError(
            f"{split_name}: non-dict "
            f"record types: {type_counts}"
        )


    key_sets = Counter(
        tuple(
            sorted(
                record.keys()
            )
        )
        for record in records
    )


    field_type_counts = {}

    all_fields = sorted(
        {
            key
            for record in records
            for key in record
        }
    )


    for field in all_fields:

        field_type_counts[
            field
        ] = dict(
            Counter(
                type(
                    record.get(
                        field
                    )
                ).__name__
                for record in records
                if field in record
            )
        )


    # Preserve only small literal examples;
    # do not dump the complete dataset.
    sample_rows = []

    sample_indices = sorted(
        set(
            [
                0,
                1,
                2,
                len(records) // 2,
                len(records) - 1,
            ]
        )
    )


    for index in sample_indices:

        sample_rows.append(
            {
                "index":
                    index,

                "record":
                    records[
                        index
                    ],
            }
        )


    return {
        "count":
            len(records),

        "record_type_counts":
            dict(
                type_counts
            ),

        "key_set_counts":
            {
                json.dumps(
                    list(keys)
                ):
                    count
                for keys, count
                in key_sets.items()
            },

        "fields":
            all_fields,

        "field_type_counts":
            field_type_counts,

        "sample_records":
            sample_rows,
    }


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Immutability
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]

    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing "
            "C3.01A4 V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # 2. Verify authorities
    # --------------------------------------------------------

    stage1_sha = verify_file(
        STAGE1,
        EXPECTED_STAGE1_SHA,
        "canonical Stage1 source",
    )

    teacher_sha = verify_file(
        TEACHER,
        EXPECTED_TEACHER_SHA,
        "canonical seed42 teacher checkpoint",
    )

    a3_sha = verify_file(
        A3_EXCERPT,
        EXPECTED_A3_EXCERPT_SHA,
        "C3.01A3 excerpt",
    )

    c300r_sha = verify_file(
        C300R_LOCK,
        EXPECTED_C300R_LOCK_SHA,
        "C3.00R lock",
    )


    c300r = json.loads(
        C300R_LOCK.read_text(
            encoding="utf-8"
        )
    )

    if (
        c300r.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):
        raise RuntimeError(
            "C3.00R is not LOCKED_PASS"
        )


    # --------------------------------------------------------
    # 3. Extract exact get_text/get_persona_label source
    # --------------------------------------------------------

    source = STAGE1.read_text(
        encoding="utf-8",
        errors="strict",
    )

    tree = ast.parse(
        source,
        filename=str(STAGE1),
    )

    wanted = {
        "get_text",
        "get_persona_label",
    }

    definitions = {}


    for node in tree.body:

        if isinstance(
            node,
            ast.FunctionDef,
        ) and node.name in wanted:

            segment = ast.get_source_segment(
                source,
                node,
            )

            if segment is None:
                raise RuntimeError(
                    f"Could not extract "
                    f"{node.name}"
                )

            definitions[
                node.name
            ] = {
                "lineno":
                    node.lineno,

                "end_lineno":
                    node.end_lineno,

                "source":
                    segment,
            }


    missing = sorted(
        wanted
        -
        set(
            definitions
        )
    )


    if missing:
        raise RuntimeError(
            f"Missing required Stage1 "
            f"definitions: {missing}"
        )


    # --------------------------------------------------------
    # 4. Inspect exact selected Stage1 checkpoint args
    # --------------------------------------------------------

    checkpoint = load_checkpoint(
        TEACHER
    )


    if checkpoint.get(
        "seed"
    ) != 42:

        raise RuntimeError(
            "Teacher checkpoint seed "
            "is not 42"
        )


    args = args_to_dict(
        checkpoint.get(
            "args"
        )
    )


    if "data_dir" not in args:
        raise RuntimeError(
            "Teacher checkpoint args "
            "contain no data_dir"
        )


    if "max_length" not in args:
        raise RuntimeError(
            "Teacher checkpoint args "
            "contain no max_length"
        )


    data_dir = Path(
        str(
            args[
                "data_dir"
            ]
        )
    )


    if not data_dir.exists():
        raise RuntimeError(
            f"Recorded Stage1 data_dir "
            f"does not exist: {data_dir}"
        )


    max_length = int(
        args[
            "max_length"
        ]
    )


    # --------------------------------------------------------
    # 5. Resolve exact train/val record files
    # using the canonical Stage1 logic.
    # --------------------------------------------------------

    train_file = find_split_file(
        data_dir,
        "train",
    )

    val_file = find_split_file(
        data_dir,
        "val",
    )


    train_sha = sha256_path(
        train_file
    )

    val_sha = sha256_path(
        val_file
    )


    # --------------------------------------------------------
    # 6. Load exact canonical records
    #
    # Static data inspection only.
    # No tokenizer/model.
    # --------------------------------------------------------

    train_records = load_records(
        train_file
    )

    val_records = load_records(
        val_file
    )


    train_audit = inspect_records(
        train_records,
        "train",
    )

    val_audit = inspect_records(
        val_records,
        "val",
    )


    # --------------------------------------------------------
    # 7. Determine which field names are referenced
    # literally inside get_text.
    # --------------------------------------------------------

    get_text_source = (
        definitions[
            "get_text"
        ][
            "source"
        ]
    )


    get_text_tree = ast.parse(
        get_text_source
    )


    string_literals = sorted(
        {
            node.value
            for node in ast.walk(
                get_text_tree
            )
            if (
                isinstance(
                    node,
                    ast.Constant
                )
                and
                isinstance(
                    node.value,
                    str,
                )
            )
        }
    )


    # --------------------------------------------------------
    # 8. Write compact evidence excerpt
    # --------------------------------------------------------

    excerpt_lines = []

    excerpt_lines.append(
        "C3.01A4 CANONICAL RECORD TEXT SEMANTICS EVIDENCE"
    )

    excerpt_lines.append(
        "=" * 100
    )

    excerpt_lines.append(
        f"stage1_source={STAGE1}"
    )

    excerpt_lines.append(
        f"stage1_sha256={stage1_sha}"
    )

    excerpt_lines.append(
        f"teacher_checkpoint={TEACHER}"
    )

    excerpt_lines.append(
        f"teacher_sha256={teacher_sha}"
    )

    excerpt_lines.append("")


    for name in [
        "get_text",
        "get_persona_label",
    ]:

        item = definitions[
            name
        ]

        excerpt_lines.append(
            "#" * 100
        )

        excerpt_lines.append(
            f"DEFINITION={name}"
        )

        excerpt_lines.append(
            f"LINES={item['lineno']}-"
            f"{item['end_lineno']}"
        )

        excerpt_lines.append(
            "#" * 100
        )

        excerpt_lines.append(
            item[
                "source"
            ]
        )

        excerpt_lines.append("")


    excerpt_lines.append(
        "CHECKPOINT DATA CONTRACT"
    )

    excerpt_lines.append(
        "=" * 100
    )

    excerpt_lines.append(
        f"data_dir={data_dir}"
    )

    excerpt_lines.append(
        f"max_length={max_length}"
    )

    excerpt_lines.append(
        f"train_file={train_file}"
    )

    excerpt_lines.append(
        f"train_file_sha256={train_sha}"
    )

    excerpt_lines.append(
        f"train_record_count="
        f"{len(train_records)}"
    )

    excerpt_lines.append(
        f"val_file={val_file}"
    )

    excerpt_lines.append(
        f"val_file_sha256={val_sha}"
    )

    excerpt_lines.append(
        f"val_record_count="
        f"{len(val_records)}"
    )

    excerpt_lines.append("")


    excerpt_lines.append(
        "TRAIN RECORD SCHEMA"
    )

    excerpt_lines.append(
        "=" * 100
    )

    excerpt_lines.append(
        f"fields="
        f"{train_audit['fields']}"
    )

    excerpt_lines.append(
        f"key_set_counts="
        f"{train_audit['key_set_counts']}"
    )

    excerpt_lines.append(
        f"field_type_counts="
        f"{train_audit['field_type_counts']}"
    )

    excerpt_lines.append("")


    excerpt_lines.append(
        "TRAIN SAMPLE RECORDS"
    )

    excerpt_lines.append(
        "=" * 100
    )


    for row in (
        train_audit[
            "sample_records"
        ]
    ):

        excerpt_lines.append(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
            )
        )


    excerpt_lines.append("")


    excerpt_lines.append(
        "VALIDATION SAMPLE RECORDS"
    )

    excerpt_lines.append(
        "=" * 100
    )


    for row in (
        val_audit[
            "sample_records"
        ]
    ):

        excerpt_lines.append(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
            )
        )


    atomic_write_text(
        EXCERPT_OUT,
        "\n".join(
            excerpt_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 9. Machine audit
    # --------------------------------------------------------

    result = {
        "status":
            "DIAGNOSTIC_COMPLETE",

        "version":
            "C3.01A4_V001",

        "stage1": {
            "path":
                str(
                    STAGE1
                ),

            "sha256":
                stage1_sha,

            "get_text":
                definitions[
                    "get_text"
                ],

            "get_persona_label":
                definitions[
                    "get_persona_label"
                ],

            "get_text_string_literals":
                string_literals,
        },

        "teacher_checkpoint": {
            "path":
                str(
                    TEACHER
                ),

            "sha256":
                teacher_sha,

            "seed":
                checkpoint[
                    "seed"
                ],

            "data_dir":
                str(
                    data_dir
                ),

            "max_length":
                max_length,
        },

        "train_records": {
            "path":
                str(
                    train_file
                ),

            "sha256":
                train_sha,

            **train_audit,
        },

        "val_records": {
            "path":
                str(
                    val_file
                ),

            "sha256":
                val_sha,

            **val_audit,
        },

        "upstream": {
            "C3_01A3_excerpt_sha256":
                a3_sha,

            "C3_00R_lock_sha256":
                c300r_sha,
        },

        "evidence_excerpt": {
            "path":
                str(
                    EXCERPT_OUT
                ),

            "sha256":
                sha256_path(
                    EXCERPT_OUT
                ),
        },

        "safety": {
            "model_instantiated":
                False,

            "tokenizer_loaded":
                False,

            "embedding_generated":
                False,

            "training_performed":
                False,

            "C3_examples_modified":
                False,
        },
    }


    atomic_write_json(
        JSON_OUT,
        result,
    )


    # --------------------------------------------------------
    # 10. Human report
    # --------------------------------------------------------

    report = [
        "C3.01A4 CANONICAL RECORD TEXT SEMANTICS AUDIT",
        "=" * 100,
        "STATUS=DIAGNOSTIC_COMPLETE",
        "",
        f"data_dir={data_dir}",
        f"max_length={max_length}",
        f"train_file={train_file}",
        f"train_file_sha256={train_sha}",
        f"train_record_count={len(train_records)}",
        f"val_file={val_file}",
        f"val_file_sha256={val_sha}",
        f"val_record_count={len(val_records)}",
        "",
        f"train_fields={train_audit['fields']}",
        f"val_fields={val_audit['fields']}",
        f"get_text_string_literals={string_literals}",
        "",
        f"evidence_excerpt={EXCERPT_OUT}",
        f"evidence_excerpt_sha256={sha256_path(EXCERPT_OUT)}",
        "",
        "model_instantiated=False",
        "tokenizer_loaded=False",
        "embedding_generated=False",
        "training_performed=False",
        "C3_examples_modified=False",
    ]


    atomic_write_text(
        TXT_OUT,
        "\n".join(report)
        + "\n",
    )


    # --------------------------------------------------------
    # 11. Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.01A4 CANONICAL RECORD TEXT SEMANTICS DECISION V001",
        "=" * 100,
        "FINAL=DIAGNOSTIC_COMPLETE",
        "The exact Stage1 get_text() rule, checkpoint data directory, and canonical train/validation record schemas have been audited.",
        "No target serialization rule has been guessed or locked in this diagnostic.",
        "No model was instantiated, no tokenizer was loaded, and no embedding or training operation was performed.",
        "The frozen C3.00R target example topology remains unchanged.",
        "",
        "NEXT=C3_01B_INTERPRET_AND_LOCK_TARGET_CONTENT_SERIALIZATION",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(decision_lines)
        + "\n",
    )


    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "----- C3.01A4 EVIDENCE BEGIN -----"
    )

    print(
        EXCERPT_OUT.read_text(
            encoding="utf-8",
        )
    )

    print(
        "----- C3.01A4 EVIDENCE END -----"
    )


try:

    main()


except Exception as exc:

    print(
        "C3.01A4 CANONICAL RECORD "
        "TEXT SEMANTICS AUDIT FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
