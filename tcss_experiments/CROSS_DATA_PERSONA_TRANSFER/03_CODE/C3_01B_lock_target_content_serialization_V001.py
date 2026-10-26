#!/usr/bin/env python3

import os

# No accidental network access.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import sys
import traceback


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
PROTOCOL = CDPT / "00_PROTOCOL"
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
# C3.01A4 exact semantics authority
# ============================================================

A4_AUDIT = (
    AUDIT
    / "C3_01A4_CANONICAL_RECORD_TEXT_SEMANTICS_AUDIT_V001.json"
)

EXPECTED_A4_AUDIT_SHA = (
    "f8d849db1fdb90c1c78cca8f4c1d7af4568ad6592bc0d473b20f94650997c667"
)


A4_EXCERPT = (
    AUDIT
    / "C3_01A4_GET_TEXT_AND_RECORD_SCHEMA_EXCERPT_V001.txt"
)

EXPECTED_A4_EXCERPT_SHA = (
    "e4b10ff39d60df6f74aa62843cc213dfaaaff60986aab090e979638635f8f043"
)


A4_DECISION = (
    SUMMARY
    / "C3_01A4_CANONICAL_RECORD_TEXT_SEMANTICS_DECISION_V001.txt"
)

EXPECTED_A4_DECISION_SHA = (
    "a55a2c078dd31e6cfbaff5ff330309dbee9de1d522f612574b926871764124d9"
)


# ============================================================
# Frozen resolved target registry
# ============================================================

RESOLVED_REGISTRY = (
    AUDIT
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_V001.jsonl"
)

EXPECTED_RESOLVED_REGISTRY_SHA = (
    "41f5863cdac82a0b37a8e4b1aa4af8b1ee2f0c2faa5dad97cd81d1014d479bac"
)


RESOLVED_LOCK = (
    PROTOCOL
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

EXPECTED_RESOLVED_LOCK_SHA = (
    "b61d101ff796969acf94aeb5dd8fd8b52c483349697651e214dafa62555bbc70"
)


RESOLVED_DECISION = (
    SUMMARY
    / "C3_00R_EXACT_EXAMPLE_OVERLAP_RESOLUTION_DECISION_V001.txt"
)

EXPECTED_RESOLVED_DECISION_SHA = (
    "5cf71a3a4233bf15cd47e2d95c101e31f3569a02e67a6672e87b44c2e2aa08c5"
)


# ============================================================
# Frozen topology
# ============================================================

EXPECTED_COUNTS = {
    "TARGET_TRAIN": 76053,
    "TARGET_DEV": 5577,
    "TARGET_TEST": 4862,
}

EXPECTED_TOTAL = 86492

CANONICAL_MODEL_NAME = (
    "distilbert-base-uncased"
)

CANONICAL_MAX_LENGTH = 128


# ============================================================
# Outputs
# ============================================================

CONTENT_REGISTRY = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_REGISTRY_V001.jsonl"
)

CONTENT_INDEX = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_INDEX_V001.tsv"
)

AUDIT_JSON = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    CONTENT_REGISTRY,
    CONTENT_INDEX,
    AUDIT_JSON,
    AUDIT_TXT,
    LOCK_JSON,
    LOCK_TXT,
    DECISION,
]


# ============================================================
# Helpers
# ============================================================

def sha256_path(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def sha256_text(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def verify_file(
    path: Path,
    expected_sha: str,
    label: str,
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
    path: Path,
    text: str,
):

    temp = Path(
        str(path) + ".tmp"
    )

    if temp.exists():

        raise RuntimeError(
            f"Unexpected temporary output: {temp}"
        )

    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        f.write(text)

        f.flush()

        os.fsync(
            f.fileno()
        )

    temp.replace(path)


def atomic_write_json(
    path: Path,
    obj,
):

    atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )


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
            "C3.01B V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # 2. Verify every authority before interpretation
    # --------------------------------------------------------

    stage1_sha = verify_file(
        STAGE1,
        EXPECTED_STAGE1_SHA,
        "canonical Stage1 source",
    )

    a4_audit_sha = verify_file(
        A4_AUDIT,
        EXPECTED_A4_AUDIT_SHA,
        "C3.01A4 audit",
    )

    a4_excerpt_sha = verify_file(
        A4_EXCERPT,
        EXPECTED_A4_EXCERPT_SHA,
        "C3.01A4 evidence",
    )

    a4_decision_sha = verify_file(
        A4_DECISION,
        EXPECTED_A4_DECISION_SHA,
        "C3.01A4 decision",
    )

    resolved_registry_sha = verify_file(
        RESOLVED_REGISTRY,
        EXPECTED_RESOLVED_REGISTRY_SHA,
        "C3.00R resolved registry",
    )

    resolved_lock_sha = verify_file(
        RESOLVED_LOCK,
        EXPECTED_RESOLVED_LOCK_SHA,
        "C3.00R resolved lock",
    )

    resolved_decision_sha = verify_file(
        RESOLVED_DECISION,
        EXPECTED_RESOLVED_DECISION_SHA,
        "C3.00R decision",
    )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        A4_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C3.01A4 is not "
            "DIAGNOSTIC_COMPLETE"
        )


    if (
        "FINAL=PASS"
        not in
        RESOLVED_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C3.00R is not PASS"
        )


    resolved_lock = json.loads(
        RESOLVED_LOCK.read_text(
            encoding="utf-8",
        )
    )


    if (
        resolved_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "C3.00R is not LOCKED_PASS"
        )


    if (
        resolved_lock[
            "final_example_counts"
        ]
        !=
        EXPECTED_COUNTS
    ):

        raise RuntimeError(
            "Frozen C3.00R target "
            "topology changed"
        )


    if int(
        resolved_lock[
            "final_total_examples"
        ]
    ) != EXPECTED_TOTAL:

        raise RuntimeError(
            "Frozen C3.00R total changed"
        )


    # --------------------------------------------------------
    # 3. Verify A4 actually established utterance records
    # --------------------------------------------------------

    a4 = json.loads(
        A4_AUDIT.read_text(
            encoding="utf-8",
        )
    )


    teacher = a4[
        "teacher_checkpoint"
    ]


    if (
        teacher[
            "max_length"
        ]
        !=
        CANONICAL_MAX_LENGTH
    ):

        raise RuntimeError(
            "Canonical max_length changed"
        )


    train_records = a4[
        "train_records"
    ]


    required_train_fields = {
        "dialogue_id",
        "label",
        "source_split",
        "speaker_id",
        "speaker_side",
        "text",
    }


    if set(
        train_records[
            "fields"
        ]
    ) != required_train_fields:

        raise RuntimeError(
            "Canonical Stage1 record "
            "schema changed"
        )


    text_types = (
        train_records[
            "field_type_counts"
        ][
            "text"
        ]
    )


    if (
        set(
            text_types
        )
        !=
        {"str"}
    ):

        raise RuntimeError(
            "Canonical Stage1 text field "
            "is not uniformly string"
        )


    # --------------------------------------------------------
    # 4. Import exact SHA-verified clean_text implementation
    # --------------------------------------------------------

    spec = (
        importlib.util
        .spec_from_file_location(
            "canonical_stage1_for_c301b",
            STAGE1,
        )
    )


    if (
        spec is None
        or
        spec.loader is None
    ):

        raise RuntimeError(
            "Could not construct Stage1 "
            "import specification"
        )


    stage1 = (
        importlib.util
        .module_from_spec(
            spec
        )
    )


    spec.loader.exec_module(
        stage1
    )


    imported_path = Path(
        stage1.__file__
    ).resolve()


    if (
        imported_path
        !=
        STAGE1.resolve()
    ):

        raise RuntimeError(
            "Imported Stage1 source does "
            "not match verified source path"
        )


    if not hasattr(
        stage1,
        "clean_text",
    ):

        raise RuntimeError(
            "Verified Stage1 source has "
            "no clean_text()"
        )


    if not hasattr(
        stage1,
        "get_text",
    ):

        raise RuntimeError(
            "Verified Stage1 source has "
            "no get_text()"
        )


    clean_text_source = (
        inspect.getsource(
            stage1.clean_text
        )
    )


    get_text_source = (
        inspect.getsource(
            stage1.get_text
        )
    )


    clean_text_source_sha = (
        sha256_text(
            clean_text_source
        )
    )

    get_text_source_sha = (
        sha256_text(
            get_text_source
        )
    )


    # --------------------------------------------------------
    # 5. Read resolved examples and derive EXACT one-utterance
    # content input.
    #
    # For example t:
    #   full generator context remains [u0,...,u(t-1)]
    #   content encoder receives clean_text(u(t-1))
    #
    # No response text is used.
    # No synthetic speaker markers are added.
    # No history concatenation is performed.
    # --------------------------------------------------------

    output_rows = []

    index_rows = []

    split_counts = Counter()

    cleaned_changed = Counter()

    content_char_lengths = defaultdict(
        list
    )

    exact_content_hashes = defaultdict(
        Counter
    )

    seen_example_ids = set()


    with RESOLVED_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_row, line in enumerate(
            f
        ):

            line = line.rstrip(
                "\n"
            )


            if not line:

                raise RuntimeError(
                    f"Blank resolved registry "
                    f"line {expected_row}"
                )


            row = json.loads(
                line
            )


            if int(
                row[
                    "resolved_example_row"
                ]
            ) != expected_row:

                raise RuntimeError(
                    "Resolved example row "
                    f"mismatch at {expected_row}"
                )


            example_id = row[
                "example_id"
            ]


            if example_id in seen_example_ids:

                raise RuntimeError(
                    f"Duplicate example_id: "
                    f"{example_id}"
                )


            seen_example_ids.add(
                example_id
            )


            split = row[
                "target_split"
            ]


            if split not in (
                EXPECTED_COUNTS
            ):

                raise RuntimeError(
                    f"Unexpected split: {split}"
                )


            context_turns = row[
                "context_turns"
            ]


            if not isinstance(
                context_turns,
                list,
            ):

                raise RuntimeError(
                    f"context_turns is not list "
                    f"at row {expected_row}"
                )


            if not context_turns:

                raise RuntimeError(
                    f"Empty context at "
                    f"row {expected_row}"
                )


            target_turn_index = int(
                row[
                    "target_turn_index"
                ]
            )


            if (
                len(
                    context_turns
                )
                !=
                target_turn_index
            ):

                raise RuntimeError(
                    f"Context length/target index "
                    f"mismatch row "
                    f"{expected_row}"
                )


            raw_latest_turn = (
                context_turns[-1]
            )


            if not isinstance(
                raw_latest_turn,
                str,
            ):

                raise RuntimeError(
                    f"Latest context turn is "
                    f"not string row "
                    f"{expected_row}"
                )


            content_text = (
                stage1.clean_text(
                    raw_latest_turn
                )
            )


            # Determinism check.
            content_text_repeat = (
                stage1.clean_text(
                    raw_latest_turn
                )
            )


            if (
                content_text
                !=
                content_text_repeat
            ):

                raise RuntimeError(
                    "clean_text() is not "
                    f"deterministic row "
                    f"{expected_row}"
                )


            if not isinstance(
                content_text,
                str,
            ):

                raise RuntimeError(
                    f"clean_text() returned "
                    f"non-string row "
                    f"{expected_row}"
                )


            if not content_text:

                raise RuntimeError(
                    f"clean_text() produced "
                    f"empty content input "
                    f"row {expected_row}"
                )


            latest_context_index = (
                target_turn_index
                -
                1
            )


            # Explicit leak-prevention check:
            # source position is always prior to
            # target response position.
            if not (
                latest_context_index
                <
                target_turn_index
            ):

                raise RuntimeError(
                    "Content source index is not "
                    "strictly before target "
                    "response index"
                )


            content_sha = (
                sha256_text(
                    content_text
                )
            )


            raw_latest_sha = (
                sha256_text(
                    raw_latest_turn
                )
            )


            out = {
                "content_row":
                    expected_row,

                "resolved_example_row":
                    expected_row,

                "original_example_row":
                    int(
                        row[
                            "original_example_row"
                        ]
                    ),

                "example_id":
                    example_id,

                "target_split":
                    split,

                "official_split":
                    row[
                        "official_split"
                    ],

                "official_dialogue_index":
                    int(
                        row[
                            "official_dialogue_index"
                        ]
                    ),

                "target_turn_index":
                    target_turn_index,

                "content_source_turn_index":
                    latest_context_index,

                "content_source_rule":
                    "LATEST_PRECEDING_UTTERANCE",

                "raw_latest_context_turn":
                    raw_latest_turn,

                "raw_latest_context_sha256":
                    raw_latest_sha,

                "content_input_text":
                    content_text,

                "content_input_sha256":
                    content_sha,

                "content_input_character_count":
                    len(
                        content_text
                    ),

                "canonical_clean_text_applied":
                    True,

                "history_turns_concatenated":
                    False,

                "speaker_marker_added":
                    False,

                "separator_added":
                    False,

                "target_response_used":
                    False,

                "future_turn_used":
                    False,
            }


            output_rows.append(
                out
            )


            index_rows.append(
                {
                    key:
                        out[
                            key
                        ]
                    for key in [
                        "content_row",
                        "resolved_example_row",
                        "original_example_row",
                        "example_id",
                        "target_split",
                        "official_split",
                        "official_dialogue_index",
                        "target_turn_index",
                        "content_source_turn_index",
                        "raw_latest_context_sha256",
                        "content_input_sha256",
                        "content_input_character_count",
                    ]
                }
            )


            split_counts[
                split
            ] += 1


            if (
                raw_latest_turn
                !=
                content_text
            ):

                cleaned_changed[
                    split
                ] += 1


            content_char_lengths[
                split
            ].append(
                len(
                    content_text
                )
            )


            exact_content_hashes[
                split
            ][
                content_sha
            ] += 1


    # --------------------------------------------------------
    # 6. No example-topology changes allowed
    # --------------------------------------------------------

    if (
        len(
            output_rows
        )
        !=
        EXPECTED_TOTAL
    ):

        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} "
            f"content rows; observed "
            f"{len(output_rows)}"
        )


    if dict(
        split_counts
    ) != EXPECTED_COUNTS:

        raise RuntimeError(
            "C3.01B attempted or observed "
            "a target topology change.\n"
            f"expected={EXPECTED_COUNTS}\n"
            f"observed={dict(split_counts)}"
        )


    # --------------------------------------------------------
    # 7. Diagnostic-only repeated content inputs.
    #
    # These do NOT change the frozen example topology.
    # Same utterance text can naturally occur in multiple
    # conversations. The target response is absent from z_c
    # input, so this is not the C3.00R response-leakage
    # criterion.
    # --------------------------------------------------------

    content_overlap = {}


    for left, right in [
        (
            "TARGET_TRAIN",
            "TARGET_DEV",
        ),
        (
            "TARGET_TRAIN",
            "TARGET_TEST",
        ),
        (
            "TARGET_DEV",
            "TARGET_TEST",
        ),
    ]:

        left_hashes = set(
            exact_content_hashes[
                left
            ]
        )

        right_hashes = set(
            exact_content_hashes[
                right
            ]
        )


        shared = (
            left_hashes
            &
            right_hashes
        )


        content_overlap[
            f"{left}_vs_{right}"
        ] = {
            "shared_content_input_hashes":
                len(
                    shared
                ),

            "policy":
                "AUDIT_ONLY_NO_EXCLUSION",
        }


    within_split_duplicates = {}


    for split in EXPECTED_COUNTS:

        counts = exact_content_hashes[
            split
        ]


        duplicate_groups = [
            count
            for count
            in counts.values()
            if count > 1
        ]


        within_split_duplicates[
            split
        ] = {
            "unique_content_inputs":
                len(
                    counts
                ),

            "duplicate_content_input_groups":
                len(
                    duplicate_groups
                ),

            "examples_in_duplicate_content_groups":
                sum(
                    duplicate_groups
                ),
        }


    # --------------------------------------------------------
    # 8. Write full content registry
    # --------------------------------------------------------

    registry_text = (
        "\n".join(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(
                    ",",
                    ":",
                ),
            )
            for row in output_rows
        )
        +
        "\n"
    )


    atomic_write_text(
        CONTENT_REGISTRY,
        registry_text,
    )


    # --------------------------------------------------------
    # 9. Compact index
    # --------------------------------------------------------

    index_columns = [
        "content_row",
        "resolved_example_row",
        "original_example_row",
        "example_id",
        "target_split",
        "official_split",
        "official_dialogue_index",
        "target_turn_index",
        "content_source_turn_index",
        "raw_latest_context_sha256",
        "content_input_sha256",
        "content_input_character_count",
    ]


    buffer = io.StringIO()


    writer = csv.DictWriter(
        buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=index_columns,
    )


    writer.writeheader()


    for row in index_rows:

        writer.writerow(
            row
        )


    atomic_write_text(
        CONTENT_INDEX,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # 10. Read-back topology/hash validation
    # --------------------------------------------------------

    reread_counts = Counter()

    reread_total = 0


    with CONTENT_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_row, line in enumerate(
            f
        ):

            row = json.loads(
                line
            )


            if int(
                row[
                    "content_row"
                ]
            ) != expected_row:

                raise RuntimeError(
                    "Content registry order "
                    "changed after write"
                )


            actual_sha = sha256_text(
                row[
                    "content_input_text"
                ]
            )


            if (
                actual_sha
                !=
                row[
                    "content_input_sha256"
                ]
            ):

                raise RuntimeError(
                    f"Content hash read-back "
                    f"failure row {expected_row}"
                )


            reread_counts[
                row[
                    "target_split"
                ]
            ] += 1


            reread_total += 1


    if (
        reread_total
        !=
        EXPECTED_TOTAL
    ):

        raise RuntimeError(
            "Read-back total changed"
        )


    if dict(
        reread_counts
    ) != EXPECTED_COUNTS:

        raise RuntimeError(
            "Read-back split topology changed"
        )


    # --------------------------------------------------------
    # 11. Statistics
    # --------------------------------------------------------

    split_stats = {}


    for split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        lengths = (
            content_char_lengths[
                split
            ]
        )


        split_stats[
            split
        ] = {
            "examples":
                split_counts[
                    split
                ],

            "clean_text_changed_examples":
                cleaned_changed[
                    split
                ],

            "content_character_count": {
                "min":
                    min(
                        lengths
                    ),

                "max":
                    max(
                        lengths
                    ),

                "mean":
                    sum(
                        lengths
                    )
                    /
                    len(
                        lengths
                    ),
            },

            "duplicates":
                within_split_duplicates[
                    split
                ],
        }


    # --------------------------------------------------------
    # 12. Audit
    # --------------------------------------------------------

    audit = {
        "status":
            "PASS",

        "version":
            "C3.01B_V001",

        "interpretation": {
            "canonical_stage1_training_granularity":
                "ONE_UTTERANCE_PER_RECORD",

            "evidence":
                (
                    "Canonical Stage1 records contain "
                    "a single string `text` field for "
                    "each speaker utterance. Speaker "
                    "and dialogue identifiers are "
                    "stored separately. PersonaContentDataset "
                    "passes get_text(record) as one text "
                    "string to the Collator."
                ),

            "target_content_input":
                "LATEST_PRECEDING_UTTERANCE",

            "formal_rule":
                (
                    "For next-turn example with context "
                    "(u_0,...,u_{t-1}) and response u_t, "
                    "x_c = canonical_clean_text(u_{t-1})."
                ),

            "reason":
                (
                    "This preserves the canonical "
                    "utterance-level input granularity "
                    "while preventing target-response "
                    "and future-turn leakage."
                ),
        },

        "canonical_content_encoder_tokenization_contract": {
            "model_name":
                CANONICAL_MODEL_NAME,

            "tokenizer":
                (
                    "AutoTokenizer.from_pretrained("
                    "model_name,use_fast=True)"
                ),

            "batch_input":
                "list of one-utterance content_input_text strings",

            "padding":
                True,

            "truncation":
                True,

            "max_length":
                CANONICAL_MAX_LENGTH,

            "return_tensors":
                "pt",

            "manual_speaker_markers":
                False,

            "manual_separator_tokens":
                False,

            "history_concatenation":
                False,
        },

        "generator_context_contract": {
            "semantic_context":
                (
                    "Full ordered C3.00R context_turns "
                    "(u_0,...,u_{t-1}) remains preserved."
                ),

            "BART_text_rendering":
                "NOT_YET_LOCKED",

            "content_encoder_serialization_does_not_replace_generator_context":
                True,
        },

        "topology": {
            "split_counts":
                dict(
                    split_counts
                ),

            "total":
                len(
                    output_rows
                ),

            "examples_added":
                0,

            "examples_removed":
                0,

            "examples_reassigned":
                0,
        },

        "split_statistics":
            split_stats,

        "exact_content_input_overlap_diagnostic":
            content_overlap,

        "upstream": {
            "Stage1_source": {
                "path":
                    str(
                        STAGE1
                    ),

                "sha256":
                    stage1_sha,

                "clean_text_source_sha256":
                    clean_text_source_sha,

                "get_text_source_sha256":
                    get_text_source_sha,
            },

            "C3_01A4_audit": {
                "path":
                    str(
                        A4_AUDIT
                    ),

                "sha256":
                    a4_audit_sha,
            },

            "C3_01A4_evidence": {
                "path":
                    str(
                        A4_EXCERPT
                    ),

                "sha256":
                    a4_excerpt_sha,
            },

            "C3_01A4_decision": {
                "path":
                    str(
                        A4_DECISION
                    ),

                "sha256":
                    a4_decision_sha,
            },

            "C3_00R_registry": {
                "path":
                    str(
                        RESOLVED_REGISTRY
                    ),

                "sha256":
                    resolved_registry_sha,
            },

            "C3_00R_lock": {
                "path":
                    str(
                        RESOLVED_LOCK
                    ),

                "sha256":
                    resolved_lock_sha,
            },

            "C3_00R_decision": {
                "path":
                    str(
                        RESOLVED_DECISION
                    ),

                "sha256":
                    resolved_decision_sha,
            },
        },

        "artifacts": {
            "content_registry": {
                "path":
                    str(
                        CONTENT_REGISTRY
                    ),

                "sha256":
                    sha256_path(
                        CONTENT_REGISTRY
                    ),
            },

            "content_index": {
                "path":
                    str(
                        CONTENT_INDEX
                    ),

                "sha256":
                    sha256_path(
                        CONTENT_INDEX
                    ),
            },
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

            "target_response_used_as_content_input":
                False,

            "future_turn_used_as_content_input":
                False,

            "C3_example_topology_modified":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        audit,
    )


    # --------------------------------------------------------
    # 13. Human audit
    # --------------------------------------------------------

    lines = [
        "C3.01B TARGET CONTENT SERIALIZATION AUDIT",
        "=" * 100,
        "STATUS=PASS",
        "",
        "CANONICAL INTERPRETATION",
        "-" * 100,
        "canonical_stage1_training_granularity=ONE_UTTERANCE_PER_RECORD",
        "target_content_source=LATEST_PRECEDING_UTTERANCE",
        "formal_rule=x_c=canonical_clean_text(u_{t-1})",
        "history_concatenated=False",
        "speaker_marker_added=False",
        "separator_added=False",
        "target_response_used=False",
        "future_turn_used=False",
        "",
        "TOKENIZATION CONTRACT FOR C3.02",
        "-" * 100,
        "model_name=distilbert-base-uncased",
        "use_fast=True",
        "padding=True",
        "truncation=True",
        "max_length=128",
        "return_tensors=pt",
        "",
        "GENERATOR CONTEXT",
        "-" * 100,
        "full_ordered_C3_00R_context_preserved=True",
        "BART_text_rendering=NOT_YET_LOCKED",
        "",
        f"TARGET_TRAIN_examples={split_counts['TARGET_TRAIN']}",
        f"TARGET_DEV_examples={split_counts['TARGET_DEV']}",
        f"TARGET_TEST_examples={split_counts['TARGET_TEST']}",
        f"TOTAL_examples={len(output_rows)}",
        "examples_removed=0",
        "examples_added=0",
        "examples_reassigned=0",
        "",
        f"clean_text_source_sha256={clean_text_source_sha}",
        f"get_text_source_sha256={get_text_source_sha}",
        f"content_registry_sha256={sha256_path(CONTENT_REGISTRY)}",
        f"content_index_sha256={sha256_path(CONTENT_INDEX)}",
        "",
        "model_instantiated=False",
        "tokenizer_loaded=False",
        "embedding_generated=False",
        "training_performed=False",
    ]


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(lines)
        + "\n",
    )


    # --------------------------------------------------------
    # 14. Protocol lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C3.01B_V001",

        "content_input_registry": {
            "path":
                str(
                    CONTENT_REGISTRY
                ),

            "sha256":
                sha256_path(
                    CONTENT_REGISTRY
                ),
        },

        "content_input_index": {
            "path":
                str(
                    CONTENT_INDEX
                ),

            "sha256":
                sha256_path(
                    CONTENT_INDEX
                ),
        },

        "example_counts":
            EXPECTED_COUNTS,

        "total_examples":
            EXPECTED_TOTAL,

        "content_input_rule":
            {
                "source":
                    "LATEST_PRECEDING_UTTERANCE",

                "formal":
                    "x_c=canonical_clean_text(u_{t-1})",

                "canonical_clean_text_source_sha256":
                    clean_text_source_sha,

                "history_concatenation":
                    False,

                "speaker_markers":
                    False,

                "separator_tokens":
                    False,

                "target_response":
                    False,

                "future_turn":
                    False,
            },

        "tokenization_rule": {
            "model_name":
                CANONICAL_MODEL_NAME,

            "use_fast":
                True,

            "padding":
                True,

            "truncation":
                True,

            "max_length":
                CANONICAL_MAX_LENGTH,

            "return_tensors":
                "pt",
        },

        "generator_full_context":
            "PRESERVED",

        "generator_text_serialization":
            "NOT_YET_LOCKED",

        "example_topology_change":
            "PROHIBITED",

        "TARGET_TEST_rule":
            "FINAL_EVALUATION_ONLY",
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = [
        "C3.01B TARGET CONTENT INPUT SERIALIZATION LOCK",
        "VERSION=V001",
        "=" * 100,
        "FINAL_STATUS=LOCKED_PASS",
        "",
        "canonical_stage1_granularity=ONE_UTTERANCE_PER_RECORD",
        "target_content_source=LATEST_PRECEDING_UTTERANCE",
        "formal_rule=x_c=canonical_clean_text(u_{t-1})",
        "",
        "history_concatenation=False",
        "speaker_markers=False",
        "separator_tokens=False",
        "target_response_used=False",
        "future_turn_used=False",
        "",
        "TOKENIZATION",
        "model_name=distilbert-base-uncased",
        "use_fast=True",
        "padding=True",
        "truncation=True",
        "max_length=128",
        "return_tensors=pt",
        "",
        "TARGET_TRAIN_examples=76053",
        "TARGET_DEV_examples=5577",
        "TARGET_TEST_examples=4862",
        "TOTAL_examples=86492",
        "example_topology_change=PROHIBITED",
        "",
        "Full ordered C3.00R context remains preserved for the generator.",
        "BART_generator_text_serialization=NOT_YET_LOCKED",
        "",
        "TARGET_TEST=FINAL_EVALUATION_ONLY",
    ]


    atomic_write_text(
        LOCK_TXT,
        "\n".join(lock_lines)
        + "\n",
    )


    # --------------------------------------------------------
    # 15. Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.01B TARGET CONTENT SERIALIZATION DECISION V001",
        "=" * 100,
        "FINAL=PASS",
        "The target content-encoder input serialization is now frozen.",
        "Canonical Adv-v2 Stage1/Stage2 learned from one utterance text string per record rather than concatenated dialogue history.",
        "For each DailyDialog next-turn example, the frozen content input is the canonical-cleaned latest preceding utterance u_{t-1}.",
        "No speaker labels, synthetic prefixes, separator tokens, target responses, or future turns are added to the content-encoder input.",
        "The full ordered dialogue history remains preserved separately for the downstream response generator.",
        "The resolved C3.00R example topology remains exactly 76053 train / 5577 dev / 4862 test examples.",
        "No model was instantiated, tokenizer loaded, embedding generated, or training performed.",
        "",
        "NEXT=C3_02_TARGET_CONTENT_REPRESENTATION_EXTRACTION",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(decision_lines)
        + "\n",
    )


    # --------------------------------------------------------
    # 16. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C3.01B SERIALIZATION SUMMARY"
    )

    print("-" * 100)

    print(
        "content_source="
        "LATEST_PRECEDING_UTTERANCE"
    )

    print(
        "history_concatenation=False"
    )

    print(
        "speaker_marker_added=False"
    )

    print(
        "separator_added=False"
    )

    print(
        "target_response_used=False"
    )

    print(
        "future_turn_used=False"
    )

    print(
        "max_length=128"
    )

    print("")

    print(
        "TARGET_TRAIN_examples="
        f"{split_counts['TARGET_TRAIN']}"
    )

    print(
        "TARGET_DEV_examples="
        f"{split_counts['TARGET_DEV']}"
    )

    print(
        "TARGET_TEST_examples="
        f"{split_counts['TARGET_TEST']}"
    )

    print(
        "TOTAL_examples="
        f"{len(output_rows)}"
    )

    print("")

    for key, value in (
        content_overlap.items()
    ):

        print(
            f"{key}_shared_content_inputs="
            f"{value['shared_content_input_hashes']}"
        )

    print("")

    print(
        "content_registry_sha256="
        + sha256_path(
            CONTENT_REGISTRY
        )
    )

    print(
        "content_index_sha256="
        + sha256_path(
            CONTENT_INDEX
        )
    )

    print(
        "audit_json_sha256="
        + sha256_path(
            AUDIT_JSON
        )
    )

    print(
        "lock_json_sha256="
        + sha256_path(
            LOCK_JSON
        )
    )

    print(
        "decision_sha256="
        + sha256_path(
            DECISION
        )
    )


try:

    main()


except Exception as exc:

    print(
        "C3.01B TARGET CONTENT "
        "SERIALIZATION LOCK FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
