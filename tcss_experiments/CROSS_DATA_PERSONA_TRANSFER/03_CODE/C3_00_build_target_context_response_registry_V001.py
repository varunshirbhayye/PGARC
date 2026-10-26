#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
import sys
import traceback
import zipfile


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

AUDIT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
SUMMARY = CDPT / "07_SUMMARY"
CACHE = CDPT / "05_CACHE"


# ============================================================
# Immutable upstream authorities
# ============================================================

C2_DECISION = (
    SUMMARY
    / "C2_02_PERSONA_BANK_INTEGRITY_DECISION_V001.txt"
)

EXPECTED_C2_DECISION_SHA = (
    "461b0ef8c8a1a562937ffe63f64485e6a1db9cbc88a06bc17249e754f6d6d17c"
)

C2_LOCK = (
    PROTOCOL
    / "C2_02_PERSONA_BANK_INTEGRITY_LOCK_V001.json"
)

EXPECTED_C2_LOCK_SHA = (
    "a809397a873027ed11b4de51502d5f3f3b4dfe021180c9b45e7f7f9aa5ee6512"
)


TARGET_SPLIT_LOCK = (
    PROTOCOL
    / "C1_05B_DAILYDIALOG_FINAL_TARGET_SPLIT_LOCK_V002.json"
)

EXPECTED_TARGET_SPLIT_LOCK_SHA = (
    "6520042b290cbdcf2b9babe80b57a1b373973a80fbf57506f82501d0ade7a28f"
)

TARGET_INDICES = (
    AUDIT
    / "C1_05B_DAILYDIALOG_FINAL_TARGET_INDICES_V002.json"
)

EXPECTED_TARGET_INDICES_SHA = (
    "b2bc6dbcf952fd0e7c9d4b8bb97b91bd52a1fa079b6140342b029daaa526bb02"
)

TARGET_ASSIGNMENTS = (
    AUDIT
    / "C1_05B_DAILYDIALOG_FINAL_DIALOGUE_ASSIGNMENTS_V002.tsv"
)

EXPECTED_TARGET_ASSIGNMENTS_SHA = (
    "357d4cc09a0b7b6cedb742576c76916b1b7bbf3222d2f071e6b761591fe4eaf1"
)


# ============================================================
# Immutable raw DailyDialog archive
# ============================================================

ARCHIVE = (
    CACHE
    / "DAILYDIALOG_RAW_V001"
    / "I17-1099.Datasets.zip"
)

EXPECTED_ARCHIVE_SHA = (
    "2de93416a95060057d8b95ef9e2ab9b17a317906f1e352414001a1887f081193"
)

NESTED = {
    "train":
        "EMNLP_dataset/train.zip",

    "validation":
        "EMNLP_dataset/validation.zip",

    "test":
        "EMNLP_dataset/test.zip",
}


# ============================================================
# Frozen expected topology
# ============================================================

EXPECTED_DIALOGUES = {
    "TARGET_TRAIN": 11118,
    "TARGET_DEV": 823,
    "TARGET_TEST": 757,
}

EXPECTED_UTTERANCES = {
    "TARGET_TRAIN": 87171,
    "TARGET_DEV": 6498,
    "TARGET_TEST": 5704,
}

EXPECTED_EXAMPLES = {
    "TARGET_TRAIN": 76053,
    "TARGET_DEV": 5675,
    "TARGET_TEST": 4947,
}

EXPECTED_TOTAL_EXAMPLES = 86675


# ============================================================
# Outputs
# ============================================================

REGISTRY_JSONL = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_V001.jsonl"
)

INDEX_TSV = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_INDEX_V001.tsv"
)

OVERLAP_CSV = (
    AUDIT
    / "C3_00_TARGET_EXACT_EXAMPLE_OVERLAP_V001.csv"
)

AUDIT_JSON = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_DECISION_V001.txt"
)


ALWAYS_OUTPUTS = [
    REGISTRY_JSONL,
    INDEX_TSV,
    OVERLAP_CSV,
    AUDIT_JSON,
    AUDIT_TXT,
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


def sha256_bytes(data: bytes) -> str:

    return hashlib.sha256(
        data
    ).hexdigest()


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


def decode_utf8(data: bytes) -> str:

    return data.decode(
        "utf-8-sig",
        errors="strict",
    )


def parse_turns(line: str):

    turns = [
        part.strip()
        for part in line.split(
            "__eou__"
        )
    ]

    while (
        turns
        and
        turns[-1] == ""
    ):

        turns.pop()

    if not turns:

        raise RuntimeError(
            "Dialogue contains zero turns"
        )

    if any(
        turn == ""
        for turn in turns
    ):

        raise RuntimeError(
            "Interior empty DailyDialog "
            "utterance detected"
        )

    return turns


def discover_text_member(
    nested,
    split_name,
):

    candidates = []

    for info in nested.infolist():

        if info.is_dir():
            continue

        basename = (
            Path(
                info.filename
            )
            .name
            .lower()
        )

        if not basename.endswith(
            ".txt"
        ):
            continue

        if "dialogues" not in basename:
            continue

        if "act" in basename:
            continue

        if "emotion" in basename:
            continue

        candidates.append(
            info.filename
        )

    if len(candidates) != 1:

        raise RuntimeError(
            f"{split_name}: expected one "
            "dialogue text member; "
            f"found={candidates}"
        )

    return candidates[0]


def load_split_text(
    outer,
    split_name,
):

    outer_member = (
        NESTED[
            split_name
        ]
    )

    nested_bytes = outer.read(
        outer_member
    )

    nested_sha = sha256_bytes(
        nested_bytes
    )

    if not zipfile.is_zipfile(
        io.BytesIO(
            nested_bytes
        )
    ):

        raise RuntimeError(
            f"{split_name}: nested member "
            "is not a ZIP"
        )

    with zipfile.ZipFile(
        io.BytesIO(
            nested_bytes
        ),
        "r",
    ) as nested:

        bad = nested.testzip()

        if bad is not None:

            raise RuntimeError(
                f"{split_name}: nested ZIP "
                f"CRC failure: {bad}"
            )

        text_member = (
            discover_text_member(
                nested,
                split_name,
            )
        )

        text_bytes = nested.read(
            text_member
        )

    lines = decode_utf8(
        text_bytes
    ).splitlines()

    dialogues = [
        parse_turns(line)
        for line in lines
    ]

    return {
        "outer_member":
            outer_member,

        "nested_archive_sha256":
            nested_sha,

        "text_member":
            text_member,

        "text_sha256":
            sha256_bytes(
                text_bytes
            ),

        "raw_lines":
            lines,

        "dialogues":
            dialogues,
    }


def canonical_example_payload(
    context_turns,
    response,
):

    return json.dumps(
        {
            "context_turns":
                context_turns,

            "response":
                response,
        },
        ensure_ascii=False,
        separators=(
            ",",
            ":",
        ),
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
        for path in (
            ALWAYS_OUTPUTS
            +
            [
                LOCK_JSON,
                LOCK_TXT,
            ]
        )
        if path.exists()
    ]

    if existing:

        raise RuntimeError(
            "Refusing to overwrite existing "
            "C3.00 V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # 2. Verify upstream provenance
    # --------------------------------------------------------

    c2_decision_sha = verify_file(
        C2_DECISION,
        EXPECTED_C2_DECISION_SHA,
        "C2.02 decision",
    )

    c2_lock_sha = verify_file(
        C2_LOCK,
        EXPECTED_C2_LOCK_SHA,
        "C2.02 lock",
    )

    target_lock_sha = verify_file(
        TARGET_SPLIT_LOCK,
        EXPECTED_TARGET_SPLIT_LOCK_SHA,
        "C1.05B final target split lock",
    )

    target_indices_sha = verify_file(
        TARGET_INDICES,
        EXPECTED_TARGET_INDICES_SHA,
        "C1.05B target indices",
    )

    target_assignments_sha = verify_file(
        TARGET_ASSIGNMENTS,
        EXPECTED_TARGET_ASSIGNMENTS_SHA,
        "C1.05B target assignments",
    )

    archive_sha = verify_file(
        ARCHIVE,
        EXPECTED_ARCHIVE_SHA,
        "DailyDialog raw archive",
    )


    c2_decision_text = (
        C2_DECISION.read_text(
            encoding="utf-8",
            errors="strict",
        )
    )

    if (
        "FINAL=PASS"
        not in
        c2_decision_text
        or
        "C2_STATUS=CLOSED_PASS"
        not in
        c2_decision_text
    ):

        raise RuntimeError(
            "C2 is not CLOSED_PASS"
        )


    c2_lock = json.loads(
        C2_LOCK.read_text(
            encoding="utf-8",
        )
    )

    if (
        c2_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "C2.02 lock is not LOCKED_PASS"
        )


    target_lock = json.loads(
        TARGET_SPLIT_LOCK.read_text(
            encoding="utf-8",
        )
    )

    if (
        target_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "Final DailyDialog split lock "
            "is not LOCKED_PASS"
        )


    index_authority = json.loads(
        TARGET_INDICES.read_text(
            encoding="utf-8",
        )
    )


    # --------------------------------------------------------
    # 3. Validate frozen index topology
    # --------------------------------------------------------

    mapping = {
        "TARGET_TRAIN": {
            "official_split":
                "train",

            "expected_dialogues":
                11118,

            "expected_utterances":
                87171,
        },

        "TARGET_DEV": {
            "official_split":
                "validation",

            "expected_dialogues":
                823,

            "expected_utterances":
                6498,
        },

        "TARGET_TEST": {
            "official_split":
                "test",

            "expected_dialogues":
                757,

            "expected_utterances":
                5704,
        },
    }


    final_indices = {}


    for target_split, info in (
        mapping.items()
    ):

        authority = (
            index_authority[
                target_split
            ]
        )

        if (
            authority[
                "official_source"
            ]
            !=
            info[
                "official_split"
            ]
        ):

            raise RuntimeError(
                f"{target_split}: official "
                "source changed"
            )


        indices = [
            int(value)
            for value in authority[
                "indices"
            ]
        ]


        if len(
            indices
        ) != info[
            "expected_dialogues"
        ]:

            raise RuntimeError(
                f"{target_split}: dialogue "
                "count changed"
            )


        if len(
            set(
                indices
            )
        ) != len(
            indices
        ):

            raise RuntimeError(
                f"{target_split}: duplicate "
                "official indices"
            )


        if (
            indices
            !=
            sorted(
                indices
            )
        ):

            raise RuntimeError(
                f"{target_split}: indices "
                "are not sorted"
            )


        final_indices[
            target_split
        ] = indices


    # --------------------------------------------------------
    # 4. Load original DailyDialog nested text
    # --------------------------------------------------------

    split_data = {}


    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as outer:

        bad = outer.testzip()

        if bad is not None:

            raise RuntimeError(
                f"Outer archive CRC "
                f"failure: {bad}"
            )


        for split_name in [
            "train",
            "validation",
            "test",
        ]:

            split_data[
                split_name
            ] = load_split_text(
                outer,
                split_name,
            )


    if len(
        split_data[
            "train"
        ][
            "dialogues"
        ]
    ) != 11118:

        raise RuntimeError(
            "Original train count changed"
        )


    if len(
        split_data[
            "validation"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Original validation count changed"
        )


    if len(
        split_data[
            "test"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Original test count changed"
        )


    # --------------------------------------------------------
    # 5. Construct causal context-response examples
    #
    # No tokenizer, no truncation, no embedding.
    # --------------------------------------------------------

    registry_rows = []

    index_rows = []

    fingerprints_by_split = {
        "TARGET_TRAIN":
            defaultdict(list),

        "TARGET_DEV":
            defaultdict(list),

        "TARGET_TEST":
            defaultdict(list),
    }


    split_example_counts = Counter()

    split_dialogue_counts = Counter()

    split_utterance_counts = Counter()

    split_context_turn_counts = defaultdict(
        list
    )

    split_response_char_counts = defaultdict(
        list
    )

    seen_example_ids = set()


    for target_split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        official_split = (
            mapping[
                target_split
            ][
                "official_split"
            ]
        )

        data = split_data[
            official_split
        ]


        for official_index in (
            final_indices[
                target_split
            ]
        ):

            if not (
                0
                <=
                official_index
                <
                len(
                    data[
                        "dialogues"
                    ]
                )
            ):

                raise RuntimeError(
                    f"{target_split}: invalid "
                    f"official index "
                    f"{official_index}"
                )


            turns = data[
                "dialogues"
            ][
                official_index
            ]


            raw_dialogue_line = (
                data[
                    "raw_lines"
                ][
                    official_index
                ]
            )


            if len(
                turns
            ) < 2:

                raise RuntimeError(
                    f"{target_split}/"
                    f"{official_index}: "
                    "dialogue has fewer "
                    "than two turns"
                )


            split_dialogue_counts[
                target_split
            ] += 1


            split_utterance_counts[
                target_split
            ] += len(
                turns
            )


            dialogue_sha = (
                sha256_text(
                    raw_dialogue_line
                )
            )


            for target_turn_index in range(
                1,
                len(
                    turns
                ),
            ):

                context_turns = (
                    turns[
                        :target_turn_index
                    ]
                )

                response = (
                    turns[
                        target_turn_index
                    ]
                )


                if len(
                    context_turns
                ) != target_turn_index:

                    raise RuntimeError(
                        "Context construction "
                        "index failure"
                    )


                # By construction no future turn
                # and no target response position
                # enters the context.
                context_source_indices = list(
                    range(
                        target_turn_index
                    )
                )


                if target_turn_index in (
                    context_source_indices
                ):

                    raise RuntimeError(
                        "Target response index "
                        "entered its own context"
                    )


                if any(
                    index
                    >
                    target_turn_index
                    for index
                    in context_source_indices
                ):

                    raise RuntimeError(
                        "Future turn entered context"
                    )


                example_key = (
                    f"{target_split}|"
                    f"{official_split}|"
                    f"{official_index}|"
                    f"{target_turn_index}"
                )


                example_id = (
                    sha256_text(
                        example_key
                    )
                )


                if example_id in (
                    seen_example_ids
                ):

                    raise RuntimeError(
                        "Duplicate example_id: "
                        f"{example_id}"
                    )


                seen_example_ids.add(
                    example_id
                )


                payload = (
                    canonical_example_payload(
                        context_turns,
                        response,
                    )
                )


                fingerprint = (
                    sha256_text(
                        payload
                    )
                )


                context_json = (
                    json.dumps(
                        context_turns,
                        ensure_ascii=False,
                        separators=(
                            ",",
                            ":",
                        ),
                    )
                )


                context_sha = (
                    sha256_text(
                        context_json
                    )
                )


                response_sha = (
                    sha256_text(
                        response
                    )
                )


                # Local speaker parity only.
                # Turn 0 -> local speaker 1.
                target_local_speaker = (
                    1
                    +
                    (
                        target_turn_index
                        %
                        2
                    )
                )


                registry_row = {
                    "example_row":
                        len(
                            registry_rows
                        ),

                    "example_id":
                        example_id,

                    "example_key":
                        example_key,

                    "target_split":
                        target_split,

                    "official_split":
                        official_split,

                    "official_dialogue_index":
                        official_index,

                    "dialogue_sha256":
                        dialogue_sha,

                    "dialogue_turn_count":
                        len(
                            turns
                        ),

                    "target_turn_index":
                        target_turn_index,

                    "target_local_speaker":
                        target_local_speaker,

                    "context_turn_count":
                        len(
                            context_turns
                        ),

                    "context_turns":
                        list(
                            context_turns
                        ),

                    "context_sha256":
                        context_sha,

                    "response":
                        response,

                    "response_sha256":
                        response_sha,

                    "example_fingerprint_sha256":
                        fingerprint,

                    "context_uses_turn_indices":
                        context_source_indices,

                    "target_response_used_in_context":
                        False,

                    "future_turn_used_in_context":
                        False,
                }


                registry_rows.append(
                    registry_row
                )


                index_rows.append(
                    {
                        "example_row":
                            registry_row[
                                "example_row"
                            ],

                        "example_id":
                            example_id,

                        "target_split":
                            target_split,

                        "official_split":
                            official_split,

                        "official_dialogue_index":
                            official_index,

                        "target_turn_index":
                            target_turn_index,

                        "target_local_speaker":
                            target_local_speaker,

                        "context_turn_count":
                            len(
                                context_turns
                            ),

                        "dialogue_turn_count":
                            len(
                                turns
                            ),

                        "context_sha256":
                            context_sha,

                        "response_sha256":
                            response_sha,

                        "example_fingerprint_sha256":
                            fingerprint,

                        "response_character_count":
                            len(
                                response
                            ),
                    }
                )


                fingerprints_by_split[
                    target_split
                ][
                    fingerprint
                ].append(
                    example_id
                )


                split_example_counts[
                    target_split
                ] += 1


                split_context_turn_counts[
                    target_split
                ].append(
                    len(
                        context_turns
                    )
                )


                split_response_char_counts[
                    target_split
                ].append(
                    len(
                        response
                    )
                )


    # --------------------------------------------------------
    # 6. Exact topology checks
    # --------------------------------------------------------

    if len(
        registry_rows
    ) != EXPECTED_TOTAL_EXAMPLES:

        raise RuntimeError(
            "Total context-response example "
            "count changed.\n"
            f"expected={EXPECTED_TOTAL_EXAMPLES}\n"
            f"observed={len(registry_rows)}"
        )


    if dict(
        split_example_counts
    ) != EXPECTED_EXAMPLES:

        raise RuntimeError(
            "Per-split example counts changed.\n"
            f"expected={EXPECTED_EXAMPLES}\n"
            f"observed="
            f"{dict(split_example_counts)}"
        )


    if dict(
        split_dialogue_counts
    ) != EXPECTED_DIALOGUES:

        raise RuntimeError(
            "Selected dialogue counts changed."
        )


    if dict(
        split_utterance_counts
    ) != EXPECTED_UTTERANCES:

        raise RuntimeError(
            "Selected utterance counts changed.\n"
            f"expected={EXPECTED_UTTERANCES}\n"
            f"observed="
            f"{dict(split_utterance_counts)}"
        )


    # Mathematical identity:
    # sum(n_i - 1) =
    # sum(n_i) - number_of_dialogues.
    for target_split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        expected_from_identity = (
            split_utterance_counts[
                target_split
            ]
            -
            split_dialogue_counts[
                target_split
            ]
        )


        if (
            split_example_counts[
                target_split
            ]
            !=
            expected_from_identity
        ):

            raise RuntimeError(
                f"{target_split}: "
                "next-turn example identity "
                "failed"
            )


    # --------------------------------------------------------
    # 7. Within-split exact example duplication
    # --------------------------------------------------------

    within_split_duplicate_summary = {}


    for target_split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        groups = (
            fingerprints_by_split[
                target_split
            ]
        )


        duplicate_groups = {
            fingerprint:
                ids
            for fingerprint, ids
            in groups.items()
            if len(ids) > 1
        }


        within_split_duplicate_summary[
            target_split
        ] = {
            "unique_example_fingerprints":
                len(
                    groups
                ),

            "duplicate_fingerprint_groups":
                len(
                    duplicate_groups
                ),

            "examples_in_duplicate_groups":
                sum(
                    len(ids)
                    for ids
                    in duplicate_groups.values()
                ),
        }


    # --------------------------------------------------------
    # 8. Cross-split exact example overlap
    # --------------------------------------------------------

    overlap_rows = []


    pair_specs = [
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
    ]


    cross_overlap_summary = {}


    for left, right in pair_specs:

        shared = sorted(
            set(
                fingerprints_by_split[
                    left
                ]
            )
            &
            set(
                fingerprints_by_split[
                    right
                ]
            )
        )


        left_example_count = 0
        right_example_count = 0


        for fingerprint in shared:

            left_ids = (
                fingerprints_by_split[
                    left
                ][
                    fingerprint
                ]
            )

            right_ids = (
                fingerprints_by_split[
                    right
                ][
                    fingerprint
                ]
            )


            left_example_count += (
                len(
                    left_ids
                )
            )

            right_example_count += (
                len(
                    right_ids
                )
            )


            overlap_rows.append(
                {
                    "left_split":
                        left,

                    "right_split":
                        right,

                    "example_fingerprint_sha256":
                        fingerprint,

                    "left_example_count":
                        len(
                            left_ids
                        ),

                    "right_example_count":
                        len(
                            right_ids
                        ),

                    "left_example_ids":
                        ";".join(
                            left_ids
                        ),

                    "right_example_ids":
                        ";".join(
                            right_ids
                        ),
                }
            )


        cross_overlap_summary[
            f"{left}_vs_{right}"
        ] = {
            "shared_exact_fingerprints":
                len(
                    shared
                ),

            "left_examples_in_shared_fingerprints":
                left_example_count,

            "right_examples_in_shared_fingerprints":
                right_example_count,
        }


    total_cross_split_shared_fingerprints = sum(
        value[
            "shared_exact_fingerprints"
        ]
        for value
        in cross_overlap_summary.values()
    )


    # --------------------------------------------------------
    # 9. Serialize registry/index artifacts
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
            for row in registry_rows
        )
        +
        "\n"
    )


    atomic_write_text(
        REGISTRY_JSONL,
        registry_text,
    )


    index_columns = [
        "example_row",
        "example_id",
        "target_split",
        "official_split",
        "official_dialogue_index",
        "target_turn_index",
        "target_local_speaker",
        "context_turn_count",
        "dialogue_turn_count",
        "context_sha256",
        "response_sha256",
        "example_fingerprint_sha256",
        "response_character_count",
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
        INDEX_TSV,
        buffer.getvalue(),
    )


    overlap_columns = [
        "left_split",
        "right_split",
        "example_fingerprint_sha256",
        "left_example_count",
        "right_example_count",
        "left_example_ids",
        "right_example_ids",
    ]


    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        lineterminator="\n",
        fieldnames=overlap_columns,
    )

    writer.writeheader()


    for row in overlap_rows:

        writer.writerow(
            row
        )


    atomic_write_text(
        OVERLAP_CSV,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # 10. Registry statistics
    # --------------------------------------------------------

    split_stats = {}


    for target_split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        context_counts = (
            split_context_turn_counts[
                target_split
            ]
        )

        response_chars = (
            split_response_char_counts[
                target_split
            ]
        )


        split_stats[
            target_split
        ] = {
            "dialogues":
                split_dialogue_counts[
                    target_split
                ],

            "utterances":
                split_utterance_counts[
                    target_split
                ],

            "examples":
                split_example_counts[
                    target_split
                ],

            "context_turn_count": {
                "min":
                    min(
                        context_counts
                    ),

                "max":
                    max(
                        context_counts
                    ),

                "mean":
                    (
                        sum(
                            context_counts
                        )
                        /
                        len(
                            context_counts
                        )
                    ),
            },

            "response_character_count": {
                "min":
                    min(
                        response_chars
                    ),

                "max":
                    max(
                        response_chars
                    ),

                "mean":
                    (
                        sum(
                            response_chars
                        )
                        /
                        len(
                            response_chars
                        )
                    ),
            },

            "within_split_exact_duplicates":
                (
                    within_split_duplicate_summary[
                        target_split
                    ]
                ),
        }


    # --------------------------------------------------------
    # 11. Determine whether operational lock is safe
    # --------------------------------------------------------

    lockable = (
        total_cross_split_shared_fingerprints
        ==
        0
    )


    # --------------------------------------------------------
    # 12. Machine-readable audit
    # --------------------------------------------------------

    audit = {
        "status":
            (
                "PASS"
                if lockable
                else
                "REVIEW_REQUIRED"
            ),

        "version":
            "C3.00_V001",

        "construction_rule": {
            "task":
                "causal next-turn response generation",

            "for_each_dialogue":
                (
                    "For every target turn t >= 1, "
                    "context is all prior turns "
                    "[0, ..., t-1] and response is turn t."
                ),

            "full_history_preserved":
                True,

            "target_response_in_context":
                False,

            "future_turns_in_context":
                False,

            "tokenization_performed":
                False,

            "truncation_performed":
                False,

            "speaker_identity_annotation_used":
                False,

            "target_local_speaker":
                (
                    "Parity-derived local dialogue "
                    "speaker only; not a persistent "
                    "identity or persona label."
                ),
        },

        "upstream": {
            "C2_02_decision": {
                "path":
                    str(
                        C2_DECISION
                    ),

                "sha256":
                    c2_decision_sha,
            },

            "C2_02_lock": {
                "path":
                    str(
                        C2_LOCK
                    ),

                "sha256":
                    c2_lock_sha,
            },

            "target_split_lock": {
                "path":
                    str(
                        TARGET_SPLIT_LOCK
                    ),

                "sha256":
                    target_lock_sha,
            },

            "target_indices": {
                "path":
                    str(
                        TARGET_INDICES
                    ),

                "sha256":
                    target_indices_sha,
            },

            "target_assignments": {
                "path":
                    str(
                        TARGET_ASSIGNMENTS
                    ),

                "sha256":
                    target_assignments_sha,
            },

            "raw_archive": {
                "path":
                    str(
                        ARCHIVE
                    ),

                "sha256":
                    archive_sha,
            },
        },

        "split_statistics":
            split_stats,

        "total_examples":
            len(
                registry_rows
            ),

        "expected_total_examples":
            EXPECTED_TOTAL_EXAMPLES,

        "cross_split_exact_example_overlap":
            cross_overlap_summary,

        "total_cross_split_shared_exact_fingerprints":
            total_cross_split_shared_fingerprints,

        "lockable_without_example_level_adjustment":
            lockable,

        "artifacts": {
            "registry_jsonl": {
                "path":
                    str(
                        REGISTRY_JSONL
                    ),

                "sha256":
                    sha256_path(
                        REGISTRY_JSONL
                    ),
            },

            "index_tsv": {
                "path":
                    str(
                        INDEX_TSV
                    ),

                "sha256":
                    sha256_path(
                        INDEX_TSV
                    ),
            },

            "overlap_csv": {
                "path":
                    str(
                        OVERLAP_CSV
                    ),

                "sha256":
                    sha256_path(
                        OVERLAP_CSV
                    ),
            },
        },

        "safety": {
            "model_loaded":
                False,

            "tokenizer_loaded":
                False,

            "embedding_generated":
                False,

            "training_performed":
                False,

            "model_output_inspected":
                False,

            "TARGET_TEST_used_for_model_selection":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        audit,
    )


    # --------------------------------------------------------
    # 13. Human-readable audit
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C3.00 TARGET CONTEXT-RESPONSE REGISTRY AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS="
        +
        (
            "PASS"
            if lockable
            else
            "REVIEW_REQUIRED"
        )
    )

    lines.append("")

    lines.append(
        "CONSTRUCTION"
    )

    lines.append("-" * 100)

    lines.append(
        "example_rule=context=all prior turns; response=current target turn"
    )

    lines.append(
        "target_turn_starts_at=1"
    )

    lines.append(
        "target_response_in_context=False"
    )

    lines.append(
        "future_turn_used_in_context=False"
    )

    lines.append(
        "tokenization_performed=False"
    )

    lines.append(
        "truncation_performed=False"
    )

    lines.append("")


    for target_split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        x = split_stats[
            target_split
        ]

        lines.append(
            f"[{target_split}]"
        )

        lines.append(
            f"dialogues={x['dialogues']}"
        )

        lines.append(
            f"utterances={x['utterances']}"
        )

        lines.append(
            f"examples={x['examples']}"
        )

        lines.append(
            "context_turn_count_min="
            f"{x['context_turn_count']['min']}"
        )

        lines.append(
            "context_turn_count_max="
            f"{x['context_turn_count']['max']}"
        )

        lines.append(
            "within_split_duplicate_fingerprint_groups="
            f"{x['within_split_exact_duplicates']['duplicate_fingerprint_groups']}"
        )

        lines.append("")


    lines.append(
        "CROSS-SPLIT EXACT EXAMPLE OVERLAP"
    )

    lines.append("-" * 100)

    for key, value in (
        cross_overlap_summary.items()
    ):

        lines.append(
            f"{key}_shared_exact_fingerprints="
            f"{value['shared_exact_fingerprints']}"
        )


    lines.append(
        "total_cross_split_shared_exact_fingerprints="
        f"{total_cross_split_shared_fingerprints}"
    )

    lines.append(
        f"lockable_without_example_level_adjustment="
        f"{lockable}"
    )

    lines.append("")

    lines.append(
        "model_loaded=False"
    )

    lines.append(
        "embedding_generated=False"
    )

    lines.append(
        "training_performed=False"
    )


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(
            lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 14. Lock only when exact cross-split examples are clean
    # --------------------------------------------------------

    if lockable:

        lock = {
            "status":
                "LOCKED_PASS",

            "version":
                "C3.00_V001",

            "registry_jsonl": {
                "path":
                    str(
                        REGISTRY_JSONL
                    ),

                "sha256":
                    sha256_path(
                        REGISTRY_JSONL
                    ),
            },

            "index_tsv": {
                "path":
                    str(
                        INDEX_TSV
                    ),

                "sha256":
                    sha256_path(
                        INDEX_TSV
                    ),
            },

            "example_counts":
                EXPECTED_EXAMPLES,

            "total_examples":
                EXPECTED_TOTAL_EXAMPLES,

            "context_rule":
                (
                    "For response turn t >= 1, "
                    "use exactly the ordered full "
                    "history turns 0..t-1."
                ),

            "response_rule":
                "response is exactly turn t",

            "target_response_in_context":
                False,

            "future_turn_in_context":
                False,

            "serialization_for_model":
                "NOT_YET_LOCKED",

            "tokenization":
                "NOT_YET_LOCKED",

            "truncation":
                "NOT_YET_LOCKED",

            "cross_split_exact_example_overlap":
                0,

            "TARGET_TEST_rule":
                (
                    "Registry construction is allowed, "
                    "but TARGET_TEST examples remain "
                    "final-evaluation only."
                ),
        }


        atomic_write_json(
            LOCK_JSON,
            lock,
        )


        lock_lines = [
            "C3.00 TARGET CONTEXT-RESPONSE REGISTRY LOCK",
            "VERSION=V001",
            "=" * 100,
            "FINAL_STATUS=LOCKED_PASS",
            "",
            "TARGET_TRAIN_examples=76053",
            "TARGET_DEV_examples=5675",
            "TARGET_TEST_examples=4947",
            "TOTAL_examples=86675",
            "",
            "context_rule=all ordered prior turns 0..t-1",
            "response_rule=exact turn t",
            "target_response_in_context=False",
            "future_turn_in_context=False",
            "",
            "serialization_for_model=NOT_YET_LOCKED",
            "tokenization=NOT_YET_LOCKED",
            "truncation=NOT_YET_LOCKED",
            "",
            "cross_split_exact_example_overlap=0",
            "",
            "TARGET_TEST remains final-evaluation only.",
        ]


        atomic_write_text(
            LOCK_TXT,
            "\n".join(
                lock_lines
            )
            + "\n",
        )


        decision_lines = [
            "C3.00 TARGET CONTEXT-RESPONSE REGISTRY DECISION V001",
            "=" * 100,
            "FINAL=PASS",
            "The DailyDialog causal next-turn context-response registry is now frozen.",
            "TARGET_TRAIN contains 76053 examples.",
            "TARGET_DEV contains 5675 examples.",
            "TARGET_TEST contains 4947 examples.",
            "Every response uses only preceding dialogue turns as context.",
            "No target response or future dialogue turn enters its own context.",
            "No exact complete context-response example is shared across final target splits.",
            "No tokenization, truncation, embedding generation, or training was performed.",
            "",
            "NEXT=C3_01_TARGET_CONTENT_INPUT_SERIALIZATION_LOCK",
        ]


    else:

        decision_lines = [
            "C3.00 TARGET CONTEXT-RESPONSE REGISTRY DECISION V001",
            "=" * 100,
            "FINAL=REVIEW_REQUIRED",
            "The exact causal context-response registry was constructed successfully.",
            "However, at least one exact complete context-response fingerprint is shared across target splits.",
            "No operational C3.00 registry lock was written.",
            "No example has been silently removed or reassigned.",
            "No tokenization, embedding generation, or training was performed.",
            "",
            "NEXT=C3_00R_RESOLVE_EXACT_EXAMPLE_OVERLAP",
        ]


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 15. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C3.00 REGISTRY SUMMARY"
    )

    print("-" * 100)

    print(
        "TARGET_TRAIN_examples="
        f"{split_example_counts['TARGET_TRAIN']}"
    )

    print(
        "TARGET_DEV_examples="
        f"{split_example_counts['TARGET_DEV']}"
    )

    print(
        "TARGET_TEST_examples="
        f"{split_example_counts['TARGET_TEST']}"
    )

    print(
        "TOTAL_examples="
        f"{len(registry_rows)}"
    )

    print("")


    for key, value in (
        cross_overlap_summary.items()
    ):

        print(
            f"{key}_shared_exact_fingerprints="
            f"{value['shared_exact_fingerprints']}"
        )


    print(
        "total_cross_split_shared_exact_fingerprints="
        f"{total_cross_split_shared_fingerprints}"
    )

    print(
        "lockable_without_example_level_adjustment="
        f"{lockable}"
    )

    print("")

    print(
        "registry_sha256="
        + sha256_path(
            REGISTRY_JSONL
        )
    )

    print(
        "index_sha256="
        + sha256_path(
            INDEX_TSV
        )
    )

    print(
        "overlap_csv_sha256="
        + sha256_path(
            OVERLAP_CSV
        )
    )

    print(
        "audit_json_sha256="
        + sha256_path(
            AUDIT_JSON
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
        "C3.00 TARGET CONTEXT-RESPONSE "
        "REGISTRY FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
