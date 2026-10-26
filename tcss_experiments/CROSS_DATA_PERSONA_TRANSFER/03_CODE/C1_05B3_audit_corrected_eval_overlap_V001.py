#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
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
SUMMARY = CDPT / "07_SUMMARY"

ARCHIVE = (
    CDPT
    / "05_CACHE"
    / "DAILYDIALOG_RAW_V001"
    / "I17-1099.Datasets.zip"
)

EXPECTED_ARCHIVE_SHA = (
    "2de93416a95060057d8b95ef9e2ab9b17a317906f1e352414001a1887f081193"
)


# ============================================================
# C1.05B2 authorities
# ============================================================

B2_JSON = (
    AUDIT
    / "C1_05B2_DAILYDIALOG_DUPLICATE_AUDIT_V001.json"
)

EXPECTED_B2_JSON_SHA = (
    "486194a2a6a6062fba82d70f752d9bb6d4f3fcd910e8d1729743f1d91e6f28fd"
)

B2_MAPPING = (
    AUDIT
    / "C1_05B2_DAILYDIALOG_DUPLICATE_MAPPING_V001.csv"
)

EXPECTED_B2_MAPPING_SHA = (
    "8332ef8bf282c2d866e943e01b4235a03c749281acca4d1164c1225560701626"
)

B2_DECISION = (
    SUMMARY
    / "C1_05B2_DAILYDIALOG_DUPLICATE_AUDIT_DECISION_V001.txt"
)

EXPECTED_B2_DECISION_SHA = (
    "848523e2a63a3acbf3e702c4ab9a3353bcb6841ae4af78dbdad0f5c4ff986864"
)


# ============================================================
# Nested source members
# ============================================================

NESTED = {
    "train":
        "EMNLP_dataset/train.zip",

    "validation":
        "EMNLP_dataset/validation.zip",

    "test":
        "EMNLP_dataset/test.zip",
}


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    AUDIT
    / "C1_05B3_CORRECTED_EVAL_OVERLAP_AUDIT_V001.json"
)

TXT_OUT = (
    AUDIT
    / "C1_05B3_CORRECTED_EVAL_OVERLAP_AUDIT_V001.txt"
)

CSV_OUT = (
    AUDIT
    / "C1_05B3_CORRECTED_DEV_TEST_DUPLICATE_MAPPING_V001.csv"
)

DECISION = (
    SUMMARY
    / "C1_05B3_CORRECTED_EVAL_OVERLAP_DECISION_V001.txt"
)

FINAL_OUTPUTS = [
    JSON_OUT,
    TXT_OUT,
    CSV_OUT,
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


def verify_file(path, expected_sha, label):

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


def decode(data):
    return data.decode(
        "utf-8-sig",
        errors="strict",
    )


def parse_turns(line):

    turns = [
        part.strip()
        for part in line.split("__eou__")
    ]

    while turns and turns[-1] == "":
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
            "Interior empty turn detected"
        )

    return turns


def normalized_turns(line):

    return tuple(
        turn.casefold()
        for turn in parse_turns(line)
    )


def discover_text_member(nested_zip, split_name):

    candidates = []

    for info in nested_zip.infolist():

        if info.is_dir():
            continue

        name = Path(
            info.filename
        ).name.lower()

        if not name.endswith(
            ".txt"
        ):
            continue

        if "dialogues" not in name:
            continue

        if "act" in name:
            continue

        if "emotion" in name:
            continue

        candidates.append(
            info.filename
        )


    if len(candidates) != 1:
        raise RuntimeError(
            f"{split_name}: could not uniquely "
            f"discover dialogue text file: "
            f"{candidates}"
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

    nested_sha = hashlib.sha256(
        nested_bytes
    ).hexdigest()


    with zipfile.ZipFile(
        io.BytesIO(
            nested_bytes
        ),
        "r",
    ) as nested:

        bad = nested.testzip()

        if bad is not None:
            raise RuntimeError(
                f"{split_name} nested CRC "
                f"failure: {bad}"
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


    lines = decode(
        text_bytes
    ).splitlines()


    dialogues = [
        normalized_turns(
            line
        )
        for line in lines
    ]


    return {
        "outer_member":
            outer_member,

        "nested_sha256":
            nested_sha,

        "text_member":
            text_member,

        "text_sha256":
            hashlib.sha256(
                text_bytes
            ).hexdigest(),

        "raw_lines":
            lines,

        "dialogues":
            dialogues,
    }


# ============================================================
# Published duplicate criterion
#
# Same number of turns and either:
#  A. all corresponding turns identical case-insensitively
#  B. >= 3 corresponding turns identical case-insensitively
# ============================================================

def build_reference_index(records):
    """
    records:
      iterable of (original_index, normalized_turn_tuple)
    """

    exact = defaultdict(list)

    positional = defaultdict(
        list
    )


    for original_index, turns in records:

        exact[
            turns
        ].append(
            original_index
        )


        n = len(
            turns
        )


        for position, text in enumerate(
            turns
        ):

            positional[
                (
                    n,
                    position,
                    text,
                )
            ].append(
                original_index
            )


    return exact, positional


def find_duplicates(
    query_turns,
    exact_index,
    positional_index,
):

    exact_matches = set(
        exact_index.get(
            query_turns,
            [],
        )
    )


    counts = Counter()

    n = len(
        query_turns
    )


    for position, text in enumerate(
        query_turns
    ):

        counts.update(
            positional_index.get(
                (
                    n,
                    position,
                    text,
                ),
                [],
            )
        )


    matches = set(
        exact_matches
    )


    for reference_index, count in (
        counts.items()
    ):

        if count >= 3:
            matches.add(
                reference_index
            )


    result = []


    for reference_index in sorted(
        matches
    ):

        result.append(
            {
                "reference_index":
                    reference_index,

                "matching_corresponding_turns":
                    counts.get(
                        reference_index,
                        0,
                    ),

                "all_turns_exact_case_insensitive":
                    (
                        reference_index
                        in exact_matches
                    ),
            }
        )


    return result


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Immutability
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]


    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing "
            "C1.05B3 V001 artifact(s):\n"
            + "\n".join(
                existing
            )
        )


    # --------------------------------------------------------
    # Verify B2 provenance
    # --------------------------------------------------------

    b2_json_sha = verify_file(
        B2_JSON,
        EXPECTED_B2_JSON_SHA,
        "C1.05B2 JSON",
    )


    b2_mapping_sha = verify_file(
        B2_MAPPING,
        EXPECTED_B2_MAPPING_SHA,
        "C1.05B2 duplicate mapping",
    )


    b2_decision_sha = verify_file(
        B2_DECISION,
        EXPECTED_B2_DECISION_SHA,
        "C1.05B2 decision",
    )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        B2_DECISION.read_text(
            encoding="utf-8",
        )
    ):
        raise RuntimeError(
            "C1.05B2 diagnostic is not complete"
        )


    b2 = json.loads(
        B2_JSON.read_text(
            encoding="utf-8",
        )
    )


    published = (
        b2[
            "published_duplicate_criterion"
        ]
    )


    if (
        published[
            "reproduced_validation_duplicates"
        ]
        != 177
        or
        published[
            "reproduced_test_duplicates"
        ]
        != 228
        or
        published[
            "published_counts_match"
        ]
        is not True
    ):
        raise RuntimeError(
            "C1.05B2 published duplicate "
            "reproduction contract changed"
        )


    # --------------------------------------------------------
    # Read B2 removal indices
    # --------------------------------------------------------

    removed = {
        "validation":
            set(),

        "test":
            set(),
    }


    with B2_MAPPING.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(
            f
        )


        expected_columns = {
            "eval_split",
            "eval_index",
            "turn_count",
            "matching_train_count",
            "max_matching_corresponding_turns",
            "any_all_turns_exact_case_insensitive",
            "matching_train_indices",
        }


        if set(
            reader.fieldnames
            or []
        ) != expected_columns:

            raise RuntimeError(
                "Unexpected C1.05B2 mapping schema"
            )


        for row in reader:

            split = row[
                "eval_split"
            ]


            if split not in removed:
                raise RuntimeError(
                    f"Unexpected eval split "
                    f"in B2 mapping: {split}"
                )


            index = int(
                row[
                    "eval_index"
                ]
            )


            if index in removed[
                split
            ]:

                raise RuntimeError(
                    "Duplicate eval index in "
                    f"B2 mapping: "
                    f"{split}/{index}"
                )


            removed[
                split
            ].add(
                index
            )


    if len(
        removed[
            "validation"
        ]
    ) != 177:

        raise RuntimeError(
            "Expected 177 validation removals"
        )


    if len(
        removed[
            "test"
        ]
    ) != 228:

        raise RuntimeError(
            "Expected 228 test removals"
        )


    # --------------------------------------------------------
    # Verify raw archive
    # --------------------------------------------------------

    if not ARCHIVE.exists():
        raise RuntimeError(
            f"Missing raw archive: {ARCHIVE}"
        )


    archive_sha = sha256_path(
        ARCHIVE
    )


    if archive_sha != EXPECTED_ARCHIVE_SHA:
        raise RuntimeError(
            "DailyDialog raw archive SHA changed"
        )


    # --------------------------------------------------------
    # Load exact nested split text
    # --------------------------------------------------------

    split_data = {}


    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as outer:

        bad = outer.testzip()

        if bad is not None:
            raise RuntimeError(
                f"Outer archive CRC failure: {bad}"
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
            "Unexpected train dialogue count"
        )


    if len(
        split_data[
            "validation"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Unexpected validation dialogue count"
        )


    if len(
        split_data[
            "test"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Unexpected test dialogue count"
        )


    # Validate removal indices before use.
    for split in [
        "validation",
        "test",
    ]:

        n = len(
            split_data[
                split
            ][
                "dialogues"
            ]
        )


        invalid = sorted(
            index
            for index
            in removed[
                split
            ]
            if not (
                0
                <= index
                < n
            )
        )


        if invalid:
            raise RuntimeError(
                f"Invalid {split} removal "
                f"indices: {invalid[:20]}"
            )


    # --------------------------------------------------------
    # Construct candidate corrected index sets
    # --------------------------------------------------------

    corrected = {
        "validation": [
            i
            for i in range(1000)
            if i not in removed[
                "validation"
            ]
        ],

        "test": [
            i
            for i in range(1000)
            if i not in removed[
                "test"
            ]
        ],
    }


    if len(
        corrected[
            "validation"
        ]
    ) != 823:

        raise RuntimeError(
            "Corrected validation count != 823"
        )


    if len(
        corrected[
            "test"
        ]
    ) != 772:

        raise RuntimeError(
            "Corrected test count != 772"
        )


    # --------------------------------------------------------
    # Recheck TRAIN -> corrected DEV/TEST overlap.
    # Must be zero under the exact same criterion.
    # --------------------------------------------------------

    train_records = [
        (
            i,
            dialogue,
        )
        for i, dialogue
        in enumerate(
            split_data[
                "train"
            ][
                "dialogues"
            ]
        )
    ]


    train_exact, train_positional = (
        build_reference_index(
            train_records
        )
    )


    residual_train_duplicates = {
        "validation":
            [],

        "test":
            [],
    }


    for split in [
        "validation",
        "test",
    ]:

        dialogues = (
            split_data[
                split
            ][
                "dialogues"
            ]
        )


        for original_index in corrected[
            split
        ]:

            matches = find_duplicates(
                dialogues[
                    original_index
                ],
                train_exact,
                train_positional,
            )


            if matches:

                residual_train_duplicates[
                    split
                ].append(
                    {
                        "eval_index":
                            original_index,

                        "train_matches":
                            matches,
                    }
                )


    if residual_train_duplicates[
        "validation"
    ]:

        raise RuntimeError(
            "Corrected validation still "
            "contains train duplicates"
        )


    if residual_train_duplicates[
        "test"
    ]:

        raise RuntimeError(
            "Corrected test still contains "
            "train duplicates"
        )


    # --------------------------------------------------------
    # Corrected DEV -> corrected TEST overlap.
    #
    # Dev is the model-selection split.
    # Test is the final evaluation split.
    # --------------------------------------------------------

    corrected_dev_records = [
        (
            original_index,
            split_data[
                "validation"
            ][
                "dialogues"
            ][
                original_index
            ],
        )
        for original_index
        in corrected[
            "validation"
        ]
    ]


    dev_exact, dev_positional = (
        build_reference_index(
            corrected_dev_records
        )
    )


    dev_test_rows = []


    for test_index in corrected[
        "test"
    ]:

        test_turns = (
            split_data[
                "test"
            ][
                "dialogues"
            ][
                test_index
            ]
        )


        matches = find_duplicates(
            test_turns,
            dev_exact,
            dev_positional,
        )


        if not matches:
            continue


        for match in matches:

            dev_index = (
                match[
                    "reference_index"
                ]
            )


            dev_raw = (
                split_data[
                    "validation"
                ][
                    "raw_lines"
                ][
                    dev_index
                ]
            )


            test_raw = (
                split_data[
                    "test"
                ][
                    "raw_lines"
                ][
                    test_index
                ]
            )


            dev_test_rows.append(
                {
                    "validation_index":
                        dev_index,

                    "test_index":
                        test_index,

                    "turn_count":
                        len(
                            test_turns
                        ),

                    "matching_corresponding_turns":
                        match[
                            "matching_corresponding_turns"
                        ],

                    "all_turns_exact_case_insensitive":
                        match[
                            "all_turns_exact_case_insensitive"
                        ],

                    "raw_text_exact":
                        (
                            dev_raw
                            ==
                            test_raw
                        ),
                }
            )


    duplicate_test_indices_vs_dev = sorted(
        {
            row[
                "test_index"
            ]
            for row in dev_test_rows
        }
    )


    duplicate_dev_indices_vs_test = sorted(
        {
            row[
                "validation_index"
            ]
            for row in dev_test_rows
        }
    )


    # --------------------------------------------------------
    # Exact raw overlap after train-deduplication
    # --------------------------------------------------------

    corrected_dev_raw = {
        split_data[
            "validation"
        ][
            "raw_lines"
        ][i]
        for i in corrected[
            "validation"
        ]
    }


    corrected_test_raw = {
        split_data[
            "test"
        ][
            "raw_lines"
        ][i]
        for i in corrected[
            "test"
        ]
    }


    corrected_exact_raw_overlap = len(
        corrected_dev_raw
        &
        corrected_test_raw
    )


    # --------------------------------------------------------
    # Candidate fully isolated test:
    # preserve corrected DEV,
    # remove TEST examples matching corrected DEV.
    #
    # This is NOT locked by this diagnostic.
    # --------------------------------------------------------

    fully_isolated_test = [
        index
        for index in corrected[
            "test"
        ]
        if index not in set(
            duplicate_test_indices_vs_dev
        )
    ]


    fully_isolated_test_utterances = sum(
        len(
            split_data[
                "test"
            ][
                "dialogues"
            ][
                index
            ]
        )
        for index
        in fully_isolated_test
    )


    corrected_dev_utterances = sum(
        len(
            split_data[
                "validation"
            ][
                "dialogues"
            ][
                index
            ]
        )
        for index
        in corrected[
            "validation"
        ]
    )


    corrected_test_utterances = sum(
        len(
            split_data[
                "test"
            ][
                "dialogues"
            ][
                index
            ]
        )
        for index
        in corrected[
            "test"
        ]
    )


    # --------------------------------------------------------
    # Save dev-test mapping
    # --------------------------------------------------------

    with CSV_OUT.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        columns = [
            "validation_index",
            "test_index",
            "turn_count",
            "matching_corresponding_turns",
            "all_turns_exact_case_insensitive",
            "raw_text_exact",
        ]


        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        writer.writeheader()


        for row in sorted(
            dev_test_rows,
            key=lambda x: (
                x[
                    "test_index"
                ],
                x[
                    "validation_index"
                ],
            ),
        ):

            writer.writerow(
                row
            )


    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    result = {
        "status":
            "DIAGNOSTIC_COMPLETE",

        "raw_archive": {
            "path":
                str(
                    ARCHIVE
                ),

            "sha256":
                archive_sha,
        },

        "upstream_B2": {
            "json": {
                "path":
                    str(
                        B2_JSON
                    ),

                "sha256":
                    b2_json_sha,
            },

            "mapping": {
                "path":
                    str(
                        B2_MAPPING
                    ),

                "sha256":
                    b2_mapping_sha,
            },

            "decision": {
                "path":
                    str(
                        B2_DECISION
                    ),

                "sha256":
                    b2_decision_sha,
            },
        },

        "train_deduplicated_candidate": {
            "TARGET_TRAIN_dialogues":
                11118,

            "TARGET_DEV_dialogues":
                len(
                    corrected[
                        "validation"
                    ]
                ),

            "TARGET_DEV_utterances":
                corrected_dev_utterances,

            "TARGET_TEST_dialogues":
                len(
                    corrected[
                        "test"
                    ]
                ),

            "TARGET_TEST_utterances":
                corrected_test_utterances,

            "validation_removed_vs_train":
                len(
                    removed[
                        "validation"
                    ]
                ),

            "test_removed_vs_train":
                len(
                    removed[
                        "test"
                    ]
                ),

            "residual_train_duplicates_in_dev":
                len(
                    residual_train_duplicates[
                        "validation"
                    ]
                ),

            "residual_train_duplicates_in_test":
                len(
                    residual_train_duplicates[
                        "test"
                    ]
                ),
        },

        "corrected_dev_test_overlap": {
            "duplicate_pair_count":
                len(
                    dev_test_rows
                ),

            "unique_validation_dialogues":
                len(
                    duplicate_dev_indices_vs_test
                ),

            "unique_test_dialogues":
                len(
                    duplicate_test_indices_vs_dev
                ),

            "exact_raw_text_overlap_count":
                corrected_exact_raw_overlap,

            "duplicate_validation_indices":
                duplicate_dev_indices_vs_test,

            "duplicate_test_indices":
                duplicate_test_indices_vs_dev,

            "criterion":
                (
                    "Same NAACL 2022 corresponding-turn "
                    "criterion used for train-to-eval "
                    "deduplication."
                ),
        },

        "candidate_fully_isolated_protocol": {
            "TARGET_TRAIN_dialogues":
                11118,

            "TARGET_DEV_dialogues":
                823,

            "TARGET_DEV_utterances":
                corrected_dev_utterances,

            "TARGET_TEST_dialogues":
                len(
                    fully_isolated_test
                ),

            "TARGET_TEST_utterances":
                fully_isolated_test_utterances,

            "additional_test_removals_due_to_dev_overlap":
                len(
                    duplicate_test_indices_vs_dev
                ),

            "status":
                "CANDIDATE_ONLY_NOT_LOCKED",
        },

        "dev_test_mapping": {
            "path":
                str(
                    CSV_OUT
                ),

            "sha256":
                sha256_path(
                    CSV_OUT
                ),
        },

        "safety": {
            "dataset_modified":
                False,

            "final_split_lock_written":
                False,

            "training_performed":
                False,

            "embeddings_generated":
                False,

            "test_outputs_or_metrics_inspected":
                False,

            "test_used_for_selection":
                False,
        },
    }


    JSON_OUT.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Human report
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C1.05B3 CORRECTED DAILYDIALOG EVAL-OVERLAP AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS=DIAGNOSTIC_COMPLETE"
    )

    lines.append("")

    lines.append(
        "AFTER PUBLISHED TRAIN->EVAL DEDUPLICATION"
    )

    lines.append("-" * 100)

    lines.append(
        "TARGET_TRAIN_dialogues=11118"
    )

    lines.append(
        "TARGET_DEV_dialogues=823"
    )

    lines.append(
        f"TARGET_DEV_utterances="
        f"{corrected_dev_utterances}"
    )

    lines.append(
        "TARGET_TEST_dialogues=772"
    )

    lines.append(
        f"TARGET_TEST_utterances="
        f"{corrected_test_utterances}"
    )

    lines.append(
        "residual_train_duplicates_in_dev=0"
    )

    lines.append(
        "residual_train_duplicates_in_test=0"
    )

    lines.append("")

    lines.append(
        "CORRECTED DEV <-> CORRECTED TEST"
    )

    lines.append("-" * 100)

    lines.append(
        f"duplicate_pair_count="
        f"{len(dev_test_rows)}"
    )

    lines.append(
        f"unique_validation_dialogues="
        f"{len(duplicate_dev_indices_vs_test)}"
    )

    lines.append(
        f"unique_test_dialogues="
        f"{len(duplicate_test_indices_vs_dev)}"
    )

    lines.append(
        f"exact_raw_text_overlap_count="
        f"{corrected_exact_raw_overlap}"
    )

    lines.append("")

    lines.append(
        "CANDIDATE FULLY ISOLATED PROTOCOL"
    )

    lines.append("-" * 100)

    lines.append(
        "TARGET_TRAIN_dialogues=11118"
    )

    lines.append(
        "TARGET_DEV_dialogues=823"
    )

    lines.append(
        f"TARGET_TEST_dialogues="
        f"{len(fully_isolated_test)}"
    )

    lines.append(
        f"additional_test_removals_due_to_dev_overlap="
        f"{len(duplicate_test_indices_vs_dev)}"
    )

    lines.append("")

    lines.append(
        "No final target split has been locked."
    )

    lines.append(
        "No dataset file was modified."
    )


    TXT_OUT.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    decision = []

    decision.append(
        "C1.05B3 CORRECTED EVAL OVERLAP DECISION V001"
    )

    decision.append("=" * 100)

    decision.append(
        "FINAL=DIAGNOSTIC_COMPLETE"
    )

    decision.append(
        "Published train-to-validation/test "
        "duplicate removals were applied in-memory only."
    )

    decision.append(
        "Residual train duplicates in corrected "
        "validation=0."
    )

    decision.append(
        "Residual train duplicates in corrected test=0."
    )

    decision.append(
        "corrected_dev_test_duplicate_pairs="
        f"{len(dev_test_rows)}"
    )

    decision.append(
        "corrected_dev_test_unique_test_dialogues="
        f"{len(duplicate_test_indices_vs_dev)}"
    )

    decision.append(
        "corrected_dev_test_exact_raw_overlaps="
        f"{corrected_exact_raw_overlap}"
    )

    decision.append(
        "No final target split has been locked yet."
    )

    decision.append(
        "No model training, embedding generation, "
        "or evaluation was performed."
    )


    DECISION.write_text(
        "\n".join(
            decision
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision
        )
    )

    print("")

    print(
        "CORRECTED SPLITS AFTER TRAIN DEDUP"
    )

    print("-" * 100)

    print(
        f"TARGET_DEV: dialogues=823 "
        f"utterances={corrected_dev_utterances}"
    )

    print(
        f"TARGET_TEST: dialogues=772 "
        f"utterances={corrected_test_utterances}"
    )

    print("")

    print(
        f"corrected_dev_test_duplicate_pair_count="
        f"{len(dev_test_rows)}"
    )

    print(
        f"corrected_dev_test_unique_validation_dialogues="
        f"{len(duplicate_dev_indices_vs_test)}"
    )

    print(
        f"corrected_dev_test_unique_test_dialogues="
        f"{len(duplicate_test_indices_vs_dev)}"
    )

    print(
        f"corrected_dev_test_exact_raw_overlap_count="
        f"{corrected_exact_raw_overlap}"
    )

    print("")

    print(
        f"candidate_fully_isolated_test_dialogues="
        f"{len(fully_isolated_test)}"
    )

    print(
        f"candidate_fully_isolated_test_utterances="
        f"{fully_isolated_test_utterances}"
    )

    print("")

    print(
        "mapping_sha256="
        + sha256_path(
            CSV_OUT
        )
    )

    print(
        "json_sha256="
        + sha256_path(
            JSON_OUT
        )
    )

    print(
        "txt_sha256="
        + sha256_path(
            TXT_OUT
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
        "C1.05B3 DIAGNOSTIC FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
