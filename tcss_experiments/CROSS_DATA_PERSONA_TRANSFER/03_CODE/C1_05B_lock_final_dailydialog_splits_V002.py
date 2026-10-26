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


# ============================================================
# Immutable raw archive
# ============================================================

ARCHIVE = (
    CDPT
    / "05_CACHE"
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
# Upstream B2 authority:
# published train -> validation/test duplicate removals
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
# Upstream B3 authority:
# corrected dev -> corrected test duplicate removals
# ============================================================

B3_JSON = (
    AUDIT
    / "C1_05B3_CORRECTED_EVAL_OVERLAP_AUDIT_V001.json"
)

EXPECTED_B3_JSON_SHA = (
    "7b9dd8ee57586b07998e1fff9e04a2f25a0c6e08fc4b34132d2ca12f18748c17"
)

B3_MAPPING = (
    AUDIT
    / "C1_05B3_CORRECTED_DEV_TEST_DUPLICATE_MAPPING_V001.csv"
)

EXPECTED_B3_MAPPING_SHA = (
    "d4fc493fae8165e34c8573e5f1a47bbf93ce98582bd1c1d362406f41220984c7"
)

B3_DECISION = (
    SUMMARY
    / "C1_05B3_CORRECTED_EVAL_OVERLAP_DECISION_V001.txt"
)

EXPECTED_B3_DECISION_SHA = (
    "26f2ec3d046cb162384cc0b7bbf95603bbd991c304d4988544a336f0b4d268f7"
)


# ============================================================
# Source-side protocol authority
# ============================================================

SOURCE_SPLIT_LOCK = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.txt"
)

EXPECTED_SOURCE_SPLIT_LOCK_SHA = (
    "1424ede4b1d07b5283f0bb4b0de8c1d540e6c900afa872b5854b1c4581406ecd"
)


# ============================================================
# Known immutable source annotation anomaly
# ============================================================

MALFORMED_TRAIN_INDEX = 7851

EXPECTED_MALFORMED_UTTERANCES = 12
EXPECTED_MALFORMED_ACT_LABELS = 11
EXPECTED_MALFORMED_EMOTION_LABELS = 11


# ============================================================
# Expected final protocol counts
# ============================================================

EXPECTED = {
    "TARGET_TRAIN_dialogues":
        11118,

    "TARGET_TRAIN_utterances":
        87171,

    "TARGET_DEV_dialogues":
        823,

    "TARGET_DEV_utterances":
        6498,

    "TARGET_TEST_dialogues":
        757,

    "TARGET_TEST_utterances":
        5704,

    "excluded_validation_train_duplicates":
        177,

    "excluded_test_train_duplicates":
        228,

    "excluded_test_dev_duplicates":
        15,
}


# ============================================================
# Final artifacts
# ============================================================

LOCK_JSON = (
    PROTOCOL
    / "C1_05B_DAILYDIALOG_FINAL_TARGET_SPLIT_LOCK_V002.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C1_05B_DAILYDIALOG_FINAL_TARGET_SPLIT_LOCK_V002.txt"
)

ASSIGNMENTS_TSV = (
    AUDIT
    / "C1_05B_DAILYDIALOG_FINAL_DIALOGUE_ASSIGNMENTS_V002.tsv"
)

INDICES_JSON = (
    AUDIT
    / "C1_05B_DAILYDIALOG_FINAL_TARGET_INDICES_V002.json"
)

DECISION = (
    SUMMARY
    / "C1_05B_DAILYDIALOG_FINAL_SPLIT_DECISION_V002.txt"
)


FINAL_OUTPUTS = [
    LOCK_JSON,
    LOCK_TXT,
    ASSIGNMENTS_TSV,
    INDICES_JSON,
    DECISION,
]


# ============================================================
# Helpers
# ============================================================

def sha256_path(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def sha256_bytes(data):

    return hashlib.sha256(
        data
    ).hexdigest()


def sha256_text(text):

    return hashlib.sha256(
        text.encode(
            "utf-8"
        )
    ).hexdigest()


def verify_file(
    path,
    expected_sha,
    label,
):

    if not path.exists():

        raise RuntimeError(
            f"Missing {label}: {path}"
        )


    actual = sha256_path(
        path
    )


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
            f"Unexpected temporary file "
            f"already exists: {temp}"
        )


    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        f.write(
            text
        )

        f.flush()

        os.fsync(
            f.fileno()
        )


    temp.replace(
        path
    )


def atomic_write_json(
    path,
    obj,
):

    text = (
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


    atomic_write_text(
        path,
        text,
    )


def decode(data):

    return data.decode(
        "utf-8-sig",
        errors="strict",
    )


def parse_turns(line):

    turns = [
        value.strip()
        for value in line.split(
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
            "Dialogue contains zero utterances"
        )


    if any(
        value == ""
        for value in turns
    ):

        raise RuntimeError(
            "Interior empty utterance detected"
        )


    return turns


def normalized_turns(line):

    return tuple(
        turn.casefold()
        for turn in parse_turns(
            line
        )
    )


def parse_labels(line):

    values = []


    for token in line.strip().split():

        try:

            values.append(
                int(
                    token
                )
            )

        except ValueError:

            raise RuntimeError(
                f"Non-integer annotation: "
                f"{token!r}"
            )


    return values


def discover_roles(
    nested,
    split_name,
):

    names = [
        info.filename
        for info in nested.infolist()
        if not info.is_dir()
    ]


    text = [
        name
        for name in names
        if (
            Path(
                name
            ).suffix.lower()
            == ".txt"
            and
            "dialogues"
            in
            Path(
                name
            ).name.lower()
            and
            "act"
            not in
            Path(
                name
            ).name.lower()
            and
            "emotion"
            not in
            Path(
                name
            ).name.lower()
        )
    ]


    act = [
        name
        for name in names
        if (
            Path(
                name
            ).suffix.lower()
            == ".txt"
            and
            "dialogues_act"
            in
            Path(
                name
            ).name.lower()
        )
    ]


    emotion = [
        name
        for name in names
        if (
            Path(
                name
            ).suffix.lower()
            == ".txt"
            and
            "dialogues_emotion"
            in
            Path(
                name
            ).name.lower()
        )
    ]


    if (
        len(text) != 1
        or
        len(act) != 1
        or
        len(emotion) != 1
    ):

        raise RuntimeError(
            f"{split_name}: could not "
            f"uniquely discover schema\n"
            f"text={text}\n"
            f"act={act}\n"
            f"emotion={emotion}"
        )


    return {
        "text":
            text[0],

        "act":
            act[0],

        "emotion":
            emotion[0],
    }


def load_split(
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
            f"{split_name}: invalid "
            "nested ZIP"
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
                f"{split_name}: nested "
                f"CRC failure: {bad}"
            )


        roles = discover_roles(
            nested,
            split_name,
        )


        text_bytes = nested.read(
            roles[
                "text"
            ]
        )

        act_bytes = nested.read(
            roles[
                "act"
            ]
        )

        emotion_bytes = nested.read(
            roles[
                "emotion"
            ]
        )


    text_lines = decode(
        text_bytes
    ).splitlines()


    act_lines = decode(
        act_bytes
    ).splitlines()


    emotion_lines = decode(
        emotion_bytes
    ).splitlines()


    if not (
        len(
            text_lines
        )
        ==
        len(
            act_lines
        )
        ==
        len(
            emotion_lines
        )
    ):

        raise RuntimeError(
            f"{split_name}: nested line "
            "counts differ"
        )


    dialogues = [
        parse_turns(
            line
        )
        for line in text_lines
    ]


    normalized = [
        normalized_turns(
            line
        )
        for line in text_lines
    ]


    return {
        "outer_member":
            outer_member,

        "nested_archive_sha256":
            nested_sha,

        "roles":
            roles,

        "text_sha256":
            sha256_bytes(
                text_bytes
            ),

        "act_sha256":
            sha256_bytes(
                act_bytes
            ),

        "emotion_sha256":
            sha256_bytes(
                emotion_bytes
            ),

        "text_lines":
            text_lines,

        "act_lines":
            act_lines,

        "emotion_lines":
            emotion_lines,

        "dialogues":
            dialogues,

        "normalized":
            normalized,
    }


def build_reference_index(
    records,
):
    """
    records:
      (original_index, normalized_turn_tuple)
    """

    exact = defaultdict(
        list
    )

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


        for position, turn in enumerate(
            turns
        ):

            positional[
                (
                    n,
                    position,
                    turn,
                )
            ].append(
                original_index
            )


    return (
        exact,
        positional,
    )


def find_duplicates(
    query_turns,
    exact_index,
    positional_index,
):
    """
    Locked corresponding-turn duplicate rule:

    same number of turns AND
      all corresponding turns equal case-insensitively
    OR
      at least three corresponding turns equal
      case-insensitively.
    """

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


    for position, turn in enumerate(
        query_turns
    ):

        counts.update(
            positional_index.get(
                (
                    n,
                    position,
                    turn,
                ),
                [],
            )
        )


    qualifying = set(
        exact_matches
    )


    for reference_index, count in (
        counts.items()
    ):

        if count >= 3:

            qualifying.add(
                reference_index
            )


    return sorted(
        qualifying
    )


def read_b2_removals():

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
                "Unexpected B2 mapping schema"
            )


        for row in reader:

            split_name = row[
                "eval_split"
            ]


            if split_name not in removed:

                raise RuntimeError(
                    f"Unexpected B2 split: "
                    f"{split_name}"
                )


            index = int(
                row[
                    "eval_index"
                ]
            )


            if index in removed[
                split_name
            ]:

                raise RuntimeError(
                    f"Duplicate B2 removal "
                    f"index: "
                    f"{split_name}/{index}"
                )


            removed[
                split_name
            ].add(
                index
            )


    return removed


def read_b3_test_removals():

    test_indices = set()

    validation_indices = set()

    pair_count = 0


    with B3_MAPPING.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:


        reader = csv.DictReader(
            f
        )


        expected_columns = {
            "validation_index",
            "test_index",
            "turn_count",
            "matching_corresponding_turns",
            "all_turns_exact_case_insensitive",
            "raw_text_exact",
        }


        if set(
            reader.fieldnames
            or []
        ) != expected_columns:

            raise RuntimeError(
                "Unexpected B3 mapping schema"
            )


        for row in reader:

            pair_count += 1


            validation_indices.add(
                int(
                    row[
                        "validation_index"
                    ]
                )
            )


            test_indices.add(
                int(
                    row[
                        "test_index"
                    ]
                )
            )


    return {
        "pair_count":
            pair_count,

        "validation_indices":
            validation_indices,

        "test_indices":
            test_indices,
    }


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Final artifacts must not already exist.
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]


    if existing:

        raise RuntimeError(
            "Refusing to overwrite "
            "existing C1.05B V002 "
            "final artifact(s):\n"
            + "\n".join(
                existing
            )
        )


    # --------------------------------------------------------
    # 2. Verify provenance artifacts.
    # --------------------------------------------------------

    source_split_lock_sha = (
        verify_file(
            SOURCE_SPLIT_LOCK,
            EXPECTED_SOURCE_SPLIT_LOCK_SHA,
            "C1.04B source split lock",
        )
    )


    b2_json_sha = verify_file(
        B2_JSON,
        EXPECTED_B2_JSON_SHA,
        "C1.05B2 JSON",
    )


    b2_mapping_sha = verify_file(
        B2_MAPPING,
        EXPECTED_B2_MAPPING_SHA,
        "C1.05B2 mapping",
    )


    b2_decision_sha = verify_file(
        B2_DECISION,
        EXPECTED_B2_DECISION_SHA,
        "C1.05B2 decision",
    )


    b3_json_sha = verify_file(
        B3_JSON,
        EXPECTED_B3_JSON_SHA,
        "C1.05B3 JSON",
    )


    b3_mapping_sha = verify_file(
        B3_MAPPING,
        EXPECTED_B3_MAPPING_SHA,
        "C1.05B3 mapping",
    )


    b3_decision_sha = verify_file(
        B3_DECISION,
        EXPECTED_B3_DECISION_SHA,
        "C1.05B3 decision",
    )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        B2_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "B2 diagnostic is not complete"
        )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        B3_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "B3 diagnostic is not complete"
        )


    # --------------------------------------------------------
    # 3. Verify diagnostic facts from JSON.
    # --------------------------------------------------------

    b2 = json.loads(
        B2_JSON.read_text(
            encoding="utf-8"
        )
    )


    b3 = json.loads(
        B3_JSON.read_text(
            encoding="utf-8"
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
            "B2 duplicate reproduction "
            "contract changed"
        )


    overlap = (
        b3[
            "corrected_dev_test_overlap"
        ]
    )


    if (
        overlap[
            "duplicate_pair_count"
        ]
        != 15
        or
        overlap[
            "unique_validation_dialogues"
        ]
        != 15
        or
        overlap[
            "unique_test_dialogues"
        ]
        != 15
        or
        overlap[
            "exact_raw_text_overlap_count"
        ]
        != 4
    ):

        raise RuntimeError(
            "B3 corrected dev/test "
            "overlap contract changed"
        )


    # --------------------------------------------------------
    # 4. Verify immutable raw archive.
    # --------------------------------------------------------

    if not ARCHIVE.exists():

        raise RuntimeError(
            f"Missing raw archive: "
            f"{ARCHIVE}"
        )


    archive_sha = sha256_path(
        ARCHIVE
    )


    if (
        archive_sha
        !=
        EXPECTED_ARCHIVE_SHA
    ):

        raise RuntimeError(
            "Raw DailyDialog archive "
            "SHA changed"
        )


    # --------------------------------------------------------
    # 5. Load exact nested source text/annotations.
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
            ] = load_split(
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
            "Train dialogue count changed"
        )


    if len(
        split_data[
            "validation"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Validation dialogue count changed"
        )


    if len(
        split_data[
            "test"
        ][
            "dialogues"
        ]
    ) != 1000:

        raise RuntimeError(
            "Test dialogue count changed"
        )


    # --------------------------------------------------------
    # 6. Re-establish annotation alignment contract.
    # --------------------------------------------------------

    mismatch_rows = []


    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        data = split_data[
            split_name
        ]


        for index, turns in enumerate(
            data[
                "dialogues"
            ]
        ):

            acts = parse_labels(
                data[
                    "act_lines"
                ][index]
            )


            emotions = parse_labels(
                data[
                    "emotion_lines"
                ][index]
            )


            if (
                len(
                    acts
                )
                !=
                len(
                    turns
                )
                or
                len(
                    emotions
                )
                !=
                len(
                    turns
                )
            ):

                mismatch_rows.append(
                    {
                        "split":
                            split_name,

                        "index":
                            index,

                        "utterances":
                            len(
                                turns
                            ),

                        "act_labels":
                            len(
                                acts
                            ),

                        "emotion_labels":
                            len(
                                emotions
                            ),
                    }
                )


    expected_mismatch = [
        {
            "split":
                "train",

            "index":
                MALFORMED_TRAIN_INDEX,

            "utterances":
                EXPECTED_MALFORMED_UTTERANCES,

            "act_labels":
                EXPECTED_MALFORMED_ACT_LABELS,

            "emotion_labels":
                EXPECTED_MALFORMED_EMOTION_LABELS,
        }
    ]


    if mismatch_rows != expected_mismatch:

        raise RuntimeError(
            "Annotation-alignment "
            "contract changed:\n"
            + repr(
                mismatch_rows
            )
        )


    # --------------------------------------------------------
    # 7. Derive final exclusion sets from locked mappings.
    # --------------------------------------------------------

    b2_removed = (
        read_b2_removals()
    )


    if len(
        b2_removed[
            "validation"
        ]
    ) != 177:

        raise RuntimeError(
            "B2 validation removal "
            "count != 177"
        )


    if len(
        b2_removed[
            "test"
        ]
    ) != 228:

        raise RuntimeError(
            "B2 test removal "
            "count != 228"
        )


    b3_removed = (
        read_b3_test_removals()
    )


    if (
        b3_removed[
            "pair_count"
        ]
        != 15
        or
        len(
            b3_removed[
                "validation_indices"
            ]
        )
        != 15
        or
        len(
            b3_removed[
                "test_indices"
            ]
        )
        != 15
    ):

        raise RuntimeError(
            "B3 mapping does not "
            "contain exactly 15 unique "
            "dev/test duplicate pairs"
        )


    # B3 was defined only on the B2-corrected
    # evaluation sets, so these must not overlap
    # B2 removals.
    if (
        b3_removed[
            "validation_indices"
        ]
        &
        b2_removed[
            "validation"
        ]
    ):

        raise RuntimeError(
            "B3 references a validation "
            "dialogue already removed by B2"
        )


    if (
        b3_removed[
            "test_indices"
        ]
        &
        b2_removed[
            "test"
        ]
    ):

        raise RuntimeError(
            "B3 references a test dialogue "
            "already removed by B2"
        )


    # --------------------------------------------------------
    # 8. Final target indices.
    # --------------------------------------------------------

    target_train = list(
        range(
            11118
        )
    )


    target_dev = [
        index
        for index in range(
            1000
        )
        if index not in b2_removed[
            "validation"
        ]
    ]


    target_test = [
        index
        for index in range(
            1000
        )
        if (
            index
            not in
            b2_removed[
                "test"
            ]
            and
            index
            not in
            b3_removed[
                "test_indices"
            ]
        )
    ]


    if len(
        target_train
    ) != 11118:

        raise RuntimeError(
            "Final train count mismatch"
        )


    if len(
        target_dev
    ) != 823:

        raise RuntimeError(
            "Final dev count mismatch"
        )


    if len(
        target_test
    ) != 757:

        raise RuntimeError(
            "Final test count mismatch"
        )


    # --------------------------------------------------------
    # 9. Utterance totals.
    # --------------------------------------------------------

    train_utterances = sum(
        len(
            split_data[
                "train"
            ][
                "dialogues"
            ][index]
        )
        for index in target_train
    )


    dev_utterances = sum(
        len(
            split_data[
                "validation"
            ][
                "dialogues"
            ][index]
        )
        for index in target_dev
    )


    test_utterances = sum(
        len(
            split_data[
                "test"
            ][
                "dialogues"
            ][index]
        )
        for index in target_test
    )


    observed_counts = {
        "TARGET_TRAIN_dialogues":
            len(
                target_train
            ),

        "TARGET_TRAIN_utterances":
            train_utterances,

        "TARGET_DEV_dialogues":
            len(
                target_dev
            ),

        "TARGET_DEV_utterances":
            dev_utterances,

        "TARGET_TEST_dialogues":
            len(
                target_test
            ),

        "TARGET_TEST_utterances":
            test_utterances,

        "excluded_validation_train_duplicates":
            len(
                b2_removed[
                    "validation"
                ]
            ),

        "excluded_test_train_duplicates":
            len(
                b2_removed[
                    "test"
                ]
            ),

        "excluded_test_dev_duplicates":
            len(
                b3_removed[
                    "test_indices"
                ]
            ),
    }


    if observed_counts != EXPECTED:

        raise RuntimeError(
            "Final target count contract "
            "does not match expected values.\n"
            f"expected={EXPECTED}\n"
            f"observed={observed_counts}"
        )


    # --------------------------------------------------------
    # 10. Independently recheck final cross-split leakage.
    # --------------------------------------------------------

    train_records = [
        (
            index,
            split_data[
                "train"
            ][
                "normalized"
            ][index],
        )
        for index in target_train
    ]


    dev_records = [
        (
            index,
            split_data[
                "validation"
            ][
                "normalized"
            ][index],
        )
        for index in target_dev
    ]


    test_records = [
        (
            index,
            split_data[
                "test"
            ][
                "normalized"
            ][index],
        )
        for index in target_test
    ]


    train_exact, train_pos = (
        build_reference_index(
            train_records
        )
    )


    dev_exact, dev_pos = (
        build_reference_index(
            dev_records
        )
    )


    residual_train_dev = []


    for index in target_dev:

        matches = find_duplicates(
            split_data[
                "validation"
            ][
                "normalized"
            ][index],
            train_exact,
            train_pos,
        )


        if matches:

            residual_train_dev.append(
                {
                    "dev_index":
                        index,

                    "train_matches":
                        matches,
                }
            )


    residual_train_test = []


    for index in target_test:

        matches = find_duplicates(
            split_data[
                "test"
            ][
                "normalized"
            ][index],
            train_exact,
            train_pos,
        )


        if matches:

            residual_train_test.append(
                {
                    "test_index":
                        index,

                    "train_matches":
                        matches,
                }
            )


    residual_dev_test = []


    for index in target_test:

        matches = find_duplicates(
            split_data[
                "test"
            ][
                "normalized"
            ][index],
            dev_exact,
            dev_pos,
        )


        if matches:

            residual_dev_test.append(
                {
                    "test_index":
                        index,

                    "dev_matches":
                        matches,
                }
            )


    if residual_train_dev:

        raise RuntimeError(
            "Final TARGET_DEV still "
            "duplicates TARGET_TRAIN"
        )


    if residual_train_test:

        raise RuntimeError(
            "Final TARGET_TEST still "
            "duplicates TARGET_TRAIN"
        )


    if residual_dev_test:

        raise RuntimeError(
            "Final TARGET_TEST still "
            "duplicates TARGET_DEV"
        )


    # Exact raw-text overlaps must therefore
    # also be zero.
    final_train_raw = {
        split_data[
            "train"
        ][
            "text_lines"
        ][index]
        for index in target_train
    }


    final_dev_raw = {
        split_data[
            "validation"
        ][
            "text_lines"
        ][index]
        for index in target_dev
    }


    final_test_raw = {
        split_data[
            "test"
        ][
            "text_lines"
        ][index]
        for index in target_test
    }


    exact_raw_overlap = {
        "train_dev":
            len(
                final_train_raw
                &
                final_dev_raw
            ),

        "train_test":
            len(
                final_train_raw
                &
                final_test_raw
            ),

        "dev_test":
            len(
                final_dev_raw
                &
                final_test_raw
            ),
    }


    if any(
        value != 0
        for value
        in exact_raw_overlap.values()
    ):

        raise RuntimeError(
            "Final exact raw-text "
            f"overlap is nonzero: "
            f"{exact_raw_overlap}"
        )


    # --------------------------------------------------------
    # 11. Build full dialogue assignment table.
    # --------------------------------------------------------

    assignment_rows = []


    # TRAIN
    for index in range(
        11118
    ):

        if (
            index
            ==
            MALFORMED_TRAIN_INDEX
        ):

            annotation_status = (
                "INCOMPLETE_ACT_EMOTION"
            )

            annotation_policy = (
                "TEXT_GENERATION_ALLOWED;"
                "ACT_EMOTION_ANALYSIS_PROHIBITED"
            )

        else:

            annotation_status = (
                "ALIGNED"
            )

            annotation_policy = (
                "NORMAL"
            )


        assignment_rows.append(
            {
                "official_split":
                    "train",

                "official_index":
                    index,

                "final_status":
                    "INCLUDED",

                "target_split":
                    "TARGET_TRAIN",

                "reason":
                    "OFFICIAL_TRAIN",

                "utterance_count":
                    len(
                        split_data[
                            "train"
                        ][
                            "dialogues"
                        ][index]
                    ),

                "text_sha256":
                    sha256_text(
                        split_data[
                            "train"
                        ][
                            "text_lines"
                        ][index]
                    ),

                "annotation_status":
                    annotation_status,

                "annotation_policy":
                    annotation_policy,
            }
        )


    # VALIDATION
    for index in range(
        1000
    ):

        if index in b2_removed[
            "validation"
        ]:

            final_status = (
                "EXCLUDED"
            )

            target_split = (
                "NONE"
            )

            reason = (
                "TRAIN_DUPLICATE_"
                "NAACL2022_CRITERION"
            )

        else:

            final_status = (
                "INCLUDED"
            )

            target_split = (
                "TARGET_DEV"
            )

            reason = (
                "CORRECTED_VALIDATION"
            )


        assignment_rows.append(
            {
                "official_split":
                    "validation",

                "official_index":
                    index,

                "final_status":
                    final_status,

                "target_split":
                    target_split,

                "reason":
                    reason,

                "utterance_count":
                    len(
                        split_data[
                            "validation"
                        ][
                            "dialogues"
                        ][index]
                    ),

                "text_sha256":
                    sha256_text(
                        split_data[
                            "validation"
                        ][
                            "text_lines"
                        ][index]
                    ),

                "annotation_status":
                    "ALIGNED",

                "annotation_policy":
                    "NORMAL",
            }
        )


    # TEST
    for index in range(
        1000
    ):

        if index in b2_removed[
            "test"
        ]:

            final_status = (
                "EXCLUDED"
            )

            target_split = (
                "NONE"
            )

            reason = (
                "TRAIN_DUPLICATE_"
                "NAACL2022_CRITERION"
            )

        elif index in b3_removed[
            "test_indices"
        ]:

            final_status = (
                "EXCLUDED"
            )

            target_split = (
                "NONE"
            )

            reason = (
                "DEV_DUPLICATE_"
                "SAME_CORRESPONDING_TURN_CRITERION"
            )

        else:

            final_status = (
                "INCLUDED"
            )

            target_split = (
                "TARGET_TEST"
            )

            reason = (
                "FINAL_EVAL_ISOLATED_TEST"
            )


        assignment_rows.append(
            {
                "official_split":
                    "test",

                "official_index":
                    index,

                "final_status":
                    final_status,

                "target_split":
                    target_split,

                "reason":
                    reason,

                "utterance_count":
                    len(
                        split_data[
                            "test"
                        ][
                            "dialogues"
                        ][index]
                    ),

                "text_sha256":
                    sha256_text(
                        split_data[
                            "test"
                        ][
                            "text_lines"
                        ][index]
                    ),

                "annotation_status":
                    "ALIGNED",

                "annotation_policy":
                    "NORMAL",
            }
        )


    if len(
        assignment_rows
    ) != 13118:

        raise RuntimeError(
            "Assignment table must "
            "contain exactly 13118 "
            "original dialogues"
        )


    # --------------------------------------------------------
    # 12. Validate assignment summary.
    # --------------------------------------------------------

    status_counter = Counter(
        (
            row[
                "official_split"
            ],
            row[
                "final_status"
            ],
            row[
                "target_split"
            ],
            row[
                "reason"
            ],
        )
        for row in assignment_rows
    )


    required_assignment_counts = {
        (
            "train",
            "INCLUDED",
            "TARGET_TRAIN",
            "OFFICIAL_TRAIN",
        ):
            11118,

        (
            "validation",
            "INCLUDED",
            "TARGET_DEV",
            "CORRECTED_VALIDATION",
        ):
            823,

        (
            "validation",
            "EXCLUDED",
            "NONE",
            "TRAIN_DUPLICATE_NAACL2022_CRITERION",
        ):
            177,

        (
            "test",
            "INCLUDED",
            "TARGET_TEST",
            "FINAL_EVAL_ISOLATED_TEST",
        ):
            757,

        (
            "test",
            "EXCLUDED",
            "NONE",
            "TRAIN_DUPLICATE_NAACL2022_CRITERION",
        ):
            228,

        (
            "test",
            "EXCLUDED",
            "NONE",
            "DEV_DUPLICATE_SAME_CORRESPONDING_TURN_CRITERION",
        ):
            15,
    }


    if (
        status_counter
        !=
        Counter(
            required_assignment_counts
        )
    ):

        raise RuntimeError(
            "Final assignment summary "
            "is not exact.\n"
            f"observed={status_counter}"
        )


    # --------------------------------------------------------
    # 13. Prepare assignment TSV in memory.
    # --------------------------------------------------------

    assignment_columns = [
        "official_split",
        "official_index",
        "final_status",
        "target_split",
        "reason",
        "utterance_count",
        "text_sha256",
        "annotation_status",
        "annotation_policy",
    ]


    buffer = io.StringIO()


    writer = csv.DictWriter(
        buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=assignment_columns,
    )


    writer.writeheader()


    for row in assignment_rows:

        writer.writerow(
            row
        )


    assignment_text = (
        buffer.getvalue()
    )


    # --------------------------------------------------------
    # 14. Exact final index authority.
    # --------------------------------------------------------

    index_payload = {
        "version":
            "C1.05B_V002",

        "indexing":
            "zero_based_within_original_nested_split",

        "TARGET_TRAIN": {
            "official_source":
                "train",

            "indices":
                target_train,

            "dialogues":
                len(
                    target_train
                ),

            "utterances":
                train_utterances,
        },

        "TARGET_DEV": {
            "official_source":
                "validation",

            "indices":
                target_dev,

            "dialogues":
                len(
                    target_dev
                ),

            "utterances":
                dev_utterances,
        },

        "TARGET_TEST": {
            "official_source":
                "test",

            "indices":
                target_test,

            "dialogues":
                len(
                    target_test
                ),

            "utterances":
                test_utterances,
        },

        "excluded": {
            "validation_train_duplicates":
                sorted(
                    b2_removed[
                        "validation"
                    ]
                ),

            "test_train_duplicates":
                sorted(
                    b2_removed[
                        "test"
                    ]
                ),

            "test_dev_duplicates":
                sorted(
                    b3_removed[
                        "test_indices"
                    ]
                ),
        },

        "known_annotation_anomaly": {
            "official_split":
                "train",

            "official_index":
                MALFORMED_TRAIN_INDEX,

            "utterances":
                12,

            "act_labels":
                11,

            "emotion_labels":
                11,

            "generation_text_use":
                "ALLOWED",

            "act_emotion_analysis":
                "PROHIBITED",
        },
    }


    # --------------------------------------------------------
    # 15. Final machine-readable lock.
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C1.05B_V002",

        "protocol_name":
            (
                "DailyDialog Corrected + "
                "Evaluation Isolation"
            ),

        "raw_archive": {
            "path":
                str(
                    ARCHIVE
                ),

            "sha256":
                archive_sha,
        },

        "provenance": {
            "C1_04B_source_split_lock": {
                "path":
                    str(
                        SOURCE_SPLIT_LOCK
                    ),

                "sha256":
                    source_split_lock_sha,
            },

            "C1_05B2_duplicate_audit": {
                "json_path":
                    str(
                        B2_JSON
                    ),

                "json_sha256":
                    b2_json_sha,

                "mapping_path":
                    str(
                        B2_MAPPING
                    ),

                "mapping_sha256":
                    b2_mapping_sha,

                "decision_path":
                    str(
                        B2_DECISION
                    ),

                "decision_sha256":
                    b2_decision_sha,
            },

            "C1_05B3_eval_overlap_audit": {
                "json_path":
                    str(
                        B3_JSON
                    ),

                "json_sha256":
                    b3_json_sha,

                "mapping_path":
                    str(
                        B3_MAPPING
                    ),

                "mapping_sha256":
                    b3_mapping_sha,

                "decision_path":
                    str(
                        B3_DECISION
                    ),

                "decision_sha256":
                    b3_decision_sha,
            },
        },

        "split_construction": {
            "step_1":
                (
                    "Use original DailyDialog "
                    "train split unchanged for "
                    "dialogue-text generation."
                ),

            "step_2":
                (
                    "Remove 177 validation and "
                    "228 test dialogues that "
                    "duplicate train under the "
                    "reproduced published "
                    "corresponding-turn criterion."
                ),

            "step_3":
                (
                    "Preserve corrected validation "
                    "as TARGET_DEV and remove "
                    "15 additional corrected-test "
                    "dialogues that duplicate "
                    "TARGET_DEV under the same "
                    "criterion."
                ),

            "model_output_used_to_define_split":
                False,

            "performance_metric_used_to_define_split":
                False,

            "test_generation_inspected_before_split_lock":
                False,
        },

        "final_splits": {
            "TARGET_TRAIN": {
                "official_source":
                    "train",

                "dialogues":
                    11118,

                "utterances":
                    87171,
            },

            "TARGET_DEV": {
                "official_source":
                    "validation",

                "dialogues":
                    823,

                "utterances":
                    6498,

                "removed_train_duplicates":
                    177,
            },

            "TARGET_TEST": {
                "official_source":
                    "test",

                "dialogues":
                    757,

                "utterances":
                    5704,

                "removed_train_duplicates":
                    228,

                "removed_dev_duplicates":
                    15,
            },
        },

        "cross_split_isolation": {
            "criterion":
                (
                    "same number of turns and "
                    "either all corresponding "
                    "turns identical case-insensitively "
                    "or at least three corresponding "
                    "turns identical case-insensitively"
                ),

            "TARGET_TRAIN_vs_TARGET_DEV_duplicates":
                0,

            "TARGET_TRAIN_vs_TARGET_TEST_duplicates":
                0,

            "TARGET_DEV_vs_TARGET_TEST_duplicates":
                0,

            "exact_raw_text_overlap": (
                exact_raw_overlap
            ),
        },

        "annotation_policy": {
            "generation_uses":
                "dialogue text",

            "known_malformed_train_dialogue": {
                "official_index":
                    MALFORMED_TRAIN_INDEX,

                "utterances":
                    12,

                "act_labels":
                    11,

                "emotion_labels":
                    11,

                "dialogue_text_generation":
                    "ALLOWED",

                "act_or_emotion_turn_level_analysis":
                    "PROHIBITED",

                "missing_label_imputation":
                    "PROHIBITED",
            },
        },

        "persona_annotation_contract": {
            "approved_description":
                "persona-unannotated target corpus",

            "forbidden_description":
                "persona-free target corpus",

            "reason":
                (
                    "No explicit persona supervision "
                    "is provided, but dialogue text can "
                    "still contain implicit identity, "
                    "preference, style, or personality cues."
                ),
        },

        "downstream_rules": [
            (
                "TARGET_TRAIN may be used "
                "for target-domain training."
            ),

            (
                "TARGET_DEV may be used "
                "for early stopping and "
                "model selection."
            ),

            (
                "TARGET_TEST is final "
                "evaluation only."
            ),

            (
                "TARGET_TEST may not influence "
                "training, early stopping, "
                "checkpoint selection, prompt "
                "selection, threshold tuning, "
                "hyperparameter selection, or "
                "baseline selection."
            ),

            (
                "Future loaders must verify "
                "raw archive SHA and exact "
                "index-lock artifact SHA."
            ),

            (
                "Excluded dialogues may not "
                "re-enter downstream datasets."
            ),
        ],

        "safety": {
            "training_performed":
                False,

            "embeddings_generated":
                False,

            "persona_bank_constructed":
                False,

            "dataset_files_modified":
                False,

            "raw_archive_modified":
                False,

            "test_model_outputs_inspected":
                False,

            "test_used_for_selection":
                False,
        },
    }


    # --------------------------------------------------------
    # 16. Human-readable lock text in memory.
    # --------------------------------------------------------

    lock_lines = []

    lock_lines.append(
        "C1.05B DAILYDIALOG FINAL TARGET SPLIT LOCK"
    )

    lock_lines.append(
        "VERSION=V002"
    )

    lock_lines.append("=" * 100)

    lock_lines.append(
        "FINAL_STATUS=LOCKED_PASS"
    )

    lock_lines.append("")

    lock_lines.append(
        "PROTOCOL_NAME=DailyDialog Corrected + Evaluation Isolation"
    )

    lock_lines.append("")

    lock_lines.append(
        f"raw_archive={ARCHIVE}"
    )

    lock_lines.append(
        f"raw_archive_sha256={archive_sha}"
    )

    lock_lines.append("")


    lock_lines.append(
        "FINAL TARGET SPLITS"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "TARGET_TRAIN_source=official train"
    )

    lock_lines.append(
        "TARGET_TRAIN_dialogues=11118"
    )

    lock_lines.append(
        "TARGET_TRAIN_utterances=87171"
    )

    lock_lines.append("")

    lock_lines.append(
        "TARGET_DEV_source=official validation"
    )

    lock_lines.append(
        "TARGET_DEV_dialogues=823"
    )

    lock_lines.append(
        "TARGET_DEV_utterances=6498"
    )

    lock_lines.append(
        "TARGET_DEV_removed_train_duplicates=177"
    )

    lock_lines.append("")

    lock_lines.append(
        "TARGET_TEST_source=official test"
    )

    lock_lines.append(
        "TARGET_TEST_dialogues=757"
    )

    lock_lines.append(
        "TARGET_TEST_utterances=5704"
    )

    lock_lines.append(
        "TARGET_TEST_removed_train_duplicates=228"
    )

    lock_lines.append(
        "TARGET_TEST_removed_dev_duplicates=15"
    )

    lock_lines.append("")


    lock_lines.append(
        "CROSS-SPLIT ISOLATION"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "TARGET_TRAIN_vs_TARGET_DEV_duplicates=0"
    )

    lock_lines.append(
        "TARGET_TRAIN_vs_TARGET_TEST_duplicates=0"
    )

    lock_lines.append(
        "TARGET_DEV_vs_TARGET_TEST_duplicates=0"
    )

    lock_lines.append(
        "TARGET_TRAIN_vs_TARGET_DEV_exact_raw_overlap=0"
    )

    lock_lines.append(
        "TARGET_TRAIN_vs_TARGET_TEST_exact_raw_overlap=0"
    )

    lock_lines.append(
        "TARGET_DEV_vs_TARGET_TEST_exact_raw_overlap=0"
    )

    lock_lines.append("")


    lock_lines.append(
        "DUPLICATE CRITERION"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "Same number of turns AND either:"
    )

    lock_lines.append(
        "  (a) all corresponding turns are identical case-insensitively; OR"
    )

    lock_lines.append(
        "  (b) at least three corresponding turns are identical case-insensitively."
    )

    lock_lines.append("")


    lock_lines.append(
        "KNOWN ORIGINAL-SOURCE ANNOTATION DEFECT"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "official_split=train"
    )

    lock_lines.append(
        "official_index=7851"
    )

    lock_lines.append(
        "utterances=12"
    )

    lock_lines.append(
        "dialogue_act_labels=11"
    )

    lock_lines.append(
        "emotion_labels=11"
    )

    lock_lines.append(
        "dialogue_text_generation=ALLOWED"
    )

    lock_lines.append(
        "turn_level_act_emotion_analysis=PROHIBITED"
    )

    lock_lines.append(
        "missing_annotation_imputation=PROHIBITED"
    )

    lock_lines.append("")


    lock_lines.append(
        "TARGET CORPUS DESCRIPTION"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "approved_term=persona-unannotated"
    )

    lock_lines.append(
        "forbidden_term=persona-free"
    )

    lock_lines.append("")


    lock_lines.append(
        "LOCKED RULES"
    )

    lock_lines.append("-" * 100)

    rules = [
        (
            "1. TARGET_TRAIN may be used "
            "for downstream target-domain training."
        ),

        (
            "2. TARGET_DEV may be used "
            "for early stopping and model selection."
        ),

        (
            "3. TARGET_TEST is final-evaluation only."
        ),

        (
            "4. TARGET_TEST may not influence training, "
            "early stopping, checkpoints, prompts, thresholds, "
            "hyperparameters, or baseline selection."
        ),

        (
            "5. Excluded validation/test duplicate dialogues "
            "must never re-enter a downstream split."
        ),

        (
            "6. All future DailyDialog loaders must use the "
            "exact zero-based original-split indices stored in "
            "C1_05B_DAILYDIALOG_FINAL_TARGET_INDICES_V002.json."
        ),

        (
            "7. Raw archive SHA must be verified before loading."
        ),

        (
            "8. Dialogue text is the primary target-domain "
            "generation data. Act/emotion annotations are "
            "not required for the primary generation objective."
        ),

        (
            "9. The malformed training dialogue at index 7851 "
            "may be used for text generation but not for "
            "turn-level act/emotion supervision or analysis."
        ),

        (
            "10. This split protocol was frozen before "
            "downstream model training/evaluation and without "
            "inspecting model outputs."
        ),
    ]


    for rule in rules:

        lock_lines.append(
            rule
        )


    # --------------------------------------------------------
    # 17. Final decision text in memory.
    # --------------------------------------------------------

    decision_lines = []

    decision_lines.append(
        "C1.05B DAILYDIALOG FINAL TARGET SPLIT DECISION V002"
    )

    decision_lines.append("=" * 100)

    decision_lines.append(
        "FINAL=PASS"
    )

    decision_lines.append(
        "DailyDialog target splits are now frozen."
    )

    decision_lines.append(
        "TARGET_TRAIN=11118 dialogues / 87171 utterances."
    )

    decision_lines.append(
        "TARGET_DEV=823 dialogues / 6498 utterances."
    )

    decision_lines.append(
        "TARGET_TEST=757 dialogues / 5704 utterances."
    )

    decision_lines.append(
        "Published train-to-evaluation duplicate removals "
        "were reproduced exactly before locking."
    )

    decision_lines.append(
        "Fifteen additional test dialogues overlapping with "
        "the corrected dev set were removed from TARGET_TEST."
    )

    decision_lines.append(
        "Final TARGET_TRAIN, TARGET_DEV and TARGET_TEST have "
        "zero cross-split duplicates under the locked "
        "corresponding-turn criterion."
    )

    decision_lines.append(
        "The single malformed train act/emotion annotation "
        "is retained only for dialogue-text generation and "
        "is explicitly excluded from act/emotion analysis."
    )

    decision_lines.append(
        "No model training, embedding generation, or "
        "test-output inspection occurred while defining "
        "these splits."
    )

    decision_lines.append("")

    decision_lines.append(
        "C1_STATUS=CLOSED_PASS"
    )

    decision_lines.append(
        "NEXT=C2_SOURCE_PERSONA_BANK_CONSTRUCTION"
    )


    # --------------------------------------------------------
    # 18. Atomically write all final artifacts.
    # --------------------------------------------------------

    atomic_write_text(
        ASSIGNMENTS_TSV,
        assignment_text,
    )


    atomic_write_json(
        INDICES_JSON,
        index_payload,
    )


    lock[
        "assignment_artifact"
    ] = {
        "path":
            str(
                ASSIGNMENTS_TSV
            ),

        "sha256":
            sha256_path(
                ASSIGNMENTS_TSV
            ),
    }


    lock[
        "index_artifact"
    ] = {
        "path":
            str(
                INDICES_JSON
            ),

        "sha256":
            sha256_path(
                INDICES_JSON
            ),
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    atomic_write_text(
        LOCK_TXT,
        "\n".join(
            lock_lines
        )
        + "\n",
    )


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 19. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "FINAL SPLIT INTEGRITY"
    )

    print("-" * 100)

    print(
        "TARGET_TRAIN_dialogues=11118"
    )

    print(
        "TARGET_TRAIN_utterances=87171"
    )

    print(
        "TARGET_DEV_dialogues=823"
    )

    print(
        "TARGET_DEV_utterances=6498"
    )

    print(
        "TARGET_TEST_dialogues=757"
    )

    print(
        "TARGET_TEST_utterances=5704"
    )

    print(
        "train_dev_duplicates=0"
    )

    print(
        "train_test_duplicates=0"
    )

    print(
        "dev_test_duplicates=0"
    )

    print(
        f"exact_raw_overlap="
        f"{exact_raw_overlap}"
    )

    print("")

    print(
        "assignments_sha256="
        + sha256_path(
            ASSIGNMENTS_TSV
        )
    )

    print(
        "indices_sha256="
        + sha256_path(
            INDICES_JSON
        )
    )

    print(
        "lock_json_sha256="
        + sha256_path(
            LOCK_JSON
        )
    )

    print(
        "lock_txt_sha256="
        + sha256_path(
            LOCK_TXT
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
        "C1.05B V002 FINAL LOCK FAILED"
    )

    print(
        f"{type(exc).__name__}: "
        f"{exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
