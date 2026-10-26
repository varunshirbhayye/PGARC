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

ARCHIVE = (
    CDPT
    / "05_CACHE"
    / "DAILYDIALOG_RAW_V001"
    / "I17-1099.Datasets.zip"
)

EXPECTED_ARCHIVE_SHA = (
    "2de93416a95060057d8b95ef9e2ab9b17a317906f1e352414001a1887f081193"
)

AUDIT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Upstream alignment diagnostic authority
# ============================================================

ALIGN_JSON = (
    AUDIT
    / "C1_05B1_DAILYDIALOG_ALIGNMENT_DIAGNOSTIC_V001.json"
)

EXPECTED_ALIGN_JSON_SHA = (
    "908a33cd8a07f023815cda8eaab3af7116d9a2ea2f52f9b06c47713471cd63f9"
)

ALIGN_DECISION = (
    SUMMARY
    / "C1_05B1_DAILYDIALOG_ALIGNMENT_DIAGNOSTIC_DECISION_V001.txt"
)

EXPECTED_ALIGN_DECISION_SHA = (
    "8d65377a13b264237037fe2a4324b79aff3a2ce668ef2d83946a25135491bdd5"
)


# ============================================================
# Nested ACL members already observed in C1.05A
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
# Published duplicate criterion
#
# Cai et al., NAACL 2022:
#
# Two dialogues are duplicates if:
#
# 1. same number of turns and every corresponding
#    turn is identical case-insensitively; OR
#
# 2. same number of turns and >=3 corresponding
#    turns contain identical text case-insensitively.
#
# Published removals:
# validation = 177
# test       = 228
# ============================================================

PUBLISHED_DEV_DUPLICATES = 177
PUBLISHED_TEST_DUPLICATES = 228

CRITERION_REFERENCE = (
    "Cai et al., NAACL 2022, Appendix A: "
    "Removal of duplicate dialogs from the DailyDialog dataset"
)


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    AUDIT
    / "C1_05B2_DAILYDIALOG_DUPLICATE_AUDIT_V001.json"
)

TXT_OUT = (
    AUDIT
    / "C1_05B2_DAILYDIALOG_DUPLICATE_AUDIT_V001.txt"
)

CSV_OUT = (
    AUDIT
    / "C1_05B2_DAILYDIALOG_DUPLICATE_MAPPING_V001.csv"
)

DECISION = (
    SUMMARY
    / "C1_05B2_DAILYDIALOG_DUPLICATE_AUDIT_DECISION_V001.txt"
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


def sha256_bytes(data):
    return hashlib.sha256(
        data
    ).hexdigest()


def verify_file(path, expected, label):

    if not path.exists():
        raise RuntimeError(
            f"Missing {label}: {path}"
        )

    actual = sha256_path(path)

    if actual != expected:
        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected}\n"
            f"actual={actual}"
        )

    return actual


def decode(data):
    return data.decode(
        "utf-8-sig",
        errors="strict",
    )


def split_lines(data):
    return decode(data).splitlines()


def parse_turns(line):
    """
    DailyDialog utterances are separated by __eou__.
    Remove only the normal trailing empty field.
    """

    turns = [
        x.strip()
        for x in line.split("__eou__")
    ]

    while (
        turns
        and turns[-1] == ""
    ):
        turns.pop()

    if not turns:
        raise RuntimeError(
            "Dialogue with zero turns"
        )

    if any(
        x == ""
        for x in turns
    ):
        raise RuntimeError(
            "Interior empty DailyDialog turn detected"
        )

    return turns


def normalized_turns(line):
    """
    Published duplicate rule says case-insensitive.

    We strip the turn boundaries already introduced
    by the dataset parser and casefold the turn text.
    No lexical normalization or fuzzy matching.
    """

    return tuple(
        turn.casefold()
        for turn in parse_turns(line)
    )


def parse_labels(line):

    values = []

    for token in line.strip().split():

        try:
            values.append(
                int(token)
            )

        except ValueError:
            raise RuntimeError(
                f"Invalid integer label: {token!r}"
            )

    return values


def discover_roles(nested_zip, split_name):

    infos = [
        info
        for info in nested_zip.infolist()
        if not info.is_dir()
    ]

    names = [
        info.filename
        for info in infos
    ]


    text_candidates = [
        name
        for name in names
        if (
            Path(name).suffix.lower() == ".txt"
            and
            "dialogues" in Path(name).name.lower()
            and
            "act" not in Path(name).name.lower()
            and
            "emotion" not in Path(name).name.lower()
        )
    ]


    act_candidates = [
        name
        for name in names
        if (
            Path(name).suffix.lower() == ".txt"
            and
            "dialogues_act" in Path(name).name.lower()
        )
    ]


    emotion_candidates = [
        name
        for name in names
        if (
            Path(name).suffix.lower() == ".txt"
            and
            "dialogues_emotion" in Path(name).name.lower()
        )
    ]


    if len(text_candidates) != 1:
        raise RuntimeError(
            f"{split_name}: expected one dialogue "
            f"text file, found {text_candidates}"
        )


    if len(act_candidates) != 1:
        raise RuntimeError(
            f"{split_name}: expected one act file, "
            f"found {act_candidates}"
        )


    if len(emotion_candidates) != 1:
        raise RuntimeError(
            f"{split_name}: expected one emotion file, "
            f"found {emotion_candidates}"
        )


    return {
        "text":
            text_candidates[0],

        "act":
            act_candidates[0],

        "emotion":
            emotion_candidates[0],
    }


def build_train_index(train_dialogues):
    """
    Build an index sufficient to reproduce the
    published criterion without O(N_train*N_eval)
    exhaustive string comparisons.
    """

    exact = defaultdict(list)

    positional = defaultdict(list)


    for train_index, turns in enumerate(
        train_dialogues
    ):

        exact[
            turns
        ].append(
            train_index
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
                train_index
            )


    return exact, positional


def find_train_duplicates(
    eval_turns,
    exact_index,
    positional_index,
):
    """
    Implements the published NAACL 2022 criterion.

    Return every train dialogue satisfying either:
      A. all corresponding turns equal case-insensitively
      B. >=3 corresponding turns equal case-insensitively
    """

    n = len(
        eval_turns
    )


    exact_matches = set(
        exact_index.get(
            eval_turns,
            [],
        )
    )


    matching_position_counts = (
        Counter()
    )


    for position, turn in enumerate(
        eval_turns
    ):

        candidates = (
            positional_index.get(
                (
                    n,
                    position,
                    turn,
                ),
                [],
            )
        )


        matching_position_counts.update(
            candidates
        )


    qualifying = set(
        exact_matches
    )


    for train_index, count in (
        matching_position_counts.items()
    ):

        if count >= 3:
            qualifying.add(
                train_index
            )


    rows = []


    for train_index in sorted(
        qualifying
    ):

        match_count = (
            matching_position_counts.get(
                train_index,
                0,
            )
        )


        rows.append(
            {
                "train_index":
                    train_index,

                "matching_corresponding_turns":
                    match_count,

                "all_turns_exact_case_insensitive":
                    (
                        train_index
                        in
                        exact_matches
                    ),
            }
        )


    return rows


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Immutable diagnostic outputs
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]


    if existing:

        raise RuntimeError(
            "Refusing to overwrite existing "
            "C1.05B2 V001 artifact(s):\n"
            + "\n".join(
                existing
            )
        )


    # --------------------------------------------------------
    # Verify upstream diagnostic
    # --------------------------------------------------------

    align_json_sha = verify_file(
        ALIGN_JSON,
        EXPECTED_ALIGN_JSON_SHA,
        "C1.05B1 alignment JSON",
    )


    align_decision_sha = verify_file(
        ALIGN_DECISION,
        EXPECTED_ALIGN_DECISION_SHA,
        "C1.05B1 alignment decision",
    )


    alignment = json.loads(
        ALIGN_JSON.read_text(
            encoding="utf-8",
        )
    )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        ALIGN_DECISION.read_text(
            encoding="utf-8",
        )
    ):
        raise RuntimeError(
            "C1.05B1 diagnostic was not complete"
        )


    # Require exactly the observed source anomaly.
    if (
        alignment[
            "top_level"
        ][
            "act_mismatch_count"
        ]
        != 1
        or
        alignment[
            "top_level"
        ][
            "emotion_mismatch_count"
        ]
        != 1
    ):
        raise RuntimeError(
            "C1.05B1 top-level anomaly contract changed"
        )


    if (
        alignment[
            "nested"
        ][
            "train"
        ][
            "act_mismatch_count"
        ]
        != 1
        or
        alignment[
            "nested"
        ][
            "train"
        ][
            "emotion_mismatch_count"
        ]
        != 1
    ):
        raise RuntimeError(
            "C1.05B1 train anomaly contract changed"
        )


    if (
        alignment[
            "nested"
        ][
            "validation"
        ][
            "act_mismatch_count"
        ]
        != 0
        or
        alignment[
            "nested"
        ][
            "validation"
        ][
            "emotion_mismatch_count"
        ]
        != 0
        or
        alignment[
            "nested"
        ][
            "test"
        ][
            "act_mismatch_count"
        ]
        != 0
        or
        alignment[
            "nested"
        ][
            "test"
        ][
            "emotion_mismatch_count"
        ]
        != 0
    ):
        raise RuntimeError(
            "Validation/test alignment contract changed"
        )


    target_matches = (
        alignment[
            "target_nested_matches"
        ]
    )


    expected_target = [
        row
        for row in target_matches
        if (
            row.get("split") == "train"
            and
            row.get("nested_index") == 7851
            and
            row.get("utterance_count") == 12
            and
            row.get("nested_act_count") == 11
            and
            row.get("nested_emotion_count") == 11
            and
            row.get("nested_act_equals_outer_act") is True
            and
            row.get("nested_emotion_equals_outer_emotion") is True
        )
    ]


    if len(
        expected_target
    ) != 1:

        raise RuntimeError(
            "Known malformed dialogue could not "
            "be re-established from C1.05B1."
        )


    # --------------------------------------------------------
    # Raw ACL archive
    # --------------------------------------------------------

    if not ARCHIVE.exists():

        raise RuntimeError(
            f"Missing raw archive: {ARCHIVE}"
        )


    archive_sha = (
        sha256_path(
            ARCHIVE
        )
    )


    if (
        archive_sha
        !=
        EXPECTED_ARCHIVE_SHA
    ):

        raise RuntimeError(
            "Raw ACL archive SHA changed."
        )


    # --------------------------------------------------------
    # Read official nested split dialogue text
    # --------------------------------------------------------

    split_data = {}


    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as outer:

        if outer.testzip() is not None:
            raise RuntimeError(
                "Outer archive CRC failure"
            )


        for split_name, member in (
            NESTED.items()
        ):

            nested_bytes = (
                outer.read(
                    member
                )
            )


            nested_sha = (
                sha256_bytes(
                    nested_bytes
                )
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
                        f"{split_name} CRC failure: "
                        f"{bad}"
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


                text_lines = (
                    split_lines(
                        text_bytes
                    )
                )

                act_lines = (
                    split_lines(
                        act_bytes
                    )
                )

                emotion_lines = (
                    split_lines(
                        emotion_bytes
                    )
                )


                if not (
                    len(text_lines)
                    ==
                    len(act_lines)
                    ==
                    len(emotion_lines)
                ):

                    raise RuntimeError(
                        f"{split_name}: split file "
                        "line counts differ"
                    )


                dialogues = [
                    normalized_turns(
                        line
                    )
                    for line
                    in text_lines
                ]


                utterance_count = sum(
                    len(
                        dialogue
                    )
                    for dialogue
                    in dialogues
                )


                act_mismatches = []

                emotion_mismatches = []


                for i, dialogue in enumerate(
                    dialogues
                ):

                    acts = parse_labels(
                        act_lines[
                            i
                        ]
                    )

                    emotions = parse_labels(
                        emotion_lines[
                            i
                        ]
                    )


                    if (
                        len(dialogue)
                        !=
                        len(acts)
                    ):

                        act_mismatches.append(
                            {
                                "index":
                                    i,

                                "utterances":
                                    len(dialogue),

                                "labels":
                                    len(acts),
                            }
                        )


                    if (
                        len(dialogue)
                        !=
                        len(emotions)
                    ):

                        emotion_mismatches.append(
                            {
                                "index":
                                    i,

                                "utterances":
                                    len(dialogue),

                                "labels":
                                    len(emotions),
                            }
                        )


                split_data[
                    split_name
                ] = {
                    "outer_member":
                        member,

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

                    "raw_text_lines":
                        text_lines,

                    "dialogues":
                        dialogues,

                    "dialogue_count":
                        len(
                            dialogues
                        ),

                    "utterance_count":
                        utterance_count,

                    "act_mismatches":
                        act_mismatches,

                    "emotion_mismatches":
                        emotion_mismatches,
                }


    # --------------------------------------------------------
    # Require known source annotation anomaly only
    # --------------------------------------------------------

    train_act = (
        split_data[
            "train"
        ][
            "act_mismatches"
        ]
    )

    train_emotion = (
        split_data[
            "train"
        ][
            "emotion_mismatches"
        ]
    )


    if train_act != [
        {
            "index": 7851,
            "utterances": 12,
            "labels": 11,
        }
    ]:

        raise RuntimeError(
            "Unexpected train dialogue-act "
            f"mismatch set: {train_act}"
        )


    if train_emotion != [
        {
            "index": 7851,
            "utterances": 12,
            "labels": 11,
        }
    ]:

        raise RuntimeError(
            "Unexpected train emotion "
            f"mismatch set: {train_emotion}"
        )


    for split_name in [
        "validation",
        "test",
    ]:

        if (
            split_data[
                split_name
            ][
                "act_mismatches"
            ]
            or
            split_data[
                split_name
            ][
                "emotion_mismatches"
            ]
        ):

            raise RuntimeError(
                f"Unexpected {split_name} "
                "annotation mismatch"
            )


    # --------------------------------------------------------
    # Exact raw-text overlaps
    # --------------------------------------------------------

    raw_sets = {
        split:
            set(
                split_data[
                    split
                ][
                    "raw_text_lines"
                ]
            )
        for split in NESTED
    }


    exact_raw_overlap = {
        "train_validation":
            len(
                raw_sets[
                    "train"
                ]
                &
                raw_sets[
                    "validation"
                ]
            ),

        "train_test":
            len(
                raw_sets[
                    "train"
                ]
                &
                raw_sets[
                    "test"
                ]
            ),

        "validation_test":
            len(
                raw_sets[
                    "validation"
                ]
                &
                raw_sets[
                    "test"
                ]
            ),
    }


    # --------------------------------------------------------
    # Published train-vs-dev/test duplicate criterion
    # --------------------------------------------------------

    train_dialogues = (
        split_data[
            "train"
        ][
            "dialogues"
        ]
    )


    exact_index, positional_index = (
        build_train_index(
            train_dialogues
        )
    )


    duplicate_rows = []

    duplicate_eval_indices = {
        "validation": [],
        "test": [],
    }


    for eval_split in [
        "validation",
        "test",
    ]:

        for eval_index, dialogue in enumerate(
            split_data[
                eval_split
            ][
                "dialogues"
            ]
        ):

            matches = (
                find_train_duplicates(
                    dialogue,
                    exact_index,
                    positional_index,
                )
            )


            if not matches:
                continue


            duplicate_eval_indices[
                eval_split
            ].append(
                eval_index
            )


            max_match = max(
                row[
                    "matching_corresponding_turns"
                ]
                for row in matches
            )


            any_all_exact = any(
                row[
                    "all_turns_exact_case_insensitive"
                ]
                for row in matches
            )


            duplicate_rows.append(
                {
                    "eval_split":
                        eval_split,

                    "eval_index":
                        eval_index,

                    "turn_count":
                        len(
                            dialogue
                        ),

                    "matching_train_count":
                        len(
                            matches
                        ),

                    "max_matching_corresponding_turns":
                        max_match,

                    "any_all_turns_exact_case_insensitive":
                        any_all_exact,

                    "matching_train_indices":
                        ";".join(
                            str(
                                row[
                                    "train_index"
                                ]
                            )
                            for row
                            in matches
                        ),
                }
            )


    reproduced_dev = len(
        duplicate_eval_indices[
            "validation"
        ]
    )

    reproduced_test = len(
        duplicate_eval_indices[
            "test"
        ]
    )


    published_counts_match = (
        reproduced_dev
        ==
        PUBLISHED_DEV_DUPLICATES
        and
        reproduced_test
        ==
        PUBLISHED_TEST_DUPLICATES
    )


    # --------------------------------------------------------
    # Corrected candidate counts
    # --------------------------------------------------------

    corrected_dev_dialogues = (
        split_data[
            "validation"
        ][
            "dialogue_count"
        ]
        -
        reproduced_dev
    )


    corrected_test_dialogues = (
        split_data[
            "test"
        ][
            "dialogue_count"
        ]
        -
        reproduced_test
    )


    corrected_dev_utterances = sum(
        len(
            split_data[
                "validation"
            ][
                "dialogues"
            ][i]
        )
        for i in range(
            split_data[
                "validation"
            ][
                "dialogue_count"
            ]
        )
        if i not in set(
            duplicate_eval_indices[
                "validation"
            ]
        )
    )


    corrected_test_utterances = sum(
        len(
            split_data[
                "test"
            ][
                "dialogues"
            ][i]
        )
        for i in range(
            split_data[
                "test"
            ][
                "dialogue_count"
            ]
        )
        if i not in set(
            duplicate_eval_indices[
                "test"
            ]
        )
    )


    # --------------------------------------------------------
    # Save CSV first
    # --------------------------------------------------------

    with CSV_OUT.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        columns = [
            "eval_split",
            "eval_index",
            "turn_count",
            "matching_train_count",
            "max_matching_corresponding_turns",
            "any_all_turns_exact_case_insensitive",
            "matching_train_indices",
        ]


        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        writer.writeheader()

        for row in duplicate_rows:
            writer.writerow(
                row
            )


    # --------------------------------------------------------
    # Machine report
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

        "upstream_alignment_diagnostic": {
            "json_path":
                str(
                    ALIGN_JSON
                ),

            "json_sha256":
                align_json_sha,

            "decision_path":
                str(
                    ALIGN_DECISION
                ),

            "decision_sha256":
                align_decision_sha,
        },

        "source_annotation_anomaly": {
            "split":
                "train",

            "nested_index":
                7851,

            "utterances":
                12,

            "dialogue_act_labels":
                11,

            "emotion_labels":
                11,

            "policy_candidate":
                (
                    "Retain dialogue text for generation; "
                    "mark annotation-incomplete and exclude "
                    "from any future turn-level act/emotion "
                    "analysis."
                ),
        },

        "official_split_statistics": {
            split: {
                "dialogues":
                    split_data[
                        split
                    ][
                        "dialogue_count"
                    ],

                "utterances":
                    split_data[
                        split
                    ][
                        "utterance_count"
                    ],

                "text_member":
                    split_data[
                        split
                    ][
                        "roles"
                    ][
                        "text"
                    ],

                "text_sha256":
                    split_data[
                        split
                    ][
                        "text_sha256"
                    ],
            }
            for split in [
                "train",
                "validation",
                "test",
            ]
        },

        "exact_raw_text_overlap_counts":
            exact_raw_overlap,

        "published_duplicate_criterion": {
            "reference":
                CRITERION_REFERENCE,

            "description":
                (
                    "Same number of turns and either all "
                    "corresponding turns identical "
                    "case-insensitively, or at least three "
                    "corresponding turns identical "
                    "case-insensitively."
                ),

            "published_validation_duplicates":
                PUBLISHED_DEV_DUPLICATES,

            "published_test_duplicates":
                PUBLISHED_TEST_DUPLICATES,

            "reproduced_validation_duplicates":
                reproduced_dev,

            "reproduced_test_duplicates":
                reproduced_test,

            "published_counts_match":
                published_counts_match,
        },

        "candidate_corrected_splits": {
            "TARGET_TRAIN": {
                "dialogues":
                    split_data[
                        "train"
                    ][
                        "dialogue_count"
                    ],

                "utterances":
                    split_data[
                        "train"
                    ][
                        "utterance_count"
                    ],
            },

            "TARGET_DEV_CORRECTED": {
                "dialogues":
                    corrected_dev_dialogues,

                "utterances":
                    corrected_dev_utterances,

                "removed_train_duplicates":
                    reproduced_dev,
            },

            "TARGET_TEST_CORRECTED": {
                "dialogues":
                    corrected_test_dialogues,

                "utterances":
                    corrected_test_utterances,

                "removed_train_duplicates":
                    reproduced_test,
            },
        },

        "duplicate_mapping": {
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
            "training_performed":
                False,

            "dataset_modified":
                False,

            "split_lock_written":
                False,

            "embeddings_generated":
                False,

            "test_results_inspected":
                False,

            "test_used_for_model_selection":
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
        "C1.05B2 DAILYDIALOG DUPLICATE / SPLIT-LEAKAGE AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS=DIAGNOSTIC_COMPLETE"
    )

    lines.append("")


    lines.append(
        "OFFICIAL SPLITS"
    )

    lines.append("-" * 100)


    for split in [
        "train",
        "validation",
        "test",
    ]:

        x = split_data[
            split
        ]

        lines.append(
            f"{split}_dialogues="
            f"{x['dialogue_count']}"
        )

        lines.append(
            f"{split}_utterances="
            f"{x['utterance_count']}"
        )


    lines.append("")

    lines.append(
        "KNOWN SOURCE ANNOTATION DEFECT"
    )

    lines.append("-" * 100)

    lines.append(
        "split=train"
    )

    lines.append(
        "nested_index=7851"
    )

    lines.append(
        "utterances=12"
    )

    lines.append(
        "dialogue_act_labels=11"
    )

    lines.append(
        "emotion_labels=11"
    )

    lines.append(
        "validation_annotation_mismatches=0"
    )

    lines.append(
        "test_annotation_mismatches=0"
    )

    lines.append("")


    lines.append(
        "EXACT RAW-TEXT OVERLAPS"
    )

    lines.append("-" * 100)

    for key, value in (
        exact_raw_overlap.items()
    ):

        lines.append(
            f"{key}={value}"
        )


    lines.append("")

    lines.append(
        "NAACL 2022 DUPLICATE CRITERION"
    )

    lines.append("-" * 100)

    lines.append(
        f"published_validation_duplicates="
        f"{PUBLISHED_DEV_DUPLICATES}"
    )

    lines.append(
        f"reproduced_validation_duplicates="
        f"{reproduced_dev}"
    )

    lines.append(
        f"published_test_duplicates="
        f"{PUBLISHED_TEST_DUPLICATES}"
    )

    lines.append(
        f"reproduced_test_duplicates="
        f"{reproduced_test}"
    )

    lines.append(
        f"published_counts_match="
        f"{published_counts_match}"
    )

    lines.append("")


    lines.append(
        "CANDIDATE CORRECTED TARGET SPLITS"
    )

    lines.append("-" * 100)

    lines.append(
        "TARGET_TRAIN_dialogues="
        f"{split_data['train']['dialogue_count']}"
    )

    lines.append(
        "TARGET_TRAIN_utterances="
        f"{split_data['train']['utterance_count']}"
    )

    lines.append(
        "TARGET_DEV_CORRECTED_dialogues="
        f"{corrected_dev_dialogues}"
    )

    lines.append(
        "TARGET_DEV_CORRECTED_utterances="
        f"{corrected_dev_utterances}"
    )

    lines.append(
        "TARGET_TEST_CORRECTED_dialogues="
        f"{corrected_test_dialogues}"
    )

    lines.append(
        "TARGET_TEST_CORRECTED_utterances="
        f"{corrected_test_utterances}"
    )

    lines.append("")

    lines.append(
        "No corrected split has been locked yet."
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
        "C1.05B2 DAILYDIALOG DUPLICATE AUDIT DECISION V001"
    )

    decision.append("=" * 100)

    decision.append(
        "FINAL=DIAGNOSTIC_COMPLETE"
    )

    decision.append(
        "The single train annotation-length defect is "
        "confirmed as an original-source anomaly."
    )

    decision.append(
        "DailyDialog train-to-validation/test duplication "
        "has been audited using the published NAACL 2022 "
        "case-insensitive corresponding-turn criterion."
    )

    decision.append(
        f"reproduced_validation_duplicates={reproduced_dev}"
    )

    decision.append(
        f"reproduced_test_duplicates={reproduced_test}"
    )

    decision.append(
        f"published_counts_match={published_counts_match}"
    )

    decision.append(
        "No corrected target split has been locked yet."
    )

    decision.append(
        "No model training, embedding generation, or "
        "evaluation was performed."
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
        "OFFICIAL SPLIT STATISTICS"
    )

    print("-" * 100)


    for split in [
        "train",
        "validation",
        "test",
    ]:

        print(
            f"{split}: "
            f"dialogues="
            f"{split_data[split]['dialogue_count']} "
            f"utterances="
            f"{split_data[split]['utterance_count']}"
        )


    print("")

    print(
        "EXACT RAW OVERLAPS"
    )

    print(
        json.dumps(
            exact_raw_overlap,
            indent=2,
        )
    )

    print("")

    print(
        f"reproduced_validation_duplicates="
        f"{reproduced_dev}"
    )

    print(
        f"reproduced_test_duplicates="
        f"{reproduced_test}"
    )

    print(
        f"published_counts_match="
        f"{published_counts_match}"
    )

    print("")

    print(
        f"candidate_corrected_dev_dialogues="
        f"{corrected_dev_dialogues}"
    )

    print(
        f"candidate_corrected_test_dialogues="
        f"{corrected_test_dialogues}"
    )

    print("")

    print(
        "duplicate_mapping_sha256="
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
        "C1.05B2 DIAGNOSTIC FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
