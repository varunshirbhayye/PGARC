#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import csv
import datetime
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

PROTOCOL = CDPT / "00_PROTOCOL"
AUDIT = CDPT / "02_DATA_AUDIT"
CACHE = CDPT / "05_CACHE"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# LOCKED UPSTREAM AUTHORITIES
# ============================================================

SOURCE_SPLIT_LOCK = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.txt"
)

EXPECTED_SOURCE_SPLIT_LOCK_SHA = (
    "1424ede4b1d07b5283f0bb4b0de8c1d540e6c900afa872b5854b1c4581406ecd"
)

SOURCE_SPLIT_DECISION = (
    SUMMARY
    / "C1_04B_SOURCE_PERSONA_SPLIT_DECISION_V001.txt"
)

EXPECTED_SOURCE_SPLIT_DECISION_SHA = (
    "adff8fe49bbd9c5cedb6a07fd1dbaf060d0b32f4d5f82c5cc8b62ed2903b0670"
)


ACQUISITION_DECISION = (
    SUMMARY
    / "C1_05A_DAILYDIALOG_ACQUISITION_DECISION_V001.txt"
)

EXPECTED_ACQUISITION_DECISION_SHA = (
    "75281b69853797e6ad13b50bb43423145dafe90ff85a99266d7b5f695d8c9703"
)


ACQUISITION_JSON = (
    AUDIT
    / "C1_05A_DAILYDIALOG_ACQUISITION_PROVENANCE_V001.json"
)

EXPECTED_ACQUISITION_JSON_SHA = (
    "b3d0a336a1dc53571342f7172b8e57dfe609534fa7953f2e05be978703dedd53"
)


ACQUISITION_MEMBER_INVENTORY = (
    AUDIT
    / "C1_05A_DAILYDIALOG_ARCHIVE_MEMBERS_V001.tsv"
)

EXPECTED_ACQUISITION_MEMBER_INVENTORY_SHA = (
    "338bb64a5e164f23643d5b9cc3c30b3f8d0e6940a7162fd35e67d095871dc3d3"
)


# ============================================================
# LOCKED RAW ARCHIVE
# ============================================================

RAW_DIR = (
    CACHE
    / "DAILYDIALOG_RAW_V001"
)

ARCHIVE = (
    RAW_DIR
    / "I17-1099.Datasets.zip"
)

EXPECTED_ARCHIVE_SHA = (
    "2de93416a95060057d8b95ef9e2ab9b17a317906f1e352414001a1887f081193"
)

EXPECTED_ARCHIVE_BYTES = 4751210


# ============================================================
# OUTER MEMBERS OBSERVED IN C1.05A
# ============================================================

README_MEMBER = (
    "EMNLP_dataset/readme.txt"
)

FULL_TEXT_MEMBER = (
    "EMNLP_dataset/dialogues_text.txt"
)

FULL_ACT_MEMBER = (
    "EMNLP_dataset/dialogues_act.txt"
)

FULL_EMOTION_MEMBER = (
    "EMNLP_dataset/dialogues_emotion.txt"
)

FULL_TOPIC_MEMBER = (
    "EMNLP_dataset/dialogues_topic.txt"
)


NESTED_SPLITS = {
    "train": (
        "EMNLP_dataset/train.zip"
    ),

    "validation": (
        "EMNLP_dataset/validation.zip"
    ),

    "test": (
        "EMNLP_dataset/test.zip"
    ),
}


# ============================================================
# OUTPUTS
# ============================================================

SCHEMA_JSON = (
    AUDIT
    / "C1_05B_DAILYDIALOG_SCHEMA_SPLIT_AUDIT_V001.json"
)

SCHEMA_TXT = (
    AUDIT
    / "C1_05B_DAILYDIALOG_SCHEMA_SPLIT_AUDIT_V001.txt"
)

NESTED_MEMBER_TSV = (
    AUDIT
    / "C1_05B_DAILYDIALOG_NESTED_MEMBER_INVENTORY_V001.tsv"
)

README_COPY = (
    AUDIT
    / "C1_05B_DAILYDIALOG_README_V001.txt"
)

SPLIT_LOCK_JSON = (
    PROTOCOL
    / "C1_05B_DAILYDIALOG_OFFICIAL_SPLIT_LOCK_V001.json"
)

SPLIT_LOCK_TXT = (
    PROTOCOL
    / "C1_05B_DAILYDIALOG_OFFICIAL_SPLIT_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_05B_DAILYDIALOG_SCHEMA_SPLIT_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    SCHEMA_JSON,
    SCHEMA_TXT,
    NESTED_MEMBER_TSV,
    README_COPY,
    SPLIT_LOCK_JSON,
    SPLIT_LOCK_TXT,
    DECISION,
]


# ============================================================
# HELPERS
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

            h.update(
                block
            )

    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:

    return hashlib.sha256(
        data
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


def safe_member_name(
    name: str,
) -> bool:

    normalized = name.replace(
        "\\",
        "/",
    )


    if normalized.startswith(
        "/"
    ):
        return False


    parts = [
        p
        for p in normalized.split(
            "/"
        )
        if p not in (
            "",
            ".",
        )
    ]


    return ".." not in parts


def decode_utf8(
    data: bytes,
    label: str,
) -> str:

    try:
        return data.decode(
            "utf-8-sig",
            errors="strict",
        )

    except UnicodeDecodeError as exc:

        raise RuntimeError(
            f"UTF-8 decoding failed for "
            f"{label}: {exc}"
        )


def text_lines(
    data: bytes,
    label: str,
):

    text = decode_utf8(
        data,
        label,
    )

    lines = text.splitlines()

    if not lines:

        raise RuntimeError(
            f"{label} contains zero lines"
        )


    return lines


def parse_dialogue_utterances(
    line: str,
    split_name: str,
    dialogue_index: int,
):

    parts = [
        part.strip()
        for part in line.split(
            "__eou__"
        )
    ]


    while (
        parts
        and
        parts[-1] == ""
    ):
        parts.pop()


    if not parts:

        raise RuntimeError(
            "Dialogue contains zero utterances: "
            f"{split_name}/"
            f"{dialogue_index}"
        )


    if any(
        part == ""
        for part in parts
    ):

        raise RuntimeError(
            "Empty interior utterance detected: "
            f"{split_name}/"
            f"{dialogue_index}"
        )


    return parts


def parse_integer_annotations(
    line: str,
    label: str,
    dialogue_index: int,
):

    tokens = (
        line
        .strip()
        .split()
    )


    if not tokens:

        raise RuntimeError(
            f"{label} dialogue "
            f"{dialogue_index} "
            "contains zero labels"
        )


    values = []

    for token in tokens:

        try:
            values.append(
                int(token)
            )

        except ValueError:

            raise RuntimeError(
                f"Non-integer label in "
                f"{label} dialogue "
                f"{dialogue_index}: "
                f"{token!r}"
            )


    return values


def unique_member_by_basename(
    infos,
    basename: str,
    split_name: str,
):

    matches = [
        info
        for info in infos
        if (
            not info.is_dir()
            and
            Path(
                info.filename
            ).name
            == basename
        )
    ]


    if len(matches) != 1:

        raise RuntimeError(
            f"Expected exactly one "
            f"{basename!r} in nested "
            f"{split_name} archive; "
            f"found {len(matches)}"
        )


    return matches[0]


# ============================================================
# MAIN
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
            "Refusing to overwrite "
            "existing C1.05B V001 "
            "artifact(s):\n"
            + "\n".join(
                existing
            )
        )


    # --------------------------------------------------------
    # 2. Verify upstream locks
    # --------------------------------------------------------

    source_split_lock_sha = (
        verify_file(
            SOURCE_SPLIT_LOCK,
            EXPECTED_SOURCE_SPLIT_LOCK_SHA,
            "C1.04B source split lock",
        )
    )


    source_split_decision_sha = (
        verify_file(
            SOURCE_SPLIT_DECISION,
            EXPECTED_SOURCE_SPLIT_DECISION_SHA,
            "C1.04B source split decision",
        )
    )


    acquisition_decision_sha = (
        verify_file(
            ACQUISITION_DECISION,
            EXPECTED_ACQUISITION_DECISION_SHA,
            "C1.05A acquisition decision",
        )
    )


    acquisition_json_sha = (
        verify_file(
            ACQUISITION_JSON,
            EXPECTED_ACQUISITION_JSON_SHA,
            "C1.05A acquisition provenance",
        )
    )


    acquisition_inventory_sha = (
        verify_file(
            ACQUISITION_MEMBER_INVENTORY,
            EXPECTED_ACQUISITION_MEMBER_INVENTORY_SHA,
            "C1.05A archive inventory",
        )
    )


    if "FINAL=PASS" not in (
        ACQUISITION_DECISION
        .read_text(
            encoding="utf-8",
            errors="strict",
        )
    ):

        raise RuntimeError(
            "C1.05A acquisition "
            "decision is not PASS"
        )


    # --------------------------------------------------------
    # 3. Verify immutable raw archive
    # --------------------------------------------------------

    if not ARCHIVE.exists():

        raise RuntimeError(
            f"Missing raw archive: "
            f"{ARCHIVE}"
        )


    archive_sha = sha256_path(
        ARCHIVE
    )


    if archive_sha != EXPECTED_ARCHIVE_SHA:

        raise RuntimeError(
            "Raw DailyDialog archive SHA "
            "changed after acquisition."
        )


    archive_bytes = (
        ARCHIVE
        .stat()
        .st_size
    )


    if archive_bytes != EXPECTED_ARCHIVE_BYTES:

        raise RuntimeError(
            "Raw DailyDialog archive size "
            "changed after acquisition."
        )


    # --------------------------------------------------------
    # 4. Read outer archive
    # --------------------------------------------------------

    nested_rows = []

    nested_results = {}

    split_raw_data = {}

    outer_member_hashes = {}


    with zipfile.ZipFile(
        ARCHIVE,
        mode="r",
    ) as outer:


        bad_outer = (
            outer.testzip()
        )


        if bad_outer is not None:

            raise RuntimeError(
                "Outer ZIP CRC failed: "
                f"{bad_outer}"
            )


        outer_infos = (
            outer.infolist()
        )


        unsafe_outer = [
            info.filename
            for info in outer_infos
            if not safe_member_name(
                info.filename
            )
        ]


        if unsafe_outer:

            raise RuntimeError(
                "Unsafe outer ZIP "
                f"member(s): "
                f"{unsafe_outer[:20]}"
            )


        outer_names = {
            info.filename
            for info in outer_infos
        }


        required_outer = {
            README_MEMBER,
            FULL_TEXT_MEMBER,
            FULL_ACT_MEMBER,
            FULL_EMOTION_MEMBER,
            FULL_TOPIC_MEMBER,
            *NESTED_SPLITS.values(),
        }


        missing_outer = sorted(
            required_outer
            -
            outer_names
        )


        if missing_outer:

            raise RuntimeError(
                "Required outer member(s) "
                "missing: "
                f"{missing_outer}"
            )


        # ----------------------------------------------------
        # 4A. Read and preserve README
        # ----------------------------------------------------

        readme_bytes = (
            outer.read(
                README_MEMBER
            )
        )


        readme_text = decode_utf8(
            readme_bytes,
            README_MEMBER,
        )


        readme_sha = (
            sha256_bytes(
                readme_bytes
            )
        )


        outer_member_hashes[
            README_MEMBER
        ] = readme_sha


        # ----------------------------------------------------
        # 4B. Top-level complete dataset files
        # ----------------------------------------------------

        full_bytes = {}


        for role, member in [
            (
                "text",
                FULL_TEXT_MEMBER,
            ),
            (
                "act",
                FULL_ACT_MEMBER,
            ),
            (
                "emotion",
                FULL_EMOTION_MEMBER,
            ),
            (
                "topic",
                FULL_TOPIC_MEMBER,
            ),
        ]:

            data = outer.read(
                member
            )

            full_bytes[
                role
            ] = data

            outer_member_hashes[
                member
            ] = sha256_bytes(
                data
            )


        full_text_lines = text_lines(
            full_bytes[
                "text"
            ],
            FULL_TEXT_MEMBER,
        )


        full_act_lines = text_lines(
            full_bytes[
                "act"
            ],
            FULL_ACT_MEMBER,
        )


        full_emotion_lines = text_lines(
            full_bytes[
                "emotion"
            ],
            FULL_EMOTION_MEMBER,
        )


        full_topic_lines = text_lines(
            full_bytes[
                "topic"
            ],
            FULL_TOPIC_MEMBER,
        )


        full_dialogue_count = len(
            full_text_lines
        )


        if not (
            len(
                full_act_lines
            )
            ==
            full_dialogue_count
            and
            len(
                full_emotion_lines
            )
            ==
            full_dialogue_count
            and
            len(
                full_topic_lines
            )
            ==
            full_dialogue_count
        ):

            raise RuntimeError(
                "Top-level DailyDialog "
                "annotation files are not "
                "dialogue-aligned."
            )


        full_utterance_count = 0

        full_act_counter = Counter()

        full_emotion_counter = Counter()

        full_topic_counter = Counter()

        full_triples = []


        for i in range(
            full_dialogue_count
        ):

            utterances = (
                parse_dialogue_utterances(
                    full_text_lines[i],
                    "FULL",
                    i,
                )
            )


            acts = (
                parse_integer_annotations(
                    full_act_lines[i],
                    "FULL_ACT",
                    i,
                )
            )


            emotions = (
                parse_integer_annotations(
                    full_emotion_lines[i],
                    "FULL_EMOTION",
                    i,
                )
            )


            topics = (
                parse_integer_annotations(
                    full_topic_lines[i],
                    "FULL_TOPIC",
                    i,
                )
            )


            if (
                len(acts)
                !=
                len(utterances)
            ):

                raise RuntimeError(
                    "FULL act/utterance "
                    "alignment failure "
                    f"at dialogue {i}"
                )


            if (
                len(emotions)
                !=
                len(utterances)
            ):

                raise RuntimeError(
                    "FULL emotion/utterance "
                    "alignment failure "
                    f"at dialogue {i}"
                )


            if len(topics) != 1:

                raise RuntimeError(
                    "Expected exactly one "
                    "topic label per dialogue "
                    f"at dialogue {i}"
                )


            full_utterance_count += (
                len(
                    utterances
                )
            )


            full_act_counter.update(
                acts
            )

            full_emotion_counter.update(
                emotions
            )

            full_topic_counter.update(
                topics
            )


            full_triples.append(
                (
                    full_text_lines[i],
                    full_act_lines[i],
                    full_emotion_lines[i],
                )
            )


        # ----------------------------------------------------
        # 4C. Nested official split archives
        # ----------------------------------------------------

        for split_name in [
            "train",
            "validation",
            "test",
        ]:

            nested_member_name = (
                NESTED_SPLITS[
                    split_name
                ]
            )


            nested_bytes = outer.read(
                nested_member_name
            )


            nested_sha = (
                sha256_bytes(
                    nested_bytes
                )
            )


            outer_member_hashes[
                nested_member_name
            ] = nested_sha


            if not zipfile.is_zipfile(
                io.BytesIO(
                    nested_bytes
                )
            ):

                raise RuntimeError(
                    f"{nested_member_name} "
                    "is not a valid nested ZIP."
                )


            with zipfile.ZipFile(
                io.BytesIO(
                    nested_bytes
                ),
                mode="r",
            ) as nested:


                bad_member = (
                    nested.testzip()
                )


                if bad_member is not None:

                    raise RuntimeError(
                        f"Nested {split_name} "
                        "CRC failure: "
                        f"{bad_member}"
                    )


                infos = (
                    nested.infolist()
                )


                unsafe = [
                    info.filename
                    for info in infos
                    if not safe_member_name(
                        info.filename
                    )
                ]


                if unsafe:

                    raise RuntimeError(
                        f"Unsafe member(s) "
                        f"inside {split_name}: "
                        f"{unsafe[:20]}"
                    )


                # --------------------------------------------
                # Exact schema discovery from nested ZIP
                # --------------------------------------------

                expected_basenames = {
                    "text":
                        f"dialogues_{split_name}.txt",

                    "act":
                        f"dialogues_act_{split_name}.txt",

                    "emotion":
                        f"dialogues_emotion_{split_name}.txt",
                }


                selected_infos = {}


                for role, basename in (
                    expected_basenames.items()
                ):

                    selected_infos[
                        role
                    ] = (
                        unique_member_by_basename(
                            infos,
                            basename,
                            split_name,
                        )
                    )


                # --------------------------------------------
                # Inventory every nested member
                # --------------------------------------------

                for info in infos:

                    member_bytes = (
                        b""
                        if info.is_dir()
                        else nested.read(
                            info.filename
                        )
                    )


                    nested_rows.append(
                        {
                            "split":
                                split_name,

                            "outer_nested_member":
                                nested_member_name,

                            "outer_nested_sha256":
                                nested_sha,

                            "member":
                                info.filename,

                            "basename":
                                Path(
                                    info.filename
                                ).name,

                            "is_directory":
                                info.is_dir(),

                            "uncompressed_bytes":
                                info.file_size,

                            "compressed_bytes":
                                info.compress_size,

                            "crc32":
                                f"{info.CRC:08x}",

                            "member_sha256":
                                (
                                    ""
                                    if info.is_dir()
                                    else sha256_bytes(
                                        member_bytes
                                    )
                                ),
                        }
                    )


                selected_data = {}


                for role, info in (
                    selected_infos.items()
                ):

                    raw = nested.read(
                        info.filename
                    )

                    selected_data[
                        role
                    ] = raw


                text_split_lines = (
                    text_lines(
                        selected_data[
                            "text"
                        ],
                        (
                            f"{split_name}:"
                            f"{selected_infos['text'].filename}"
                        ),
                    )
                )


                act_split_lines = (
                    text_lines(
                        selected_data[
                            "act"
                        ],
                        (
                            f"{split_name}:"
                            f"{selected_infos['act'].filename}"
                        ),
                    )
                )


                emotion_split_lines = (
                    text_lines(
                        selected_data[
                            "emotion"
                        ],
                        (
                            f"{split_name}:"
                            f"{selected_infos['emotion'].filename}"
                        ),
                    )
                )


                dialogue_count = len(
                    text_split_lines
                )


                if not (
                    len(
                        act_split_lines
                    )
                    ==
                    dialogue_count
                    and
                    len(
                        emotion_split_lines
                    )
                    ==
                    dialogue_count
                ):

                    raise RuntimeError(
                        f"{split_name} nested "
                        "text/act/emotion line "
                        "counts do not match."
                    )


                utterance_count = 0

                min_utterances = None

                max_utterances = None

                act_counter = Counter()

                emotion_counter = Counter()

                triples = []


                for i in range(
                    dialogue_count
                ):

                    utterances = (
                        parse_dialogue_utterances(
                            text_split_lines[i],
                            split_name,
                            i,
                        )
                    )


                    acts = (
                        parse_integer_annotations(
                            act_split_lines[i],
                            (
                                f"{split_name}_ACT"
                            ),
                            i,
                        )
                    )


                    emotions = (
                        parse_integer_annotations(
                            emotion_split_lines[i],
                            (
                                f"{split_name}_EMOTION"
                            ),
                            i,
                        )
                    )


                    if (
                        len(acts)
                        !=
                        len(utterances)
                    ):

                        raise RuntimeError(
                            f"{split_name} "
                            "act/utterance "
                            "alignment failure "
                            f"at dialogue {i}"
                        )


                    if (
                        len(emotions)
                        !=
                        len(utterances)
                    ):

                        raise RuntimeError(
                            f"{split_name} "
                            "emotion/utterance "
                            "alignment failure "
                            f"at dialogue {i}"
                        )


                    n_utt = len(
                        utterances
                    )


                    utterance_count += (
                        n_utt
                    )


                    min_utterances = (
                        n_utt
                        if min_utterances is None
                        else min(
                            min_utterances,
                            n_utt,
                        )
                    )


                    max_utterances = (
                        n_utt
                        if max_utterances is None
                        else max(
                            max_utterances,
                            n_utt,
                        )
                    )


                    act_counter.update(
                        acts
                    )


                    emotion_counter.update(
                        emotions
                    )


                    triples.append(
                        (
                            text_split_lines[i],
                            act_split_lines[i],
                            emotion_split_lines[i],
                        )
                    )


                nested_results[
                    split_name
                ] = {
                    "outer_member":
                        nested_member_name,

                    "nested_archive_sha256":
                        nested_sha,

                    "nested_member_count":
                        len(
                            infos
                        ),

                    "selected_members": {
                        role:
                            {
                                "path":
                                    info.filename,

                                "sha256":
                                    sha256_bytes(
                                        selected_data[
                                            role
                                        ]
                                    ),

                                "bytes":
                                    len(
                                        selected_data[
                                            role
                                        ]
                                    ),
                            }
                        for role, info
                        in selected_infos.items()
                    },

                    "dialogues":
                        dialogue_count,

                    "utterances":
                        utterance_count,

                    "min_utterances_per_dialogue":
                        min_utterances,

                    "max_utterances_per_dialogue":
                        max_utterances,

                    "mean_utterances_per_dialogue":
                        (
                            utterance_count
                            /
                            dialogue_count
                        ),

                    "act_labels":
                        sorted(
                            act_counter
                        ),

                    "emotion_labels":
                        sorted(
                            emotion_counter
                        ),

                    "act_label_counts":
                        dict(
                            sorted(
                                act_counter.items()
                            )
                        ),

                    "emotion_label_counts":
                        dict(
                            sorted(
                                emotion_counter.items()
                            )
                        ),

                    "alignment_check":
                        "PASS",

                    "zip_crc_check":
                        "PASS",

                    "unsafe_member_count":
                        0,
                }


                split_raw_data[
                    split_name
                ] = {
                    "text_lines":
                        text_split_lines,

                    "act_lines":
                        act_split_lines,

                    "emotion_lines":
                        emotion_split_lines,

                    "triples":
                        triples,
                }


    # --------------------------------------------------------
    # 5. Prove official nested splits partition full corpus
    # --------------------------------------------------------

    combined_triples = []

    total_split_dialogues = 0

    total_split_utterances = 0


    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        combined_triples.extend(
            split_raw_data[
                split_name
            ][
                "triples"
            ]
        )


        total_split_dialogues += (
            nested_results[
                split_name
            ][
                "dialogues"
            ]
        )


        total_split_utterances += (
            nested_results[
                split_name
            ][
                "utterances"
            ]
        )


    dialogue_total_match = (
        total_split_dialogues
        ==
        full_dialogue_count
    )


    utterance_total_match = (
        total_split_utterances
        ==
        full_utterance_count
    )


    triple_partition_exact = (
        Counter(
            combined_triples
        )
        ==
        Counter(
            full_triples
        )
    )


    if not dialogue_total_match:

        raise RuntimeError(
            "Nested split dialogue totals "
            "do not equal full corpus."
        )


    if not utterance_total_match:

        raise RuntimeError(
            "Nested split utterance totals "
            "do not equal full corpus."
        )


    if not triple_partition_exact:

        raise RuntimeError(
            "Nested train/validation/test "
            "text+act+emotion tuples do not "
            "exactly partition the full corpus."
        )


    # --------------------------------------------------------
    # 6. Additional schema facts
    # --------------------------------------------------------

    observed_nested_member_basenames = sorted(
        {
            row[
                "basename"
            ]
            for row in nested_rows
            if row[
                "basename"
            ]
        }
    )


    persona_named_members = sorted(
        {
            row[
                "member"
            ]
            for row in nested_rows
            if "persona" in (
                row[
                    "member"
                ].lower()
            )
        }
    )


    outer_persona_named_members = sorted(
        {
            member
            for member
            in outer_member_hashes
            if "persona" in (
                member.lower()
            )
        }
    )


    explicit_persona_annotation_member_detected = (
        bool(
            persona_named_members
        )
        or
        bool(
            outer_persona_named_members
        )
    )


    # This only concerns explicit dataset schema.
    # It does NOT claim dialogues contain no implicit
    # speaker/style/personality cues.
    if explicit_persona_annotation_member_detected:

        raise RuntimeError(
            "Unexpected member with 'persona' "
            "in filename was detected. "
            "Manual review required."
        )


    # --------------------------------------------------------
    # 7. README consistency information
    # --------------------------------------------------------

    readme_mentions = {}


    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        count = (
            nested_results[
                split_name
            ][
                "dialogues"
            ]
        )


        readme_mentions[
            f"{split_name}_dialogue_count_string"
        ] = (
            str(
                count
            )
            in readme_text
        )


    readme_mentions[
        "full_dialogue_count_string"
    ] = (
        str(
            full_dialogue_count
        )
        in readme_text
    )


    # --------------------------------------------------------
    # 8. Build nested-member TSV in memory
    # --------------------------------------------------------

    tsv_buffer = io.StringIO()

    writer = csv.DictWriter(
        tsv_buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=[
            "split",
            "outer_nested_member",
            "outer_nested_sha256",
            "member",
            "basename",
            "is_directory",
            "uncompressed_bytes",
            "compressed_bytes",
            "crc32",
            "member_sha256",
        ],
    )


    writer.writeheader()


    for row in sorted(
        nested_rows,
        key=lambda x: (
            x[
                "split"
            ],
            x[
                "member"
            ],
        ),
    ):

        writer.writerow(
            row
        )


    nested_tsv_text = (
        tsv_buffer
        .getvalue()
    )


    # --------------------------------------------------------
    # 9. Final audit object
    # --------------------------------------------------------

    result = {
        "status":
            "PASS",

        "stage":
            "C1.05B",

        "version":
            "V001",

        "generated_at":
            datetime.datetime.now(
                datetime.timezone.utc
            )
            .astimezone()
            .isoformat(),

        "upstream_authorities": {
            "C1_04B_source_split_lock": {
                "path":
                    str(
                        SOURCE_SPLIT_LOCK
                    ),

                "sha256":
                    source_split_lock_sha,
            },

            "C1_04B_source_split_decision": {
                "path":
                    str(
                        SOURCE_SPLIT_DECISION
                    ),

                "sha256":
                    source_split_decision_sha,
            },

            "C1_05A_acquisition_decision": {
                "path":
                    str(
                        ACQUISITION_DECISION
                    ),

                "sha256":
                    acquisition_decision_sha,
            },

            "C1_05A_acquisition_provenance": {
                "path":
                    str(
                        ACQUISITION_JSON
                    ),

                "sha256":
                    acquisition_json_sha,
            },

            "C1_05A_outer_inventory": {
                "path":
                    str(
                        ACQUISITION_MEMBER_INVENTORY
                    ),

                "sha256":
                    acquisition_inventory_sha,
            },
        },

        "raw_archive": {
            "path":
                str(
                    ARCHIVE
                ),

            "bytes":
                archive_bytes,

            "sha256":
                archive_sha,

            "crc_check":
                "PASS",
        },

        "readme": {
            "outer_member":
                README_MEMBER,

            "sha256":
                readme_sha,

            "mentions_discovered_counts":
                readme_mentions,
        },

        "full_corpus": {
            "text_member":
                FULL_TEXT_MEMBER,

            "act_member":
                FULL_ACT_MEMBER,

            "emotion_member":
                FULL_EMOTION_MEMBER,

            "topic_member":
                FULL_TOPIC_MEMBER,

            "dialogues":
                full_dialogue_count,

            "utterances":
                full_utterance_count,

            "act_labels":
                sorted(
                    full_act_counter
                ),

            "emotion_labels":
                sorted(
                    full_emotion_counter
                ),

            "topic_labels":
                sorted(
                    full_topic_counter
                ),

            "act_label_counts":
                dict(
                    sorted(
                        full_act_counter.items()
                    )
                ),

            "emotion_label_counts":
                dict(
                    sorted(
                        full_emotion_counter.items()
                    )
                ),

            "topic_label_counts":
                dict(
                    sorted(
                        full_topic_counter.items()
                    )
                ),

            "text_act_emotion_topic_alignment":
                "PASS",
        },

        "official_splits":
            nested_results,

        "partition_validation": {
            "sum_split_dialogues":
                total_split_dialogues,

            "full_dialogues":
                full_dialogue_count,

            "dialogue_total_match":
                dialogue_total_match,

            "sum_split_utterances":
                total_split_utterances,

            "full_utterances":
                full_utterance_count,

            "utterance_total_match":
                utterance_total_match,

            "text_act_emotion_tuple_multiset_partition_exact":
                triple_partition_exact,
        },

        "schema": {
            "observed_nested_member_basenames":
                observed_nested_member_basenames,

            "explicit_persona_annotation_member_detected":
                explicit_persona_annotation_member_detected,

            "interpretation":
                (
                    "No explicit persona-labelled file/member "
                    "was detected in the acquired archive "
                    "schema. This does not imply that dialogue "
                    "text contains no implicit identity, "
                    "preference, style, or personality cues."
                ),
        },

        "locked_target_split_mapping": {
            "TARGET_TRAIN":
                "DailyDialog nested train.zip",

            "TARGET_DEV":
                "DailyDialog nested validation.zip",

            "TARGET_TEST":
                "DailyDialog nested test.zip",

            "selection_rule":
                (
                    "TARGET_TEST is prohibited from "
                    "downstream training, early stopping, "
                    "checkpoint selection, threshold tuning, "
                    "prompt selection, or any other "
                    "model-selection decision."
                ),
        },

        "safety": {
            "training_performed":
                False,

            "embeddings_generated":
                False,

            "persona_bank_constructed":
                False,

            "raw_archive_modified":
                False,

            "nested_archives_extracted_to_disk":
                False,

            "DailyDialog_text_transformed":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }


    # --------------------------------------------------------
    # 10. Write artifacts only AFTER every validation passes
    # --------------------------------------------------------

    README_COPY.write_bytes(
        readme_bytes
    )


    NESTED_MEMBER_TSV.write_text(
        nested_tsv_text,
        encoding="utf-8",
    )


    result[
        "generated_artifacts"
    ] = {
        "readme_copy": {
            "path":
                str(
                    README_COPY
                ),

            "sha256":
                sha256_path(
                    README_COPY
                ),
        },

        "nested_member_inventory": {
            "path":
                str(
                    NESTED_MEMBER_TSV
                ),

            "sha256":
                sha256_path(
                    NESTED_MEMBER_TSV
                ),
        },
    }


    SCHEMA_JSON.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 11. Human-readable audit
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C1.05B DAILYDIALOG ARCHIVE SCHEMA + OFFICIAL SPLIT AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS=PASS"
    )

    lines.append("")


    lines.append(
        "RAW ARCHIVE"
    )

    lines.append("-" * 100)

    lines.append(
        f"path={ARCHIVE}"
    )

    lines.append(
        f"bytes={archive_bytes}"
    )

    lines.append(
        f"sha256={archive_sha}"
    )

    lines.append(
        "outer_crc_check=PASS"
    )

    lines.append("")


    lines.append(
        "FULL CORPUS"
    )

    lines.append("-" * 100)

    lines.append(
        f"dialogues={full_dialogue_count}"
    )

    lines.append(
        f"utterances={full_utterance_count}"
    )

    lines.append(
        f"act_labels={sorted(full_act_counter)}"
    )

    lines.append(
        f"emotion_labels={sorted(full_emotion_counter)}"
    )

    lines.append(
        f"topic_labels={sorted(full_topic_counter)}"
    )

    lines.append(
        "text_act_emotion_topic_alignment=PASS"
    )

    lines.append("")


    lines.append(
        "OFFICIAL NESTED SPLITS"
    )

    lines.append("-" * 100)


    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        x = (
            nested_results[
                split_name
            ]
        )


        lines.append(
            f"[{split_name.upper()}]"
        )

        lines.append(
            f"archive_member="
            f"{x['outer_member']}"
        )

        lines.append(
            f"archive_sha256="
            f"{x['nested_archive_sha256']}"
        )

        lines.append(
            f"dialogues="
            f"{x['dialogues']}"
        )

        lines.append(
            f"utterances="
            f"{x['utterances']}"
        )

        lines.append(
            f"min_utterances_per_dialogue="
            f"{x['min_utterances_per_dialogue']}"
        )

        lines.append(
            f"max_utterances_per_dialogue="
            f"{x['max_utterances_per_dialogue']}"
        )

        lines.append(
            f"mean_utterances_per_dialogue="
            f"{x['mean_utterances_per_dialogue']:.6f}"
        )

        lines.append(
            f"act_labels="
            f"{x['act_labels']}"
        )

        lines.append(
            f"emotion_labels="
            f"{x['emotion_labels']}"
        )

        lines.append(
            f"text_member="
            f"{x['selected_members']['text']['path']}"
        )

        lines.append(
            f"text_sha256="
            f"{x['selected_members']['text']['sha256']}"
        )

        lines.append(
            f"act_member="
            f"{x['selected_members']['act']['path']}"
        )

        lines.append(
            f"act_sha256="
            f"{x['selected_members']['act']['sha256']}"
        )

        lines.append(
            f"emotion_member="
            f"{x['selected_members']['emotion']['path']}"
        )

        lines.append(
            f"emotion_sha256="
            f"{x['selected_members']['emotion']['sha256']}"
        )

        lines.append(
            "alignment_check=PASS"
        )

        lines.append(
            "nested_crc_check=PASS"
        )

        lines.append("")


    lines.append(
        "PARTITION VALIDATION"
    )

    lines.append("-" * 100)

    lines.append(
        f"sum_split_dialogues="
        f"{total_split_dialogues}"
    )

    lines.append(
        f"full_dialogues="
        f"{full_dialogue_count}"
    )

    lines.append(
        f"dialogue_total_match="
        f"{dialogue_total_match}"
    )

    lines.append(
        f"sum_split_utterances="
        f"{total_split_utterances}"
    )

    lines.append(
        f"full_utterances="
        f"{full_utterance_count}"
    )

    lines.append(
        f"utterance_total_match="
        f"{utterance_total_match}"
    )

    lines.append(
        "text_act_emotion_tuple_multiset_partition_exact="
        f"{triple_partition_exact}"
    )

    lines.append("")


    lines.append(
        "PERSONA-SUPERVISION SCHEMA CHECK"
    )

    lines.append("-" * 100)

    lines.append(
        "explicit_persona_annotation_member_detected="
        f"{explicit_persona_annotation_member_detected}"
    )

    lines.append(
        "Interpretation: no explicit persona-labelled file "
        "was detected. This does NOT imply that the dialogue "
        "text contains no implicit persona/style information."
    )

    lines.append("")


    lines.append(
        "LOCKED TARGET MAPPING"
    )

    lines.append("-" * 100)

    lines.append(
        "TARGET_TRAIN=train.zip"
    )

    lines.append(
        "TARGET_DEV=validation.zip"
    )

    lines.append(
        "TARGET_TEST=test.zip"
    )

    lines.append(
        "TARGET_TEST_SELECTION_USE=PROHIBITED"
    )

    lines.append("")


    lines.append(
        "SAFETY"
    )

    lines.append("-" * 100)

    lines.append(
        "training_performed=False"
    )

    lines.append(
        "embeddings_generated=False"
    )

    lines.append(
        "persona_bank_constructed=False"
    )

    lines.append(
        "raw_archive_modified=False"
    )

    lines.append(
        "nested_archives_extracted_to_disk=False"
    )

    lines.append(
        "DailyDialog_text_transformed=False"
    )

    lines.append(
        "TARGET_TEST_used_for_selection=False"
    )


    SCHEMA_TXT.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 12. Official target split lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C1.05B_V001",

        "raw_archive": {
            "path":
                str(
                    ARCHIVE
                ),

            "sha256":
                archive_sha,
        },

        "target_splits": {
            "TARGET_TRAIN": {
                "outer_member":
                    NESTED_SPLITS[
                        "train"
                    ],

                "nested_archive_sha256":
                    nested_results[
                        "train"
                    ][
                        "nested_archive_sha256"
                    ],

                "dialogues":
                    nested_results[
                        "train"
                    ][
                        "dialogues"
                    ],

                "utterances":
                    nested_results[
                        "train"
                    ][
                        "utterances"
                    ],

                "text_member":
                    nested_results[
                        "train"
                    ][
                        "selected_members"
                    ][
                        "text"
                    ],

                "act_member":
                    nested_results[
                        "train"
                    ][
                        "selected_members"
                    ][
                        "act"
                    ],

                "emotion_member":
                    nested_results[
                        "train"
                    ][
                        "selected_members"
                    ][
                        "emotion"
                    ],
            },

            "TARGET_DEV": {
                "outer_member":
                    NESTED_SPLITS[
                        "validation"
                    ],

                "nested_archive_sha256":
                    nested_results[
                        "validation"
                    ][
                        "nested_archive_sha256"
                    ],

                "dialogues":
                    nested_results[
                        "validation"
                    ][
                        "dialogues"
                    ],

                "utterances":
                    nested_results[
                        "validation"
                    ][
                        "utterances"
                    ],

                "text_member":
                    nested_results[
                        "validation"
                    ][
                        "selected_members"
                    ][
                        "text"
                    ],

                "act_member":
                    nested_results[
                        "validation"
                    ][
                        "selected_members"
                    ][
                        "act"
                    ],

                "emotion_member":
                    nested_results[
                        "validation"
                    ][
                        "selected_members"
                    ][
                        "emotion"
                    ],
            },

            "TARGET_TEST": {
                "outer_member":
                    NESTED_SPLITS[
                        "test"
                    ],

                "nested_archive_sha256":
                    nested_results[
                        "test"
                    ][
                        "nested_archive_sha256"
                    ],

                "dialogues":
                    nested_results[
                        "test"
                    ][
                        "dialogues"
                    ],

                "utterances":
                    nested_results[
                        "test"
                    ][
                        "utterances"
                    ],

                "text_member":
                    nested_results[
                        "test"
                    ][
                        "selected_members"
                    ][
                        "text"
                    ],

                "act_member":
                    nested_results[
                        "test"
                    ][
                        "selected_members"
                    ][
                        "act"
                    ],

                "emotion_member":
                    nested_results[
                        "test"
                    ][
                        "selected_members"
                    ][
                        "emotion"
                    ],
            },
        },

        "partition_validation": (
            result[
                "partition_validation"
            ]
        ),

        "persona_annotation_contract": {
            "explicit_persona_annotation_member_detected":
                False,

            "wording":
                "persona-unannotated",

            "forbidden_wording":
                "persona-free",
        },

        "rules": [
            (
                "TARGET_TRAIN may be used for "
                "target-domain generator training."
            ),

            (
                "TARGET_DEV may be used for "
                "early stopping and model selection."
            ),

            (
                "TARGET_TEST may only be used "
                "for final locked evaluation."
            ),

            (
                "TARGET_TEST must not be used "
                "for threshold, prompt, checkpoint, "
                "hyperparameter, or model selection."
            ),

            (
                "DailyDialog is described as "
                "persona-unannotated, not persona-free."
            ),

            (
                "Raw archive and nested-member hashes "
                "must be checked before downstream use."
            ),
        ],
    }


    SPLIT_LOCK_JSON.write_text(
        json.dumps(
            lock,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    lock_lines = []

    lock_lines.append(
        "C1.05B DAILYDIALOG OFFICIAL TARGET SPLIT LOCK"
    )

    lock_lines.append(
        "VERSION=V001"
    )

    lock_lines.append("=" * 100)

    lock_lines.append(
        "FINAL_STATUS=LOCKED_PASS"
    )

    lock_lines.append("")

    lock_lines.append(
        f"raw_archive={ARCHIVE}"
    )

    lock_lines.append(
        f"raw_archive_sha256={archive_sha}"
    )

    lock_lines.append("")


    for target_name, split_name in [
        (
            "TARGET_TRAIN",
            "train",
        ),
        (
            "TARGET_DEV",
            "validation",
        ),
        (
            "TARGET_TEST",
            "test",
        ),
    ]:

        x = (
            nested_results[
                split_name
            ]
        )


        lock_lines.append(
            f"[{target_name}]"
        )

        lock_lines.append(
            f"outer_member="
            f"{x['outer_member']}"
        )

        lock_lines.append(
            f"nested_archive_sha256="
            f"{x['nested_archive_sha256']}"
        )

        lock_lines.append(
            f"dialogues="
            f"{x['dialogues']}"
        )

        lock_lines.append(
            f"utterances="
            f"{x['utterances']}"
        )

        lock_lines.append(
            f"text_member="
            f"{x['selected_members']['text']['path']}"
        )

        lock_lines.append(
            f"text_sha256="
            f"{x['selected_members']['text']['sha256']}"
        )

        lock_lines.append(
            f"act_member="
            f"{x['selected_members']['act']['path']}"
        )

        lock_lines.append(
            f"act_sha256="
            f"{x['selected_members']['act']['sha256']}"
        )

        lock_lines.append(
            f"emotion_member="
            f"{x['selected_members']['emotion']['path']}"
        )

        lock_lines.append(
            f"emotion_sha256="
            f"{x['selected_members']['emotion']['sha256']}"
        )

        lock_lines.append("")


    lock_lines.append(
        "PARTITION"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "train+validation+test dialogue total "
        "matches full dataset=True"
    )

    lock_lines.append(
        "train+validation+test utterance total "
        "matches full dataset=True"
    )

    lock_lines.append(
        "text+act+emotion tuple multiset "
        "partitions full dataset exactly=True"
    )

    lock_lines.append("")

    lock_lines.append(
        "PERSONA ANNOTATION CONTRACT"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "explicit_persona_annotation_member_detected=False"
    )

    lock_lines.append(
        "approved_term=persona-unannotated"
    )

    lock_lines.append(
        "do_not_use=persona-free"
    )

    lock_lines.append("")

    lock_lines.append(
        "RULES"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "1. TARGET_TRAIN may be used for downstream training."
    )

    lock_lines.append(
        "2. TARGET_DEV may be used for early stopping/model selection."
    )

    lock_lines.append(
        "3. TARGET_TEST is final-evaluation only."
    )

    lock_lines.append(
        "4. TARGET_TEST may not influence thresholds, prompts, "
        "checkpoints, hyperparameters, or model selection."
    )

    lock_lines.append(
        "5. DailyDialog must be described as persona-unannotated, "
        "not persona-free."
    )

    lock_lines.append(
        "6. Future loaders must verify locked archive/member hashes."
    )


    SPLIT_LOCK_TXT.write_text(
        "\n".join(
            lock_lines
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 13. Decision
    # --------------------------------------------------------

    decision = []

    decision.append(
        "C1.05B DAILYDIALOG SCHEMA/SPLIT DECISION V001"
    )

    decision.append("=" * 100)

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "The exact DailyDialog nested train, validation, "
        "and test archive schemas were successfully audited."
    )

    decision.append(
        "Dialogue text, dialogue-act labels, and emotion "
        "labels are aligned within every official split."
    )

    decision.append(
        "The three official split archives exactly partition "
        "the complete top-level text+act+emotion corpus."
    )

    decision.append(
        "No explicit persona-annotation file/member was "
        "detected in the acquired archive schema."
    )

    decision.append(
        "DailyDialog is therefore locked as the "
        "persona-unannotated target dialogue corpus."
    )

    decision.append(
        "TARGET_TEST is reserved for final evaluation only."
    )

    decision.append(
        "No model training or embedding generation occurred."
    )

    decision.append("")

    decision.append(
        "NEXT=C2_SOURCE_PERSONA_BANK_CONSTRUCTION"
    )


    DECISION.write_text(
        "\n".join(
            decision
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 14. Console output
    # --------------------------------------------------------

    print(
        "\n".join(
            decision
        )
    )

    print("")


    print(
        "DISCOVERED DAILYDIALOG SPLIT STATISTICS"
    )

    print("-" * 100)


    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        x = (
            nested_results[
                split_name
            ]
        )


        print(
            f"{split_name}: "
            f"dialogues={x['dialogues']} "
            f"utterances={x['utterances']} "
            f"act_labels={x['act_labels']} "
            f"emotion_labels={x['emotion_labels']}"
        )


        print(
            f"  text="
            f"{x['selected_members']['text']['path']}"
        )

        print(
            f"  act="
            f"{x['selected_members']['act']['path']}"
        )

        print(
            f"  emotion="
            f"{x['selected_members']['emotion']['path']}"
        )


    print("")

    print(
        f"full_dialogues="
        f"{full_dialogue_count}"
    )

    print(
        f"full_utterances="
        f"{full_utterance_count}"
    )

    print(
        f"partition_exact="
        f"{triple_partition_exact}"
    )

    print(
        "explicit_persona_annotation_member_detected="
        f"{explicit_persona_annotation_member_detected}"
    )

    print("")

    print(
        "schema_json_sha256="
        + sha256_path(
            SCHEMA_JSON
        )
    )

    print(
        "schema_txt_sha256="
        + sha256_path(
            SCHEMA_TXT
        )
    )

    print(
        "nested_inventory_sha256="
        + sha256_path(
            NESTED_MEMBER_TSV
        )
    )

    print(
        "readme_sha256="
        + sha256_path(
            README_COPY
        )
    )

    print(
        "split_lock_json_sha256="
        + sha256_path(
            SPLIT_LOCK_JSON
        )
    )

    print(
        "split_lock_txt_sha256="
        + sha256_path(
            SPLIT_LOCK_TXT
        )
    )

    print(
        "decision_sha256="
        + sha256_path(
            DECISION
        )
    )


# ============================================================
# FAIL CLOSED
# ============================================================

try:
    main()

except Exception as exc:

    print(
        "C1.05B FAILED"
    )

    print(
        f"{type(exc).__name__}: "
        f"{exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
