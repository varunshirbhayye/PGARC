#!/usr/bin/env python3

from pathlib import Path
import hashlib
import io
import json
import zipfile
import traceback
import sys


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

OUT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"

JSON_OUT = (
    OUT
    / "C1_05B1_DAILYDIALOG_ALIGNMENT_DIAGNOSTIC_V001.json"
)

TXT_OUT = (
    OUT
    / "C1_05B1_DAILYDIALOG_ALIGNMENT_DIAGNOSTIC_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_05B1_DAILYDIALOG_ALIGNMENT_DIAGNOSTIC_DECISION_V001.txt"
)


FULL_TEXT = "EMNLP_dataset/dialogues_text.txt"
FULL_ACT = "EMNLP_dataset/dialogues_act.txt"
FULL_EMOTION = "EMNLP_dataset/dialogues_emotion.txt"

NESTED = {
    "train": "EMNLP_dataset/train.zip",
    "validation": "EMNLP_dataset/validation.zip",
    "test": "EMNLP_dataset/test.zip",
}


# C1.05B failed at Python dialogue index 672.
TARGET_INDEX = 672


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def decode(data):
    return data.decode(
        "utf-8-sig",
        errors="strict",
    )


def lines_from_bytes(data):
    return decode(data).splitlines()


def parse_utterances(line):
    pieces = [
        x.strip()
        for x in line.split("__eou__")
    ]

    while pieces and pieces[-1] == "":
        pieces.pop()

    return pieces


def parse_labels(line):
    return [
        int(x)
        for x in line.strip().split()
    ]


def basename(name):
    return Path(name).name


def discover_nested_roles(names):
    """
    Discover rather than assume exact nested paths.

    Required:
      one dialogue text file
      one dialogue act file
      one dialogue emotion file
    """

    files = [
        x
        for x in names
        if x.lower().endswith(".txt")
    ]

    text_candidates = [
        x for x in files
        if (
            "dialogues_" in basename(x).lower()
            and "act" not in basename(x).lower()
            and "emotion" not in basename(x).lower()
        )
    ]

    act_candidates = [
        x for x in files
        if "dialogues_act" in basename(x).lower()
    ]

    emotion_candidates = [
        x for x in files
        if "dialogues_emotion" in basename(x).lower()
    ]

    if len(text_candidates) != 1:
        raise RuntimeError(
            "Could not uniquely discover nested dialogue "
            f"text file. candidates={text_candidates}"
        )

    if len(act_candidates) != 1:
        raise RuntimeError(
            "Could not uniquely discover nested act file. "
            f"candidates={act_candidates}"
        )

    if len(emotion_candidates) != 1:
        raise RuntimeError(
            "Could not uniquely discover nested emotion file. "
            f"candidates={emotion_candidates}"
        )

    return {
        "text": text_candidates[0],
        "act": act_candidates[0],
        "emotion": emotion_candidates[0],
    }


def short_repr(value, limit=1200):
    value = repr(value)

    if len(value) <= limit:
        return value

    return value[:limit] + "...<TRUNCATED>"


def main():

    # --------------------------------------------------------
    # Raw archive integrity
    # --------------------------------------------------------

    if not ARCHIVE.exists():
        raise RuntimeError(
            f"Archive missing: {ARCHIVE}"
        )

    actual_sha = sha256(ARCHIVE)

    if actual_sha != EXPECTED_ARCHIVE_SHA:
        raise RuntimeError(
            "Raw archive SHA mismatch"
        )


    result = {
        "status": "DIAGNOSTIC_COMPLETE",
        "archive": {
            "path": str(ARCHIVE),
            "sha256": actual_sha,
        },
        "target": {
            "python_zero_based_index": TARGET_INDEX,
            "physical_line_number": TARGET_INDEX + 1,
        },
        "top_level": {},
        "nested": {},
        "target_nested_matches": [],
    }


    report = []

    report.append(
        "C1.05B1 DAILYDIALOG ALIGNMENT DIAGNOSTIC"
    )

    report.append("=" * 100)

    report.append(
        f"archive_sha256={actual_sha}"
    )

    report.append(
        f"target_zero_based_index={TARGET_INDEX}"
    )

    report.append(
        f"target_physical_line={TARGET_INDEX + 1}"
    )

    report.append("")


    with zipfile.ZipFile(
        ARCHIVE,
        "r",
    ) as outer:

        # ----------------------------------------------------
        # Top-level files
        # ----------------------------------------------------

        text_lines = lines_from_bytes(
            outer.read(FULL_TEXT)
        )

        act_lines = lines_from_bytes(
            outer.read(FULL_ACT)
        )

        emotion_lines = lines_from_bytes(
            outer.read(FULL_EMOTION)
        )


        result["top_level"]["line_counts"] = {
            "text": len(text_lines),
            "act": len(act_lines),
            "emotion": len(emotion_lines),
        }


        report.append("TOP-LEVEL LINE COUNTS")
        report.append("-" * 100)

        report.append(
            f"text_lines={len(text_lines)}"
        )

        report.append(
            f"act_lines={len(act_lines)}"
        )

        report.append(
            f"emotion_lines={len(emotion_lines)}"
        )

        report.append("")


        if not (
            len(text_lines)
            ==
            len(act_lines)
            ==
            len(emotion_lines)
        ):
            report.append(
                "WARNING: top-level file line counts differ."
            )


        n = min(
            len(text_lines),
            len(act_lines),
            len(emotion_lines),
        )


        act_mismatches = []
        emotion_mismatches = []


        for i in range(n):

            utterance_count = len(
                parse_utterances(
                    text_lines[i]
                )
            )

            act_count = len(
                parse_labels(
                    act_lines[i]
                )
            )

            emotion_count = len(
                parse_labels(
                    emotion_lines[i]
                )
            )


            if utterance_count != act_count:

                act_mismatches.append(
                    {
                        "index": i,
                        "physical_line": i + 1,
                        "utterances": utterance_count,
                        "acts": act_count,
                    }
                )


            if utterance_count != emotion_count:

                emotion_mismatches.append(
                    {
                        "index": i,
                        "physical_line": i + 1,
                        "utterances": utterance_count,
                        "emotions": emotion_count,
                    }
                )


        result[
            "top_level"
        ][
            "act_mismatch_count"
        ] = len(
            act_mismatches
        )

        result[
            "top_level"
        ][
            "emotion_mismatch_count"
        ] = len(
            emotion_mismatches
        )

        result[
            "top_level"
        ][
            "first_act_mismatches"
        ] = act_mismatches[:50]

        result[
            "top_level"
        ][
            "first_emotion_mismatches"
        ] = emotion_mismatches[:50]


        report.append(
            "TOP-LEVEL ALIGNMENT SUMMARY"
        )

        report.append("-" * 100)

        report.append(
            f"act_mismatch_count="
            f"{len(act_mismatches)}"
        )

        report.append(
            f"emotion_mismatch_count="
            f"{len(emotion_mismatches)}"
        )

        report.append(
            "first_act_mismatch_indices="
            + repr(
                [
                    x["index"]
                    for x in act_mismatches[:20]
                ]
            )
        )

        report.append(
            "first_emotion_mismatch_indices="
            + repr(
                [
                    x["index"]
                    for x in emotion_mismatches[:20]
                ]
            )
        )

        report.append("")


        # ----------------------------------------------------
        # Exact target + surrounding lines
        # ----------------------------------------------------

        start = max(
            0,
            TARGET_INDEX - 3,
        )

        end = min(
            n,
            TARGET_INDEX + 4,
        )


        target_window = []


        report.append(
            "TARGET WINDOW"
        )

        report.append("-" * 100)


        for i in range(
            start,
            end,
        ):

            utts = parse_utterances(
                text_lines[i]
            )

            acts = parse_labels(
                act_lines[i]
            )

            emotions = parse_labels(
                emotion_lines[i]
            )


            row = {
                "index": i,
                "physical_line": i + 1,
                "utterance_count": len(utts),
                "act_count": len(acts),
                "emotion_count": len(emotions),
                "text_raw": text_lines[i],
                "act_raw": act_lines[i],
                "emotion_raw": emotion_lines[i],
            }


            target_window.append(
                row
            )


            report.append(
                f"[INDEX {i} / PHYSICAL LINE {i + 1}]"
            )

            report.append(
                f"utterance_count={len(utts)} "
                f"act_count={len(acts)} "
                f"emotion_count={len(emotions)}"
            )

            report.append(
                "TEXT="
                + short_repr(
                    text_lines[i]
                )
            )

            report.append(
                "ACT="
                + short_repr(
                    act_lines[i]
                )
            )

            report.append(
                "EMOTION="
                + short_repr(
                    emotion_lines[i]
                )
            )

            report.append("")


        result[
            "top_level"
        ][
            "target_window"
        ] = target_window


        target_text = (
            text_lines[
                TARGET_INDEX
            ]
        )


        # ----------------------------------------------------
        # Nested split diagnostics
        # ----------------------------------------------------

        report.append(
            "NESTED SPLIT DIAGNOSTICS"
        )

        report.append("=" * 100)


        for split_name, outer_member in (
            NESTED.items()
        ):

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

                bad_crc = nested.testzip()

                if bad_crc is not None:
                    raise RuntimeError(
                        f"{split_name} nested ZIP "
                        f"CRC failure: {bad_crc}"
                    )


                names = [
                    info.filename
                    for info in nested.infolist()
                    if not info.is_dir()
                ]


                roles = discover_nested_roles(
                    names
                )


                split_text_lines = (
                    lines_from_bytes(
                        nested.read(
                            roles["text"]
                        )
                    )
                )

                split_act_lines = (
                    lines_from_bytes(
                        nested.read(
                            roles["act"]
                        )
                    )
                )

                split_emotion_lines = (
                    lines_from_bytes(
                        nested.read(
                            roles["emotion"]
                        )
                    )
                )


                split_result = {
                    "outer_member": outer_member,
                    "nested_sha256": nested_sha,
                    "members": names,
                    "discovered_roles": roles,
                    "line_counts": {
                        "text":
                            len(
                                split_text_lines
                            ),

                        "act":
                            len(
                                split_act_lines
                            ),

                        "emotion":
                            len(
                                split_emotion_lines
                            ),
                    },
                }


                nested_act_mismatch = []

                nested_emotion_mismatch = []


                local_n = min(
                    len(
                        split_text_lines
                    ),
                    len(
                        split_act_lines
                    ),
                    len(
                        split_emotion_lines
                    ),
                )


                for j in range(
                    local_n
                ):

                    utt_count = len(
                        parse_utterances(
                            split_text_lines[j]
                        )
                    )

                    act_count = len(
                        parse_labels(
                            split_act_lines[j]
                        )
                    )

                    emotion_count = len(
                        parse_labels(
                            split_emotion_lines[j]
                        )
                    )


                    if (
                        utt_count
                        !=
                        act_count
                    ):

                        nested_act_mismatch.append(
                            {
                                "index":
                                    j,

                                "physical_line":
                                    j + 1,

                                "utterances":
                                    utt_count,

                                "acts":
                                    act_count,
                            }
                        )


                    if (
                        utt_count
                        !=
                        emotion_count
                    ):

                        nested_emotion_mismatch.append(
                            {
                                "index":
                                    j,

                                "physical_line":
                                    j + 1,

                                "utterances":
                                    utt_count,

                                "emotions":
                                    emotion_count,
                            }
                        )


                split_result[
                    "act_mismatch_count"
                ] = len(
                    nested_act_mismatch
                )

                split_result[
                    "emotion_mismatch_count"
                ] = len(
                    nested_emotion_mismatch
                )

                split_result[
                    "first_act_mismatches"
                ] = nested_act_mismatch[:20]

                split_result[
                    "first_emotion_mismatches"
                ] = nested_emotion_mismatch[:20]


                # --------------------------------------------
                # Search exact target text line in this split
                # --------------------------------------------

                matches = [
                    j
                    for j, value
                    in enumerate(
                        split_text_lines
                    )
                    if value == target_text
                ]


                split_result[
                    "target_text_match_indices"
                ] = matches


                for j in matches:

                    nested_utts = (
                        parse_utterances(
                            split_text_lines[j]
                        )
                    )

                    nested_acts = (
                        parse_labels(
                            split_act_lines[j]
                        )
                    )

                    nested_emotions = (
                        parse_labels(
                            split_emotion_lines[j]
                        )
                    )


                    comparison = {
                        "split":
                            split_name,

                        "nested_index":
                            j,

                        "nested_physical_line":
                            j + 1,

                        "utterance_count":
                            len(
                                nested_utts
                            ),

                        "nested_act_count":
                            len(
                                nested_acts
                            ),

                        "nested_emotion_count":
                            len(
                                nested_emotions
                            ),

                        "nested_act_raw":
                            split_act_lines[j],

                        "nested_emotion_raw":
                            split_emotion_lines[j],

                        "outer_act_raw_at_672":
                            act_lines[
                                TARGET_INDEX
                            ],

                        "outer_emotion_raw_at_672":
                            emotion_lines[
                                TARGET_INDEX
                            ],

                        "nested_act_equals_outer_act":
                            (
                                split_act_lines[j]
                                ==
                                act_lines[
                                    TARGET_INDEX
                                ]
                            ),

                        "nested_emotion_equals_outer_emotion":
                            (
                                split_emotion_lines[j]
                                ==
                                emotion_lines[
                                    TARGET_INDEX
                                ]
                            ),
                    }


                    result[
                        "target_nested_matches"
                    ].append(
                        comparison
                    )


                result[
                    "nested"
                ][
                    split_name
                ] = split_result


                report.append(
                    f"[{split_name.upper()}]"
                )

                report.append(
                    f"nested_sha256={nested_sha}"
                )

                report.append(
                    f"members={names}"
                )

                report.append(
                    f"discovered_text={roles['text']}"
                )

                report.append(
                    f"discovered_act={roles['act']}"
                )

                report.append(
                    f"discovered_emotion={roles['emotion']}"
                )

                report.append(
                    "line_counts="
                    + repr(
                        split_result[
                            "line_counts"
                        ]
                    )
                )

                report.append(
                    f"act_mismatch_count="
                    f"{len(nested_act_mismatch)}"
                )

                report.append(
                    f"emotion_mismatch_count="
                    f"{len(nested_emotion_mismatch)}"
                )

                report.append(
                    f"target_text_match_indices={matches}"
                )

                report.append("")


        # ----------------------------------------------------
        # Detailed target comparison
        # ----------------------------------------------------

        report.append(
            "TARGET DIALOGUE NESTED MATCH COMPARISON"
        )

        report.append("=" * 100)


        if not result[
            "target_nested_matches"
        ]:

            report.append(
                "NO_EXACT_NESTED_TEXT_MATCH_FOUND"
            )


        for match in result[
            "target_nested_matches"
        ]:

            report.append(
                f"split={match['split']}"
            )

            report.append(
                f"nested_index="
                f"{match['nested_index']}"
            )

            report.append(
                f"nested_physical_line="
                f"{match['nested_physical_line']}"
            )

            report.append(
                f"utterance_count="
                f"{match['utterance_count']}"
            )

            report.append(
                f"nested_act_count="
                f"{match['nested_act_count']}"
            )

            report.append(
                f"nested_emotion_count="
                f"{match['nested_emotion_count']}"
            )

            report.append(
                "nested_act_raw="
                + repr(
                    match[
                        "nested_act_raw"
                    ]
                )
            )

            report.append(
                "outer_act_raw_at_672="
                + repr(
                    match[
                        "outer_act_raw_at_672"
                    ]
                )
            )

            report.append(
                "nested_act_equals_outer_act="
                f"{match['nested_act_equals_outer_act']}"
            )

            report.append(
                "nested_emotion_raw="
                + repr(
                    match[
                        "nested_emotion_raw"
                    ]
                )
            )

            report.append(
                "outer_emotion_raw_at_672="
                + repr(
                    match[
                        "outer_emotion_raw_at_672"
                    ]
                )
            )

            report.append(
                "nested_emotion_equals_outer_emotion="
                f"{match['nested_emotion_equals_outer_emotion']}"
            )

            report.append("")


    # --------------------------------------------------------
    # Diagnostic interpretation flags only.
    # No protocol decision is made here.
    # --------------------------------------------------------

    all_nested_act_aligned = all(
        result[
            "nested"
        ][split][
            "act_mismatch_count"
        ] == 0
        for split in NESTED
    )


    all_nested_emotion_aligned = all(
        result[
            "nested"
        ][split][
            "emotion_mismatch_count"
        ] == 0
        for split in NESTED
    )


    result[
        "diagnostic_flags"
    ] = {
        "top_level_act_fully_aligned":
            (
                len(
                    result[
                        "top_level"
                    ][
                        "first_act_mismatches"
                    ]
                )
                == 0
                and
                result[
                    "top_level"
                ][
                    "act_mismatch_count"
                ]
                == 0
            ),

        "top_level_emotion_fully_aligned":
            (
                result[
                    "top_level"
                ][
                    "emotion_mismatch_count"
                ]
                == 0
            ),

        "all_nested_act_files_fully_aligned":
            all_nested_act_aligned,

        "all_nested_emotion_files_fully_aligned":
            all_nested_emotion_aligned,

        "target_found_in_nested_split":
            (
                len(
                    result[
                        "target_nested_matches"
                    ]
                )
                > 0
            ),
    }


    report.append(
        "DIAGNOSTIC FLAGS"
    )

    report.append("-" * 100)


    for key, value in (
        result[
            "diagnostic_flags"
        ].items()
    ):

        report.append(
            f"{key}={value}"
        )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    JSON_OUT.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    TXT_OUT.write_text(
        "\n".join(
            report
        )
        + "\n",
        encoding="utf-8",
    )


    decision_lines = [
        "C1.05B1 DAILYDIALOG ALIGNMENT DIAGNOSTIC DECISION V001",
        "=" * 100,
        "FINAL=DIAGNOSTIC_COMPLETE",
        "",
        "No dataset modification was performed.",
        "No split lock was written.",
        "No model training or embedding generation was performed.",
        "",
        "C1.05B must remain unresolved until this diagnostic is interpreted.",
    ]


    DECISION.write_text(
        "\n".join(
            decision_lines
        )
        + "\n",
        encoding="utf-8",
    )


    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "TOP-LEVEL:"
    )

    print(
        "act_mismatch_count="
        f"{result['top_level']['act_mismatch_count']}"
    )

    print(
        "emotion_mismatch_count="
        f"{result['top_level']['emotion_mismatch_count']}"
    )


    for split in [
        "train",
        "validation",
        "test",
    ]:

        x = result[
            "nested"
        ][split]

        print(
            f"{split}: "
            f"text_lines={x['line_counts']['text']} "
            f"act_lines={x['line_counts']['act']} "
            f"emotion_lines={x['line_counts']['emotion']} "
            f"act_mismatches={x['act_mismatch_count']} "
            f"emotion_mismatches={x['emotion_mismatch_count']}"
        )


    print("")

    for match in result[
        "target_nested_matches"
    ]:

        print(
            "TARGET_MATCH "
            f"split={match['split']} "
            f"nested_index={match['nested_index']} "
            f"utterances={match['utterance_count']} "
            f"acts={match['nested_act_count']} "
            f"emotions={match['nested_emotion_count']} "
            f"nested_act_equals_outer_act="
            f"{match['nested_act_equals_outer_act']} "
            f"nested_emotion_equals_outer_emotion="
            f"{match['nested_emotion_equals_outer_emotion']}"
        )


    print("")

    for key, value in result[
        "diagnostic_flags"
    ].items():

        print(
            f"{key}={value}"
        )


try:
    main()

except Exception as exc:

    print(
        "C1.05B1 DIAGNOSTIC FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
