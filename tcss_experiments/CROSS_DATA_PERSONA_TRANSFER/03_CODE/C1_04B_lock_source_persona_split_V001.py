#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import datetime
import hashlib
import json
import math
import re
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

DATA = Path(
    "/data/mtech/Varun/Project1/"
    "NLP_Project_V6/"
    "Persona-Chat/"
    "personachat"
)

PROTOCOL = CDPT / "00_PROTOCOL"
AUDIT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# INPUT AUTHORITIES
# ============================================================

TRAIN_FILE = (
    DATA
    / "train_self_original.txt"
)

VALID_FILE = (
    DATA
    / "valid_self_original.txt"
)

EXPECTED_TRAIN_SHA = (
    "bd8c2e33bd91a414d446a53184b1f6a266b5a9218bc03137d5fde9984da1aac7"
)

EXPECTED_VALID_SHA = (
    "ff529cfe915b8c0dace3d486e7ab69cce658e93669ff477be6dc536b2e3d75df"
)


CHECKPOINT_LOCK = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.txt"
)

EXPECTED_CHECKPOINT_LOCK_SHA = (
    "abf59c0966990eb7aa8a458c4a59b461f86e80e59bbe16e319ee5f9da4bc3bdf"
)


CHECKPOINT_DECISION = (
    SUMMARY
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_DECISION_V002.txt"
)

EXPECTED_CHECKPOINT_DECISION_SHA = (
    "2577e728ed411f2dcdb375f0feafad6571c9a2ca7731cc3c7a4ea46217680353"
)


PERSONA_RULE_LOCK = (
    PROTOCOL
    / "C1_03C_PERSONA_REPRESENTATION_RULE_LOCK_V001.txt"
)

EXPECTED_PERSONA_RULE_SHA = (
    "8284ae0665a8b548eaadbd005c546f1231188854277920eba439f8b8e9f42fa5"
)


# ============================================================
# SPLIT RULE
# ============================================================

TARGET_SPEAKER_SIDE = "B"
TARGET_PROFILE_ROLE = "your persona"

DEV_FRACTION = 0.10
SPLIT_SEED = 42

# Deterministic ranking salt.
# No dependence on Python/NumPy RNG implementation.
SPLIT_SALT = (
    "C1_04B_SOURCE_PERSONA_SPLIT"
    "|V001"
    "|SEED42"
    "|TARGET_B"
)


# ============================================================
# OUTPUTS
# ============================================================

LOCK_JSON = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.txt"
)

PROFILE_TSV = (
    AUDIT
    / "C1_04B_SOURCE_PROFILE_ASSIGNMENTS_V001.tsv"
)

DIALOGUE_TSV = (
    AUDIT
    / "C1_04B_SOURCE_DIALOGUE_ASSIGNMENTS_V001.tsv"
)

DECISION = (
    SUMMARY
    / "C1_04B_SOURCE_PERSONA_SPLIT_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    LOCK_JSON,
    LOCK_TXT,
    PROFILE_TSV,
    DIALOGUE_TSV,
    DECISION,
]


# ============================================================
# HELPERS
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def normalize_sentence(text: str) -> str:
    return " ".join(
        text.strip().lower().split()
    )


def canonical_profile_text(sentences):
    normalized = sorted(
        normalize_sentence(x)
        for x in sentences
        if x.strip()
    )

    return "\n".join(normalized)


def profile_hash(sentences) -> str:
    canonical = canonical_profile_text(
        sentences
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def deterministic_rank_digest(
    p_hash: str,
) -> str:

    material = (
        SPLIT_SALT
        + "|"
        + p_hash
    )

    return hashlib.sha256(
        material.encode("utf-8")
    ).hexdigest()


def parse_self_original(
    path: Path,
    official_split: str,
):
    """
    Parse PersonaChat *_self_original.txt.

    Locked semantics from C1.03A/B:
      field 0 -> Speaker A
      field 1 -> Speaker B
      'your persona' -> Speaker B persona

    One source dialogue is assigned exactly once,
    using Speaker B as the downstream target persona.
    """

    dialogues = []

    current = None
    previous_number = None

    def new_dialogue():
        return {
            "official_split":
                official_split,

            "dialogue_index":
                len(dialogues),

            "your_persona":
                [],

            "turns":
                [],
        }

    def flush():
        nonlocal current

        if current is None:
            return

        if (
            current["your_persona"]
            or
            current["turns"]
        ):
            dialogues.append(
                current
            )

        current = None


    with path.open(
        "r",
        encoding="utf-8",
        errors="strict",
    ) as f:

        for physical_line, raw in enumerate(
            f,
            start=1,
        ):

            line = raw.rstrip("\n")

            match = re.match(
                r"^(\d+)\s(.*)$",
                line,
            )

            if match is None:
                raise RuntimeError(
                    "Unparseable PersonaChat line "
                    f"{physical_line} in {path}"
                )


            number = int(
                match.group(1)
            )

            payload = (
                match.group(2)
            )


            if current is None:
                current = (
                    new_dialogue()
                )

            elif (
                number == 1
                and
                previous_number is not None
                and
                previous_number != 1
            ):
                flush()

                current = (
                    new_dialogue()
                )


            previous_number = number

            lower = payload.lower()


            if lower.startswith(
                "your persona:"
            ):
                text = (
                    payload
                    .split(
                        ":",
                        1,
                    )[1]
                    .strip()
                )

                if not text:
                    raise RuntimeError(
                        "Empty your-persona "
                        f"statement at line "
                        f"{physical_line}"
                    )

                current[
                    "your_persona"
                ].append(
                    text
                )

                continue


            if lower.startswith(
                "partner's persona:"
            ):
                raise RuntimeError(
                    "Unexpected partner persona "
                    f"in self_original file "
                    f"at line {physical_line}"
                )


            if "\t" not in payload:
                raise RuntimeError(
                    "Unexpected non-persona "
                    "non-dialogue line "
                    f"{physical_line}"
                )


            fields = payload.split(
                "\t"
            )


            if len(fields) < 2:
                raise RuntimeError(
                    "Dialogue line contains "
                    "fewer than two fields "
                    f"at line {physical_line}"
                )


            speaker_a = (
                fields[0].strip()
            )

            speaker_b = (
                fields[1].strip()
            )


            if not speaker_a:
                raise RuntimeError(
                    "Empty Speaker-A field "
                    f"at line {physical_line}"
                )


            if not speaker_b:
                raise RuntimeError(
                    "Empty Speaker-B field "
                    f"at line {physical_line}"
                )


            current[
                "turns"
            ].append(
                {
                    "turn_index":
                        len(
                            current[
                                "turns"
                            ]
                        ),

                    "speaker_A":
                        speaker_a,

                    "speaker_B":
                        speaker_b,
                }
            )


    flush()


    # --------------------------------------------------------
    # Dialogue-level structural validation
    # --------------------------------------------------------

    for dialogue in dialogues:

        if not dialogue[
            "your_persona"
        ]:
            raise RuntimeError(
                "Dialogue without your-persona "
                f"profile: "
                f"{official_split}/"
                f"{dialogue['dialogue_index']}"
            )


        if not dialogue[
            "turns"
        ]:
            raise RuntimeError(
                "Dialogue without turns: "
                f"{official_split}/"
                f"{dialogue['dialogue_index']}"
            )


        dialogue[
            "target_profile_hash"
        ] = profile_hash(
            dialogue[
                "your_persona"
            ]
        )


        dialogue[
            "profile_sentence_count"
        ] = len(
            dialogue[
                "your_persona"
            ]
        )


        dialogue[
            "turn_pair_count"
        ] = len(
            dialogue[
                "turns"
            ]
        )


    return dialogues


def verify_file(
    path: Path,
    expected_sha: str,
    label: str,
):
    if not path.exists():
        raise RuntimeError(
            f"Missing {label}: {path}"
        )

    actual = sha256(
        path
    )

    if actual != expected_sha:
        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected_sha}\n"
            f"actual={actual}"
        )

    return actual


# ============================================================
# MAIN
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
            "Refusing to overwrite an existing "
            "C1.04B V001 final artifact:\n"
            + "\n".join(existing)
        )


    # --------------------------------------------------------
    # Verify upstream locked authorities
    # --------------------------------------------------------

    checkpoint_lock_sha = (
        verify_file(
            CHECKPOINT_LOCK,
            EXPECTED_CHECKPOINT_LOCK_SHA,
            "C1.04A checkpoint lock",
        )
    )

    checkpoint_decision_sha = (
        verify_file(
            CHECKPOINT_DECISION,
            EXPECTED_CHECKPOINT_DECISION_SHA,
            "C1.04A checkpoint decision",
        )
    )

    persona_rule_sha = (
        verify_file(
            PERSONA_RULE_LOCK,
            EXPECTED_PERSONA_RULE_SHA,
            "C1.03C persona rule lock",
        )
    )


    if "FINAL=PASS" not in (
        CHECKPOINT_DECISION.read_text(
            encoding="utf-8",
            errors="strict",
        )
    ):
        raise RuntimeError(
            "C1.04A checkpoint decision "
            "is not FINAL=PASS"
        )


    # --------------------------------------------------------
    # Verify exact canonical source files
    # --------------------------------------------------------

    train_sha = verify_file(
        TRAIN_FILE,
        EXPECTED_TRAIN_SHA,
        "train_self_original.txt",
    )

    valid_sha = verify_file(
        VALID_FILE,
        EXPECTED_VALID_SHA,
        "valid_self_original.txt",
    )


    # --------------------------------------------------------
    # Parse canonical source files
    # --------------------------------------------------------

    train_dialogues = (
        parse_self_original(
            TRAIN_FILE,
            "official_train",
        )
    )

    valid_dialogues = (
        parse_self_original(
            VALID_FILE,
            "official_valid",
        )
    )


    # Expected structural counts already independently
    # established in C1.01.
    if len(train_dialogues) != 8939:
        raise RuntimeError(
            "Unexpected official train "
            f"dialogue count: "
            f"{len(train_dialogues)}"
        )


    if len(valid_dialogues) != 1000:
        raise RuntimeError(
            "Unexpected official valid "
            f"dialogue count: "
            f"{len(valid_dialogues)}"
        )


    train_turn_pairs = sum(
        d["turn_pair_count"]
        for d in train_dialogues
    )

    valid_turn_pairs = sum(
        d["turn_pair_count"]
        for d in valid_dialogues
    )


    if train_turn_pairs != 65719:
        raise RuntimeError(
            "Unexpected train turn-pair count: "
            f"{train_turn_pairs}"
        )


    if valid_turn_pairs != 7801:
        raise RuntimeError(
            "Unexpected valid turn-pair count: "
            f"{valid_turn_pairs}"
        )


    # --------------------------------------------------------
    # Build profile statistics
    # --------------------------------------------------------

    train_profile_dialogues = Counter()
    train_profile_turns = Counter()

    valid_profile_dialogues = Counter()
    valid_profile_turns = Counter()

    train_profile_sentence_counts = (
        defaultdict(set)
    )

    valid_profile_sentence_counts = (
        defaultdict(set)
    )


    for d in train_dialogues:

        p = d[
            "target_profile_hash"
        ]

        train_profile_dialogues[
            p
        ] += 1

        train_profile_turns[
            p
        ] += d[
            "turn_pair_count"
        ]

        train_profile_sentence_counts[
            p
        ].add(
            d[
                "profile_sentence_count"
            ]
        )


    for d in valid_dialogues:

        p = d[
            "target_profile_hash"
        ]

        valid_profile_dialogues[
            p
        ] += 1

        valid_profile_turns[
            p
        ] += d[
            "turn_pair_count"
        ]

        valid_profile_sentence_counts[
            p
        ].add(
            d[
                "profile_sentence_count"
            ]
        )


    train_profiles = set(
        train_profile_dialogues
    )

    valid_profiles = set(
        valid_profile_dialogues
    )


    # C1.03B/C established:
    # train B = 4334
    # valid B = 409
    # overlap = 0
    if len(train_profiles) != 4334:
        raise RuntimeError(
            "Unexpected official-train "
            "target-profile count: "
            f"{len(train_profiles)}"
        )


    if len(valid_profiles) != 409:
        raise RuntimeError(
            "Unexpected official-valid "
            "target-profile count: "
            f"{len(valid_profiles)}"
        )


    train_valid_overlap = (
        train_profiles
        &
        valid_profiles
    )


    if train_valid_overlap:
        raise RuntimeError(
            "Official train/valid target "
            "persona overlap detected: "
            f"{len(train_valid_overlap)}"
        )


    # Same profile hash must always have the same
    # number of canonical profile sentences.
    if any(
        len(values) != 1
        for values
        in train_profile_sentence_counts.values()
    ):
        raise RuntimeError(
            "Inconsistent sentence count for "
            "a repeated official-train profile"
        )


    if any(
        len(values) != 1
        for values
        in valid_profile_sentence_counts.values()
    ):
        raise RuntimeError(
            "Inconsistent sentence count for "
            "a repeated official-valid profile"
        )


    # --------------------------------------------------------
    # Deterministic SOURCE_TRAIN / SOURCE_DEV ranking
    # --------------------------------------------------------

    ranked_train_profiles = sorted(
        train_profiles,
        key=lambda p: (
            deterministic_rank_digest(
                p
            ),
            p,
        ),
    )


    n_total_train_profiles = len(
        ranked_train_profiles
    )


    # floor(10%): 433 profiles for N=4334.
    n_dev_profiles = int(
        math.floor(
            n_total_train_profiles
            * DEV_FRACTION
        )
    )


    if n_dev_profiles != 433:
        raise RuntimeError(
            "Unexpected deterministic "
            f"dev profile count: "
            f"{n_dev_profiles}"
        )


    dev_profiles = set(
        ranked_train_profiles[
            :n_dev_profiles
        ]
    )


    source_train_profiles = (
        train_profiles
        -
        dev_profiles
    )


    source_test_profiles = set(
        valid_profiles
    )


    # --------------------------------------------------------
    # Pairwise target-persona isolation
    # --------------------------------------------------------

    if (
        source_train_profiles
        &
        dev_profiles
    ):
        raise RuntimeError(
            "SOURCE_TRAIN/SOURCE_DEV "
            "persona overlap"
        )


    if (
        source_train_profiles
        &
        source_test_profiles
    ):
        raise RuntimeError(
            "SOURCE_TRAIN/SOURCE_TEST "
            "persona overlap"
        )


    if (
        dev_profiles
        &
        source_test_profiles
    ):
        raise RuntimeError(
            "SOURCE_DEV/SOURCE_TEST "
            "persona overlap"
        )


    if (
        len(
            source_train_profiles
            |
            dev_profiles
        )
        != 4334
    ):
        raise RuntimeError(
            "SOURCE_TRAIN + SOURCE_DEV "
            "do not cover official train personas"
        )


    # --------------------------------------------------------
    # Assign every dialogue ONCE using Speaker-B persona
    # --------------------------------------------------------

    dialogue_rows = []

    split_dialogue_counts = Counter()
    split_turn_counts = Counter()


    for d in train_dialogues:

        p = d[
            "target_profile_hash"
        ]


        if p in dev_profiles:
            source_split = (
                "SOURCE_DEV"
            )

        elif p in source_train_profiles:
            source_split = (
                "SOURCE_TRAIN"
            )

        else:
            raise RuntimeError(
                "Official-train dialogue "
                "has no source split"
            )


        split_dialogue_counts[
            source_split
        ] += 1

        split_turn_counts[
            source_split
        ] += d[
            "turn_pair_count"
        ]


        dialogue_rows.append(
            {
                "source_split":
                    source_split,

                "official_split":
                    "official_train",

                "dialogue_index":
                    d[
                        "dialogue_index"
                    ],

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "target_profile_hash":
                    p,

                "profile_sentence_count":
                    d[
                        "profile_sentence_count"
                    ],

                "turn_pair_count":
                    d[
                        "turn_pair_count"
                    ],
            }
        )


    for d in valid_dialogues:

        p = d[
            "target_profile_hash"
        ]


        if p not in source_test_profiles:
            raise RuntimeError(
                "Official-valid profile not "
                "assigned to SOURCE_TEST"
            )


        source_split = (
            "SOURCE_TEST"
        )


        split_dialogue_counts[
            source_split
        ] += 1

        split_turn_counts[
            source_split
        ] += d[
            "turn_pair_count"
        ]


        dialogue_rows.append(
            {
                "source_split":
                    source_split,

                "official_split":
                    "official_valid",

                "dialogue_index":
                    d[
                        "dialogue_index"
                    ],

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "target_profile_hash":
                    p,

                "profile_sentence_count":
                    d[
                        "profile_sentence_count"
                    ],

                "turn_pair_count":
                    d[
                        "turn_pair_count"
                    ],
            }
        )


    if len(dialogue_rows) != 9939:
        raise RuntimeError(
            "Unexpected total dialogue "
            f"assignment count: "
            f"{len(dialogue_rows)}"
        )


    # --------------------------------------------------------
    # Ensure each dialogue ID occurs exactly once
    # within its official source file.
    # --------------------------------------------------------

    dialogue_keys = [
        (
            row[
                "official_split"
            ],
            row[
                "dialogue_index"
            ],
        )
        for row in dialogue_rows
    ]


    if (
        len(dialogue_keys)
        !=
        len(set(dialogue_keys))
    ):
        raise RuntimeError(
            "A source dialogue was assigned "
            "more than once"
        )


    # --------------------------------------------------------
    # Profile rows
    # --------------------------------------------------------

    profile_rows = []


    train_rank_position = {
        p: rank
        for rank, p
        in enumerate(
            ranked_train_profiles
        )
    }


    for p in sorted(
        source_train_profiles
    ):

        profile_rows.append(
            {
                "source_split":
                    "SOURCE_TRAIN",

                "official_split":
                    "official_train",

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "profile_hash":
                    p,

                "ranking_digest":
                    deterministic_rank_digest(
                        p
                    ),

                "ranking_position":
                    train_rank_position[
                        p
                    ],

                "dialogue_count":
                    train_profile_dialogues[
                        p
                    ],

                "turn_pair_count":
                    train_profile_turns[
                        p
                    ],

                "profile_sentence_count":
                    next(
                        iter(
                            train_profile_sentence_counts[
                                p
                            ]
                        )
                    ),
            }
        )


    for p in sorted(
        dev_profiles
    ):

        profile_rows.append(
            {
                "source_split":
                    "SOURCE_DEV",

                "official_split":
                    "official_train",

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "profile_hash":
                    p,

                "ranking_digest":
                    deterministic_rank_digest(
                        p
                    ),

                "ranking_position":
                    train_rank_position[
                        p
                    ],

                "dialogue_count":
                    train_profile_dialogues[
                        p
                    ],

                "turn_pair_count":
                    train_profile_turns[
                        p
                    ],

                "profile_sentence_count":
                    next(
                        iter(
                            train_profile_sentence_counts[
                                p
                            ]
                        )
                    ),
            }
        )


    for p in sorted(
        source_test_profiles
    ):

        profile_rows.append(
            {
                "source_split":
                    "SOURCE_TEST",

                "official_split":
                    "official_valid",

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "profile_hash":
                    p,

                "ranking_digest":
                    "NA_OFFICIAL_VALID_TEST",

                "ranking_position":
                    -1,

                "dialogue_count":
                    valid_profile_dialogues[
                        p
                    ],

                "turn_pair_count":
                    valid_profile_turns[
                        p
                    ],

                "profile_sentence_count":
                    next(
                        iter(
                            valid_profile_sentence_counts[
                                p
                            ]
                        )
                    ),
            }
        )


    split_profile_counts = Counter(
        row[
            "source_split"
        ]
        for row in profile_rows
    )


    if split_profile_counts[
        "SOURCE_TRAIN"
    ] != 3901:
        raise RuntimeError(
            "Unexpected SOURCE_TRAIN "
            "profile count"
        )


    if split_profile_counts[
        "SOURCE_DEV"
    ] != 433:
        raise RuntimeError(
            "Unexpected SOURCE_DEV "
            "profile count"
        )


    if split_profile_counts[
        "SOURCE_TEST"
    ] != 409:
        raise RuntimeError(
            "Unexpected SOURCE_TEST "
            "profile count"
        )


    # --------------------------------------------------------
    # Build text artifacts in memory FIRST.
    # Nothing final is written until every check passes.
    # --------------------------------------------------------

    profile_columns = [
        "source_split",
        "official_split",
        "target_speaker_side",
        "target_profile_role",
        "profile_hash",
        "ranking_digest",
        "ranking_position",
        "dialogue_count",
        "turn_pair_count",
        "profile_sentence_count",
    ]


    profile_lines = [
        "\t".join(
            profile_columns
        )
    ]


    for row in sorted(
        profile_rows,
        key=lambda x: (
            x[
                "source_split"
            ],
            x[
                "profile_hash"
            ],
        ),
    ):

        profile_lines.append(
            "\t".join(
                str(
                    row[
                        column
                    ]
                )
                for column
                in profile_columns
            )
        )


    dialogue_columns = [
        "source_split",
        "official_split",
        "dialogue_index",
        "target_speaker_side",
        "target_profile_role",
        "target_profile_hash",
        "profile_sentence_count",
        "turn_pair_count",
    ]


    dialogue_lines = [
        "\t".join(
            dialogue_columns
        )
    ]


    for row in sorted(
        dialogue_rows,
        key=lambda x: (
            x[
                "source_split"
            ],
            x[
                "official_split"
            ],
            x[
                "dialogue_index"
            ],
        ),
    ):

        dialogue_lines.append(
            "\t".join(
                str(
                    row[
                        column
                    ]
                )
                for column
                in dialogue_columns
            )
        )


    # --------------------------------------------------------
    # Final lock content
    # --------------------------------------------------------

    result = {
        "status":
            "PASS",

        "lock_version":
            "C1.04B_V001",

        "generated_at":
            datetime.datetime.now(
                datetime.timezone.utc
            )
            .astimezone()
            .isoformat(),

        "upstream_authorities": {
            "checkpoint_lock": {
                "path":
                    str(
                        CHECKPOINT_LOCK
                    ),

                "sha256":
                    checkpoint_lock_sha,
            },

            "checkpoint_decision": {
                "path":
                    str(
                        CHECKPOINT_DECISION
                    ),

                "sha256":
                    checkpoint_decision_sha,
            },

            "persona_representation_rule": {
                "path":
                    str(
                        PERSONA_RULE_LOCK
                    ),

                "sha256":
                    persona_rule_sha,
            },
        },

        "source_files": {
            "official_train": {
                "path":
                    str(
                        TRAIN_FILE
                    ),

                "sha256":
                    train_sha,

                "dialogues":
                    8939,

                "turn_pairs":
                    65719,

                "unique_target_profiles":
                    4334,
            },

            "official_valid": {
                "path":
                    str(
                        VALID_FILE
                    ),

                "sha256":
                    valid_sha,

                "dialogues":
                    1000,

                "turn_pairs":
                    7801,

                "unique_target_profiles":
                    409,
            },
        },

        "target_definition": {
            "speaker_side":
                TARGET_SPEAKER_SIDE,

            "persona_role":
                TARGET_PROFILE_ROLE,

            "field_mapping":
                (
                    "Speaker B = tab field 1 "
                    "= your persona"
                ),

            "reason":
                (
                    "Preserve canonical self_original "
                    "target semantics and assign each "
                    "dialogue exactly once."
                ),
        },

        "split_algorithm": {
            "SOURCE_TRAIN_SOURCE_DEV_base":
                "official train_self_original",

            "SOURCE_TEST_base":
                "official valid_self_original",

            "dev_fraction":
                DEV_FRACTION,

            "split_seed":
                SPLIT_SEED,

            "ranking_algorithm":
                (
                    "SHA256("
                    "SPLIT_SALT + '|' + "
                    "profile_hash)"
                ),

            "split_salt":
                SPLIT_SALT,

            "dev_selection":
                (
                    "first floor(0.10*N) "
                    "profiles after deterministic "
                    "digest ranking"
                ),

            "grouping_unit":
                "canonical target profile hash",

            "dialogue_assignment":
                (
                    "all dialogues belonging to a "
                    "target profile inherit that "
                    "profile's source split"
                ),
        },

        "splits": {
            "SOURCE_TRAIN": {
                "profiles":
                    split_profile_counts[
                        "SOURCE_TRAIN"
                    ],

                "dialogues":
                    split_dialogue_counts[
                        "SOURCE_TRAIN"
                    ],

                "turn_pairs":
                    split_turn_counts[
                        "SOURCE_TRAIN"
                    ],
            },

            "SOURCE_DEV": {
                "profiles":
                    split_profile_counts[
                        "SOURCE_DEV"
                    ],

                "dialogues":
                    split_dialogue_counts[
                        "SOURCE_DEV"
                    ],

                "turn_pairs":
                    split_turn_counts[
                        "SOURCE_DEV"
                    ],
            },

            "SOURCE_TEST": {
                "profiles":
                    split_profile_counts[
                        "SOURCE_TEST"
                    ],

                "dialogues":
                    split_dialogue_counts[
                        "SOURCE_TEST"
                    ],

                "turn_pairs":
                    split_turn_counts[
                        "SOURCE_TEST"
                    ],
            },
        },

        "isolation_checks": {
            "train_dev_target_profile_overlap":
                0,

            "train_test_target_profile_overlap":
                0,

            "dev_test_target_profile_overlap":
                0,

            "official_train_valid_target_profile_overlap":
                0,

            "dialogue_assigned_more_than_once":
                False,
        },

        "interpretation": {
            "SOURCE_TEST_meaning":
                (
                    "Held out from downstream "
                    "generator training, early "
                    "stopping, model selection, "
                    "threshold selection and prompt "
                    "selection."
                ),

            "important_limitation":
                (
                    "The frozen Adv-v2 representation "
                    "model historically used its own "
                    "speaker-block split drawn from both "
                    "PersonaChat official train and valid "
                    "files. Therefore SOURCE_TEST is "
                    "generator-level held-out data, not "
                    "claimed to be unseen during prior "
                    "Adv-v2 representation learning."
                ),

            "test_profile_text_usage":
                (
                    "Explicit SOURCE_TEST persona profile "
                    "text may be encoded at inference as "
                    "the conditioning persona. Test "
                    "responses must not be used for "
                    "training or selection."
                ),
        },

        "safety": {
            "training_performed":
                False,

            "embeddings_generated":
                False,

            "persona_bank_constructed":
                False,

            "DailyDialog_downloaded":
                False,

            "test_responses_used_for_selection":
                False,
        },
    }


    # --------------------------------------------------------
    # Write assignments first.
    # --------------------------------------------------------

    PROFILE_TSV.write_text(
        "\n".join(
            profile_lines
        )
        + "\n",
        encoding="utf-8",
    )


    DIALOGUE_TSV.write_text(
        "\n".join(
            dialogue_lines
        )
        + "\n",
        encoding="utf-8",
    )


    result[
        "assignment_artifacts"
    ] = {
        "profile_assignments": {
            "path":
                str(
                    PROFILE_TSV
                ),

            "sha256":
                sha256(
                    PROFILE_TSV
                ),
        },

        "dialogue_assignments": {
            "path":
                str(
                    DIALOGUE_TSV
                ),

            "sha256":
                sha256(
                    DIALOGUE_TSV
                ),
        },
    }


    # --------------------------------------------------------
    # Machine-readable lock
    # --------------------------------------------------------

    LOCK_JSON.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Human-readable lock
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C1.04B SOURCE PERSONA SPLIT LOCK"
    )

    lines.append(
        "VERSION=V001"
    )

    lines.append("=" * 96)

    lines.append(
        "FINAL_STATUS=LOCKED_PASS"
    )

    lines.append("")


    lines.append(
        "TARGET SPEAKER"
    )

    lines.append("-" * 96)

    lines.append(
        "target_side=B"
    )

    lines.append(
        "target_profile=your persona"
    )

    lines.append(
        "target_response=tab field 1"
    )

    lines.append(
        "Each dialogue is assigned exactly once."
    )

    lines.append("")


    lines.append(
        "SOURCE SPLIT"
    )

    lines.append("-" * 96)


    for name in [
        "SOURCE_TRAIN",
        "SOURCE_DEV",
        "SOURCE_TEST",
    ]:

        values = result[
            "splits"
        ][name]

        lines.append(
            f"{name}_profiles="
            f"{values['profiles']}"
        )

        lines.append(
            f"{name}_dialogues="
            f"{values['dialogues']}"
        )

        lines.append(
            f"{name}_turn_pairs="
            f"{values['turn_pairs']}"
        )


    lines.append("")

    lines.append(
        "SPLIT ALGORITHM"
    )

    lines.append("-" * 96)

    lines.append(
        "SOURCE_TRAIN/SOURCE_DEV originate "
        "from train_self_original.txt."
    )

    lines.append(
        "SOURCE_TEST is the complete "
        "valid_self_original.txt target-persona set."
    )

    lines.append(
        "SOURCE_DEV uses 10% of official-train "
        "target-persona profiles."
    )

    lines.append(
        f"split_seed={SPLIT_SEED}"
    )

    lines.append(
        f"split_salt={SPLIT_SALT}"
    )

    lines.append(
        "ranking=SHA256(split_salt | profile_hash)"
    )

    lines.append(
        "grouping_unit=target persona profile"
    )

    lines.append("")


    lines.append(
        "ISOLATION"
    )

    lines.append("-" * 96)

    lines.append(
        "SOURCE_TRAIN ∩ SOURCE_DEV target personas = 0"
    )

    lines.append(
        "SOURCE_TRAIN ∩ SOURCE_TEST target personas = 0"
    )

    lines.append(
        "SOURCE_DEV ∩ SOURCE_TEST target personas = 0"
    )

    lines.append(
        "No dialogue is assigned to more than one source split."
    )

    lines.append("")


    lines.append(
        "IMPORTANT INTERPRETATION"
    )

    lines.append("-" * 96)

    lines.append(
        "SOURCE_TEST is held out from downstream generator "
        "training and model selection."
    )

    lines.append("")

    lines.append(
        "SOURCE_TEST is NOT claimed to be unseen by the "
        "already-frozen Adv-v2 representation learner, "
        "because historical Adv-v2 preprocessing used its "
        "own pseudo-speaker split drawn from both original "
        "PersonaChat train and valid files."
    )

    lines.append("")

    lines.append(
        "SOURCE_TEST persona profile text may be supplied "
        "at inference as the requested persona condition. "
        "SOURCE_TEST responses may not be used for training, "
        "early stopping, threshold tuning, prompt selection, "
        "or model selection."
    )

    lines.append("")


    lines.append(
        "LOCKED RULES"
    )

    lines.append("-" * 96)

    rules = [
        (
            "1. Primary source generation examples target "
            "Speaker B / your-persona responses only."
        ),

        (
            "2. No target persona profile may cross "
            "SOURCE_TRAIN, SOURCE_DEV, or SOURCE_TEST."
        ),

        (
            "3. Every dialogue remains entirely within "
            "one source split."
        ),

        (
            "4. SOURCE_TEST must remain untouched for "
            "downstream model selection."
        ),

        (
            "5. SOURCE_TEST persona text is an inference "
            "condition, not a training target."
        ),

        (
            "6. Source split assignments may not be "
            "re-randomized after downstream results are seen."
        ),

        (
            "7. Future persona-bank generation must preserve "
            "these exact profile hashes and split labels."
        ),

        (
            "8. Persona vectors for model seed s must follow "
            "C1.03C and use the locked canonical FULL "
            "checkpoint seed s."
        ),
    ]


    for rule in rules:
        lines.append(
            rule
        )


    lines.append("")

    lines.append(
        "ASSIGNMENT ARTIFACTS"
    )

    lines.append("-" * 96)

    lines.append(
        f"profile_assignments={PROFILE_TSV}"
    )

    lines.append(
        "profile_assignments_sha256="
        + result[
            "assignment_artifacts"
        ][
            "profile_assignments"
        ][
            "sha256"
        ]
    )

    lines.append(
        f"dialogue_assignments={DIALOGUE_TSV}"
    )

    lines.append(
        "dialogue_assignments_sha256="
        + result[
            "assignment_artifacts"
        ][
            "dialogue_assignments"
        ][
            "sha256"
        ]
    )


    lines.append("")

    lines.append(
        "SAFETY"
    )

    lines.append("-" * 96)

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
        "DailyDialog_downloaded=False"
    )

    lines.append(
        "test_responses_used_for_selection=False"
    )


    LOCK_TXT.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # Final decision
    # --------------------------------------------------------

    decision = []

    decision.append(
        "C1.04B SOURCE PERSONA SPLIT DECISION V001"
    )

    decision.append("=" * 96)

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "Source target speaker is locked to "
        "Speaker B / your persona."
    )

    decision.append(
        "SOURCE_TRAIN, SOURCE_DEV and SOURCE_TEST "
        "are target-persona disjoint."
    )

    decision.append(
        "Every PersonaChat dialogue is assigned exactly once."
    )

    decision.append(
        "SOURCE_TEST is reserved from downstream "
        "generator training and model selection."
    )

    decision.append(
        "No persona embeddings have been generated."
    )

    decision.append(
        "No DailyDialog data has been acquired."
    )

    decision.append("")

    decision.append(
        "NEXT=C1.05_DAILYDIALOG_ACQUISITION_AND_PROVENANCE"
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

    for split_name in [
        "SOURCE_TRAIN",
        "SOURCE_DEV",
        "SOURCE_TEST",
    ]:

        x = result[
            "splits"
        ][
            split_name
        ]

        print(
            f"{split_name}: "
            f"profiles={x['profiles']} "
            f"dialogues={x['dialogues']} "
            f"turn_pairs={x['turn_pairs']}"
        )


    print("")

    print(
        "profile_assignment_sha256="
        + sha256(
            PROFILE_TSV
        )
    )

    print(
        "dialogue_assignment_sha256="
        + sha256(
            DIALOGUE_TSV
        )
    )

    print(
        "lock_txt_sha256="
        + sha256(
            LOCK_TXT
        )
    )

    print(
        "lock_json_sha256="
        + sha256(
            LOCK_JSON
        )
    )

    print(
        "decision_sha256="
        + sha256(
            DECISION
        )
    )


# ============================================================
# FAIL-CLOSED WRAPPER
# ============================================================

try:
    main()

except Exception as exc:

    print(
        "C1.04B FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    # Do not manufacture a PASS artifact.
    sys.exit(2)
