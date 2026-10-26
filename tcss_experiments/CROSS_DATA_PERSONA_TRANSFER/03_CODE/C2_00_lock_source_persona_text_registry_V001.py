#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import io
import json
import os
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
# Canonical PersonaChat source files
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


# ============================================================
# Upstream locked authorities
# ============================================================

PERSONA_RULE_LOCK = (
    PROTOCOL
    / "C1_03C_PERSONA_REPRESENTATION_RULE_LOCK_V001.txt"
)

EXPECTED_PERSONA_RULE_SHA = (
    "8284ae0665a8b548eaadbd005c546f1231188854277920eba439f8b8e9f42fa5"
)


CHECKPOINT_LOCK = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.txt"
)

EXPECTED_CHECKPOINT_LOCK_SHA = (
    "abf59c0966990eb7aa8a458c4a59b461f86e80e59bbe16e319ee5f9da4bc3bdf"
)


SOURCE_SPLIT_LOCK = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.txt"
)

EXPECTED_SOURCE_SPLIT_LOCK_SHA = (
    "1424ede4b1d07b5283f0bb4b0de8c1d540e6c900afa872b5854b1c4581406ecd"
)


PROFILE_ASSIGNMENTS = (
    AUDIT
    / "C1_04B_SOURCE_PROFILE_ASSIGNMENTS_V001.tsv"
)

EXPECTED_PROFILE_ASSIGNMENTS_SHA = (
    "ffbb0026e9bbd71d6a0d5347a19a2d933f4f321c6bff4d32825fd04d6e85a14a"
)


C1_FINAL_DECISION = (
    SUMMARY
    / "C1_05B_DAILYDIALOG_FINAL_SPLIT_DECISION_V002.txt"
)

EXPECTED_C1_FINAL_DECISION_SHA = (
    "57f77d98dcb3a18e05163baaf6d2476607b06bfc7fce09176a61e169f5fd123f"
)


# ============================================================
# Expected source persona topology
# ============================================================

EXPECTED_SPLIT_COUNTS = {
    "SOURCE_TRAIN": 3901,
    "SOURCE_DEV": 433,
    "SOURCE_TEST": 409,
}

EXPECTED_TOTAL_PROFILES = 4743


# ============================================================
# Outputs
# ============================================================

REGISTRY_JSONL = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_V001.jsonl"
)

REGISTRY_TSV = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_V001.tsv"
)

AUDIT_JSON = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    REGISTRY_JSONL,
    REGISTRY_TSV,
    AUDIT_JSON,
    AUDIT_TXT,
    LOCK_JSON,
    LOCK_TXT,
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

    atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )


def normalize_sentence(text):

    return " ".join(
        text.strip().lower().split()
    )


def canonical_normalized_profile(
    sentences,
):

    return "\n".join(
        sorted(
            normalize_sentence(
                sentence
            )
            for sentence
            in sentences
            if sentence.strip()
        )
    )


def profile_hash(
    sentences,
):

    return sha256_text(
        canonical_normalized_profile(
            sentences
        )
    )


def canonical_raw_profile(
    sentences,
):
    """
    Order-invariant representation of exact raw profile
    sentences. Sentence case/punctuation is preserved.
    """

    return tuple(
        sorted(
            sentence.strip()
            for sentence
            in sentences
        )
    )


def parse_personachat_profiles(
    path,
    official_split,
):
    """
    Parse only `your persona:` profiles.

    C1.03A/B + C1.04B already locked:
      Speaker B = field 1 = `your persona`.

    No dialogue text is used to construct persona vectors.
    """

    dialogues = []

    current_profile = None
    previous_number = None


    def flush():

        nonlocal current_profile

        if current_profile is None:
            return


        if not current_profile:

            raise RuntimeError(
                f"Dialogue with empty `your persona` "
                f"profile in {official_split}"
            )


        dialogues.append(
            tuple(
                current_profile
            )
        )

        current_profile = None


    with path.open(
        "r",
        encoding="utf-8",
        errors="strict",
    ) as f:

        for physical_line, raw in enumerate(
            f,
            start=1,
        ):

            line = raw.rstrip(
                "\n"
            )


            match = re.match(
                r"^(\d+)\s(.*)$",
                line,
            )


            if match is None:

                raise RuntimeError(
                    f"Unparseable PersonaChat line "
                    f"{physical_line}: {path}"
                )


            number = int(
                match.group(1)
            )

            payload = (
                match.group(2)
            )


            if current_profile is None:

                current_profile = []


            elif (
                number == 1
                and
                previous_number is not None
                and
                previous_number != 1
            ):

                flush()

                current_profile = []


            previous_number = number


            lower = payload.lower()


            if lower.startswith(
                "your persona:"
            ):

                sentence = (
                    payload
                    .split(
                        ":",
                        1,
                    )[1]
                    .strip()
                )


                if not sentence:

                    raise RuntimeError(
                        "Empty persona sentence "
                        f"at physical line "
                        f"{physical_line}"
                    )


                current_profile.append(
                    sentence
                )


                continue


            # Dialogue line or any other non-persona material
            # is deliberately ignored here.


    flush()


    return dialogues


def read_profile_assignments():

    rows = []


    with PROFILE_ASSIGNMENTS.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t",
        )


        expected = {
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
        }


        if set(
            reader.fieldnames
            or []
        ) != expected:

            raise RuntimeError(
                "Unexpected C1.04B profile "
                "assignment schema.\n"
                f"observed={reader.fieldnames}"
            )


        for row in reader:

            rows.append(
                row
            )


    return rows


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
            "C2.00 V001 artifact(s):\n"
            + "\n".join(
                existing
            )
        )


    # --------------------------------------------------------
    # 2. Verify all upstream authorities
    # --------------------------------------------------------

    persona_rule_sha = verify_file(
        PERSONA_RULE_LOCK,
        EXPECTED_PERSONA_RULE_SHA,
        "C1.03C persona representation lock",
    )


    checkpoint_lock_sha = verify_file(
        CHECKPOINT_LOCK,
        EXPECTED_CHECKPOINT_LOCK_SHA,
        "C1.04A checkpoint lock",
    )


    source_split_lock_sha = verify_file(
        SOURCE_SPLIT_LOCK,
        EXPECTED_SOURCE_SPLIT_LOCK_SHA,
        "C1.04B source split lock",
    )


    profile_assignment_sha = verify_file(
        PROFILE_ASSIGNMENTS,
        EXPECTED_PROFILE_ASSIGNMENTS_SHA,
        "C1.04B profile assignments",
    )


    c1_final_decision_sha = verify_file(
        C1_FINAL_DECISION,
        EXPECTED_C1_FINAL_DECISION_SHA,
        "C1 final decision",
    )


    if (
        "C1_STATUS=CLOSED_PASS"
        not in
        C1_FINAL_DECISION.read_text(
            encoding="utf-8",
            errors="strict",
        )
    ):

        raise RuntimeError(
            "C1 is not CLOSED_PASS"
        )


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
    # 3. Read locked C1.04B profile assignments
    # --------------------------------------------------------

    assignment_rows = (
        read_profile_assignments()
    )


    if len(
        assignment_rows
    ) != EXPECTED_TOTAL_PROFILES:

        raise RuntimeError(
            "Expected exactly 4743 locked "
            f"source profiles; observed "
            f"{len(assignment_rows)}"
        )


    assignment_counts = Counter(
        row[
            "source_split"
        ]
        for row in assignment_rows
    )


    if dict(
        assignment_counts
    ) != EXPECTED_SPLIT_COUNTS:

        raise RuntimeError(
            "Locked source split counts changed.\n"
            f"expected={EXPECTED_SPLIT_COUNTS}\n"
            f"observed={dict(assignment_counts)}"
        )


    assignment_by_hash = {}


    for row in assignment_rows:

        p_hash = row[
            "profile_hash"
        ]


        if p_hash in assignment_by_hash:

            raise RuntimeError(
                "Duplicate profile hash in "
                f"C1.04B assignments: {p_hash}"
            )


        if row[
            "target_speaker_side"
        ] != "B":

            raise RuntimeError(
                "Unexpected target speaker "
                f"for {p_hash}"
            )


        if row[
            "target_profile_role"
        ] != "your_persona":

            raise RuntimeError(
                "Unexpected target persona role "
                f"for {p_hash}"
            )


        assignment_by_hash[
            p_hash
        ] = row


    # --------------------------------------------------------
    # 4. Parse exact source profile text
    # --------------------------------------------------------

    train_dialogue_profiles = (
        parse_personachat_profiles(
            TRAIN_FILE,
            "official_train",
        )
    )


    valid_dialogue_profiles = (
        parse_personachat_profiles(
            VALID_FILE,
            "official_valid",
        )
    )


    if len(
        train_dialogue_profiles
    ) != 8939:

        raise RuntimeError(
            "Unexpected official-train "
            f"dialogue count: "
            f"{len(train_dialogue_profiles)}"
        )


    if len(
        valid_dialogue_profiles
    ) != 1000:

        raise RuntimeError(
            "Unexpected official-valid "
            f"dialogue count: "
            f"{len(valid_dialogue_profiles)}"
        )


    # --------------------------------------------------------
    # 5. Map each normalized profile hash to every exact
    # raw sentence set observed in source.
    # --------------------------------------------------------

    raw_variants_by_hash = defaultdict(
        set
    )

    occurrences_by_hash = Counter()

    official_split_by_hash = defaultdict(
        set
    )


    for official_split, profiles in [
        (
            "official_train",
            train_dialogue_profiles,
        ),
        (
            "official_valid",
            valid_dialogue_profiles,
        ),
    ]:

        for sentences in profiles:

            p_hash = profile_hash(
                sentences
            )


            raw_variant = (
                canonical_raw_profile(
                    sentences
                )
            )


            raw_variants_by_hash[
                p_hash
            ].add(
                raw_variant
            )


            occurrences_by_hash[
                p_hash
            ] += 1


            official_split_by_hash[
                p_hash
            ].add(
                official_split
            )


    # --------------------------------------------------------
    # 6. Audit every locked target persona
    # --------------------------------------------------------

    missing_hashes = []

    split_mismatches = []

    sentence_count_mismatches = []

    ambiguous_raw_profiles = []

    cross_official_split_profiles = []

    registry_rows = []


    for p_hash in sorted(
        assignment_by_hash
    ):

        assignment = (
            assignment_by_hash[
                p_hash
            ]
        )


        if p_hash not in raw_variants_by_hash:

            missing_hashes.append(
                p_hash
            )

            continue


        variants = (
            raw_variants_by_hash[
                p_hash
            ]
        )


        if len(
            variants
        ) != 1:

            ambiguous_raw_profiles.append(
                {
                    "profile_hash":
                        p_hash,

                    "raw_variant_count":
                        len(
                            variants
                        ),

                    "variants":
                        [
                            list(
                                value
                            )
                            for value
                            in sorted(
                                variants
                            )
                        ],
                }
            )

            continue


        observed_official_splits = (
            official_split_by_hash[
                p_hash
            ]
        )


        if len(
            observed_official_splits
        ) != 1:

            cross_official_split_profiles.append(
                {
                    "profile_hash":
                        p_hash,

                    "official_splits":
                        sorted(
                            observed_official_splits
                        ),
                }
            )

            continue


        observed_official_split = next(
            iter(
                observed_official_splits
            )
        )


        if (
            observed_official_split
            !=
            assignment[
                "official_split"
            ]
        ):

            split_mismatches.append(
                {
                    "profile_hash":
                        p_hash,

                    "assignment":
                        assignment[
                            "official_split"
                        ],

                    "observed":
                        observed_official_split,
                }
            )

            continue


        exact_sentences = list(
            next(
                iter(
                    variants
                )
            )
        )


        expected_sentence_count = int(
            assignment[
                "profile_sentence_count"
            ]
        )


        if (
            len(
                exact_sentences
            )
            !=
            expected_sentence_count
        ):

            sentence_count_mismatches.append(
                {
                    "profile_hash":
                        p_hash,

                    "expected":
                        expected_sentence_count,

                    "observed":
                        len(
                            exact_sentences
                        ),
                }
            )

            continue


        sentence_hashes = [
            sha256_text(
                sentence
            )
            for sentence
            in exact_sentences
        ]


        raw_profile_serialization = (
            "\n".join(
                exact_sentences
            )
        )


        registry_rows.append(
            {
                "profile_hash":
                    p_hash,

                "source_split":
                    assignment[
                        "source_split"
                    ],

                "official_split":
                    observed_official_split,

                "target_speaker_side":
                    "B",

                "target_profile_role":
                    "your_persona",

                "profile_sentence_count":
                    len(
                        exact_sentences
                    ),

                "dialogue_count":
                    int(
                        assignment[
                            "dialogue_count"
                        ]
                    ),

                "turn_pair_count":
                    int(
                        assignment[
                            "turn_pair_count"
                        ]
                    ),

                "raw_profile_sha256":
                    sha256_text(
                        raw_profile_serialization
                    ),

                "sentences":
                    exact_sentences,

                "sentence_sha256":
                    sentence_hashes,
            }
        )


    # --------------------------------------------------------
    # 7. Fail closed on any ambiguity
    # --------------------------------------------------------

    if missing_hashes:

        raise RuntimeError(
            "Locked profiles missing from "
            "canonical source files.\n"
            f"count={len(missing_hashes)}\n"
            f"first={missing_hashes[:10]}"
        )


    if ambiguous_raw_profiles:

        raise RuntimeError(
            "At least one normalized profile hash "
            "maps to multiple exact raw profile "
            "sentence sets. No embedding rule will "
            "be guessed.\n"
            f"count={len(ambiguous_raw_profiles)}\n"
            f"first="
            f"{ambiguous_raw_profiles[:3]}"
        )


    if cross_official_split_profiles:

        raise RuntimeError(
            "A locked profile appears in multiple "
            "official source splits.\n"
            f"{cross_official_split_profiles[:10]}"
        )


    if split_mismatches:

        raise RuntimeError(
            "Official split mismatch between "
            "registry and C1.04B.\n"
            f"{split_mismatches[:10]}"
        )


    if sentence_count_mismatches:

        raise RuntimeError(
            "Profile sentence-count mismatch.\n"
            f"{sentence_count_mismatches[:10]}"
        )


    if len(
        registry_rows
    ) != EXPECTED_TOTAL_PROFILES:

        raise RuntimeError(
            "Final profile registry does not "
            "contain exactly 4743 profiles."
        )


    final_split_counts = Counter(
        row[
            "source_split"
        ]
        for row in registry_rows
    )


    if dict(
        final_split_counts
    ) != EXPECTED_SPLIT_COUNTS:

        raise RuntimeError(
            "Final registry split counts changed."
        )


    # --------------------------------------------------------
    # 8. Verify hash reconstruction exactly
    # --------------------------------------------------------

    reconstruction_failures = []


    for row in registry_rows:

        reconstructed = profile_hash(
            row[
                "sentences"
            ]
        )


        if (
            reconstructed
            !=
            row[
                "profile_hash"
            ]
        ):

            reconstruction_failures.append(
                row[
                    "profile_hash"
                ]
            )


    if reconstruction_failures:

        raise RuntimeError(
            "Profile hashes do not reconstruct "
            "from exact registered sentences."
        )


    # --------------------------------------------------------
    # 9. Global sentence statistics
    # --------------------------------------------------------

    total_profile_sentences = sum(
        row[
            "profile_sentence_count"
        ]
        for row in registry_rows
    )


    sentence_count_distribution = Counter(
        row[
            "profile_sentence_count"
        ]
        for row in registry_rows
    )


    split_sentence_counts = Counter()


    for row in registry_rows:

        split_sentence_counts[
            row[
                "source_split"
            ]
        ] += row[
            "profile_sentence_count"
        ]


    # --------------------------------------------------------
    # 10. Build JSONL registry in memory
    # --------------------------------------------------------

    jsonl_lines = []


    for row in sorted(
        registry_rows,
        key=lambda x: (
            x[
                "source_split"
            ],
            x[
                "profile_hash"
            ],
        ),
    ):

        jsonl_lines.append(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
            )
        )


    jsonl_text = (
        "\n".join(
            jsonl_lines
        )
        + "\n"
    )


    # --------------------------------------------------------
    # 11. Build TSV registry in memory
    # --------------------------------------------------------

    tsv_buffer = io.StringIO()


    tsv_columns = [
        "profile_hash",
        "source_split",
        "official_split",
        "target_speaker_side",
        "target_profile_role",
        "profile_sentence_count",
        "dialogue_count",
        "turn_pair_count",
        "raw_profile_sha256",
        "sentences_json",
        "sentence_sha256_json",
    ]


    writer = csv.DictWriter(
        tsv_buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=tsv_columns,
    )


    writer.writeheader()


    for row in sorted(
        registry_rows,
        key=lambda x: (
            x[
                "source_split"
            ],
            x[
                "profile_hash"
            ],
        ),
    ):

        writer.writerow(
            {
                "profile_hash":
                    row[
                        "profile_hash"
                    ],

                "source_split":
                    row[
                        "source_split"
                    ],

                "official_split":
                    row[
                        "official_split"
                    ],

                "target_speaker_side":
                    row[
                        "target_speaker_side"
                    ],

                "target_profile_role":
                    row[
                        "target_profile_role"
                    ],

                "profile_sentence_count":
                    row[
                        "profile_sentence_count"
                    ],

                "dialogue_count":
                    row[
                        "dialogue_count"
                    ],

                "turn_pair_count":
                    row[
                        "turn_pair_count"
                    ],

                "raw_profile_sha256":
                    row[
                        "raw_profile_sha256"
                    ],

                "sentences_json":
                    json.dumps(
                        row[
                            "sentences"
                        ],
                        ensure_ascii=False,
                    ),

                "sentence_sha256_json":
                    json.dumps(
                        row[
                            "sentence_sha256"
                        ],
                        ensure_ascii=False,
                    ),
            }
        )


    tsv_text = (
        tsv_buffer.getvalue()
    )


    # --------------------------------------------------------
    # 12. Write registry artifacts atomically
    # --------------------------------------------------------

    atomic_write_text(
        REGISTRY_JSONL,
        jsonl_text,
    )


    atomic_write_text(
        REGISTRY_TSV,
        tsv_text,
    )


    registry_jsonl_sha = (
        sha256_path(
            REGISTRY_JSONL
        )
    )


    registry_tsv_sha = (
        sha256_path(
            REGISTRY_TSV
        )
    )


    # --------------------------------------------------------
    # 13. Audit record
    # --------------------------------------------------------

    audit = {
        "status":
            "PASS",

        "version":
            "C2.00_V001",

        "source_authorities": {
            "train_self_original": {
                "path":
                    str(
                        TRAIN_FILE
                    ),

                "sha256":
                    train_sha,
            },

            "valid_self_original": {
                "path":
                    str(
                        VALID_FILE
                    ),

                "sha256":
                    valid_sha,
            },
        },

        "upstream_locks": {
            "persona_representation_rule": {
                "path":
                    str(
                        PERSONA_RULE_LOCK
                    ),

                "sha256":
                    persona_rule_sha,
            },

            "canonical_checkpoint_lock": {
                "path":
                    str(
                        CHECKPOINT_LOCK
                    ),

                "sha256":
                    checkpoint_lock_sha,
            },

            "source_persona_split_lock": {
                "path":
                    str(
                        SOURCE_SPLIT_LOCK
                    ),

                "sha256":
                    source_split_lock_sha,
            },

            "source_profile_assignments": {
                "path":
                    str(
                        PROFILE_ASSIGNMENTS
                    ),

                "sha256":
                    profile_assignment_sha,
            },

            "C1_final_decision": {
                "path":
                    str(
                        C1_FINAL_DECISION
                    ),

                "sha256":
                    c1_final_decision_sha,
            },
        },

        "registry": {
            "profiles":
                len(
                    registry_rows
                ),

            "split_profile_counts":
                dict(
                    sorted(
                        final_split_counts.items()
                    )
                ),

            "total_profile_sentences":
                total_profile_sentences,

            "split_sentence_counts":
                dict(
                    sorted(
                        split_sentence_counts.items()
                    )
                ),

            "profile_sentence_count_distribution":
                {
                    str(k):
                        v
                    for k, v
                    in sorted(
                        sentence_count_distribution.items()
                    )
                },

            "missing_locked_profiles":
                0,

            "ambiguous_raw_profile_hashes":
                0,

            "cross_official_split_profiles":
                0,

            "sentence_count_mismatches":
                0,

            "profile_hash_reconstruction_failures":
                0,
        },

        "text_contract": {
            "prefix_removed":
                "your persona:",

            "leading_trailing_whitespace_removed":
                True,

            "case_preserved_for_model_input":
                True,

            "punctuation_preserved_for_model_input":
                True,

            "profile_sentence_order_for_embedding":
                (
                    "lexicographic ordering of exact "
                    "raw sentences; mean aggregation is "
                    "order-invariant"
                ),

            "profile_hash_normalization":
                (
                    "lowercase + whitespace normalization "
                    "+ sorted sentences, exactly matching "
                    "C1 profile identity rule"
                ),

            "dialogue_utterances_used_to_build_persona":
                False,

            "target_response_used_to_build_persona":
                False,
        },

        "artifacts": {
            "registry_jsonl": {
                "path":
                    str(
                        REGISTRY_JSONL
                    ),

                "sha256":
                    registry_jsonl_sha,
            },

            "registry_tsv": {
                "path":
                    str(
                        REGISTRY_TSV
                    ),

                "sha256":
                    registry_tsv_sha,
            },
        },

        "safety": {
            "model_loaded":
                False,

            "embeddings_generated":
                False,

            "training_performed":
                False,

            "persona_bank_constructed":
                False,

            "DailyDialog_modified":
                False,

            "test_responses_used":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        audit,
    )


    # --------------------------------------------------------
    # 14. Human-readable audit
    # --------------------------------------------------------

    audit_lines = []

    audit_lines.append(
        "C2.00 SOURCE PERSONA TEXT REGISTRY AUDIT"
    )

    audit_lines.append("=" * 100)

    audit_lines.append(
        "STATUS=PASS"
    )

    audit_lines.append("")

    audit_lines.append(
        f"profiles_total="
        f"{len(registry_rows)}"
    )

    audit_lines.append(
        f"SOURCE_TRAIN_profiles="
        f"{final_split_counts['SOURCE_TRAIN']}"
    )

    audit_lines.append(
        f"SOURCE_DEV_profiles="
        f"{final_split_counts['SOURCE_DEV']}"
    )

    audit_lines.append(
        f"SOURCE_TEST_profiles="
        f"{final_split_counts['SOURCE_TEST']}"
    )

    audit_lines.append(
        f"total_profile_sentences="
        f"{total_profile_sentences}"
    )

    audit_lines.append(
        f"split_sentence_counts="
        f"{dict(sorted(split_sentence_counts.items()))}"
    )

    audit_lines.append(
        f"profile_sentence_count_distribution="
        f"{dict(sorted(sentence_count_distribution.items()))}"
    )

    audit_lines.append("")

    audit_lines.append(
        "missing_locked_profiles=0"
    )

    audit_lines.append(
        "ambiguous_raw_profile_hashes=0"
    )

    audit_lines.append(
        "cross_official_split_profiles=0"
    )

    audit_lines.append(
        "sentence_count_mismatches=0"
    )

    audit_lines.append(
        "profile_hash_reconstruction_failures=0"
    )

    audit_lines.append("")

    audit_lines.append(
        "model_input_case_preserved=True"
    )

    audit_lines.append(
        "model_input_punctuation_preserved=True"
    )

    audit_lines.append(
        "dialogue_utterances_used=False"
    )

    audit_lines.append(
        "target_responses_used=False"
    )

    audit_lines.append("")

    audit_lines.append(
        f"registry_jsonl_sha256="
        f"{registry_jsonl_sha}"
    )

    audit_lines.append(
        f"registry_tsv_sha256="
        f"{registry_tsv_sha}"
    )


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(
            audit_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 15. Final C2.00 lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C2.00_V001",

        "profile_count":
            4743,

        "split_counts":
            EXPECTED_SPLIT_COUNTS,

        "registry_jsonl": {
            "path":
                str(
                    REGISTRY_JSONL
                ),

            "sha256":
                registry_jsonl_sha,
        },

        "registry_tsv": {
            "path":
                str(
                    REGISTRY_TSV
                ),

            "sha256":
                registry_tsv_sha,
        },

        "embedding_input_rule": {
            "input_source":
                (
                    "exact `your persona` sentence text "
                    "from canonical PersonaChat "
                    "*_self_original.txt files"
                ),

            "prefix":
                "removed",

            "case":
                "preserved",

            "punctuation":
                "preserved",

            "sentence_encoding":
                "each sentence independently",

            "sentence_representation":
                "z_p = W_p(E(sentence))",

            "profile_aggregation":
                "arithmetic mean",

            "post_aggregation":
                "L2 normalization",

            "dialogue_history":
                "not used",

            "target_response":
                "not used",
        },

        "downstream_split_rule": {
            "SOURCE_TRAIN":
                "training only",

            "SOURCE_DEV":
                "development/model selection only",

            "SOURCE_TEST":
                "final source-side evaluation only",

            "SOURCE_TEST_profile_text_encoding":
                (
                    "allowed as inference conditioning; "
                    "SOURCE_TEST responses remain prohibited "
                    "from training/model selection"
                ),
        },
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = []

    lock_lines.append(
        "C2.00 SOURCE PERSONA TEXT REGISTRY LOCK"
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
        "profiles_total=4743"
    )

    lock_lines.append(
        "SOURCE_TRAIN_profiles=3901"
    )

    lock_lines.append(
        "SOURCE_DEV_profiles=433"
    )

    lock_lines.append(
        "SOURCE_TEST_profiles=409"
    )

    lock_lines.append("")

    lock_lines.append(
        "PERSONA MODEL INPUT"
    )

    lock_lines.append("-" * 100)

    lock_lines.append(
        "source=exact canonical `your persona` sentence text"
    )

    lock_lines.append(
        "prefix_removed=True"
    )

    lock_lines.append(
        "case_preserved=True"
    )

    lock_lines.append(
        "punctuation_preserved=True"
    )

    lock_lines.append(
        "sentence_encoding=independent"
    )

    lock_lines.append(
        "sentence_representation=z_p=W_p(E(sentence))"
    )

    lock_lines.append(
        "profile_aggregation=arithmetic_mean"
    )

    lock_lines.append(
        "post_aggregation=L2_normalization"
    )

    lock_lines.append(
        "dialogue_history_used=False"
    )

    lock_lines.append(
        "target_response_used=False"
    )

    lock_lines.append("")

    lock_lines.append(
        f"registry_jsonl={REGISTRY_JSONL}"
    )

    lock_lines.append(
        f"registry_jsonl_sha256={registry_jsonl_sha}"
    )

    lock_lines.append(
        f"registry_tsv={REGISTRY_TSV}"
    )

    lock_lines.append(
        f"registry_tsv_sha256={registry_tsv_sha}"
    )

    lock_lines.append("")

    lock_lines.append(
        "SOURCE_TEST persona text may be encoded "
        "at inference, but SOURCE_TEST responses "
        "must remain excluded from training/model selection."
    )


    atomic_write_text(
        LOCK_TXT,
        "\n".join(
            lock_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 16. Decision
    # --------------------------------------------------------

    decision_lines = []

    decision_lines.append(
        "C2.00 SOURCE PERSONA TEXT REGISTRY DECISION V001"
    )

    decision_lines.append("=" * 100)

    decision_lines.append(
        "FINAL=PASS"
    )

    decision_lines.append(
        "All 4743 locked source target-persona profiles "
        "map unambiguously to exact canonical PersonaChat "
        "`your persona` sentence text."
    )

    decision_lines.append(
        "No normalized profile hash maps to multiple "
        "raw sentence sets."
    )

    decision_lines.append(
        "Exact profile sentences reconstruct every "
        "locked profile hash."
    )

    decision_lines.append(
        "The exact persona text registry is now frozen."
    )

    decision_lines.append(
        "No model was loaded and no embedding was generated."
    )

    decision_lines.append("")

    decision_lines.append(
        "NEXT=C2_01_SOURCE_PERSONA_BANK_EXTRACTION"
    )


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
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
        "REGISTRY SUMMARY"
    )

    print("-" * 100)

    print(
        f"profiles_total="
        f"{len(registry_rows)}"
    )

    print(
        f"SOURCE_TRAIN_profiles="
        f"{final_split_counts['SOURCE_TRAIN']}"
    )

    print(
        f"SOURCE_DEV_profiles="
        f"{final_split_counts['SOURCE_DEV']}"
    )

    print(
        f"SOURCE_TEST_profiles="
        f"{final_split_counts['SOURCE_TEST']}"
    )

    print(
        f"total_profile_sentences="
        f"{total_profile_sentences}"
    )

    print(
        "ambiguous_raw_profile_hashes=0"
    )

    print(
        "profile_hash_reconstruction_failures=0"
    )

    print("")

    print(
        "registry_jsonl_sha256="
        + registry_jsonl_sha
    )

    print(
        "registry_tsv_sha256="
        + registry_tsv_sha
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
        "C2.00 SOURCE PERSONA REGISTRY FAILED"
    )

    print(
        f"{type(exc).__name__}: "
        f"{exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
