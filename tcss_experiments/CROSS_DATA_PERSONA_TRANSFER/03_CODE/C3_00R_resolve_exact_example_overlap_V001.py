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
# Immutable C3.00 authorities
# ============================================================

RAW_REGISTRY = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_V001.jsonl"
)

EXPECTED_RAW_REGISTRY_SHA = (
    "7bdd31dfd1556f4097cdb42682548a0f6dabd55dce89c334edf1c994f82d519d"
)


RAW_INDEX = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_INDEX_V001.tsv"
)

EXPECTED_RAW_INDEX_SHA = (
    "e81bfd74f45737b3518777df3c5137e109eb28810b93297270cd166c1ef68cff"
)


RAW_OVERLAP = (
    AUDIT
    / "C3_00_TARGET_EXACT_EXAMPLE_OVERLAP_V001.csv"
)

EXPECTED_RAW_OVERLAP_SHA = (
    "419f0dafb8385fd3e0f8f84dac51bc8b78c1c8193cc2ae9943e7315b7d45e5ae"
)


RAW_AUDIT = (
    AUDIT
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_AUDIT_V001.json"
)

EXPECTED_RAW_AUDIT_SHA = (
    "1e9b2b05d192d6eed2bb6fcc164d3d389dcaa6e3d94a57562676ea24f3eb1f27"
)


RAW_DECISION = (
    SUMMARY
    / "C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY_DECISION_V001.txt"
)

EXPECTED_RAW_DECISION_SHA = (
    "e897cd704914bf1904b929a400a58a1eb91e827c573d7690362e06fabc629eec"
)


# ============================================================
# Upstream C2 closed authority
# ============================================================

C2_DECISION = (
    SUMMARY
    / "C2_02_PERSONA_BANK_INTEGRITY_DECISION_V001.txt"
)

EXPECTED_C2_DECISION_SHA = (
    "461b0ef8c8a1a562937ffe63f64485e6a1db9cbc88a06bc17249e754f6d6d17c"
)


# ============================================================
# Original registry topology
# ============================================================

ORIGINAL_COUNTS = {
    "TARGET_TRAIN": 76053,
    "TARGET_DEV": 5675,
    "TARGET_TEST": 4947,
}

ORIGINAL_TOTAL = 86675


EXPECTED_PAIRWISE_SHARED_FINGERPRINTS = {
    "TARGET_TRAIN_vs_TARGET_DEV": 97,
    "TARGET_TRAIN_vs_TARGET_TEST": 78,
    "TARGET_DEV_vs_TARGET_TEST": 7,
}


# ============================================================
# Outputs
# ============================================================

RESOLVED_REGISTRY = (
    AUDIT
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_V001.jsonl"
)

RESOLVED_INDEX = (
    AUDIT
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_INDEX_V001.tsv"
)

EXCLUSIONS = (
    AUDIT
    / "C3_00R_EXACT_EXAMPLE_EXCLUSIONS_V001.tsv"
)

AUDIT_JSON = (
    AUDIT
    / "C3_00R_EXACT_EXAMPLE_OVERLAP_RESOLUTION_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C3_00R_EXACT_EXAMPLE_OVERLAP_RESOLUTION_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_00R_EXACT_EXAMPLE_OVERLAP_RESOLUTION_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    RESOLVED_REGISTRY,
    RESOLVED_INDEX,
    EXCLUSIONS,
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
        os.fsync(f.fileno())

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


def canonical_payload(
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
        separators=(",", ":"),
    )


def context_serialization(
    context_turns,
):

    return json.dumps(
        context_turns,
        ensure_ascii=False,
        separators=(",", ":"),
    )


# ============================================================
# Load and revalidate complete raw registry
# ============================================================

def load_registry():

    rows = []

    seen_example_ids = set()

    split_counts = Counter()


    with RAW_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_row, line in enumerate(f):

            line = line.rstrip("\n")

            if not line:

                raise RuntimeError(
                    f"Blank raw registry line "
                    f"at row {expected_row}"
                )


            row = json.loads(line)


            if int(
                row[
                    "example_row"
                ]
            ) != expected_row:

                raise RuntimeError(
                    f"Non-sequential example_row "
                    f"at {expected_row}"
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


            target_split = row[
                "target_split"
            ]


            if target_split not in (
                ORIGINAL_COUNTS
            ):

                raise RuntimeError(
                    f"Unexpected target split: "
                    f"{target_split}"
                )


            # --------------------------------------------
            # Recompute stable example identity
            # --------------------------------------------

            expected_example_id = (
                sha256_text(
                    row[
                        "example_key"
                    ]
                )
            )


            if example_id != expected_example_id:

                raise RuntimeError(
                    f"example_id reconstruction "
                    f"failure at row "
                    f"{expected_row}"
                )


            # --------------------------------------------
            # Recompute context hash
            # --------------------------------------------

            expected_context_sha = (
                sha256_text(
                    context_serialization(
                        row[
                            "context_turns"
                        ]
                    )
                )
            )


            if (
                row[
                    "context_sha256"
                ]
                !=
                expected_context_sha
            ):

                raise RuntimeError(
                    f"context SHA reconstruction "
                    f"failure at row "
                    f"{expected_row}"
                )


            # --------------------------------------------
            # Recompute response hash
            # --------------------------------------------

            expected_response_sha = (
                sha256_text(
                    row[
                        "response"
                    ]
                )
            )


            if (
                row[
                    "response_sha256"
                ]
                !=
                expected_response_sha
            ):

                raise RuntimeError(
                    f"response SHA reconstruction "
                    f"failure at row "
                    f"{expected_row}"
                )


            # --------------------------------------------
            # Recompute complete example fingerprint
            # --------------------------------------------

            expected_fingerprint = (
                sha256_text(
                    canonical_payload(
                        row[
                            "context_turns"
                        ],
                        row[
                            "response"
                        ],
                    )
                )
            )


            if (
                row[
                    "example_fingerprint_sha256"
                ]
                !=
                expected_fingerprint
            ):

                raise RuntimeError(
                    f"example fingerprint "
                    f"reconstruction failure "
                    f"at row {expected_row}"
                )


            # --------------------------------------------
            # Causality checks
            # --------------------------------------------

            target_turn_index = int(
                row[
                    "target_turn_index"
                ]
            )


            context_indices = [
                int(value)
                for value
                in row[
                    "context_uses_turn_indices"
                ]
            ]


            if context_indices != list(
                range(
                    target_turn_index
                )
            ):

                raise RuntimeError(
                    f"Context turn-index contract "
                    f"failure at row "
                    f"{expected_row}"
                )


            if len(
                row[
                    "context_turns"
                ]
            ) != target_turn_index:

                raise RuntimeError(
                    f"Context length failure "
                    f"at row {expected_row}"
                )


            if (
                row[
                    "target_response_used_in_context"
                ]
                is not False
            ):

                raise RuntimeError(
                    f"Target response leakage "
                    f"flag at row {expected_row}"
                )


            if (
                row[
                    "future_turn_used_in_context"
                ]
                is not False
            ):

                raise RuntimeError(
                    f"Future-turn leakage flag "
                    f"at row {expected_row}"
                )


            rows.append(row)

            split_counts[
                target_split
            ] += 1


    if len(rows) != ORIGINAL_TOTAL:

        raise RuntimeError(
            f"Expected {ORIGINAL_TOTAL} raw "
            f"examples, observed {len(rows)}"
        )


    if dict(
        split_counts
    ) != ORIGINAL_COUNTS:

        raise RuntimeError(
            "Raw C3.00 split counts changed.\n"
            f"expected={ORIGINAL_COUNTS}\n"
            f"observed={dict(split_counts)}"
        )


    return rows


# ============================================================
# Load original pairwise overlap mapping for provenance only
# ============================================================

def load_overlap_mapping():

    pair_fingerprints = {
        "TARGET_TRAIN_vs_TARGET_DEV":
            set(),

        "TARGET_TRAIN_vs_TARGET_TEST":
            set(),

        "TARGET_DEV_vs_TARGET_TEST":
            set(),
    }


    with RAW_OVERLAP.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)


        expected_columns = [
            "left_split",
            "right_split",
            "example_fingerprint_sha256",
            "left_example_count",
            "right_example_count",
            "left_example_ids",
            "right_example_ids",
        ]


        if reader.fieldnames != expected_columns:

            raise RuntimeError(
                "Unexpected C3.00 overlap "
                f"CSV schema: "
                f"{reader.fieldnames}"
            )


        for row in reader:

            pair = (
                f"{row['left_split']}"
                f"_vs_"
                f"{row['right_split']}"
            )


            if pair not in pair_fingerprints:

                raise RuntimeError(
                    f"Unexpected overlap pair: "
                    f"{pair}"
                )


            fingerprint = (
                row[
                    "example_fingerprint_sha256"
                ]
            )


            if fingerprint in (
                pair_fingerprints[
                    pair
                ]
            ):

                raise RuntimeError(
                    f"Duplicate fingerprint row "
                    f"in overlap CSV for "
                    f"{pair}: {fingerprint}"
                )


            pair_fingerprints[
                pair
            ].add(
                fingerprint
            )


    observed = {
        pair:
            len(values)
        for pair, values
        in pair_fingerprints.items()
    }


    if (
        observed
        !=
        EXPECTED_PAIRWISE_SHARED_FINGERPRINTS
    ):

        raise RuntimeError(
            "C3.00 overlap mapping counts "
            "changed.\n"
            f"expected="
            f"{EXPECTED_PAIRWISE_SHARED_FINGERPRINTS}\n"
            f"observed={observed}"
        )


    return pair_fingerprints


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
            "C3.00R V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # 2. Verify upstream artifacts
    # --------------------------------------------------------

    raw_registry_sha = verify_file(
        RAW_REGISTRY,
        EXPECTED_RAW_REGISTRY_SHA,
        "C3.00 raw registry",
    )

    raw_index_sha = verify_file(
        RAW_INDEX,
        EXPECTED_RAW_INDEX_SHA,
        "C3.00 raw index",
    )

    raw_overlap_sha = verify_file(
        RAW_OVERLAP,
        EXPECTED_RAW_OVERLAP_SHA,
        "C3.00 overlap mapping",
    )

    raw_audit_sha = verify_file(
        RAW_AUDIT,
        EXPECTED_RAW_AUDIT_SHA,
        "C3.00 audit JSON",
    )

    raw_decision_sha = verify_file(
        RAW_DECISION,
        EXPECTED_RAW_DECISION_SHA,
        "C3.00 decision",
    )

    c2_decision_sha = verify_file(
        C2_DECISION,
        EXPECTED_C2_DECISION_SHA,
        "C2.02 closed decision",
    )


    raw_decision_text = (
        RAW_DECISION.read_text(
            encoding="utf-8",
        )
    )


    if (
        "FINAL=REVIEW_REQUIRED"
        not in
        raw_decision_text
        or
        "NEXT=C3_00R_RESOLVE_EXACT_EXAMPLE_OVERLAP"
        not in
        raw_decision_text
    ):

        raise RuntimeError(
            "C3.00 is not in the expected "
            "REVIEW_REQUIRED state."
        )


    if (
        "C2_STATUS=CLOSED_PASS"
        not in
        C2_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C2 is no longer CLOSED_PASS"
        )


    raw_audit = json.loads(
        RAW_AUDIT.read_text(
            encoding="utf-8",
        )
    )


    if (
        raw_audit.get(
            "status"
        )
        !=
        "REVIEW_REQUIRED"
    ):

        raise RuntimeError(
            "C3.00 audit status changed"
        )


    if int(
        raw_audit.get(
            "total_examples",
            -1,
        )
    ) != ORIGINAL_TOTAL:

        raise RuntimeError(
            "C3.00 raw total changed"
        )


    if int(
        raw_audit.get(
            "total_cross_split_shared_exact_fingerprints",
            -1,
        )
    ) != 182:

        raise RuntimeError(
            "C3.00 shared fingerprint "
            "pairwise total changed"
        )


    # --------------------------------------------------------
    # 3. Load/revalidate raw examples and overlap mapping
    # --------------------------------------------------------

    rows = load_registry()

    pair_fingerprints = (
        load_overlap_mapping()
    )


    rows_by_split = {
        split:
            [
                row
                for row in rows
                if row[
                    "target_split"
                ]
                ==
                split
            ]
        for split in [
            "TARGET_TRAIN",
            "TARGET_DEV",
            "TARGET_TEST",
        ]
    }


    # --------------------------------------------------------
    # 4. Deterministic hierarchy:
    #
    # TRAIN > DEV > TEST
    #
    # Train:
    #   retain every original training example.
    #
    # Dev:
    #   exclude every example whose COMPLETE
    #   fingerprint occurs anywhere in train.
    #
    # Test:
    #   exclude every example whose COMPLETE
    #   fingerprint occurs in train; then exclude
    #   every remaining example whose fingerprint
    #   occurs in RETAINED dev.
    #
    # Within-split duplicates are preserved.
    # --------------------------------------------------------

    train_fingerprints = {
        row[
            "example_fingerprint_sha256"
        ]
        for row in rows_by_split[
            "TARGET_TRAIN"
        ]
    }


    retained_train = list(
        rows_by_split[
            "TARGET_TRAIN"
        ]
    )


    retained_dev = []

    retained_test = []

    exclusions = []


    # --------------------------------------------
    # DEV
    # --------------------------------------------

    for row in rows_by_split[
        "TARGET_DEV"
    ]:

        fingerprint = row[
            "example_fingerprint_sha256"
        ]


        if fingerprint in train_fingerprints:

            exclusions.append(
                {
                    "original_example_row":
                        int(
                            row[
                                "example_row"
                            ]
                        ),

                    "example_id":
                        row[
                            "example_id"
                        ],

                    "target_split":
                        "TARGET_DEV",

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
                        int(
                            row[
                                "target_turn_index"
                            ]
                        ),

                    "example_fingerprint_sha256":
                        fingerprint,

                    "exclusion_reason":
                        "EXACT_COMPLETE_EXAMPLE_OVERLAP_WITH_TARGET_TRAIN",

                    "priority_policy":
                        "TARGET_TRAIN_GT_TARGET_DEV_GT_TARGET_TEST",
                }
            )

        else:

            retained_dev.append(
                row
            )


    retained_dev_fingerprints = {
        row[
            "example_fingerprint_sha256"
        ]
        for row in retained_dev
    }


    # --------------------------------------------
    # TEST
    # --------------------------------------------

    for row in rows_by_split[
        "TARGET_TEST"
    ]:

        fingerprint = row[
            "example_fingerprint_sha256"
        ]


        if fingerprint in train_fingerprints:

            reason = (
                "EXACT_COMPLETE_EXAMPLE_"
                "OVERLAP_WITH_TARGET_TRAIN"
            )


        elif (
            fingerprint
            in
            retained_dev_fingerprints
        ):

            reason = (
                "EXACT_COMPLETE_EXAMPLE_"
                "OVERLAP_WITH_RETAINED_TARGET_DEV"
            )


        else:

            reason = None


        if reason is not None:

            exclusions.append(
                {
                    "original_example_row":
                        int(
                            row[
                                "example_row"
                            ]
                        ),

                    "example_id":
                        row[
                            "example_id"
                        ],

                    "target_split":
                        "TARGET_TEST",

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
                        int(
                            row[
                                "target_turn_index"
                            ]
                        ),

                    "example_fingerprint_sha256":
                        fingerprint,

                    "exclusion_reason":
                        reason,

                    "priority_policy":
                        "TARGET_TRAIN_GT_TARGET_DEV_GT_TARGET_TEST",
                }
            )

        else:

            retained_test.append(
                row
            )


    # --------------------------------------------------------
    # 5. Validate exclusion provenance against original
    # pairwise overlap fingerprints
    # --------------------------------------------------------

    removed_dev_fingerprints = {
        row[
            "example_fingerprint_sha256"
        ]
        for row in exclusions
        if (
            row[
                "target_split"
            ]
            ==
            "TARGET_DEV"
        )
    }


    removed_test_train_fingerprints = {
        row[
            "example_fingerprint_sha256"
        ]
        for row in exclusions
        if (
            row[
                "target_split"
            ]
            ==
            "TARGET_TEST"
            and
            row[
                "exclusion_reason"
            ]
            ==
            "EXACT_COMPLETE_EXAMPLE_OVERLAP_WITH_TARGET_TRAIN"
        )
    }


    removed_test_dev_fingerprints = {
        row[
            "example_fingerprint_sha256"
        ]
        for row in exclusions
        if (
            row[
                "target_split"
            ]
            ==
            "TARGET_TEST"
            and
            row[
                "exclusion_reason"
            ]
            ==
            "EXACT_COMPLETE_EXAMPLE_OVERLAP_WITH_RETAINED_TARGET_DEV"
        )
    }


    if not removed_dev_fingerprints.issubset(
        pair_fingerprints[
            "TARGET_TRAIN_vs_TARGET_DEV"
        ]
    ):

        raise RuntimeError(
            "DEV exclusion contains a "
            "fingerprint absent from the "
            "original train-dev overlap audit."
        )


    if not (
        removed_test_train_fingerprints
        .issubset(
            pair_fingerprints[
                "TARGET_TRAIN_vs_TARGET_TEST"
            ]
        )
    ):

        raise RuntimeError(
            "TEST-vs-TRAIN exclusion contains "
            "a fingerprint absent from the "
            "original train-test overlap audit."
        )


    if not (
        removed_test_dev_fingerprints
        .issubset(
            pair_fingerprints[
                "TARGET_DEV_vs_TARGET_TEST"
            ]
        )
    ):

        raise RuntimeError(
            "TEST-vs-DEV exclusion contains "
            "a fingerprint absent from the "
            "original dev-test overlap audit."
        )


    # Every train-dev shared fingerprint must vanish from dev.
    if (
        removed_dev_fingerprints
        !=
        pair_fingerprints[
            "TARGET_TRAIN_vs_TARGET_DEV"
        ]
    ):

        raise RuntimeError(
            "Not every train-dev shared "
            "fingerprint was removed from dev."
        )


    # Every train-test shared fingerprint must vanish from test.
    if (
        removed_test_train_fingerprints
        !=
        pair_fingerprints[
            "TARGET_TRAIN_vs_TARGET_TEST"
        ]
    ):

        raise RuntimeError(
            "Not every train-test shared "
            "fingerprint was removed from test."
        )


    # --------------------------------------------------------
    # 6. Final retained topology
    # --------------------------------------------------------

    retained = (
        retained_train
        +
        retained_dev
        +
        retained_test
    )


    if len(
        retained
    ) + len(
        exclusions
    ) != ORIGINAL_TOTAL:

        raise RuntimeError(
            "Retained + excluded does not "
            "equal original registry total."
        )


    retained_ids = {
        row[
            "example_id"
        ]
        for row in retained
    }


    excluded_ids = {
        row[
            "example_id"
        ]
        for row in exclusions
    }


    if (
        retained_ids
        &
        excluded_ids
    ):

        raise RuntimeError(
            "An example appears in both retained "
            "and excluded sets."
        )


    if len(
        retained_ids
    ) != len(
        retained
    ):

        raise RuntimeError(
            "Duplicate example_id in retained set."
        )


    if len(
        excluded_ids
    ) != len(
        exclusions
    ):

        raise RuntimeError(
            "Duplicate example_id in exclusions."
        )


    final_counts = {
        "TARGET_TRAIN":
            len(
                retained_train
            ),

        "TARGET_DEV":
            len(
                retained_dev
            ),

        "TARGET_TEST":
            len(
                retained_test
            ),
    }


    if (
        final_counts[
            "TARGET_TRAIN"
        ]
        !=
        ORIGINAL_COUNTS[
            "TARGET_TRAIN"
        ]
    ):

        raise RuntimeError(
            "TARGET_TRAIN must remain unchanged."
        )


    if not (
        0
        <
        final_counts[
            "TARGET_DEV"
        ]
        <=
        ORIGINAL_COUNTS[
            "TARGET_DEV"
        ]
    ):

        raise RuntimeError(
            "Invalid resolved TARGET_DEV count."
        )


    if not (
        0
        <
        final_counts[
            "TARGET_TEST"
        ]
        <=
        ORIGINAL_COUNTS[
            "TARGET_TEST"
        ]
    ):

        raise RuntimeError(
            "Invalid resolved TARGET_TEST count."
        )


    # --------------------------------------------------------
    # 7. Final cross-split fingerprint isolation
    # --------------------------------------------------------

    final_fingerprints = {
        "TARGET_TRAIN": {
            row[
                "example_fingerprint_sha256"
            ]
            for row in retained_train
        },

        "TARGET_DEV": {
            row[
                "example_fingerprint_sha256"
            ]
            for row in retained_dev
        },

        "TARGET_TEST": {
            row[
                "example_fingerprint_sha256"
            ]
            for row in retained_test
        },
    }


    final_overlap = {
        "TARGET_TRAIN_vs_TARGET_DEV":
            len(
                final_fingerprints[
                    "TARGET_TRAIN"
                ]
                &
                final_fingerprints[
                    "TARGET_DEV"
                ]
            ),

        "TARGET_TRAIN_vs_TARGET_TEST":
            len(
                final_fingerprints[
                    "TARGET_TRAIN"
                ]
                &
                final_fingerprints[
                    "TARGET_TEST"
                ]
            ),

        "TARGET_DEV_vs_TARGET_TEST":
            len(
                final_fingerprints[
                    "TARGET_DEV"
                ]
                &
                final_fingerprints[
                    "TARGET_TEST"
                ]
            ),
    }


    if any(
        value != 0
        for value
        in final_overlap.values()
    ):

        raise RuntimeError(
            "Resolved target registry still "
            "contains cross-split exact overlap:\n"
            f"{final_overlap}"
        )


    # --------------------------------------------------------
    # 8. Audit within-split duplicates.
    #
    # PRESERVE them. They are not cross-split leakage.
    # --------------------------------------------------------

    within_split = {}


    for split, split_rows in [
        (
            "TARGET_TRAIN",
            retained_train,
        ),
        (
            "TARGET_DEV",
            retained_dev,
        ),
        (
            "TARGET_TEST",
            retained_test,
        ),
    ]:

        counts = Counter(
            row[
                "example_fingerprint_sha256"
            ]
            for row in split_rows
        )


        duplicate_groups = {
            fingerprint:
                count
            for fingerprint, count
            in counts.items()
            if count > 1
        }


        within_split[
            split
        ] = {
            "examples":
                len(
                    split_rows
                ),

            "unique_fingerprints":
                len(
                    counts
                ),

            "duplicate_fingerprint_groups":
                len(
                    duplicate_groups
                ),

            "examples_in_duplicate_groups":
                sum(
                    duplicate_groups.values()
                ),
        }


    # --------------------------------------------------------
    # 9. Exclusion counts
    # --------------------------------------------------------

    exclusion_counts = Counter(
        (
            row[
                "target_split"
            ],
            row[
                "exclusion_reason"
            ],
        )
        for row in exclusions
    )


    exclusion_summary = {
        (
            f"{split}|{reason}"
        ):
            count
        for (
            split,
            reason
        ), count
        in sorted(
            exclusion_counts.items()
        )
    }


    excluded_fingerprint_count = len(
        {
            row[
                "example_fingerprint_sha256"
            ]
            for row in exclusions
        }
    )


    # --------------------------------------------------------
    # 10. Serialize resolved registry
    # --------------------------------------------------------

    resolved_rows = []


    for resolved_example_row, row in enumerate(
        retained
    ):

        new_row = dict(row)

        new_row[
            "original_example_row"
        ] = int(
            row[
                "example_row"
            ]
        )

        new_row[
            "resolved_example_row"
        ] = (
            resolved_example_row
        )

        new_row[
            "cross_split_resolution_status"
        ] = "RETAINED"

        new_row[
            "cross_split_resolution_policy"
        ] = (
            "TARGET_TRAIN_GT_TARGET_DEV_GT_TARGET_TEST"
        )

        resolved_rows.append(
            new_row
        )


    registry_text = (
        "\n".join(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in resolved_rows
        )
        +
        "\n"
    )


    atomic_write_text(
        RESOLVED_REGISTRY,
        registry_text,
    )


    # --------------------------------------------------------
    # 11. Resolved compact index
    # --------------------------------------------------------

    index_columns = [
        "resolved_example_row",
        "original_example_row",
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
    ]


    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=index_columns,
    )

    writer.writeheader()


    for row in resolved_rows:

        writer.writerow(
            {
                column:
                    row[
                        column
                    ]
                for column
                in index_columns
            }
        )


    atomic_write_text(
        RESOLVED_INDEX,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # 12. Exact exclusion table
    # --------------------------------------------------------

    exclusion_columns = [
        "original_example_row",
        "example_id",
        "target_split",
        "official_split",
        "official_dialogue_index",
        "target_turn_index",
        "example_fingerprint_sha256",
        "exclusion_reason",
        "priority_policy",
    ]


    exclusions.sort(
        key=lambda row: (
            row[
                "target_split"
            ],
            row[
                "original_example_row"
            ],
        )
    )


    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=exclusion_columns,
    )

    writer.writeheader()


    for row in exclusions:

        writer.writerow(
            row
        )


    atomic_write_text(
        EXCLUSIONS,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # 13. Re-read output registry and verify hashes/counts
    # --------------------------------------------------------

    reread_counts = Counter()

    reread_fingerprints = defaultdict(
        set
    )

    reread_total = 0


    with RESOLVED_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_resolved_row, line in enumerate(
            f
        ):

            row = json.loads(
                line
            )


            if int(
                row[
                    "resolved_example_row"
                ]
            ) != expected_resolved_row:

                raise RuntimeError(
                    "Resolved registry row order "
                    "failed after write."
                )


            fingerprint = (
                sha256_text(
                    canonical_payload(
                        row[
                            "context_turns"
                        ],
                        row[
                            "response"
                        ],
                    )
                )
            )


            if (
                fingerprint
                !=
                row[
                    "example_fingerprint_sha256"
                ]
            ):

                raise RuntimeError(
                    "Resolved output fingerprint "
                    "failed read-back verification."
                )


            split = row[
                "target_split"
            ]


            reread_counts[
                split
            ] += 1


            reread_fingerprints[
                split
            ].add(
                fingerprint
            )


            reread_total += 1


    if dict(
        reread_counts
    ) != final_counts:

        raise RuntimeError(
            "Resolved registry count changed "
            "after read-back."
        )


    if reread_total != len(
        retained
    ):

        raise RuntimeError(
            "Resolved total changed "
            "after read-back."
        )


    readback_overlap = {
        "TARGET_TRAIN_vs_TARGET_DEV":
            len(
                reread_fingerprints[
                    "TARGET_TRAIN"
                ]
                &
                reread_fingerprints[
                    "TARGET_DEV"
                ]
            ),

        "TARGET_TRAIN_vs_TARGET_TEST":
            len(
                reread_fingerprints[
                    "TARGET_TRAIN"
                ]
                &
                reread_fingerprints[
                    "TARGET_TEST"
                ]
            ),

        "TARGET_DEV_vs_TARGET_TEST":
            len(
                reread_fingerprints[
                    "TARGET_DEV"
                ]
                &
                reread_fingerprints[
                    "TARGET_TEST"
                ]
            ),
    }


    if any(
        value != 0
        for value
        in readback_overlap.values()
    ):

        raise RuntimeError(
            "Cross-split overlap reappeared "
            "after registry write/read-back."
        )


    # --------------------------------------------------------
    # 14. Machine audit
    # --------------------------------------------------------

    audit = {
        "status":
            "PASS",

        "version":
            "C3.00R_V001",

        "resolution_policy": {
            "priority":
                [
                    "TARGET_TRAIN",
                    "TARGET_DEV",
                    "TARGET_TEST",
                ],

            "rule":
                (
                    "Keep all TARGET_TRAIN examples. "
                    "Remove TARGET_DEV examples whose "
                    "complete context-response fingerprint "
                    "appears in TARGET_TRAIN. Then remove "
                    "TARGET_TEST examples whose fingerprint "
                    "appears in TARGET_TRAIN or retained "
                    "TARGET_DEV."
                ),

            "within_split_duplicates":
                "PRESERVED",

            "dialogue_assignment_changed":
                False,

            "example_level_only":
                True,

            "model_output_used":
                False,

            "metric_used":
                False,
        },

        "upstream": {
            "raw_registry": {
                "path":
                    str(
                        RAW_REGISTRY
                    ),

                "sha256":
                    raw_registry_sha,
            },

            "raw_index": {
                "path":
                    str(
                        RAW_INDEX
                    ),

                "sha256":
                    raw_index_sha,
            },

            "raw_overlap": {
                "path":
                    str(
                        RAW_OVERLAP
                    ),

                "sha256":
                    raw_overlap_sha,
            },

            "raw_audit": {
                "path":
                    str(
                        RAW_AUDIT
                    ),

                "sha256":
                    raw_audit_sha,
            },

            "raw_decision": {
                "path":
                    str(
                        RAW_DECISION
                    ),

                "sha256":
                    raw_decision_sha,
            },

            "C2_closed_decision": {
                "path":
                    str(
                        C2_DECISION
                    ),

                "sha256":
                    c2_decision_sha,
            },
        },

        "original": {
            "split_counts":
                ORIGINAL_COUNTS,

            "total_examples":
                ORIGINAL_TOTAL,

            "pairwise_shared_fingerprint_counts":
                EXPECTED_PAIRWISE_SHARED_FINGERPRINTS,

            "pairwise_shared_sum":
                182,

            "distinct_shared_fingerprints_union":
                len(
                    set().union(
                        *pair_fingerprints.values()
                    )
                ),
        },

        "resolved": {
            "split_counts":
                final_counts,

            "total_examples":
                len(
                    retained
                ),

            "excluded_examples":
                len(
                    exclusions
                ),

            "excluded_distinct_fingerprints":
                excluded_fingerprint_count,

            "exclusion_summary":
                exclusion_summary,

            "cross_split_shared_fingerprints":
                final_overlap,

            "readback_cross_split_shared_fingerprints":
                readback_overlap,

            "within_split_duplicate_summary":
                within_split,
        },

        "artifacts": {
            "resolved_registry": {
                "path":
                    str(
                        RESOLVED_REGISTRY
                    ),

                "sha256":
                    sha256_path(
                        RESOLVED_REGISTRY
                    ),
            },

            "resolved_index": {
                "path":
                    str(
                        RESOLVED_INDEX
                    ),

                "sha256":
                    sha256_path(
                        RESOLVED_INDEX
                    ),
            },

            "exclusions": {
                "path":
                    str(
                        EXCLUSIONS
                    ),

                "sha256":
                    sha256_path(
                        EXCLUSIONS
                    ),
            },
        },

        "safety": {
            "tokenizer_loaded":
                False,

            "model_loaded":
                False,

            "embedding_generated":
                False,

            "training_performed":
                False,

            "model_output_inspected":
                False,

            "metric_used_to_remove_examples":
                False,

            "TARGET_TEST_used_for_model_selection":
                False,

            "original_C3_00_artifact_modified":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        audit,
    )


    # --------------------------------------------------------
    # 15. Human audit
    # --------------------------------------------------------

    audit_lines = [
        "C3.00R EXACT EXAMPLE OVERLAP RESOLUTION AUDIT",
        "=" * 100,
        "STATUS=PASS",
        "",
        "POLICY=TARGET_TRAIN > TARGET_DEV > TARGET_TEST",
        "within_split_duplicates=PRESERVED",
        "resolution_level=example",
        "dialogue_assignment_changed=False",
        "",
        f"original_TARGET_TRAIN_examples={ORIGINAL_COUNTS['TARGET_TRAIN']}",
        f"original_TARGET_DEV_examples={ORIGINAL_COUNTS['TARGET_DEV']}",
        f"original_TARGET_TEST_examples={ORIGINAL_COUNTS['TARGET_TEST']}",
        f"original_TOTAL_examples={ORIGINAL_TOTAL}",
        "",
        f"resolved_TARGET_TRAIN_examples={final_counts['TARGET_TRAIN']}",
        f"resolved_TARGET_DEV_examples={final_counts['TARGET_DEV']}",
        f"resolved_TARGET_TEST_examples={final_counts['TARGET_TEST']}",
        f"resolved_TOTAL_examples={len(retained)}",
        f"excluded_examples={len(exclusions)}",
        f"excluded_distinct_fingerprints={excluded_fingerprint_count}",
        "",
        f"exclusion_summary={exclusion_summary}",
        "",
        f"final_train_dev_shared_fingerprints={final_overlap['TARGET_TRAIN_vs_TARGET_DEV']}",
        f"final_train_test_shared_fingerprints={final_overlap['TARGET_TRAIN_vs_TARGET_TEST']}",
        f"final_dev_test_shared_fingerprints={final_overlap['TARGET_DEV_vs_TARGET_TEST']}",
        "",
        "tokenizer_loaded=False",
        "embedding_generated=False",
        "training_performed=False",
        "original_C3_00_artifact_modified=False",
    ]


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(
            audit_lines
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # 16. Operational lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C3.00R_V001",

        "resolved_registry": {
            "path":
                str(
                    RESOLVED_REGISTRY
                ),

            "sha256":
                sha256_path(
                    RESOLVED_REGISTRY
                ),
        },

        "resolved_index": {
            "path":
                str(
                    RESOLVED_INDEX
                ),

            "sha256":
                sha256_path(
                    RESOLVED_INDEX
                ),
        },

        "exclusions": {
            "path":
                str(
                    EXCLUSIONS
                ),

            "sha256":
                sha256_path(
                    EXCLUSIONS
                ),
        },

        "final_example_counts":
            final_counts,

        "final_total_examples":
            len(
                retained
            ),

        "priority_policy":
            (
                "TARGET_TRAIN > TARGET_DEV > TARGET_TEST"
            ),

        "cross_split_exact_complete_example_overlap": {
            "TARGET_TRAIN_vs_TARGET_DEV":
                0,

            "TARGET_TRAIN_vs_TARGET_TEST":
                0,

            "TARGET_DEV_vs_TARGET_TEST":
                0,
        },

        "within_split_duplicates":
            "PRESERVED",

        "context_rule":
            (
                "For target turn t>=1, "
                "context is ordered turns 0..t-1."
            ),

        "response_rule":
            "response is exact target turn t",

        "serialization_for_model":
            "NOT_YET_LOCKED",

        "tokenization":
            "NOT_YET_LOCKED",

        "truncation":
            "NOT_YET_LOCKED",

        "TARGET_TEST_rule":
            "FINAL_EVALUATION_ONLY",
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = [
        "C3.00R RESOLVED TARGET CONTEXT-RESPONSE REGISTRY LOCK",
        "VERSION=V001",
        "=" * 100,
        "FINAL_STATUS=LOCKED_PASS",
        "",
        "priority_policy=TARGET_TRAIN > TARGET_DEV > TARGET_TEST",
        "within_split_duplicates=PRESERVED",
        "resolution_level=example",
        "",
        f"TARGET_TRAIN_examples={final_counts['TARGET_TRAIN']}",
        f"TARGET_DEV_examples={final_counts['TARGET_DEV']}",
        f"TARGET_TEST_examples={final_counts['TARGET_TEST']}",
        f"TOTAL_examples={len(retained)}",
        f"excluded_examples={len(exclusions)}",
        "",
        "TARGET_TRAIN_vs_TARGET_DEV_shared_exact_fingerprints=0",
        "TARGET_TRAIN_vs_TARGET_TEST_shared_exact_fingerprints=0",
        "TARGET_DEV_vs_TARGET_TEST_shared_exact_fingerprints=0",
        "",
        "context_rule=ordered complete prior turns 0..t-1",
        "response_rule=exact turn t",
        "serialization_for_model=NOT_YET_LOCKED",
        "tokenization=NOT_YET_LOCKED",
        "truncation=NOT_YET_LOCKED",
        "",
        "TARGET_TEST=FINAL_EVALUATION_ONLY",
    ]


    atomic_write_text(
        LOCK_TXT,
        "\n".join(
            lock_lines
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # 17. Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.00R EXACT EXAMPLE OVERLAP RESOLUTION DECISION V001",
        "=" * 100,
        "FINAL=PASS",
        "Exact context-response leakage across target splits has been deterministically removed at the example level.",
        "TARGET_TRAIN was preserved unchanged.",
        "TARGET_DEV examples overlapping TARGET_TRAIN were excluded.",
        "TARGET_TEST examples overlapping TARGET_TRAIN or retained TARGET_DEV were excluded.",
        "Within-split duplicate examples were preserved because they are not cross-split leakage.",
        "The resolved train/dev/test registry has zero exact complete context-response fingerprint overlap across splits.",
        "No tokenization, truncation, embedding generation, training, model output, or performance metric was used in this resolution.",
        "",
        "NEXT=C3_01_TARGET_CONTENT_INPUT_SERIALIZATION_LOCK",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # 18. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C3.00R RESOLVED REGISTRY SUMMARY"
    )

    print("-" * 100)

    print(
        f"original_TARGET_TRAIN="
        f"{ORIGINAL_COUNTS['TARGET_TRAIN']}"
    )

    print(
        f"original_TARGET_DEV="
        f"{ORIGINAL_COUNTS['TARGET_DEV']}"
    )

    print(
        f"original_TARGET_TEST="
        f"{ORIGINAL_COUNTS['TARGET_TEST']}"
    )

    print("")

    print(
        f"resolved_TARGET_TRAIN="
        f"{final_counts['TARGET_TRAIN']}"
    )

    print(
        f"resolved_TARGET_DEV="
        f"{final_counts['TARGET_DEV']}"
    )

    print(
        f"resolved_TARGET_TEST="
        f"{final_counts['TARGET_TEST']}"
    )

    print(
        f"resolved_TOTAL="
        f"{len(retained)}"
    )

    print(
        f"excluded_examples="
        f"{len(exclusions)}"
    )

    print(
        f"excluded_distinct_fingerprints="
        f"{excluded_fingerprint_count}"
    )

    print(
        f"exclusion_summary="
        f"{exclusion_summary}"
    )

    print("")

    print(
        "final_train_dev_shared_fingerprints="
        f"{final_overlap['TARGET_TRAIN_vs_TARGET_DEV']}"
    )

    print(
        "final_train_test_shared_fingerprints="
        f"{final_overlap['TARGET_TRAIN_vs_TARGET_TEST']}"
    )

    print(
        "final_dev_test_shared_fingerprints="
        f"{final_overlap['TARGET_DEV_vs_TARGET_TEST']}"
    )

    print("")

    for split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        info = within_split[
            split
        ]

        print(
            f"{split}_within_duplicate_groups="
            f"{info['duplicate_fingerprint_groups']} "
            f"examples_in_duplicate_groups="
            f"{info['examples_in_duplicate_groups']}"
        )

    print("")

    print(
        "resolved_registry_sha256="
        + sha256_path(
            RESOLVED_REGISTRY
        )
    )

    print(
        "resolved_index_sha256="
        + sha256_path(
            RESOLVED_INDEX
        )
    )

    print(
        "exclusions_sha256="
        + sha256_path(
            EXCLUSIONS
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
        "C3.00R EXACT EXAMPLE OVERLAP "
        "RESOLUTION FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
