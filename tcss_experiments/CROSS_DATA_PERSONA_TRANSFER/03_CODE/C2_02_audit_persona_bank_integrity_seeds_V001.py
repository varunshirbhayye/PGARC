#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# Deterministic CPU audit
# ============================================================

torch.set_num_threads(4)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

torch.use_deterministic_algorithms(True)


# ============================================================
# Paths
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

BANK = (
    CDPT
    / "05_CACHE"
    / "C2_SOURCE_PERSONA_BANK_V001"
)

AUDIT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Immutable upstream authorities
# ============================================================

BANK_MANIFEST = (
    BANK
    / "BANK_MANIFEST_V001.json"
)

EXPECTED_BANK_MANIFEST_SHA = (
    "77aacfca000b42e5ca9f3ef9105df2d21ab589793fbeae724eb9567e706854fa"
)


PROFILE_INDEX = (
    BANK
    / "profile_index.tsv"
)

EXPECTED_PROFILE_INDEX_SHA = (
    "efb2f73b4e3cc7372d7a23a75c4b29e9c02bfdcbb5a67e7f1f84c382021fe7f5"
)


SENTENCE_INDEX = (
    BANK
    / "sentence_index.tsv"
)

EXPECTED_SENTENCE_INDEX_SHA = (
    "2bb36115d55afbe3b4f24691c832d00f68f5dca3234044735d937fc307f93f41"
)


REGISTRY = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_V001.jsonl"
)

EXPECTED_REGISTRY_SHA = (
    "f13f528fc675ed9732a7a661dd215b4af385ac8ab78ba2b27e36b6d58b150342"
)


C2_01_LOCK = (
    PROTOCOL
    / "C2_01_SOURCE_PERSONA_BANK_LOCK_V001.json"
)

EXPECTED_C2_01_LOCK_SHA = (
    "28a0ab70dfdf66a46fe3ec7b3e46b350135b86a3c6679e11829181f06aedd32a"
)


C2_01_DECISION = (
    SUMMARY
    / "C2_01_SOURCE_PERSONA_BANK_DECISION_V001.txt"
)

EXPECTED_C2_01_DECISION_SHA = (
    "1b0a0ad082749b648d33cf59241e5445947d6fd9ceeba05fc6ee5d8cbcf17aa5"
)


RECOVERY_JSON = (
    AUDIT
    / "C2_01R_PERSONA_BANK_PROVENANCE_RECOVERY_V001.json"
)

EXPECTED_RECOVERY_JSON_SHA = (
    "6a9413f36f7cc08aed87ce0600875d13be0f6aa6c373a548d06f2a4375cfbdc7"
)


RECOVERY_DECISION = (
    SUMMARY
    / "C2_01R_PERSONA_BANK_PROVENANCE_RECOVERY_DECISION_V001.txt"
)

EXPECTED_RECOVERY_DECISION_SHA = (
    "bb42f9b713df414402f02317412b8c0b4d9418a91d981c9a51c2f7034e327ed9"
)


# ============================================================
# Known successful C2.01 bank hashes
# ============================================================

EXPECTED_SEED_HASHES = {
    42: {
        "sentence_zp_raw.npy":
            "b6301ba346717403774964228d419a4b93637d9f44592e63de4ba1e199a31eec",

        "profile_zp_mean_raw.npy":
            "36f6dce093025b1f9f7a9df31075ff511372b6daf2036987d6799120f73abb27",

        "profile_zp_l2.npy":
            "1c6b90b2c5619968731f6e7e4ed4299b5b9efd7eddcb241ff62134a3f9f785d0",

        "metadata.json":
            "f85a80f319e02b1d6f3a3f52e6d6b5f04474823fc3b1d21f021f3b709d6514ed",
    },

    43: {
        "sentence_zp_raw.npy":
            "be89e691334fe81c043afd4f02925a7c210275b59a2a1f5f8cab02fa7d24df52",

        "profile_zp_mean_raw.npy":
            "33250f763457d74956fb0aff6ce4c75093140e8488c41617e10b678a5091b5dc",

        "profile_zp_l2.npy":
            "75b0560df20cc7538c9c3528fb1b7dd318a0bee0424283faf33685f76fe45c00",

        "metadata.json":
            "e17db4e8cac23f93468f2bb70b89cb6ea83e415b91f180a59b67bac1dbc2ea29",
    },

    44: {
        "sentence_zp_raw.npy":
            "dc50f32595d64e2167f4360d72770b659875f134dc43427b72527b11b140738d",

        "profile_zp_mean_raw.npy":
            "2c7ef80c4cc081c159490d25bd5f8eba451faafad4ba957c44d456d375c0dd1d",

        "profile_zp_l2.npy":
            "13bcd968a8dd11d28f77c4a199e1aebf24841b8de0940f18adbd6560543f6e23",

        "metadata.json":
            "a31513d421449dfae96da431d413d701040da3c012067f0ff9ab5b2cd394d6a0",
    },
}


# ============================================================
# Fixed topology
# ============================================================

SEEDS = [42, 43, 44]

PROFILE_COUNT = 4743
SENTENCE_COUNT = 20237
DIM = 128

EXPECTED_SPLIT_COUNTS = {
    "SOURCE_TRAIN": 3901,
    "SOURCE_DEV": 433,
    "SOURCE_TEST": 409,
}


# ============================================================
# Outputs
# ============================================================

AUDIT_JSON = (
    AUDIT
    / "C2_02_PERSONA_BANK_INTEGRITY_SEED_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C2_02_PERSONA_BANK_INTEGRITY_SEED_AUDIT_V001.txt"
)

PROFILE_AUDIT_CSV = (
    AUDIT
    / "C2_02_PROFILE_VECTOR_INTEGRITY_V001.csv"
)

CROSS_SEED_CSV = (
    AUDIT
    / "C2_02_CROSS_SEED_PROFILE_SIMILARITY_V001.csv"
)

LOCK_JSON = (
    PROTOCOL
    / "C2_02_PERSONA_BANK_INTEGRITY_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C2_02_PERSONA_BANK_INTEGRITY_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C2_02_PERSONA_BANK_INTEGRITY_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    AUDIT_JSON,
    AUDIT_TXT,
    PROFILE_AUDIT_CSV,
    CROSS_SEED_CSV,
    LOCK_JSON,
    LOCK_TXT,
    DECISION,
]


# ============================================================
# Basic helpers
# ============================================================

def sha256_path(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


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


def describe(values):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    if x.ndim != 1:

        raise RuntimeError(
            "describe() expects 1-D input"
        )

    if len(x) == 0:

        raise RuntimeError(
            "describe() received empty input"
        )

    if not np.isfinite(x).all():

        raise RuntimeError(
            "Non-finite value in statistics"
        )

    return {
        "n":
            int(
                len(x)
            ),

        "mean":
            float(
                np.mean(x)
            ),

        "sample_sd":
            (
                float(
                    np.std(
                        x,
                        ddof=1,
                    )
                )
                if len(x) > 1
                else 0.0
            ),

        "min":
            float(
                np.min(x)
            ),

        "p05":
            float(
                np.quantile(
                    x,
                    0.05,
                )
            ),

        "median":
            float(
                np.median(x)
            ),

        "p95":
            float(
                np.quantile(
                    x,
                    0.95,
                )
            ),

        "max":
            float(
                np.max(x)
            ),
    }


# ============================================================
# Registry/index loading
# ============================================================

def load_registry():

    rows = []

    with REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            line = line.rstrip("\n")

            if not line:

                raise RuntimeError(
                    f"Blank registry line {line_number}"
                )

            rows.append(
                json.loads(
                    line
                )
            )

    if len(rows) != PROFILE_COUNT:

        raise RuntimeError(
            f"Registry contains {len(rows)} "
            f"profiles instead of {PROFILE_COUNT}"
        )

    return rows


def load_tsv(
    path,
    expected_columns,
):

    rows = []

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t",
        )

        if (
            reader.fieldnames
            !=
            expected_columns
        ):

            raise RuntimeError(
                f"Unexpected schema in {path}\n"
                f"expected={expected_columns}\n"
                f"observed={reader.fieldnames}"
            )

        for row in reader:

            rows.append(row)

    return rows


# ============================================================
# Exact-vector duplicate audit
# ============================================================

def exact_duplicate_summary(
    array,
    max_groups_to_record=20,
):

    groups = defaultdict(list)

    for row_index in range(
        array.shape[0]
    ):

        raw = (
            np.ascontiguousarray(
                array[
                    row_index
                ]
            )
            .tobytes()
        )

        digest = hashlib.sha256(
            raw
        ).hexdigest()

        groups[
            digest
        ].append(
            row_index
        )

    duplicate_groups = [
        indices
        for indices in groups.values()
        if len(indices) > 1
    ]

    duplicate_groups.sort(
        key=lambda x: (
            -len(x),
            x[0],
        )
    )

    # Verify each SHA-group is actually bit-identical.
    for indices in duplicate_groups:

        first_bytes = (
            np.ascontiguousarray(
                array[
                    indices[0]
                ]
            )
            .tobytes()
        )

        for index in indices[1:]:

            candidate_bytes = (
                np.ascontiguousarray(
                    array[
                        index
                    ]
                )
                .tobytes()
            )

            if candidate_bytes != first_bytes:

                raise RuntimeError(
                    "Unexpected row-hash collision"
                )

    return {
        "rows":
            int(
                array.shape[0]
            ),

        "unique_exact_vectors":
            int(
                len(groups)
            ),

        "duplicate_group_count":
            int(
                len(
                    duplicate_groups
                )
            ),

        "rows_in_duplicate_groups":
            int(
                sum(
                    len(group)
                    for group
                    in duplicate_groups
                )
            ),

        "max_duplicate_group_size":
            (
                int(
                    max(
                        len(group)
                        for group
                        in duplicate_groups
                    )
                )
                if duplicate_groups
                else 1
            ),

        "first_duplicate_groups":
            [
                group
                for group
                in duplicate_groups[
                    :max_groups_to_record
                ]
            ],
    }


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
            "C2.02 V001 artifact(s):\n"
            + "\n".join(existing)
        )

    if not BANK.exists():

        raise RuntimeError(
            f"Missing persona bank: {BANK}"
        )

    staging = Path(
        str(BANK) + ".staging"
    )

    if staging.exists():

        raise RuntimeError(
            f"Unexpected leftover staging "
            f"directory: {staging}"
        )


    # --------------------------------------------------------
    # 2. Verify upstream immutable authorities
    # --------------------------------------------------------

    bank_manifest_sha = verify_file(
        BANK_MANIFEST,
        EXPECTED_BANK_MANIFEST_SHA,
        "C2.01 bank manifest",
    )

    profile_index_sha = verify_file(
        PROFILE_INDEX,
        EXPECTED_PROFILE_INDEX_SHA,
        "C2.01 profile index",
    )

    sentence_index_sha = verify_file(
        SENTENCE_INDEX,
        EXPECTED_SENTENCE_INDEX_SHA,
        "C2.01 sentence index",
    )

    registry_sha = verify_file(
        REGISTRY,
        EXPECTED_REGISTRY_SHA,
        "C2.00 registry",
    )

    c2_lock_sha = verify_file(
        C2_01_LOCK,
        EXPECTED_C2_01_LOCK_SHA,
        "C2.01 bank lock",
    )

    c2_decision_sha = verify_file(
        C2_01_DECISION,
        EXPECTED_C2_01_DECISION_SHA,
        "C2.01 decision",
    )

    recovery_json_sha = verify_file(
        RECOVERY_JSON,
        EXPECTED_RECOVERY_JSON_SHA,
        "C2.01R recovery JSON",
    )

    recovery_decision_sha = verify_file(
        RECOVERY_DECISION,
        EXPECTED_RECOVERY_DECISION_SHA,
        "C2.01R recovery decision",
    )


    if "FINAL=PASS" not in (
        C2_01_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C2.01 decision is not PASS"
        )


    if "FINAL=PASS" not in (
        RECOVERY_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C2.01R recovery is not PASS"
        )


    recovery = json.loads(
        RECOVERY_JSON.read_text(
            encoding="utf-8",
        )
    )


    if (
        recovery.get(
            "scientific_status"
        )
        !=
        "C2.01_VALID_PASS"
    ):

        raise RuntimeError(
            "Recovered C2.01 scientific "
            "status is not VALID_PASS"
        )


    # --------------------------------------------------------
    # 3. Bank manifest contract
    # --------------------------------------------------------

    manifest = json.loads(
        BANK_MANIFEST.read_text(
            encoding="utf-8",
        )
    )


    if manifest.get(
        "status"
    ) != "PASS":

        raise RuntimeError(
            "Bank manifest is not PASS"
        )


    if manifest.get(
        "version"
    ) != "C2.01_V001":

        raise RuntimeError(
            "Unexpected bank manifest version"
        )


    if (
        manifest.get(
            "model_name"
        )
        !=
        "distilbert-base-uncased"
    ):

        raise RuntimeError(
            "Unexpected bank model name"
        )


    if int(
        manifest.get(
            "max_length"
        )
    ) != 128:

        raise RuntimeError(
            "Unexpected max_length"
        )


    if manifest.get(
        "dimensions",
        {}
    ) != {
        "hidden": 768,
        "persona": 128,
    }:

        raise RuntimeError(
            "Bank dimension contract changed"
        )


    counts = manifest[
        "counts"
    ]


    expected_counts = {
        "profiles": 4743,
        "sentences": 20237,
        "SOURCE_TRAIN_profiles": 3901,
        "SOURCE_DEV_profiles": 433,
        "SOURCE_TEST_profiles": 409,
    }


    for key, value in (
        expected_counts.items()
    ):

        if int(
            counts.get(
                key,
                -1,
            )
        ) != value:

            raise RuntimeError(
                f"Manifest count mismatch "
                f"for {key}"
            )


    if set(
        manifest[
            "seeds"
        ]
    ) != {
        "42",
        "43",
        "44",
    }:

        raise RuntimeError(
            "Manifest seed set changed"
        )


    # --------------------------------------------------------
    # 4. Load registry and exact index files
    # --------------------------------------------------------

    registry = load_registry()


    profile_index = load_tsv(
        PROFILE_INDEX,
        [
            "profile_row",
            "profile_hash",
            "source_split",
            "official_split",
            "sentence_start",
            "sentence_count",
            "sentence_end_exclusive",
        ],
    )


    sentence_index = load_tsv(
        SENTENCE_INDEX,
        [
            "sentence_row",
            "profile_row",
            "profile_hash",
            "source_split",
            "sentence_position",
            "sentence_sha256",
        ],
    )


    if len(
        profile_index
    ) != PROFILE_COUNT:

        raise RuntimeError(
            "Profile-index row count changed"
        )


    if len(
        sentence_index
    ) != SENTENCE_COUNT:

        raise RuntimeError(
            "Sentence-index row count changed"
        )


    # --------------------------------------------------------
    # 5. Profile-index ↔ registry exact consistency
    # --------------------------------------------------------

    cursor = 0

    split_counts = Counter()


    for profile_row in range(
        PROFILE_COUNT
    ):

        registry_row = registry[
            profile_row
        ]

        index_row = profile_index[
            profile_row
        ]


        if int(
            index_row[
                "profile_row"
            ]
        ) != profile_row:

            raise RuntimeError(
                f"Non-sequential profile_row "
                f"at {profile_row}"
            )


        if (
            index_row[
                "profile_hash"
            ]
            !=
            registry_row[
                "profile_hash"
            ]
        ):

            raise RuntimeError(
                f"Profile hash mismatch "
                f"at row {profile_row}"
            )


        if (
            index_row[
                "source_split"
            ]
            !=
            registry_row[
                "source_split"
            ]
        ):

            raise RuntimeError(
                f"Source split mismatch "
                f"at profile {profile_row}"
            )


        if (
            index_row[
                "official_split"
            ]
            !=
            registry_row[
                "official_split"
            ]
        ):

            raise RuntimeError(
                f"Official split mismatch "
                f"at profile {profile_row}"
            )


        sentence_count = int(
            index_row[
                "sentence_count"
            ]
        )


        if (
            sentence_count
            !=
            int(
                registry_row[
                    "profile_sentence_count"
                ]
            )
        ):

            raise RuntimeError(
                f"Profile sentence count "
                f"mismatch at row {profile_row}"
            )


        start = int(
            index_row[
                "sentence_start"
            ]
        )

        end = int(
            index_row[
                "sentence_end_exclusive"
            ]
        )


        if start != cursor:

            raise RuntimeError(
                f"Non-contiguous profile slice "
                f"at row {profile_row}"
            )


        if end != (
            start
            +
            sentence_count
        ):

            raise RuntimeError(
                f"Invalid sentence slice "
                f"at profile {profile_row}"
            )


        split_counts[
            index_row[
                "source_split"
            ]
        ] += 1


        # Sentence-index rows inside this profile.
        sentence_shas = (
            registry_row[
                "sentence_sha256"
            ]
        )


        for sentence_position in range(
            sentence_count
        ):

            sentence_row = (
                start
                +
                sentence_position
            )

            srow = sentence_index[
                sentence_row
            ]


            if int(
                srow[
                    "sentence_row"
                ]
            ) != sentence_row:

                raise RuntimeError(
                    f"Non-sequential sentence_row "
                    f"at {sentence_row}"
                )


            if int(
                srow[
                    "profile_row"
                ]
            ) != profile_row:

                raise RuntimeError(
                    f"Sentence/profile row mismatch "
                    f"at sentence {sentence_row}"
                )


            if (
                srow[
                    "profile_hash"
                ]
                !=
                registry_row[
                    "profile_hash"
                ]
            ):

                raise RuntimeError(
                    f"Sentence profile-hash mismatch "
                    f"at sentence {sentence_row}"
                )


            if (
                srow[
                    "source_split"
                ]
                !=
                registry_row[
                    "source_split"
                ]
            ):

                raise RuntimeError(
                    f"Sentence source-split mismatch "
                    f"at sentence {sentence_row}"
                )


            if int(
                srow[
                    "sentence_position"
                ]
            ) != sentence_position:

                raise RuntimeError(
                    f"Sentence-position mismatch "
                    f"at sentence {sentence_row}"
                )


            if (
                srow[
                    "sentence_sha256"
                ]
                !=
                sentence_shas[
                    sentence_position
                ]
            ):

                raise RuntimeError(
                    f"Sentence SHA mismatch "
                    f"at sentence {sentence_row}"
                )


        cursor = end


    if cursor != SENTENCE_COUNT:

        raise RuntimeError(
            "Final sentence cursor does not "
            "equal sentence count"
        )


    if dict(
        split_counts
    ) != EXPECTED_SPLIT_COUNTS:

        raise RuntimeError(
            "Profile split topology changed"
        )


    # --------------------------------------------------------
    # 6. Load/verify all seed artifacts
    # --------------------------------------------------------

    banks = {}

    metadata_path_status = {}

    duplicate_checks = {}

    split_stats = {}

    profile_integrity_rows = [
        {
            "profile_row":
                i,

            "profile_hash":
                profile_index[
                    i
                ][
                    "profile_hash"
                ],

            "source_split":
                profile_index[
                    i
                ][
                    "source_split"
                ],

            "sentence_count":
                int(
                    profile_index[
                        i
                    ][
                        "sentence_count"
                    ]
                ),
        }
        for i in range(
            PROFILE_COUNT
        )
    ]


    for seed in SEEDS:

        seed_dir = (
            BANK
            / f"seed{seed}"
        )


        if not seed_dir.exists():

            raise RuntimeError(
                f"Missing seed directory: {seed_dir}"
            )


        # -----------------------------------------------
        # Exact artifact hashes
        # -----------------------------------------------

        for filename, expected_sha in (
            EXPECTED_SEED_HASHES[
                seed
            ].items()
        ):

            verify_file(
                seed_dir
                / filename,
                expected_sha,
                f"seed{seed}/{filename}",
            )


        seed_manifest = (
            manifest[
                "seeds"
            ][
                str(seed)
            ]
        )


        if (
            seed_manifest[
                "metadata_sha256"
            ]
            !=
            EXPECTED_SEED_HASHES[
                seed
            ][
                "metadata.json"
            ]
        ):

            raise RuntimeError(
                f"Manifest metadata SHA mismatch "
                f"for seed {seed}"
            )


        for manifest_key, filename in [
            (
                "sentence_zp_raw_sha256",
                "sentence_zp_raw.npy",
            ),
            (
                "profile_zp_mean_raw_sha256",
                "profile_zp_mean_raw.npy",
            ),
            (
                "profile_zp_l2_sha256",
                "profile_zp_l2.npy",
            ),
        ]:

            if (
                seed_manifest[
                    manifest_key
                ]
                !=
                EXPECTED_SEED_HASHES[
                    seed
                ][
                    filename
                ]
            ):

                raise RuntimeError(
                    f"Manifest representation "
                    f"SHA mismatch seed {seed}: "
                    f"{manifest_key}"
                )


        sentence = np.load(
            seed_dir
            / "sentence_zp_raw.npy",
            allow_pickle=False,
            mmap_mode="r",
        )

        mean_raw = np.load(
            seed_dir
            / "profile_zp_mean_raw.npy",
            allow_pickle=False,
            mmap_mode="r",
        )

        profile_l2 = np.load(
            seed_dir
            / "profile_zp_l2.npy",
            allow_pickle=False,
            mmap_mode="r",
        )


        for name, array, shape in [
            (
                "sentence",
                sentence,
                (
                    SENTENCE_COUNT,
                    DIM,
                ),
            ),
            (
                "mean_raw",
                mean_raw,
                (
                    PROFILE_COUNT,
                    DIM,
                ),
            ),
            (
                "profile_l2",
                profile_l2,
                (
                    PROFILE_COUNT,
                    DIM,
                ),
            ),
        ]:

            if array.shape != shape:

                raise RuntimeError(
                    f"Seed {seed} {name} "
                    f"shape mismatch: "
                    f"{array.shape}"
                )


            if array.dtype != np.float32:

                raise RuntimeError(
                    f"Seed {seed} {name} "
                    f"dtype is not float32"
                )


            if not np.isfinite(
                array
            ).all():

                raise RuntimeError(
                    f"Seed {seed} {name} "
                    "contains non-finite values"
                )


        metadata_path = (
            seed_dir
            / "metadata.json"
        )

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8",
            )
        )


        if metadata.get(
            "status"
        ) != "PASS":

            raise RuntimeError(
                f"Seed {seed} metadata "
                "is not PASS"
            )


        if int(
            metadata.get(
                "seed"
            )
        ) != seed:

            raise RuntimeError(
                f"Seed metadata mismatch "
                f"for seed {seed}"
            )


        if (
            metadata.get(
                "model_name"
            )
            !=
            "distilbert-base-uncased"
        ):

            raise RuntimeError(
                f"Unexpected model name "
                f"for seed {seed}"
            )


        if int(
            metadata.get(
                "max_length"
            )
        ) != 128:

            raise RuntimeError(
                f"Unexpected max_length "
                f"for seed {seed}"
            )


        if int(
            metadata[
                "token_length_audit"
            ][
                "sentences_exceeding_max_length"
            ]
        ) != 0:

            raise RuntimeError(
                f"Seed {seed} unexpectedly "
                "contains truncated persona sentences"
            )


        # -----------------------------------------------
        # Embedded metadata path handling
        # -----------------------------------------------

        metadata_path_status[
            str(seed)
        ] = {}


        for rep_key, filename in [
            (
                "sentence_zp_raw",
                "sentence_zp_raw.npy",
            ),
            (
                "profile_zp_mean_raw",
                "profile_zp_mean_raw.npy",
            ),
            (
                "profile_zp_l2",
                "profile_zp_l2.npy",
            ),
        ]:

            rep = (
                metadata[
                    "representations"
                ][
                    rep_key
                ]
            )

            promoted = (
                seed_dir
                / filename
            )

            recorded = Path(
                rep[
                    "path"
                ]
            )


            if (
                rep[
                    "sha256"
                ]
                !=
                sha256_path(
                    promoted
                )
            ):

                raise RuntimeError(
                    f"Metadata representation SHA "
                    f"mismatch seed {seed}, "
                    f"{rep_key}"
                )


            if recorded.exists():

                if (
                    recorded.resolve()
                    !=
                    promoted.resolve()
                ):

                    raise RuntimeError(
                        f"Unexpected existing "
                        f"metadata path seed "
                        f"{seed}: {recorded}"
                    )

                status = (
                    "PROMOTED_PATH_VALID"
                )

            else:

                if (
                    "C2_SOURCE_PERSONA_BANK_V001.staging"
                    in
                    str(
                        recorded
                    )
                    and
                    recorded.name
                    ==
                    promoted.name
                ):

                    status = (
                        "STALE_STAGING_PATH_STRING_"
                        "ARTIFACT_HASH_VALID"
                    )

                else:

                    raise RuntimeError(
                        f"Unresolvable metadata "
                        f"path seed {seed}, "
                        f"{rep_key}: {recorded}"
                    )


            metadata_path_status[
                str(seed)
            ][
                rep_key
            ] = {
                "recorded_path":
                    str(
                        recorded
                    ),

                "promoted_path":
                    str(
                        promoted
                    ),

                "status":
                    status,

                "sha256":
                    sha256_path(
                        promoted
                    ),
            }


        # -----------------------------------------------
        # Exact profile reconstruction
        # -----------------------------------------------

        mean_exact_count = 0
        l2_exact_count = 0

        max_mean_abs_diff = 0.0
        max_l2_abs_diff = 0.0


        for profile_row in range(
            PROFILE_COUNT
        ):

            pindex = (
                profile_index[
                    profile_row
                ]
            )

            start = int(
                pindex[
                    "sentence_start"
                ]
            )

            end = int(
                pindex[
                    "sentence_end_exclusive"
                ]
            )


            block = torch.from_numpy(
                np.array(
                    sentence[
                        start:
                        end
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            )


            reconstructed_mean = (
                block
                .mean(
                    dim=0
                )
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )


            saved_mean = np.array(
                mean_raw[
                    profile_row
                ],
                dtype=np.float32,
                copy=True,
            )


            mean_bit_exact = (
                reconstructed_mean
                .tobytes()
                ==
                saved_mean
                .tobytes()
            )


            mean_diff = float(
                np.max(
                    np.abs(
                        reconstructed_mean
                        .astype(
                            np.float64
                        )
                        -
                        saved_mean
                        .astype(
                            np.float64
                        )
                    )
                )
            )


            max_mean_abs_diff = max(
                max_mean_abs_diff,
                mean_diff,
            )


            if mean_bit_exact:

                mean_exact_count += 1


            reconstructed_l2 = (
                F.normalize(
                    torch.from_numpy(
                        saved_mean.copy()
                    ),
                    p=2,
                    dim=0,
                    eps=1e-12,
                )
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )


            saved_l2 = np.array(
                profile_l2[
                    profile_row
                ],
                dtype=np.float32,
                copy=True,
            )


            l2_bit_exact = (
                reconstructed_l2
                .tobytes()
                ==
                saved_l2
                .tobytes()
            )


            l2_diff = float(
                np.max(
                    np.abs(
                        reconstructed_l2
                        .astype(
                            np.float64
                        )
                        -
                        saved_l2
                        .astype(
                            np.float64
                        )
                    )
                )
            )


            max_l2_abs_diff = max(
                max_l2_abs_diff,
                l2_diff,
            )


            if l2_bit_exact:

                l2_exact_count += 1


            pre_norm = float(
                np.linalg.norm(
                    saved_mean
                    .astype(
                        np.float64
                    )
                )
            )


            unit_error = float(
                abs(
                    np.linalg.norm(
                        saved_l2
                        .astype(
                            np.float64
                        )
                    )
                    -
                    1.0
                )
            )


            profile_integrity_rows[
                profile_row
            ][
                f"seed{seed}_mean_bit_exact"
            ] = mean_bit_exact


            profile_integrity_rows[
                profile_row
            ][
                f"seed{seed}_l2_bit_exact"
            ] = l2_bit_exact


            profile_integrity_rows[
                profile_row
            ][
                f"seed{seed}_pre_l2_norm"
            ] = pre_norm


            profile_integrity_rows[
                profile_row
            ][
                f"seed{seed}_unit_norm_error"
            ] = unit_error


        if mean_exact_count != PROFILE_COUNT:

            raise RuntimeError(
                f"Seed {seed}: only "
                f"{mean_exact_count}/{PROFILE_COUNT} "
                "profile means reconstruct exactly"
            )


        if l2_exact_count != PROFILE_COUNT:

            raise RuntimeError(
                f"Seed {seed}: only "
                f"{l2_exact_count}/{PROFILE_COUNT} "
                "normalized profiles reconstruct exactly"
            )


        profile_norms = np.linalg.norm(
            np.asarray(
                profile_l2,
                dtype=np.float64,
            ),
            axis=1,
        )


        max_unit_error = float(
            np.max(
                np.abs(
                    profile_norms
                    -
                    1.0
                )
            )
        )


        if max_unit_error > 1e-5:

            raise RuntimeError(
                f"Seed {seed}: normalized "
                f"profile max unit error "
                f"is too large: {max_unit_error}"
            )


        # -----------------------------------------------
        # Exact-vector duplication
        # -----------------------------------------------

        duplicate_checks[
            str(seed)
        ] = {
            "sentence_zp_raw":
                exact_duplicate_summary(
                    sentence
                ),

            "profile_zp_mean_raw":
                exact_duplicate_summary(
                    mean_raw
                ),

            "profile_zp_l2":
                exact_duplicate_summary(
                    profile_l2
                ),
        }


        # -----------------------------------------------
        # Split-wise representation statistics
        # -----------------------------------------------

        split_stats[
            str(seed)
        ] = {}


        for split_name in [
            "SOURCE_TRAIN",
            "SOURCE_DEV",
            "SOURCE_TEST",
        ]:

            indices = np.array(
                [
                    i
                    for i, row
                    in enumerate(
                        profile_index
                    )
                    if row[
                        "source_split"
                    ]
                    ==
                    split_name
                ],
                dtype=np.int64,
            )


            if (
                len(
                    indices
                )
                !=
                EXPECTED_SPLIT_COUNTS[
                    split_name
                ]
            ):

                raise RuntimeError(
                    f"Seed {seed}: split "
                    f"count changed for "
                    f"{split_name}"
                )


            raw_block = np.asarray(
                mean_raw[
                    indices
                ],
                dtype=np.float64,
            )


            l2_block = np.asarray(
                profile_l2[
                    indices
                ],
                dtype=np.float64,
            )


            raw_norms = np.linalg.norm(
                raw_block,
                axis=1,
            )


            normalized_norms = (
                np.linalg.norm(
                    l2_block,
                    axis=1,
                )
            )


            centroid = np.mean(
                l2_block,
                axis=0,
            )


            centroid_norm = float(
                np.linalg.norm(
                    centroid
                )
            )


            cosine_to_centroid_direction = None


            if centroid_norm > 0:

                centroid_unit = (
                    centroid
                    /
                    centroid_norm
                )


                cosine_to_centroid_direction = (
                    l2_block
                    @
                    centroid_unit
                )


            split_stats[
                str(seed)
            ][
                split_name
            ] = {
                "profiles":
                    int(
                        len(
                            indices
                        )
                    ),

                "raw_mean_norm":
                    describe(
                        raw_norms
                    ),

                "normalized_norm":
                    describe(
                        normalized_norms
                    ),

                "normalized_centroid_norm":
                    centroid_norm,

                "cosine_to_centroid_direction":
                    (
                        describe(
                            cosine_to_centroid_direction
                        )
                        if cosine_to_centroid_direction
                        is not None
                        else None
                    ),
            }


        banks[
            seed
        ] = {
            "sentence":
                sentence,

            "mean_raw":
                mean_raw,

            "profile_l2":
                profile_l2,

            "mean_exact_count":
                mean_exact_count,

            "l2_exact_count":
                l2_exact_count,

            "max_mean_abs_diff":
                max_mean_abs_diff,

            "max_l2_abs_diff":
                max_l2_abs_diff,

            "max_unit_error":
                max_unit_error,
        }


    # --------------------------------------------------------
    # 7. Confirm seed banks are actually distinct
    # --------------------------------------------------------

    seed_pair_distinctness = {}


    for left, right in [
        (42, 43),
        (42, 44),
        (43, 44),
    ]:

        sentence_equal = bool(
            np.array_equal(
                banks[
                    left
                ][
                    "sentence"
                ],
                banks[
                    right
                ][
                    "sentence"
                ],
            )
        )


        mean_equal = bool(
            np.array_equal(
                banks[
                    left
                ][
                    "mean_raw"
                ],
                banks[
                    right
                ][
                    "mean_raw"
                ],
            )
        )


        l2_equal = bool(
            np.array_equal(
                banks[
                    left
                ][
                    "profile_l2"
                ],
                banks[
                    right
                ][
                    "profile_l2"
                ],
            )
        )


        if (
            sentence_equal
            or
            mean_equal
            or
            l2_equal
        ):

            raise RuntimeError(
                f"Unexpected exact bank equality "
                f"between seed {left} and "
                f"seed {right}"
            )


        seed_pair_distinctness[
            f"{left}_{right}"
        ] = {
            "sentence_bank_exact_equal":
                False,

            "profile_mean_bank_exact_equal":
                False,

            "profile_l2_bank_exact_equal":
                False,
        }


    # --------------------------------------------------------
    # 8. Cross-seed corresponding-profile statistics
    # --------------------------------------------------------

    cross_seed_rows = []


    profile_arrays = {
        seed:
            np.asarray(
                banks[
                    seed
                ][
                    "profile_l2"
                ],
                dtype=np.float64,
            )
        for seed in SEEDS
    }


    cos_42_43 = np.einsum(
        "ij,ij->i",
        profile_arrays[42],
        profile_arrays[43],
    )

    cos_42_44 = np.einsum(
        "ij,ij->i",
        profile_arrays[42],
        profile_arrays[44],
    )

    cos_43_44 = np.einsum(
        "ij,ij->i",
        profile_arrays[43],
        profile_arrays[44],
    )


    dist_42_43 = np.linalg.norm(
        profile_arrays[42]
        -
        profile_arrays[43],
        axis=1,
    )

    dist_42_44 = np.linalg.norm(
        profile_arrays[42]
        -
        profile_arrays[44],
        axis=1,
    )

    dist_43_44 = np.linalg.norm(
        profile_arrays[43]
        -
        profile_arrays[44],
        axis=1,
    )


    all_cross_values = [
        cos_42_43,
        cos_42_44,
        cos_43_44,
        dist_42_43,
        dist_42_44,
        dist_43_44,
    ]


    if not all(
        np.isfinite(
            value
        ).all()
        for value
        in all_cross_values
    ):

        raise RuntimeError(
            "Non-finite cross-seed similarity value"
        )


    for profile_row in range(
        PROFILE_COUNT
    ):

        cross_seed_rows.append(
            {
                "profile_row":
                    profile_row,

                "profile_hash":
                    profile_index[
                        profile_row
                    ][
                        "profile_hash"
                    ],

                "source_split":
                    profile_index[
                        profile_row
                    ][
                        "source_split"
                    ],

                "cosine_42_43":
                    float(
                        cos_42_43[
                            profile_row
                        ]
                    ),

                "cosine_42_44":
                    float(
                        cos_42_44[
                            profile_row
                        ]
                    ),

                "cosine_43_44":
                    float(
                        cos_43_44[
                            profile_row
                        ]
                    ),

                "euclidean_42_43":
                    float(
                        dist_42_43[
                            profile_row
                        ]
                    ),

                "euclidean_42_44":
                    float(
                        dist_42_44[
                            profile_row
                        ]
                    ),

                "euclidean_43_44":
                    float(
                        dist_43_44[
                            profile_row
                        ]
                    ),
            }
        )


    cross_seed_summary = {}


    pair_arrays = {
        "42_43": {
            "cosine":
                cos_42_43,

            "euclidean":
                dist_42_43,
        },

        "42_44": {
            "cosine":
                cos_42_44,

            "euclidean":
                dist_42_44,
        },

        "43_44": {
            "cosine":
                cos_43_44,

            "euclidean":
                dist_43_44,
        },
    }


    for pair_name, values in (
        pair_arrays.items()
    ):

        cross_seed_summary[
            pair_name
        ] = {
            "ALL": {
                "cosine":
                    describe(
                        values[
                            "cosine"
                        ]
                    ),

                "euclidean":
                    describe(
                        values[
                            "euclidean"
                        ]
                    ),

                "negative_cosine_count":
                    int(
                        np.sum(
                            values[
                                "cosine"
                            ]
                            <
                            0
                        )
                    ),
            }
        }


        for split_name in [
            "SOURCE_TRAIN",
            "SOURCE_DEV",
            "SOURCE_TEST",
        ]:

            indices = np.array(
                [
                    i
                    for i, row
                    in enumerate(
                        profile_index
                    )
                    if row[
                        "source_split"
                    ]
                    ==
                    split_name
                ],
                dtype=np.int64,
            )


            cross_seed_summary[
                pair_name
            ][
                split_name
            ] = {
                "cosine":
                    describe(
                        values[
                            "cosine"
                        ][
                            indices
                        ]
                    ),

                "euclidean":
                    describe(
                        values[
                            "euclidean"
                        ][
                            indices
                        ]
                    ),

                "negative_cosine_count":
                    int(
                        np.sum(
                            values[
                                "cosine"
                            ][
                                indices
                            ]
                            <
                            0
                        )
                    ),
            }


    # --------------------------------------------------------
    # 9. Save detailed CSVs
    # --------------------------------------------------------

    profile_columns = [
        "profile_row",
        "profile_hash",
        "source_split",
        "sentence_count",

        "seed42_mean_bit_exact",
        "seed42_l2_bit_exact",
        "seed42_pre_l2_norm",
        "seed42_unit_norm_error",

        "seed43_mean_bit_exact",
        "seed43_l2_bit_exact",
        "seed43_pre_l2_norm",
        "seed43_unit_norm_error",

        "seed44_mean_bit_exact",
        "seed44_l2_bit_exact",
        "seed44_pre_l2_norm",
        "seed44_unit_norm_error",
    ]


    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=profile_columns,
        lineterminator="\n",
    )

    writer.writeheader()

    for row in profile_integrity_rows:

        writer.writerow(
            {
                column:
                    row[
                        column
                    ]
                for column
                in profile_columns
            }
        )


    atomic_write_text(
        PROFILE_AUDIT_CSV,
        buffer.getvalue(),
    )


    cross_columns = [
        "profile_row",
        "profile_hash",
        "source_split",
        "cosine_42_43",
        "cosine_42_44",
        "cosine_43_44",
        "euclidean_42_43",
        "euclidean_42_44",
        "euclidean_43_44",
    ]


    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=cross_columns,
        lineterminator="\n",
    )

    writer.writeheader()

    for row in cross_seed_rows:

        writer.writerow(
            {
                column:
                    row[
                        column
                    ]
                for column
                in cross_columns
            }
        )


    atomic_write_text(
        CROSS_SEED_CSV,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # 10. Final machine audit
    # --------------------------------------------------------

    seed_integrity = {}


    for seed in SEEDS:

        seed_integrity[
            str(seed)
        ] = {
            "profile_mean_exact_reconstruction":
                f"{banks[seed]['mean_exact_count']}/{PROFILE_COUNT}",

            "profile_l2_exact_reconstruction":
                f"{banks[seed]['l2_exact_count']}/{PROFILE_COUNT}",

            "max_profile_mean_absolute_difference":
                banks[
                    seed
                ][
                    "max_mean_abs_diff"
                ],

            "max_profile_l2_absolute_difference":
                banks[
                    seed
                ][
                    "max_l2_abs_diff"
                ],

            "max_unit_norm_error":
                banks[
                    seed
                ][
                    "max_unit_error"
                ],

            "duplicate_vectors":
                duplicate_checks[
                    str(seed)
                ],

            "split_statistics":
                split_stats[
                    str(seed)
                ],

            "metadata_path_resolution":
                metadata_path_status[
                    str(seed)
                ],
        }


    result = {
        "status":
            "PASS",

        "version":
            "C2.02_V001",

        "upstream": {
            "bank_manifest": {
                "path":
                    str(
                        BANK_MANIFEST
                    ),

                "sha256":
                    bank_manifest_sha,
            },

            "profile_index": {
                "path":
                    str(
                        PROFILE_INDEX
                    ),

                "sha256":
                    profile_index_sha,
            },

            "sentence_index": {
                "path":
                    str(
                        SENTENCE_INDEX
                    ),

                "sha256":
                    sentence_index_sha,
            },

            "registry": {
                "path":
                    str(
                        REGISTRY
                    ),

                "sha256":
                    registry_sha,
            },

            "C2_01_lock": {
                "path":
                    str(
                        C2_01_LOCK
                    ),

                "sha256":
                    c2_lock_sha,
            },

            "C2_01_decision": {
                "path":
                    str(
                        C2_01_DECISION
                    ),

                "sha256":
                    c2_decision_sha,
            },

            "C2_01R_recovery": {
                "json_path":
                    str(
                        RECOVERY_JSON
                    ),

                "json_sha256":
                    recovery_json_sha,

                "decision_path":
                    str(
                        RECOVERY_DECISION
                    ),

                "decision_sha256":
                    recovery_decision_sha,
            },
        },

        "index_integrity": {
            "profiles":
                PROFILE_COUNT,

            "sentences":
                SENTENCE_COUNT,

            "profile_rows_sequential":
                True,

            "sentence_rows_sequential":
                True,

            "profile_slices_contiguous":
                True,

            "registry_profile_hashes_exact":
                True,

            "registry_sentence_hashes_exact":
                True,

            "source_split_counts":
                dict(
                    split_counts
                ),
        },

        "seed_integrity":
            seed_integrity,

        "seed_pair_distinctness":
            seed_pair_distinctness,

        "cross_seed_corresponding_profile_statistics":
            cross_seed_summary,

        "metadata_path_note": {
            "scientific_effect":
                "NONE",

            "rule":
                (
                    "The promoted bank files and their "
                    "verified SHA-256 values are authoritative. "
                    "An embedded metadata path string that "
                    "still references the former staging "
                    "directory is recorded as a non-scientific "
                    "path-string artifact and is not edited."
                ),
        },

        "generated_artifacts": {
            "profile_integrity_csv": {
                "path":
                    str(
                        PROFILE_AUDIT_CSV
                    ),

                "sha256":
                    sha256_path(
                        PROFILE_AUDIT_CSV
                    ),
            },

            "cross_seed_similarity_csv": {
                "path":
                    str(
                        CROSS_SEED_CSV
                    ),

                "sha256":
                    sha256_path(
                        CROSS_SEED_CSV
                    ),
            },
        },

        "safety": {
            "model_loaded":
                False,

            "embeddings_generated":
                False,

            "training_performed":
                False,

            "existing_persona_bank_modified":
                False,

            "SOURCE_TEST_responses_used":
                False,

            "DailyDialog_used":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        result,
    )


    # --------------------------------------------------------
    # 11. Human-readable audit
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C2.02 PERSONA BANK INTEGRITY + SEED AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS=PASS"
    )

    lines.append("")

    lines.append(
        "INDEX INTEGRITY"
    )

    lines.append("-" * 100)

    lines.append(
        "profiles=4743"
    )

    lines.append(
        "sentences=20237"
    )

    lines.append(
        "profile_rows_sequential=True"
    )

    lines.append(
        "sentence_rows_sequential=True"
    )

    lines.append(
        "profile_slices_contiguous=True"
    )

    lines.append(
        "registry_profile_hashes_exact=True"
    )

    lines.append(
        "registry_sentence_hashes_exact=True"
    )

    lines.append("")


    for seed in SEEDS:

        x = seed_integrity[
            str(seed)
        ]

        lines.append(
            f"[SEED {seed}]"
        )

        lines.append(
            "profile_mean_exact_reconstruction="
            f"{x['profile_mean_exact_reconstruction']}"
        )

        lines.append(
            "profile_l2_exact_reconstruction="
            f"{x['profile_l2_exact_reconstruction']}"
        )

        lines.append(
            "max_profile_mean_absolute_difference="
            f"{x['max_profile_mean_absolute_difference']}"
        )

        lines.append(
            "max_profile_l2_absolute_difference="
            f"{x['max_profile_l2_absolute_difference']}"
        )

        lines.append(
            "max_unit_norm_error="
            f"{x['max_unit_norm_error']}"
        )

        lines.append(
            "sentence_exact_duplicate_groups="
            f"{x['duplicate_vectors']['sentence_zp_raw']['duplicate_group_count']}"
        )

        lines.append(
            "profile_l2_exact_duplicate_groups="
            f"{x['duplicate_vectors']['profile_zp_l2']['duplicate_group_count']}"
        )

        lines.append("")


    lines.append(
        "SEED BANK DISTINCTNESS"
    )

    lines.append("-" * 100)

    for pair_name, values in (
        seed_pair_distinctness.items()
    ):

        lines.append(
            f"{pair_name}_profile_l2_exact_equal="
            f"{values['profile_l2_bank_exact_equal']}"
        )


    lines.append("")

    lines.append(
        "CROSS-SEED CORRESPONDING PROFILE COSINE"
    )

    lines.append("-" * 100)


    for pair_name in [
        "42_43",
        "42_44",
        "43_44",
    ]:

        stats = (
            cross_seed_summary[
                pair_name
            ][
                "ALL"
            ][
                "cosine"
            ]
        )

        lines.append(
            f"{pair_name}: "
            f"mean={stats['mean']:.8f} "
            f"sample_sd={stats['sample_sd']:.8f} "
            f"min={stats['min']:.8f} "
            f"median={stats['median']:.8f} "
            f"max={stats['max']:.8f}"
        )


    lines.append("")

    lines.append(
        "METADATA PATH HANDLING"
    )

    lines.append("-" * 100)

    for seed in SEEDS:

        for rep_key, info in (
            metadata_path_status[
                str(seed)
            ].items()
        ):

            lines.append(
                f"seed{seed}_{rep_key}_path_status="
                f"{info['status']}"
            )


    lines.append("")

    lines.append(
        "existing_persona_bank_modified=False"
    )

    lines.append(
        "embeddings_generated=False"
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
    # 12. Lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C2.02_V001",

        "bank_directory":
            str(
                BANK
            ),

        "bank_manifest_sha256":
            bank_manifest_sha,

        "profiles":
            PROFILE_COUNT,

        "sentences":
            SENTENCE_COUNT,

        "seeds":
            SEEDS,

        "integrity_contract": {
            "profile_index_registry_exact":
                True,

            "sentence_index_registry_exact":
                True,

            "profile_mean_reconstruction":
                "BIT_EXACT_ALL_PROFILES_ALL_SEEDS",

            "profile_l2_reconstruction":
                "BIT_EXACT_ALL_PROFILES_ALL_SEEDS",

            "profile_l2_unit_norm_tolerance":
                1e-5,

            "seed_banks_distinct":
                True,

            "matched_seed_downstream_rule":
                True,
        },

        "metadata_path_authority": {
            "authoritative":
                (
                    "promoted BANK directory + "
                    "locked SHA-256"
                ),

            "non_authoritative":
                (
                    "pre-promotion absolute path "
                    "string embedded in seed metadata"
                ),

            "existing_metadata_edited":
                False,
        },

        "matched_seed_rule": {
            "42":
                "seed42/profile_zp_l2.npy",

            "43":
                "seed43/profile_zp_l2.npy",

            "44":
                "seed44/profile_zp_l2.npy",
        },

        "cross_seed_mixing":
            "PROHIBITED",
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = [
        "C2.02 PERSONA BANK INTEGRITY LOCK",
        "VERSION=V001",
        "=" * 100,
        "FINAL_STATUS=LOCKED_PASS",
        "",
        "profiles=4743",
        "sentences=20237",
        "seeds=42,43,44",
        "",
        "profile_index_registry_exact=True",
        "sentence_index_registry_exact=True",
        "profile_mean_reconstruction=BIT_EXACT_ALL_PROFILES_ALL_SEEDS",
        "profile_l2_reconstruction=BIT_EXACT_ALL_PROFILES_ALL_SEEDS",
        "seed_banks_distinct=True",
        "",
        "MATCHED-SEED RULE",
        "seed42 downstream -> seed42/profile_zp_l2.npy",
        "seed43 downstream -> seed43/profile_zp_l2.npy",
        "seed44 downstream -> seed44/profile_zp_l2.npy",
        "cross_seed_mixing=PROHIBITED",
        "",
        "Metadata absolute path strings written before staging promotion are non-authoritative.",
        "Promoted files plus locked SHA-256 values are authoritative.",
        "existing_C2_01_metadata_edited=False",
    ]


    atomic_write_text(
        LOCK_TXT,
        "\n".join(
            lock_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 13. Decision
    # --------------------------------------------------------

    decision_lines = [
        "C2.02 PERSONA BANK INTEGRITY DECISION V001",
        "=" * 100,
        "FINAL=PASS",
        "All 4743 profile means reconstruct bit-exactly from the 20237 saved sentence-level z_p vectors for seeds 42/43/44.",
        "All 4743 L2-normalized profile vectors reconstruct bit-exactly from their saved raw profile means for seeds 42/43/44.",
        "Profile/sentence indices are exactly consistent with the frozen C2.00 source persona registry.",
        "All three seed-specific persona banks are distinct and remain tied to their matching canonical seed.",
        "Exact-vector duplication and cross-seed corresponding-profile statistics have been audited and saved.",
        "Any stale pre-promotion staging path string inside metadata is treated only as a non-scientific metadata-path artifact; promoted files and SHA-256 values remain authoritative.",
        "No existing bank artifact was modified and no embedding was regenerated.",
        "",
        "C2_STATUS=CLOSED_PASS",
        "NEXT=C3_00_TARGET_CONTEXT_RESPONSE_REGISTRY",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 14. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C2.02 KEY RESULTS"
    )

    print("-" * 100)


    for seed in SEEDS:

        x = seed_integrity[
            str(seed)
        ]

        print(
            f"seed={seed} "
            f"mean_exact={x['profile_mean_exact_reconstruction']} "
            f"l2_exact={x['profile_l2_exact_reconstruction']} "
            f"max_unit_error={x['max_unit_norm_error']} "
            f"profile_duplicate_groups="
            f"{x['duplicate_vectors']['profile_zp_l2']['duplicate_group_count']}"
        )


    for pair_name in [
        "42_43",
        "42_44",
        "43_44",
    ]:

        stats = (
            cross_seed_summary[
                pair_name
            ][
                "ALL"
            ][
                "cosine"
            ]
        )

        print(
            f"cross_seed={pair_name} "
            f"cos_mean={stats['mean']} "
            f"cos_sd={stats['sample_sd']} "
            f"cos_min={stats['min']} "
            f"cos_max={stats['max']}"
        )


    print("")

    print(
        "profile_audit_csv_sha256="
        + sha256_path(
            PROFILE_AUDIT_CSV
        )
    )

    print(
        "cross_seed_csv_sha256="
        + sha256_path(
            CROSS_SEED_CSV
        )
    )

    print(
        "audit_json_sha256="
        + sha256_path(
            AUDIT_JSON
        )
    )

    print(
        "audit_txt_sha256="
        + sha256_path(
            AUDIT_TXT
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
        "C2.02 PERSONA BANK INTEGRITY AUDIT FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
