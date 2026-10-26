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

import numpy as np
import torch
import torch.nn.functional as F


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

AUDIT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
CACHE = CDPT / "05_CACHE"
SUMMARY = CDPT / "07_SUMMARY"


BANK = (
    CACHE
    / "C3_TARGET_CONTENT_BANK_V001"
)

BANK_MANIFEST = (
    BANK
    / "BANK_MANIFEST_V001.json"
)

EXPECTED_BANK_MANIFEST_SHA = (
    "b3456dc02a068a3e5913f860c9ae0059f706aaa145e093713cc54e5cd6fba37c"
)


# ============================================================
# C3.01B row authority
# ============================================================

CONTENT_REGISTRY = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_REGISTRY_V001.jsonl"
)

EXPECTED_CONTENT_REGISTRY_SHA = (
    "81bd5e371aa5bd64649ff5518ad23c885ff1fc58d9cac6eea841953c7108a95d"
)

CONTENT_INDEX = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_INDEX_V001.tsv"
)

EXPECTED_CONTENT_INDEX_SHA = (
    "78d53a3e2e5f36d29a070e4fa67a15d518bb5ec06023a783a4d88e0e88ffe4a6"
)

C301B_LOCK = (
    PROTOCOL
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_LOCK_V001.json"
)

EXPECTED_C301B_LOCK_SHA = (
    "96c7b3f32806c931da68cb5ee92d306ecf9c5a699602cfc60c06218434a2f9d2"
)


# ============================================================
# C3.02 authorities
# ============================================================

C302_AUDIT = (
    AUDIT
    / "C3_02_TARGET_CONTENT_BANK_AUDIT_V001.json"
)

EXPECTED_C302_AUDIT_SHA = (
    "13f430cb7776fa3abc71c60c473b98cec1d5fe57d7afe7e87b31ad2843602c8a"
)

C302_LOCK = (
    PROTOCOL
    / "C3_02_TARGET_CONTENT_BANK_LOCK_V001.json"
)

EXPECTED_C302_LOCK_SHA = (
    "255784d045374dff5bf030019f766167080c6b324e71a9003d247d2aa5a05b20"
)

C302_DECISION = (
    SUMMARY
    / "C3_02_TARGET_CONTENT_BANK_DECISION_V001.txt"
)

EXPECTED_C302_DECISION_SHA = (
    "96e055df48a815926b298b5290b0bc0042e64c70e1a6b4821b99b9cfcf43ddae"
)


# ============================================================
# Frozen topology
# ============================================================

SEEDS = [42, 43, 44]

EXPECTED_COUNTS = {
    "TARGET_TRAIN": 76053,
    "TARGET_DEV": 5577,
    "TARGET_TEST": 4862,
}

TOTAL = 86492
DIM = 128

EXPECTED_TRUNCATED = 19


# ============================================================
# Immutable C3.02 seed artifact hashes
# ============================================================

EXPECTED_SEED_HASHES = {
    42: {
        "target_zc_raw.npy":
            "8aa85cc3da90b3a54547afa24008d8e114408708c0c6e2b8bc5f647a019c58c5",

        "target_zc_normalized.npy":
            "37ca8699ec2bc9d33c193a32d54ec8a8a51484bf27df5548e5e8f0215b8f13a5",

        "metadata.json":
            "fe068e83ce3c86aeee43fcf558057e8f4394ca6d564ca52a5ef04ae6a03e1005",
    },

    43: {
        "target_zc_raw.npy":
            "76d7ce87f86a2894fb58f73d00b634eefa425be588f50aa57a80e4a7ab3fd787",

        "target_zc_normalized.npy":
            "2d6562f7058488ee92f33922131275207e33b4d684432b477f27954d336a43d8",

        "metadata.json":
            "999993058c716b0f63ac07df168dd2c0c78b18d1cf83446a6a4b39c061a1a62a",
    },

    44: {
        "target_zc_raw.npy":
            "a4768b3aa28f7347eddffb74e0669a669a2b5e6812ac521bee655680e98a5063",

        "target_zc_normalized.npy":
            "4f629054f935c833fac3e2efe2f1f2b55402f88a359504d661b34ec8b3141c98",

        "metadata.json":
            "977de4a347af8789aee321e909d959363b02b9c47e68d3466e3d8a9e60b8cb50",
    },
}


# ============================================================
# Outputs
# ============================================================

AUDIT_JSON = (
    AUDIT
    / "C3_03_TARGET_CONTENT_BANK_INTEGRITY_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C3_03_TARGET_CONTENT_BANK_INTEGRITY_AUDIT_V001.txt"
)

CROSS_SEED_CSV = (
    AUDIT
    / "C3_03_TARGET_CONTENT_CROSS_SEED_SIMILARITY_V001.csv"
)

LOCK_JSON = (
    PROTOCOL
    / "C3_03_TARGET_CONTENT_BANK_INTEGRITY_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C3_03_TARGET_CONTENT_BANK_INTEGRITY_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_03_TARGET_CONTENT_BANK_INTEGRITY_DECISION_V001.txt"
)

FINAL_OUTPUTS = [
    AUDIT_JSON,
    AUDIT_TXT,
    CROSS_SEED_CSV,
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

            h.update(block)

    return h.hexdigest()


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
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

    actual = sha256_path(path)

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


def describe(values):

    x = np.asarray(
        values,
        dtype=np.float64,
    )

    if x.ndim != 1 or len(x) == 0:

        raise RuntimeError(
            "describe() requires "
            "non-empty 1-D values"
        )

    if not np.isfinite(x).all():

        raise RuntimeError(
            "describe() received "
            "non-finite values"
        )

    return {
        "n":
            int(len(x)),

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


def exact_duplicate_summary(array):

    groups = defaultdict(list)

    for index in range(
        array.shape[0]
    ):

        row_bytes = (
            np.ascontiguousarray(
                array[index]
            )
            .tobytes()
        )

        digest = hashlib.sha256(
            row_bytes
        ).hexdigest()

        groups[
            digest
        ].append(index)

    duplicate_groups = [
        indices
        for indices
        in groups.values()
        if len(indices) > 1
    ]

    duplicate_groups.sort(
        key=lambda x: (
            -len(x),
            x[0],
        )
    )

    # Confirm there was no SHA collision.
    for indices in duplicate_groups:

        reference = (
            np.ascontiguousarray(
                array[
                    indices[0]
                ]
            )
            .tobytes()
        )

        for index in indices[1:]:

            candidate = (
                np.ascontiguousarray(
                    array[index]
                )
                .tobytes()
            )

            if candidate != reference:

                raise RuntimeError(
                    "Unexpected SHA collision "
                    "in vector audit"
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
    }


# ============================================================
# C3.01B registry/index alignment
# ============================================================

def load_registry_and_index():

    registry = []

    split_counts = Counter()

    content_groups = defaultdict(
        list
    )


    with CONTENT_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_row, line in enumerate(f):

            row = json.loads(line)

            if int(
                row[
                    "content_row"
                ]
            ) != expected_row:

                raise RuntimeError(
                    "Non-sequential content_row "
                    f"at {expected_row}"
                )

            if int(
                row[
                    "resolved_example_row"
                ]
            ) != expected_row:

                raise RuntimeError(
                    "Resolved/content row "
                    f"misalignment at "
                    f"{expected_row}"
                )

            text = row[
                "content_input_text"
            ]

            if (
                sha256_text(text)
                !=
                row[
                    "content_input_sha256"
                ]
            ):

                raise RuntimeError(
                    "Content text SHA mismatch "
                    f"at row {expected_row}"
                )

            split = row[
                "target_split"
            ]

            if split not in EXPECTED_COUNTS:

                raise RuntimeError(
                    f"Unexpected split {split}"
                )

            registry.append(row)

            split_counts[
                split
            ] += 1

            content_groups[
                row[
                    "content_input_sha256"
                ]
            ].append(
                expected_row
            )


    if len(registry) != TOTAL:

        raise RuntimeError(
            f"Registry count changed: "
            f"{len(registry)}"
        )


    if dict(
        split_counts
    ) != EXPECTED_COUNTS:

        raise RuntimeError(
            "Registry split topology changed"
        )


    # --------------------------------------------------------
    # Compact index alignment
    # --------------------------------------------------------

    with CONTENT_INDEX.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t",
        )

        expected_fields = [
            "content_row",
            "resolved_example_row",
            "original_example_row",
            "example_id",
            "target_split",
            "official_split",
            "official_dialogue_index",
            "target_turn_index",
            "content_source_turn_index",
            "raw_latest_context_sha256",
            "content_input_sha256",
            "content_input_character_count",
        ]

        if (
            reader.fieldnames
            !=
            expected_fields
        ):

            raise RuntimeError(
                "C3.01B content index "
                "schema changed"
            )

        count = 0

        for index_row, row in enumerate(
            reader
        ):

            if index_row >= len(
                registry
            ):

                raise RuntimeError(
                    "Content index has too "
                    "many rows"
                )

            reference = registry[
                index_row
            ]

            if int(
                row[
                    "content_row"
                ]
            ) != index_row:

                raise RuntimeError(
                    f"Content index row order "
                    f"failure at {index_row}"
                )

            if (
                row[
                    "example_id"
                ]
                !=
                reference[
                    "example_id"
                ]
            ):

                raise RuntimeError(
                    f"example_id index "
                    f"misalignment at "
                    f"{index_row}"
                )

            if (
                row[
                    "target_split"
                ]
                !=
                reference[
                    "target_split"
                ]
            ):

                raise RuntimeError(
                    f"split index misalignment "
                    f"at {index_row}"
                )

            if (
                row[
                    "content_input_sha256"
                ]
                !=
                reference[
                    "content_input_sha256"
                ]
            ):

                raise RuntimeError(
                    f"content SHA index "
                    f"misalignment at "
                    f"{index_row}"
                )

            count += 1


    if count != TOTAL:

        raise RuntimeError(
            f"Content index count changed: "
            f"{count}"
        )


    return (
        registry,
        content_groups,
    )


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
            "C3.03 V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    if not BANK.exists():

        raise RuntimeError(
            f"Missing C3 content bank: "
            f"{BANK}"
        )


    staging = Path(
        str(BANK)
        +
        ".staging"
    )

    if staging.exists():

        raise RuntimeError(
            f"Unexpected leftover "
            f"staging directory: "
            f"{staging}"
        )


    # --------------------------------------------------------
    # Verify immutable upstream files
    # --------------------------------------------------------

    bank_manifest_sha = verify_file(
        BANK_MANIFEST,
        EXPECTED_BANK_MANIFEST_SHA,
        "C3.02 bank manifest",
    )

    content_registry_sha = verify_file(
        CONTENT_REGISTRY,
        EXPECTED_CONTENT_REGISTRY_SHA,
        "C3.01B content registry",
    )

    content_index_sha = verify_file(
        CONTENT_INDEX,
        EXPECTED_CONTENT_INDEX_SHA,
        "C3.01B content index",
    )

    c301b_lock_sha = verify_file(
        C301B_LOCK,
        EXPECTED_C301B_LOCK_SHA,
        "C3.01B lock",
    )

    c302_audit_sha = verify_file(
        C302_AUDIT,
        EXPECTED_C302_AUDIT_SHA,
        "C3.02 audit",
    )

    c302_lock_sha = verify_file(
        C302_LOCK,
        EXPECTED_C302_LOCK_SHA,
        "C3.02 lock",
    )

    c302_decision_sha = verify_file(
        C302_DECISION,
        EXPECTED_C302_DECISION_SHA,
        "C3.02 decision",
    )


    if (
        "FINAL=PASS"
        not in
        C302_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C3.02 decision is not PASS"
        )


    c302_lock = json.loads(
        C302_LOCK.read_text(
            encoding="utf-8",
        )
    )

    if (
        c302_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "C3.02 lock is not "
            "LOCKED_PASS"
        )


    if (
        c302_lock[
            "example_counts"
        ]
        !=
        EXPECTED_COUNTS
    ):

        raise RuntimeError(
            "C3.02 example topology changed"
        )


    if int(
        c302_lock[
            "total_examples"
        ]
    ) != TOTAL:

        raise RuntimeError(
            "C3.02 total changed"
        )


    if (
        c302_lock[
            "downstream_primary_content_representation"
        ]
        !=
        "z_c_normalized"
    ):

        raise RuntimeError(
            "Primary content representation "
            "changed"
        )


    manifest = json.loads(
        BANK_MANIFEST.read_text(
            encoding="utf-8",
        )
    )


    if (
        manifest.get(
            "status"
        )
        !=
        "PASS"
    ):

        raise RuntimeError(
            "C3.02 bank manifest "
            "is not PASS"
        )


    if (
        manifest.get(
            "version"
        )
        !=
        "C3.02_V001"
    ):

        raise RuntimeError(
            "Unexpected bank version"
        )


    if (
        manifest[
            "counts"
        ]
        !=
        {
            **EXPECTED_COUNTS,
            "TOTAL": TOTAL,
        }
    ):

        raise RuntimeError(
            "Bank-manifest topology changed"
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
            "Bank seed set changed"
        )


    # --------------------------------------------------------
    # Registry/index alignment
    # --------------------------------------------------------

    (
        registry,
        content_groups,
    ) = load_registry_and_index()


    split_indices = {
        split:
            np.array(
                [
                    i
                    for i, row
                    in enumerate(
                        registry
                    )
                    if row[
                        "target_split"
                    ]
                    ==
                    split
                ],
                dtype=np.int64,
            )
        for split
        in EXPECTED_COUNTS
    }


    for split, expected in (
        EXPECTED_COUNTS.items()
    ):

        if (
            len(
                split_indices[
                    split
                ]
            )
            !=
            expected
        ):

            raise RuntimeError(
                f"Split index count "
                f"mismatch: {split}"
            )


    repeated_content_groups = {
        content_hash:
            indices
        for content_hash, indices
        in content_groups.items()
        if len(indices) > 1
    }


    # --------------------------------------------------------
    # Verify seed banks
    # --------------------------------------------------------

    arrays = {}

    seed_integrity = {}

    metadata_path_status = {}


    for seed in SEEDS:

        seed_dir = (
            BANK
            /
            f"seed{seed}"
        )


        for filename, expected_sha in (
            EXPECTED_SEED_HASHES[
                seed
            ].items()
        ):

            verify_file(
                seed_dir
                /
                filename,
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
                "target_zc_raw_sha256"
            ]
            !=
            EXPECTED_SEED_HASHES[
                seed
            ][
                "target_zc_raw.npy"
            ]
        ):

            raise RuntimeError(
                f"Manifest raw SHA "
                f"mismatch seed {seed}"
            )


        if (
            seed_manifest[
                "target_zc_normalized_sha256"
            ]
            !=
            EXPECTED_SEED_HASHES[
                seed
            ][
                "target_zc_normalized.npy"
            ]
        ):

            raise RuntimeError(
                f"Manifest normalized SHA "
                f"mismatch seed {seed}"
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
                f"Manifest metadata SHA "
                f"mismatch seed {seed}"
            )


        raw_path = (
            seed_dir
            /
            "target_zc_raw.npy"
        )

        norm_path = (
            seed_dir
            /
            "target_zc_normalized.npy"
        )

        metadata_path = (
            seed_dir
            /
            "metadata.json"
        )


        raw = np.load(
            raw_path,
            allow_pickle=False,
            mmap_mode="r",
        )

        normalized = np.load(
            norm_path,
            allow_pickle=False,
            mmap_mode="r",
        )


        if raw.shape != (
            TOTAL,
            DIM,
        ):

            raise RuntimeError(
                f"Raw shape mismatch "
                f"seed {seed}: "
                f"{raw.shape}"
            )


        if normalized.shape != (
            TOTAL,
            DIM,
        ):

            raise RuntimeError(
                f"Normalized shape mismatch "
                f"seed {seed}: "
                f"{normalized.shape}"
            )


        if (
            raw.dtype
            !=
            np.float32
            or
            normalized.dtype
            !=
            np.float32
        ):

            raise RuntimeError(
                f"Dtype mismatch seed {seed}"
            )


        if not np.isfinite(
            raw
        ).all():

            raise RuntimeError(
                f"Non-finite raw z_c "
                f"seed {seed}"
            )


        if not np.isfinite(
            normalized
        ).all():

            raise RuntimeError(
                f"Non-finite normalized "
                f"z_c seed {seed}"
            )


        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8",
            )
        )


        if (
            metadata.get(
                "status"
            )
            !=
            "PASS"
        ):

            raise RuntimeError(
                f"Metadata not PASS "
                f"seed {seed}"
            )


        if int(
            metadata[
                "seed"
            ]
        ) != seed:

            raise RuntimeError(
                f"Metadata seed mismatch "
                f"for seed {seed}"
            )


        if (
            int(
                metadata[
                    "token_length_audit"
                ][
                    "examples_exceeding_max_length"
                ]
            )
            !=
            EXPECTED_TRUNCATED
        ):

            raise RuntimeError(
                f"Truncation count changed "
                f"seed {seed}"
            )


        if (
            metadata[
                "normalized_reconstruction"
            ]
            !=
            "BIT_EXACT_ALL_ROWS"
        ):

            raise RuntimeError(
                f"C3.02 normalized "
                f"reconstruction contract "
                f"changed seed {seed}"
            )


        # -----------------------------------------------
        # Entire-bank bit-exact reconstruction
        # -----------------------------------------------

        reconstruction_failures = 0

        for start in range(
            0,
            TOTAL,
            4096,
        ):

            end = min(
                start + 4096,
                TOTAL,
            )

            raw_block = torch.from_numpy(
                np.array(
                    raw[
                        start:end
                    ],
                    dtype=np.float32,
                    copy=True,
                )
            )

            reconstructed = (
                F.normalize(
                    raw_block,
                    p=2,
                    dim=1,
                )
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )


            saved = np.array(
                normalized[
                    start:end
                ],
                dtype=np.float32,
                copy=True,
            )


            if (
                reconstructed.tobytes()
                !=
                saved.tobytes()
            ):

                reconstruction_failures += 1


        if reconstruction_failures:

            raise RuntimeError(
                f"Normalized reconstruction "
                f"failure seed {seed}"
            )


        norms = np.linalg.norm(
            np.asarray(
                normalized,
                dtype=np.float64,
            ),
            axis=1,
        )


        max_unit_error = float(
            np.max(
                np.abs(
                    norms
                    -
                    1.0
                )
            )
        )


        if max_unit_error > 1e-5:

            raise RuntimeError(
                f"Unit norm error too large "
                f"seed {seed}: "
                f"{max_unit_error}"
            )


        raw_norms = np.linalg.norm(
            np.asarray(
                raw,
                dtype=np.float64,
            ),
            axis=1,
        )


        # -----------------------------------------------
        # Duplicate-vector audit
        # -----------------------------------------------

        raw_duplicate_summary = (
            exact_duplicate_summary(
                raw
            )
        )

        normalized_duplicate_summary = (
            exact_duplicate_summary(
                normalized
            )
        )


        # -----------------------------------------------
        # Same content-input -> same exact vector?
        #
        # Diagnostic only. This is not required to pass:
        # different batch sequence lengths can produce
        # tiny floating-point implementation differences.
        # -----------------------------------------------

        repeated_groups_all_bit_exact = 0

        repeated_groups_not_bit_exact = 0

        repeated_examples_total = 0


        for indices in (
            repeated_content_groups.values()
        ):

            repeated_examples_total += (
                len(indices)
            )


            reference = (
                np.ascontiguousarray(
                    normalized[
                        indices[0]
                    ]
                )
                .tobytes()
            )


            all_equal = True


            for index in indices[1:]:

                candidate = (
                    np.ascontiguousarray(
                        normalized[index]
                    )
                    .tobytes()
                )


                if candidate != reference:

                    all_equal = False
                    break


            if all_equal:

                repeated_groups_all_bit_exact += 1

            else:

                repeated_groups_not_bit_exact += 1


        # -----------------------------------------------
        # Split-wise statistics
        # -----------------------------------------------

        split_stats = {}


        for split in [
            "TARGET_TRAIN",
            "TARGET_DEV",
            "TARGET_TEST",
        ]:

            indices = (
                split_indices[
                    split
                ]
            )


            split_raw_norms = (
                raw_norms[
                    indices
                ]
            )

            split_norms = (
                norms[
                    indices
                ]
            )


            normalized_block = (
                np.asarray(
                    normalized[
                        indices
                    ],
                    dtype=np.float64,
                )
            )


            centroid = np.mean(
                normalized_block,
                axis=0,
            )


            centroid_norm = float(
                np.linalg.norm(
                    centroid
                )
            )


            split_stats[
                split
            ] = {
                "examples":
                    int(
                        len(indices)
                    ),

                "raw_norm":
                    describe(
                        split_raw_norms
                    ),

                "normalized_norm":
                    describe(
                        split_norms
                    ),

                "normalized_centroid_norm":
                    centroid_norm,
            }


        # -----------------------------------------------
        # Metadata pre-promotion path handling
        # -----------------------------------------------

        metadata_path_status[
            str(seed)
        ] = {}


        for rep_key, promoted_path in [
            (
                "target_zc_raw",
                raw_path,
            ),
            (
                "target_zc_normalized",
                norm_path,
            ),
        ]:

            info = (
                metadata[
                    "representations"
                ][
                    rep_key
                ]
            )


            if (
                info[
                    "sha256"
                ]
                !=
                sha256_path(
                    promoted_path
                )
            ):

                raise RuntimeError(
                    f"Metadata SHA mismatch "
                    f"seed {seed}, "
                    f"{rep_key}"
                )


            recorded = Path(
                info[
                    "path"
                ]
            )


            if recorded.exists():

                if (
                    recorded.resolve()
                    !=
                    promoted_path.resolve()
                ):

                    raise RuntimeError(
                        f"Unexpected existing "
                        f"metadata path "
                        f"seed {seed}: "
                        f"{recorded}"
                    )


                status = (
                    "PROMOTED_PATH_VALID"
                )


            elif (
                "C3_TARGET_CONTENT_BANK_V001.staging"
                in
                str(recorded)
                and
                recorded.name
                ==
                promoted_path.name
            ):

                status = (
                    "STALE_STAGING_PATH_STRING_"
                    "ARTIFACT_HASH_VALID"
                )


            else:

                raise RuntimeError(
                    f"Unrecognized metadata "
                    f"path seed {seed}, "
                    f"{rep_key}: "
                    f"{recorded}"
                )


            metadata_path_status[
                str(seed)
            ][
                rep_key
            ] = {
                "recorded_path":
                    str(recorded),

                "promoted_path":
                    str(
                        promoted_path
                    ),

                "status":
                    status,

                "sha256":
                    sha256_path(
                        promoted_path
                    ),
            }


        arrays[
            seed
        ] = {
            "raw":
                raw,

            "normalized":
                normalized,
        }


        seed_integrity[
            str(seed)
        ] = {
            "shape":
                [
                    TOTAL,
                    DIM,
                ],

            "dtype":
                "float32",

            "finite":
                True,

            "truncated_examples":
                EXPECTED_TRUNCATED,

            "normalized_reconstruction":
                "BIT_EXACT_ALL_ROWS",

            "max_unit_norm_error":
                max_unit_error,

            "raw_exact_duplicate_summary":
                raw_duplicate_summary,

            "normalized_exact_duplicate_summary":
                normalized_duplicate_summary,

            "repeated_content_input_vector_behavior": {
                "repeated_content_hash_groups":
                    len(
                        repeated_content_groups
                    ),

                "examples_in_repeated_content_groups":
                    repeated_examples_total,

                "groups_all_vectors_bit_exact":
                    repeated_groups_all_bit_exact,

                "groups_not_all_vectors_bit_exact":
                    repeated_groups_not_bit_exact,

                "correctness_condition":
                    False,
            },

            "split_statistics":
                split_stats,
        }


    # --------------------------------------------------------
    # Seed-bank distinctness
    # --------------------------------------------------------

    seed_pair_distinctness = {}


    for left, right in [
        (42, 43),
        (42, 44),
        (43, 44),
    ]:

        raw_equal = bool(
            np.array_equal(
                arrays[
                    left
                ][
                    "raw"
                ],
                arrays[
                    right
                ][
                    "raw"
                ],
            )
        )

        normalized_equal = bool(
            np.array_equal(
                arrays[
                    left
                ][
                    "normalized"
                ],
                arrays[
                    right
                ][
                    "normalized"
                ],
            )
        )


        if (
            raw_equal
            or
            normalized_equal
        ):

            raise RuntimeError(
                f"Unexpected exact content-bank "
                f"equality seed {left} "
                f"vs seed {right}"
            )


        seed_pair_distinctness[
            f"{left}_{right}"
        ] = {
            "raw_bank_exact_equal":
                False,

            "normalized_bank_exact_equal":
                False,
        }


    # --------------------------------------------------------
    # Cross-seed corresponding-row similarity
    #
    # No threshold: independent seeds define independent
    # latent coordinate systems.
    # --------------------------------------------------------

    pair_specs = [
        (
            42,
            43,
        ),
        (
            42,
            44,
        ),
        (
            43,
            44,
        ),
    ]


    pair_values = {}


    for left, right in pair_specs:

        cosines = np.empty(
            TOTAL,
            dtype=np.float64,
        )

        distances = np.empty(
            TOTAL,
            dtype=np.float64,
        )


        for start in range(
            0,
            TOTAL,
            4096,
        ):

            end = min(
                start + 4096,
                TOTAL,
            )


            a = np.asarray(
                arrays[
                    left
                ][
                    "normalized"
                ][
                    start:end
                ],
                dtype=np.float64,
            )


            b = np.asarray(
                arrays[
                    right
                ][
                    "normalized"
                ][
                    start:end
                ],
                dtype=np.float64,
            )


            cosines[
                start:end
            ] = np.einsum(
                "ij,ij->i",
                a,
                b,
            )


            distances[
                start:end
            ] = np.linalg.norm(
                a - b,
                axis=1,
            )


        if (
            not np.isfinite(
                cosines
            ).all()
            or
            not np.isfinite(
                distances
            ).all()
        ):

            raise RuntimeError(
                f"Non-finite cross-seed "
                f"similarity {left}_{right}"
            )


        pair_values[
            f"{left}_{right}"
        ] = {
            "cosine":
                cosines,

            "euclidean":
                distances,
        }


    cross_seed_summary = {}


    for pair_name, values in (
        pair_values.items()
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
            }
        }


        for split in [
            "TARGET_TRAIN",
            "TARGET_DEV",
            "TARGET_TEST",
        ]:

            indices = (
                split_indices[
                    split
                ]
            )


            cross_seed_summary[
                pair_name
            ][
                split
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
            }


    # --------------------------------------------------------
    # Save per-row cross-seed diagnostics
    # --------------------------------------------------------

    columns = [
        "content_row",
        "example_id",
        "target_split",
        "content_input_sha256",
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
        fieldnames=columns,
        lineterminator="\n",
    )


    writer.writeheader()


    for row_index, row in enumerate(
        registry
    ):

        writer.writerow(
            {
                "content_row":
                    row_index,

                "example_id":
                    row[
                        "example_id"
                    ],

                "target_split":
                    row[
                        "target_split"
                    ],

                "content_input_sha256":
                    row[
                        "content_input_sha256"
                    ],

                "cosine_42_43":
                    float(
                        pair_values[
                            "42_43"
                        ][
                            "cosine"
                        ][
                            row_index
                        ]
                    ),

                "cosine_42_44":
                    float(
                        pair_values[
                            "42_44"
                        ][
                            "cosine"
                        ][
                            row_index
                        ]
                    ),

                "cosine_43_44":
                    float(
                        pair_values[
                            "43_44"
                        ][
                            "cosine"
                        ][
                            row_index
                        ]
                    ),

                "euclidean_42_43":
                    float(
                        pair_values[
                            "42_43"
                        ][
                            "euclidean"
                        ][
                            row_index
                        ]
                    ),

                "euclidean_42_44":
                    float(
                        pair_values[
                            "42_44"
                        ][
                            "euclidean"
                        ][
                            row_index
                        ]
                    ),

                "euclidean_43_44":
                    float(
                        pair_values[
                            "43_44"
                        ][
                            "euclidean"
                        ][
                            row_index
                        ]
                    ),
            }
        )


    atomic_write_text(
        CROSS_SEED_CSV,
        buffer.getvalue(),
    )


    # --------------------------------------------------------
    # Final machine audit
    # --------------------------------------------------------

    result = {
        "status":
            "PASS",

        "version":
            "C3.03_V001",

        "bank_directory":
            str(BANK),

        "counts":
            {
                **EXPECTED_COUNTS,
                "TOTAL":
                    TOTAL,
            },

        "registry_alignment": {
            "content_registry_rows":
                TOTAL,

            "content_index_rows":
                TOTAL,

            "row_order_exact":
                True,

            "example_id_alignment_exact":
                True,

            "content_sha_alignment_exact":
                True,
        },

        "truncation_contract": {
            "max_length":
                128,

            "examples_exceeding_max_length":
                EXPECTED_TRUNCATED,

            "same_count_all_seeds":
                True,

            "interpretation":
                (
                    "Expected canonical tokenizer "
                    "truncation; no example removed."
                ),
        },

        "seed_integrity":
            seed_integrity,

        "seed_pair_distinctness":
            seed_pair_distinctness,

        "cross_seed_corresponding_row_statistics":
            cross_seed_summary,

        "metadata_path_resolution":
            metadata_path_status,

        "metadata_path_note": {
            "scientific_effect":
                "NONE",

            "authoritative":
                (
                    "promoted C3 bank files "
                    "plus verified SHA-256"
                ),

            "existing_C3_02_metadata_edited":
                False,
        },

        "artifacts": {
            "cross_seed_csv": {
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

        "upstream": {
            "bank_manifest_sha256":
                bank_manifest_sha,

            "C3_01B_content_registry_sha256":
                content_registry_sha,

            "C3_01B_content_index_sha256":
                content_index_sha,

            "C3_01B_lock_sha256":
                c301b_lock_sha,

            "C3_02_audit_sha256":
                c302_audit_sha,

            "C3_02_lock_sha256":
                c302_lock_sha,

            "C3_02_decision_sha256":
                c302_decision_sha,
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

            "existing_content_bank_modified":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        result,
    )


    # --------------------------------------------------------
    # Human-readable audit
    # --------------------------------------------------------

    lines = [
        "C3.03 TARGET CONTENT BANK INTEGRITY AUDIT",
        "=" * 100,
        "STATUS=PASS",
        "",
        "REGISTRY ALIGNMENT",
        "-" * 100,
        "content_registry_rows=86492",
        "content_index_rows=86492",
        "row_order_exact=True",
        "example_id_alignment_exact=True",
        "content_sha_alignment_exact=True",
        "",
        "TRUNCATION",
        "-" * 100,
        "max_length=128",
        "examples_exceeding_max_length=19",
        "same_count_all_seeds=True",
        "interpretation=EXPECTED_CANONICAL_TRUNCATION",
        "",
    ]


    for seed in SEEDS:

        x = seed_integrity[
            str(seed)
        ]

        lines.extend(
            [
                f"[SEED {seed}]",
                "shape=[86492, 128]",
                "dtype=float32",
                "finite=True",
                "normalized_reconstruction=BIT_EXACT_ALL_ROWS",
                (
                    "max_unit_norm_error="
                    f"{x['max_unit_norm_error']}"
                ),
                (
                    "normalized_exact_duplicate_groups="
                    f"{x['normalized_exact_duplicate_summary']['duplicate_group_count']}"
                ),
                (
                    "repeated_content_hash_groups="
                    f"{x['repeated_content_input_vector_behavior']['repeated_content_hash_groups']}"
                ),
                (
                    "repeated_content_groups_all_vectors_bit_exact="
                    f"{x['repeated_content_input_vector_behavior']['groups_all_vectors_bit_exact']}"
                ),
                (
                    "repeated_content_groups_not_all_vectors_bit_exact="
                    f"{x['repeated_content_input_vector_behavior']['groups_not_all_vectors_bit_exact']}"
                ),
                "",
            ]
        )


    lines.append(
        "CROSS-SEED CORRESPONDING ROW COSINE"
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


    lines.extend(
        [
            "",
            "model_loaded=False",
            "tokenizer_loaded=False",
            "embedding_generated=False",
            "training_performed=False",
            "existing_content_bank_modified=False",
        ]
    )


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(lines)
        + "\n",
    )


    # --------------------------------------------------------
    # Lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C3.03_V001",

        "bank_directory":
            str(BANK),

        "bank_manifest_sha256":
            bank_manifest_sha,

        "example_counts":
            EXPECTED_COUNTS,

        "total_examples":
            TOTAL,

        "representation_dim":
            DIM,

        "content_input":
            "LATEST_PRECEDING_UTTERANCE",

        "primary_representation":
            "z_c_normalized",

        "normalized_reconstruction":
            "BIT_EXACT_ALL_ROWS_ALL_SEEDS",

        "unit_norm_tolerance":
            1e-5,

        "canonical_truncated_examples":
            19,

        "matched_seed_rule": {
            "42":
                "seed42/target_zc_normalized.npy",

            "43":
                "seed43/target_zc_normalized.npy",

            "44":
                "seed44/target_zc_normalized.npy",
        },

        "cross_seed_mixing":
            "PROHIBITED",

        "example_topology_change":
            "PROHIBITED",

        "TARGET_TEST_rule":
            "FINAL_EVALUATION_ONLY",
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = [
        "C3.03 TARGET CONTENT BANK INTEGRITY LOCK",
        "VERSION=V001",
        "=" * 100,
        "FINAL_STATUS=LOCKED_PASS",
        "",
        "TARGET_TRAIN_examples=76053",
        "TARGET_DEV_examples=5577",
        "TARGET_TEST_examples=4862",
        "TOTAL_examples=86492",
        "",
        "representation_dim=128",
        "primary_representation=z_c_normalized",
        "normalized_reconstruction=BIT_EXACT_ALL_ROWS_ALL_SEEDS",
        "canonical_truncated_examples=19",
        "",
        "seed42 downstream -> seed42/target_zc_normalized.npy",
        "seed43 downstream -> seed43/target_zc_normalized.npy",
        "seed44 downstream -> seed44/target_zc_normalized.npy",
        "cross_seed_mixing=PROHIBITED",
        "",
        "example_topology_change=PROHIBITED",
        "TARGET_TEST=FINAL_EVALUATION_ONLY",
    ]


    atomic_write_text(
        LOCK_TXT,
        "\n".join(lock_lines)
        + "\n",
    )


    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.03 TARGET CONTENT BANK INTEGRITY DECISION V001",
        "=" * 100,
        "FINAL=PASS",
        "The frozen DailyDialog target-content representation bank passed final integrity validation.",
        "All 86492 rows remain exactly aligned with the frozen C3.01B content-input registry and index.",
        "For seeds 42/43/44, normalized z_c reconstructs bit-exactly from saved raw z_c for every row.",
        "All normalized representations are finite and satisfy the locked unit-norm tolerance.",
        "The 19 inputs exceeding 128 tokens are preserved and use the canonical truncation rule; no example was removed.",
        "All three seed-specific content banks are distinct and remain bound to their matched downstream seeds.",
        "Repeated content-input and cross-seed similarity diagnostics were recorded but were not used for selection or filtering.",
        "No model, tokenizer, embedding generation, training, or generator evaluation occurred in this audit.",
        "",
        "C3_STATUS=CLOSED_PASS",
        "NEXT=C4_00_GENERATOR_ARCHITECTURE_AND_CONTEXT_SERIALIZATION_LOCK",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(decision_lines)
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
        "C3.03 KEY RESULTS"
    )

    print("-" * 100)


    for seed in SEEDS:

        x = seed_integrity[
            str(seed)
        ]

        print(
            f"seed={seed} "
            "shape=[86492, 128] "
            "reconstruction=BIT_EXACT_ALL_ROWS "
            f"truncated=19 "
            f"max_unit_error="
            f"{x['max_unit_norm_error']} "
            f"exact_duplicate_groups="
            f"{x['normalized_exact_duplicate_summary']['duplicate_group_count']}"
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
        "C3.03 TARGET CONTENT BANK "
        "INTEGRITY AUDIT FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
