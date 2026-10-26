#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

SUMMARY = PT / "summary"
SUMMARY.mkdir(parents=True, exist_ok=True)


# =====================================================================
# Helpers
# =====================================================================

def sha256_file(path, block=16 * 1024 * 1024):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def verify_digest(json_path, digest_path):

    expected = (
        Path(digest_path)
        .read_text()
        .strip()
        .split()[0]
    )

    actual = sha256_file(
        json_path
    )

    if actual != expected:

        raise RuntimeError(
            f"SHA256 failure: {json_path}"
        )

    return actual


def load_array(path):

    x = np.load(
        path,
        allow_pickle=False,
    )

    return x


def array_record(path):

    path = Path(path)

    x = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    return {
        "path":
            str(path.resolve()),

        "shape":
            list(x.shape),

        "dtype":
            str(x.dtype),

        "sha256":
            sha256_file(path),

        "size_bytes":
            int(path.stat().st_size),
    }


# =====================================================================
# Verify original final protocol
# =====================================================================

LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256"
)

lock_hash = verify_digest(
    LOCK,
    LOCK_SHA,
)


# =====================================================================
# Verify test-provenance addendum
# =====================================================================

ADDENDUM = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

ADDENDUM_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.sha256"
)

addendum_hash = verify_digest(
    ADDENDUM,
    ADDENDUM_SHA,
)


# =====================================================================
# Canonical fixed attacker-training caches
# =====================================================================

E1_S42 = (
    TAI
    / "E1_external_leakage"
    / "cache"
    / "seed42"
)

E8_FIXED = (
    TAI
    / "E8_efficiency_reproducibility"
    / "cache"
    / "E8_05_FIXED_S42_V002"
)


CACHE = {
    42: E1_S42,
    43: E8_FIXED / "seed43",
    44: E8_FIXED / "seed44",
}


required = [
    "train_indices.npy",
    "train_persona_labels.npy",
    "train_content_labels.npy",
    "ZC_FINAL_ADVV2_train.npy",
]


for seed, directory in CACHE.items():

    for name in required:

        p = directory / name

        if not p.exists():

            raise FileNotFoundError(
                f"S{seed}: {p}"
            )


# =====================================================================
# Load exact arrays
# =====================================================================

arrays = {}

for seed, directory in CACHE.items():

    arrays[seed] = {

        "indices":
            load_array(
                directory
                / "train_indices.npy"
            ),

        "persona":
            load_array(
                directory
                / "train_persona_labels.npy"
            ),

        "content":
            load_array(
                directory
                / "train_content_labels.npy"
            ),

        "zc":
            load_array(
                directory
                / "ZC_FINAL_ADVV2_train.npy"
            ),
    }


# =====================================================================
# Hard shape requirements
# =====================================================================

for seed in [42, 43, 44]:

    a = arrays[seed]

    if a["indices"].shape != (30000,):

        raise RuntimeError(
            f"S{seed} train_indices shape "
            f"{a['indices'].shape}"
        )

    if a["persona"].shape != (30000,):

        raise RuntimeError(
            f"S{seed} persona-label shape "
            f"{a['persona'].shape}"
        )

    if a["content"].shape != (30000,):

        raise RuntimeError(
            f"S{seed} content-label shape "
            f"{a['content'].shape}"
        )

    if a["zc"].shape != (30000, 128):

        raise RuntimeError(
            f"S{seed} zc shape "
            f"{a['zc'].shape}"
        )


# =====================================================================
# Fixed seed-42 probe-set identity
# =====================================================================

REFERENCE_INDEX_HASH = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

REFERENCE_PERSONA_HASH = (
    "e5e38d773fcb5fd3b85147ca2dba26a3"
    "fdfc83688fa53a3874f2542f656b124c"
)

REFERENCE_CONTENT_HASH = (
    "c0b754005d214602c0c14dd3cea1aeaf"
    "51e2a57b2afdb0ea6b60405c9f1bf115"
)


for seed, directory in CACHE.items():

    idx_hash = sha256_file(
        directory
        / "train_indices.npy"
    )

    persona_hash = sha256_file(
        directory
        / "train_persona_labels.npy"
    )

    content_hash = sha256_file(
        directory
        / "train_content_labels.npy"
    )

    if idx_hash != REFERENCE_INDEX_HASH:

        raise RuntimeError(
            f"S{seed}: fixed-index SHA mismatch"
        )

    if persona_hash != REFERENCE_PERSONA_HASH:

        raise RuntimeError(
            f"S{seed}: fixed persona-label SHA mismatch"
        )

    if content_hash != REFERENCE_CONTENT_HASH:

        raise RuntimeError(
            f"S{seed}: fixed content-label SHA mismatch"
        )


# =====================================================================
# Exact cross-seed equality
# =====================================================================

ref_indices = arrays[42]["indices"]
ref_persona = arrays[42]["persona"]
ref_content = arrays[42]["content"]


for seed in [43, 44]:

    if not np.array_equal(
        arrays[seed]["indices"],
        ref_indices,
    ):

        raise RuntimeError(
            f"S{seed}: indices differ "
            f"from fixed S42 indices"
        )


    if not np.array_equal(
        arrays[seed]["persona"],
        ref_persona,
    ):

        raise RuntimeError(
            f"S{seed}: persona labels differ "
            f"from fixed S42 labels"
        )


    if not np.array_equal(
        arrays[seed]["content"],
        ref_content,
    ):

        raise RuntimeError(
            f"S{seed}: content labels differ "
            f"from fixed S42 labels"
        )


# =====================================================================
# Index integrity
# =====================================================================

if len(
    np.unique(
        ref_indices
    )
) != 30000:

    raise RuntimeError(
        "Fixed train indices contain duplicates."
    )


if (
    ref_indices.min() < 0
    or
    ref_indices.max() >= 117676
):

    raise RuntimeError(
        "Fixed train indices outside "
        "frozen train population."
    )


# =====================================================================
# Label integrity
# =====================================================================

if (
    ref_persona.min() < 0
    or
    ref_persona.max() >= 200
):

    raise RuntimeError(
        "Persona-label range invalid."
    )


if (
    ref_content.min() < 0
    or
    ref_content.max() >= 50
):

    raise RuntimeError(
        "Content-label range invalid."
    )


# =====================================================================
# zc integrity
# =====================================================================

zc_stats = {}

for seed in [42, 43, 44]:

    z = arrays[seed]["zc"]

    if not np.isfinite(z).all():

        raise RuntimeError(
            f"S{seed}: non-finite zc values"
        )


    norms = np.linalg.norm(
        z,
        axis=1,
    )

    max_norm_error = float(
        np.max(
            np.abs(
                norms - 1.0
            )
        )
    )


    if max_norm_error > 5e-5:

        raise RuntimeError(
            f"S{seed}: normalized zc error "
            f"{max_norm_error}"
        )


    zc_stats[str(seed)] = {

        "max_abs_norm_error":
            max_norm_error,

        "mean_norm":
            float(
                np.mean(
                    norms
                )
            ),
    }


# =====================================================================
# Hash supporting E8 provenance
# =====================================================================

E8 = (
    TAI
    / "E8_efficiency_reproducibility"
)

E8_PROTOCOL = (
    E8
    / "summary"
    / "E8_05_PROTOCOL_LOCK_V001.json"
)

E8_STATUS = (
    E8
    / "summary"
    / "E8_05_FINAL_STATUS_V002.json"
)


for p in [
    E8_PROTOCOL,
    E8_STATUS,
]:

    if not p.exists():
        raise FileNotFoundError(p)


supporting = {

    "e8_05_protocol_lock": {
        "path":
            str(
                E8_PROTOCOL.resolve()
            ),

        "sha256":
            sha256_file(
                E8_PROTOCOL
            ),
    },

    "e8_05_final_status": {
        "path":
            str(
                E8_STATUS.resolve()
            ),

        "sha256":
            sha256_file(
                E8_STATUS
            ),
    },
}


# Optional cache manifests.
manifest_records = {}

for seed, directory in CACHE.items():

    p = directory / "cache_manifest.json"

    manifest_records[
        str(seed)
    ] = {

        "path":
            str(
                p.resolve()
            )
            if p.exists()
            else None,

        "exists":
            p.exists(),

        "sha256":
            sha256_file(p)
            if p.exists()
            else None,
    }


# =====================================================================
# Freeze records
# =====================================================================

artifact_records = {}

for seed, directory in CACHE.items():

    artifact_records[
        str(seed)
    ] = {

        "source_directory":
            str(
                directory.resolve()
            ),

        "role":
            (
                "canonical E1 seed42 reference"
                if seed == 42
                else
                "E8_05 fixed-seed42-index regeneration"
            ),

        "train_indices":
            array_record(
                directory
                / "train_indices.npy"
            ),

        "train_persona_labels":
            array_record(
                directory
                / "train_persona_labels.npy"
            ),

        "train_content_labels":
            array_record(
                directory
                / "train_content_labels.npy"
            ),

        "zc_final_advv2_train":
            array_record(
                directory
                / "ZC_FINAL_ADVV2_train.npy"
            ),
    }


# =====================================================================
# Final lock
# =====================================================================

lock = {

    "artifact":
        "PT_04B_FIXED_ATTACKER_TRAIN_LOCK",

    "version":
        "V001",

    "status":
        "FROZEN",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "original_final_protocol": {
        "path":
            str(
                LOCK.resolve()
            ),

        "sha256":
            lock_hash,
    },

    "test_provenance_addendum": {
        "path":
            str(
                ADDENDUM.resolve()
            ),

        "sha256":
            addendum_hash,
    },

    "operational_protocol": {

        "model_seeds":
            [42, 43, 44],

        "attacker_training_examples":
            30000,

        "fixed_training_index_source":
            "E1 seed42",

        "fixed_training_indices_sha256":
            REFERENCE_INDEX_HASH,

        "attacker_random_seed":
            42,

        "test_evaluation_examples":
            14633,

        "test_sampling":
            "FULL LEGACY BENCHMARK TEST; NO SUBSAMPLING",

        "primary_privacy_metric":
            "Pworst = maximum persona accuracy across the five frozen external attackers",

        "primary_utility_metric":
            "Cbest = maximum content accuracy across the five frozen external attackers",

        "external_attackers": [
            "RIDGE",
            "LOGREG",
            "MLP2",
            "MLP3",
            "KNN5",
        ],
    },

    "cross_seed_fixed_index_equality":
        True,

    "cross_seed_persona_label_equality":
        True,

    "cross_seed_content_label_equality":
        True,

    "artifact_records":
        artifact_records,

    "normalization_checks":
        zc_stats,

    "cache_manifests":
        manifest_records,

    "supporting_e8_provenance":
        supporting,

    "test_file_accessed":
        False,

    "test_model_inference":
        False,

    "test_predictions_computed":
        False,

    "test_metrics_computed":
        False,

    "model_retrained":
        False,

    "protocol_retuned":
        False,
}


OUT = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json"
)

OUT.write_text(
    json.dumps(
        lock,
        indent=2
    ) + "\n"
)


OUT_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256"
)

out_hash = sha256_file(
    OUT
)

OUT_SHA.write_text(
    f"{out_hash}  {OUT.name}\n"
)


# =====================================================================
# Console
# =====================================================================

print()
print("=" * 112)
print("PT_04B — FIXED ATTACKER-TRAIN ARTIFACT LOCK")
print("=" * 112)

print(
    "FINAL PROTOCOL LOCK           : PASS"
)

print(
    "TEST PROVENANCE ADDENDUM      : PASS"
)

print(
    "FIXED TRAIN EXAMPLES          : 30000"
)

print(
    "FIXED INDEX SHA256            :",
    REFERENCE_INDEX_HASH
)

print(
    "ALL SEEDS SAME INDICES        : TRUE"
)

print(
    "ALL SEEDS SAME PERSONA LABELS : TRUE"
)

print(
    "ALL SEEDS SAME CONTENT LABELS : TRUE"
)

print()

for seed in [42, 43, 44]:

    record = artifact_records[
        str(seed)
    ]

    print(
        f"S{seed} ZC SHAPE                :",
        tuple(
            record[
                "zc_final_advv2_train"
            ][
                "shape"
            ]
        )
    )

    print(
        f"S{seed} ZC SHA256               :",
        record[
            "zc_final_advv2_train"
        ][
            "sha256"
        ]
    )

    print(
        f"S{seed} MAX NORM ERROR          :",
        zc_stats[
            str(seed)
        ][
            "max_abs_norm_error"
        ]
    )

print()

print(
    "ATTACKER RNG                  : 42"
)

print(
    "LEGACY TEST SIZE              : 14633"
)

print(
    "LEGACY TEST SUBSAMPLING       : FALSE"
)

print(
    "TEST MODEL INFERENCE          : FALSE"
)

print(
    "TEST METRICS                  : FALSE"
)

print(
    "MODEL RETRAINED               : FALSE"
)

print(
    "PROTOCOL RETUNED              : FALSE"
)

print(
    "PT_04B LOCK SHA256            :",
    out_hash
)

print(
    "PT_04B STATUS                 : FROZEN"
)

print("=" * 112)

print()
print("LOCK  :", OUT)
print("DIGEST:", OUT_SHA)
