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
FINAL = MASTER / "final_test"

CACHE = (
    FINAL
    / "cache"
    / "PT_04C_V001"
)

OUT = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.json"
)

OUT_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.sha256"
)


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
            f"SHA256 verification failed: {json_path}"
        )

    return actual


def np_record(path):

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

        "size_bytes":
            int(path.stat().st_size),

        "sha256":
            sha256_file(path),
    }


# ---------------------------------------------------------------------
# Verify upstream immutable protocol
# ---------------------------------------------------------------------

FINAL_LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

FINAL_LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256"
)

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

ATTACK_LOCK = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json"
)

ATTACK_LOCK_SHA = (
    MASTER
    / "final_protocol"
    / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256"
)

PREEXEC = (
    PT
    / "summary"
    / "PT_04C_PREEXECUTION_AUDIT_V001.json"
)

PREEXEC_SHA = (
    PT
    / "summary"
    / "PT_04C_PREEXECUTION_AUDIT_V001.sha256"
)


final_lock_sha = verify_digest(
    FINAL_LOCK,
    FINAL_LOCK_SHA,
)

addendum_sha = verify_digest(
    ADDENDUM,
    ADDENDUM_SHA,
)

attack_lock_sha = verify_digest(
    ATTACK_LOCK,
    ATTACK_LOCK_SHA,
)

preexec_sha = verify_digest(
    PREEXEC,
    PREEXEC_SHA,
)


# ---------------------------------------------------------------------
# Expected files
# ---------------------------------------------------------------------

expected_shapes = {
    "test_indices.npy":
        (14633,),

    "test_persona_labels.npy":
        (14633,),

    "test_content_labels.npy":
        (14633,),

    "ZC_FINAL_ADVV2_RAW_test.npy":
        (14633, 128),

    "ZC_FINAL_ADVV2_test.npy":
        (14633, 128),
}


records = {}
loaded = {}


for seed in [42, 43, 44]:

    d = (
        CACHE
        / f"seed{seed}"
    )

    if not d.exists():

        raise FileNotFoundError(
            d
        )


    manifest = (
        d
        / "cache_manifest.json"
    )

    if not manifest.exists():

        raise FileNotFoundError(
            manifest
        )


    manifest_obj = json.loads(
        manifest.read_text()
    )


    if (
        manifest_obj.get(
            "status"
        )
        != "PASS"
    ):

        raise RuntimeError(
            f"S{seed}: cache manifest not PASS"
        )


    if int(
        manifest_obj.get(
            "seed"
        )
    ) != seed:

        raise RuntimeError(
            f"S{seed}: manifest seed mismatch"
        )


    seed_record = {
        "cache_directory":
            str(d.resolve()),

        "cache_manifest": {
            "path":
                str(manifest.resolve()),

            "sha256":
                sha256_file(
                    manifest
                ),
        },

        "arrays": {},
    }


    loaded[
        seed
    ] = {}


    for name, expected_shape in (
        expected_shapes.items()
    ):

        p = d / name

        if not p.exists():

            raise FileNotFoundError(
                p
            )


        x = np.load(
            p,
            mmap_mode="r",
            allow_pickle=False,
        )


        if tuple(
            x.shape
        ) != expected_shape:

            raise RuntimeError(
                f"S{seed} {name}: "
                f"shape={x.shape}, "
                f"expected={expected_shape}"
            )


        if name.startswith(
            "ZC_"
        ):

            if not np.isfinite(
                x
            ).all():

                raise RuntimeError(
                    f"S{seed}: non-finite {name}"
                )


        loaded[
            seed
        ][
            name
        ] = np.asarray(
            x
        )


        seed_record[
            "arrays"
        ][
            name
        ] = np_record(
            p
        )


    zc = loaded[
        seed
    ][
        "ZC_FINAL_ADVV2_test.npy"
    ]


    norms = np.linalg.norm(
        zc,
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
            f"S{seed}: normalized zc failure "
            f"{max_norm_error}"
        )


    seed_record[
        "normalization"
    ] = {
        "mean_norm":
            float(
                norms.mean()
            ),

        "max_abs_norm_error":
            max_norm_error,
    }


    records[
        str(seed)
    ] = seed_record


# ---------------------------------------------------------------------
# Test identity MUST be identical across all model seeds
# ---------------------------------------------------------------------

identity_files = [
    "test_indices.npy",
    "test_persona_labels.npy",
    "test_content_labels.npy",
]


for name in identity_files:

    reference = loaded[
        42
    ][
        name
    ]


    for seed in [43, 44]:

        if not np.array_equal(
            reference,
            loaded[
                seed
            ][
                name
            ],
        ):

            raise RuntimeError(
                f"{name} differs between "
                f"S42 and S{seed}"
            )


# ---------------------------------------------------------------------
# Hard expected identity hashes from completed PT_04C campaign
# ---------------------------------------------------------------------

EXPECTED_IDENTITY_HASHES = {

    "test_indices.npy":
        "40b53cb9f8c9eaa863015b3db4cdb4a6"
        "6e42a8a7e9256b211acea8b24406c5a0",

    "test_persona_labels.npy":
        "ea64c0a87a019786420e1a2b5e263a9d"
        "721c6dd8ce49c9a21f6fac80bc964dbf",

    "test_content_labels.npy":
        "e4fdf33b33260331b42b77c5b94b7b8"
        "9fe0ac483b71804655f8835719540bb02",
}


for name, expected_hash in (
    EXPECTED_IDENTITY_HASHES.items()
):

    actual = records[
        "42"
    ][
        "arrays"
    ][
        name
    ][
        "sha256"
    ]

    if actual != expected_hash:

        raise RuntimeError(
            f"Unexpected frozen identity hash "
            f"for {name}"
        )


# ---------------------------------------------------------------------
# Representation hashes observed in completed campaign
# ---------------------------------------------------------------------

EXPECTED_ZC_HASHES = {

    42:
        "ed5077ec53327ad1715026c85e663a8b"
        "dab8135c1962171fb22b0c359e3d2be9",

    43:
        "26eec7d675ab5ea17da2a080c2f7fa61"
        "eca604e800f05bfb78b3f0b22d2875df",

    44:
        "9c27165c372d99189d8f2253f670f7db"
        "acd2169a85cb759cb111303107ddf08a",
}


EXPECTED_RAW_HASHES = {

    42:
        "121e6b67db1f0363186d9dded885468c"
        "fce427be730925cf4176ec4270d76261",

    43:
        "38a8222d1f2fab2352c87b219bd7ce99"
        "d6ca4a95044a5a14ad067eb7c86fca02",

    44:
        "336f99333b428f2e86cb93186f4524c9"
        "c06e66897dc16e366c2ca0bfcc824ba0",
}


for seed in [42, 43, 44]:

    zc_hash = records[
        str(seed)
    ][
        "arrays"
    ][
        "ZC_FINAL_ADVV2_test.npy"
    ][
        "sha256"
    ]

    raw_hash = records[
        str(seed)
    ][
        "arrays"
    ][
        "ZC_FINAL_ADVV2_RAW_test.npy"
    ][
        "sha256"
    ]


    if zc_hash != EXPECTED_ZC_HASHES[
        seed
    ]:

        raise RuntimeError(
            f"S{seed}: normalized zc hash mismatch"
        )


    if raw_hash != EXPECTED_RAW_HASHES[
        seed
    ]:

        raise RuntimeError(
            f"S{seed}: raw zc hash mismatch"
        )


# ---------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------

lock = {

    "artifact":
        "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK",

    "version":
        "V001",

    "status":
        "FROZEN",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "evaluation_role":
        "LEGACY_BENCHMARK_TEST",

    "protocol_hashes": {
        "final_protocol_lock":
            final_lock_sha,

        "test_provenance_addendum":
            addendum_sha,

        "fixed_attacker_train_lock":
            attack_lock_sha,

        "pt04c_preexecution_audit":
            preexec_sha,
    },

    "test_examples":
        14633,

    "test_subsampling":
        False,

    "model_seeds":
        [42, 43, 44],

    "shared_test_indices":
        True,

    "shared_test_persona_labels":
        True,

    "shared_test_content_labels":
        True,

    "seed_records":
        records,

    "external_attacker_training_performed":
        False,

    "external_attacker_evaluation_performed":
        False,

    "primary_pworst_computed":
        False,

    "primary_cbest_computed":
        False,

    "model_retrained":
        False,

    "model_parameters_updated":
        False,

    "protocol_retuned":
        False,

    "test_driven_model_selection":
        False,
}


OUT.write_text(
    json.dumps(
        lock,
        indent=2
    ) + "\n"
)


out_hash = sha256_file(
    OUT
)


OUT_SHA.write_text(
    f"{out_hash}  {OUT.name}\n"
)


print()
print("=" * 112)
print("PT_04D — LEGACY TEST REPRESENTATION LOCK")
print("=" * 112)

print(
    "UPSTREAM PROTOCOL HASHES      : PASS"
)

print(
    "MODEL SEEDS                   : 42,43,44"
)

print(
    "TEST EXAMPLES                 : 14633"
)

print(
    "TEST SUBSAMPLING              : FALSE"
)

print(
    "SHARED TEST INDICES           : TRUE"
)

print(
    "SHARED PERSONA LABELS         : TRUE"
)

print(
    "SHARED CONTENT LABELS         : TRUE"
)

print()

for seed in [42, 43, 44]:

    print(
        f"S{seed} ZC SHA256                :",
        records[
            str(seed)
        ][
            "arrays"
        ][
            "ZC_FINAL_ADVV2_test.npy"
        ][
            "sha256"
        ]
    )

    print(
        f"S{seed} ZC SHAPE                 :",
        tuple(
            records[
                str(seed)
            ][
                "arrays"
            ][
                "ZC_FINAL_ADVV2_test.npy"
            ][
                "shape"
            ]
        )
    )

    print(
        f"S{seed} MAX NORM ERROR           :",
        records[
            str(seed)
        ][
            "normalization"
        ][
            "max_abs_norm_error"
        ]
    )

print()

print(
    "EXTERNAL ATTACKERS RUN        : FALSE"
)

print(
    "PWORST COMPUTED               : FALSE"
)

print(
    "CBEST COMPUTED                : FALSE"
)

print(
    "MODEL RETRAINED               : FALSE"
)

print(
    "PROTOCOL RETUNED              : FALSE"
)

print(
    "PT_04D LOCK SHA256            :",
    out_hash
)

print(
    "PT_04D STATUS                 : FROZEN"
)

print("=" * 112)

print()
print("LOCK  :", OUT)
print("DIGEST:", OUT_SHA)
