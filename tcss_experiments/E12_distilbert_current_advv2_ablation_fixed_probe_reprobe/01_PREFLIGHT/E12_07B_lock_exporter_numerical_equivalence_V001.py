#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E8 = TAI / "E8_efficiency_reproducibility"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

AUDIT_07A = (
    E12
    / "01_PREFLIGHT"
    / "E12_07A_FULL_EXPORTER_VALIDATION_V001.json"
)

OUT = (
    E12
    / "00_PROTOCOL"
    / "E12_07B_EXPORTER_NUMERICAL_EQUIVALENCE_LOCK_V001.json"
)


EXPECTED_FULL_SHA = {
    42:
        "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    43:
        "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    44:
        "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
}


TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def corrected_cache(seed):

    if seed == 42:
        return (
            E1
            / "cache"
            / "seed42"
        )

    return (
        E8
        / "cache"
        / "E8_05_FIXED_S42_V002"
        / f"seed{seed}"
    )


print("=" * 120)
print("E12_07B — EXPORTER NUMERICAL-EQUIVALENCE LOCK")
print("=" * 120)


require(
    AUDIT_07A.exists(),
    f"Missing E12_07A audit: {AUDIT_07A}",
)


audit = json.loads(
    AUDIT_07A.read_text()
)


require(
    audit.get("experiment") == "E12",
    "Wrong experiment in E12_07A audit.",
)

require(
    audit.get("stage") == "E12_07A",
    "Wrong stage in E12_07A audit.",
)

require(
    audit.get("model_training") is False,
    "E12_07A unexpectedly trained a model.",
)

require(
    audit.get("hyperparameter_retuning") is False,
    "E12_07A unexpectedly retuned parameters.",
)

require(
    audit.get("legacy_test_used") is False,
    "Legacy test usage detected.",
)

require(
    audit.get("fixed_train_indices_sha256")
    == TRAIN_INDEX_SHA,
    "Fixed train-index SHA mismatch.",
)

require(
    audit.get("fixed_val_indices_sha256")
    == VAL_INDEX_SHA,
    "Fixed val-index SHA mismatch.",
)


rows = audit.get("rows", [])

require(
    len(rows) == 3,
    f"Expected 3 FULL validation rows, found {len(rows)}",
)


seeds = sorted(
    int(row["seed"])
    for row in rows
)

require(
    seeds == [42, 43, 44],
    f"Unexpected seeds: {seeds}",
)


# ---------------------------------------------------------------------
# Machine-defined tolerances
# ---------------------------------------------------------------------

FLOAT32_EPS = float(
    np.finfo(
        np.float32
    ).eps
)

# Representation equality:
# permit at most one float32 machine epsilon.
REPRESENTATION_ATOL = (
    FLOAT32_EPS
)

# F.normalize itself can accumulate rounding across dimensions.
# Permit at most two float32 epsilons for the resulting vector norm.
NORM_ATOL = (
    2.0
    * FLOAT32_EPS
)


print(
    "FLOAT32 EPS                 :",
    FLOAT32_EPS,
)

print(
    "REPRESENTATION MAX ATOL     :",
    REPRESENTATION_ATOL,
)

print(
    "UNIT-NORM MAX ATOL          :",
    NORM_ATOL,
)

print()


locked_rows = []


for row in sorted(
    rows,
    key=lambda x: int(x["seed"]),
):

    seed = int(
        row["seed"]
    )

    print("-" * 120)
    print(f"SEED {seed}")
    print("-" * 120)


    require(
        row["checkpoint_sha256"]
        == EXPECTED_FULL_SHA[seed],
        f"S{seed}: FULL checkpoint SHA mismatch.",
    )


    require(
        row["train_shape"]
        == [30000, 128],
        f"S{seed}: train shape mismatch.",
    )

    require(
        row["val_shape"]
        == [10000, 128],
        f"S{seed}: val shape mismatch.",
    )


    train_diff = float(
        row[
            "train_max_abs_diff"
        ]
    )

    val_diff = float(
        row[
            "val_max_abs_diff"
        ]
    )


    require(
        train_diff
        <= REPRESENTATION_ATOL,
        (
            f"S{seed}: train representation "
            f"difference {train_diff} exceeds "
            f"float32 epsilon {REPRESENTATION_ATOL}"
        ),
    )

    require(
        val_diff
        <= REPRESENTATION_ATOL,
        (
            f"S{seed}: val representation "
            f"difference {val_diff} exceeds "
            f"float32 epsilon {REPRESENTATION_ATOL}"
        ),
    )


    train_norm_err = float(
        row[
            "train_norm_statistics"
        ][
            "max_abs_error_from_one"
        ]
    )

    val_norm_err = float(
        row[
            "val_norm_statistics"
        ][
            "max_abs_error_from_one"
        ]
    )


    require(
        train_norm_err
        <= NORM_ATOL,
        (
            f"S{seed}: train norm error "
            f"{train_norm_err} exceeds "
            f"{NORM_ATOL}"
        ),
    )

    require(
        val_norm_err
        <= NORM_ATOL,
        (
            f"S{seed}: val norm error "
            f"{val_norm_err} exceeds "
            f"{NORM_ATOL}"
        ),
    )


    # -------------------------------------------------------------
    # Existing corrected cache dtype must be float32.
    # -------------------------------------------------------------

    cache = corrected_cache(
        seed
    )


    ztrain_path = (
        cache
        / "ZC_FINAL_ADVV2_train.npy"
    )

    zval_path = (
        cache
        / "ZC_FINAL_ADVV2_val.npy"
    )


    require(
        ztrain_path.exists()
        and zval_path.exists(),
        f"S{seed}: corrected FULL cache arrays missing.",
    )


    ztrain = np.load(
        ztrain_path,
        mmap_mode="r",
    )

    zval = np.load(
        zval_path,
        mmap_mode="r",
    )


    require(
        ztrain.dtype
        == np.float32,
        (
            f"S{seed}: corrected train representation "
            f"dtype is {ztrain.dtype}, not float32"
        ),
    )

    require(
        zval.dtype
        == np.float32,
        (
            f"S{seed}: corrected val representation "
            f"dtype is {zval.dtype}, not float32"
        ),
    )


    print(
        "CHECKPOINT SHA              : PASS"
    )

    print(
        "TRAIN MAX ABS DIFF          :",
        train_diff,
    )

    print(
        "VAL MAX ABS DIFF            :",
        val_diff,
    )

    print(
        "TRAIN DIFF <= FLOAT32 EPS   : PASS"
    )

    print(
        "VAL DIFF <= FLOAT32 EPS     : PASS"
    )

    print(
        "TRAIN NORM ERROR <= 2 EPS   : PASS"
    )

    print(
        "VAL NORM ERROR <= 2 EPS     : PASS"
    )

    print(
        "CORRECTED CACHE DTYPE       : float32 PASS"
    )


    locked_rows.append({
        "seed":
            seed,

        "checkpoint_sha256":
            EXPECTED_FULL_SHA[
                seed
            ],

        "train_max_abs_diff":
            train_diff,

        "val_max_abs_diff":
            val_diff,

        "train_norm_max_abs_error":
            train_norm_err,

        "val_norm_max_abs_error":
            val_norm_err,

        "reference_cache_dtype":
            "float32",

        "bitwise_identical_train":
            bool(
                row[
                    "train_exact_array_equal"
                ]
            ),

        "bitwise_identical_val":
            bool(
                row[
                    "val_exact_array_equal"
                ]
            ),

        "numerically_equivalent_within_float32_eps":
            True,
    })


lock = {

    "experiment":
        "E12",

    "stage":
        "E12_07B",

    "status":
        "PASS",

    "decision":
        (
            "NUMERICALLY_EQUIVALENT_"
            "WITHIN_FLOAT32_MACHINE_EPSILON"
        ),

    "bitwise_identity_claim":
        False,

    "numerical_equivalence_claim":
        True,

    "acceptance_basis":
        (
            "Maximum absolute representation difference "
            "must be <= numpy.float32 machine epsilon."
        ),

    "float32_machine_epsilon":
        FLOAT32_EPS,

    "representation_max_abs_tolerance":
        REPRESENTATION_ATOL,

    "unit_norm_max_abs_tolerance":
        NORM_ATOL,

    "e12_07a_audit":
        str(
            AUDIT_07A
        ),

    "e12_07a_audit_sha256":
        sha256_file(
            AUDIT_07A
        ),

    "fixed_train_indices_sha256":
        TRAIN_INDEX_SHA,

    "fixed_val_indices_sha256":
        VAL_INDEX_SHA,

    "validated_seeds":
        [42, 43, 44],

    "representation":
        "z_c_normalized",

    "extractor":
        (
            "train_stage2_gated_teacher."
            "extract_representations"
        ),

    "model_training":
        False,

    "hyperparameter_retuning":
        False,

    "validation_selection":
        False,

    "legacy_test_used":
        False,

    "rows":
        locked_rows,
}


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        lock,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


lock_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{lock_sha}  {OUT.name}\n"
)


print()
print("=" * 120)
print("E12_07B FINAL DECISION")
print("=" * 120)

print(
    "BITWISE IDENTITY            : FALSE"
)

print(
    "NUMERICAL EQUIVALENCE       : PASS"
)

print(
    "ACCEPTANCE                  : <= 1 FLOAT32 EPS"
)

print(
    "FULL REFERENCE REUSE        : ALLOWED"
)

print(
    "MODEL TRAINING              : FALSE"
)

print(
    "RETUNING                    : FALSE"
)

print(
    "LEGACY TEST                 : FALSE"
)

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 120)
print(
    "FINAL: E12 EXPORTER "
    "NUMERICAL-EQUIVALENCE LOCK PASS"
)
print("=" * 120)
