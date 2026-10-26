#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import sys

import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

E10 = (
    ROOT
    / "tai_experiments"
    / "E10_component_ablation_architecture_generalization"
)

OLD = Path(
    "/data/mtech/Varun/Project2/"
    "final_selected_model_component_ablation_distilbert_k200"
)

OLD_STAGE_A = (
    OLD
    / "training"
    / "train_stage_a.py"
)

OLD_STAGE_B = (
    OLD
    / "training"
    / "train_stage_b.py"
)

DATA_DIR = (
    ROOT
    / "processed_data"
)

LABELS_DIR = (
    ROOT
    / "content_labels"
)

CACHE_OUT = (
    E10
    / "05_CACHE"
    / "E10_00_ALIGNED_LABELS_V001"
)

LOCK_PATH = (
    E10
    / "00_PROTOCOL"
    / "E10_00_COMPONENT_ABLATION_LOCK_V001.json"
)

CACHE_OUT.mkdir(
    parents=True,
    exist_ok=True,
)

LOCK_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CANONICAL SOURCES
# ============================================================

sys.path.insert(
    0,
    str(ROOT / "training"),
)

import train_stage1_persona_subspace as stage1


ARCH_PATHS = {

    "GPT2_DECODER_ONLY": {
        "train":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_train.npy"
            ),
        "val":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_val.npy"
            ),
    },

    "BART_ENCODER_SIDE": {
        "train":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_train.npy"
            ),
        "val":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_val.npy"
            ),
    },
}


FIXED_REFERENCE = (
    E9
    / "05_CACHE"
    / "E9_22_RAW_GATE_FIXED_PROBE_V001"
    / "DISTILBERT_ENCODER_ONLY"
    / "S42"
)


# ============================================================
# LOCKED EXPECTATIONS
# ============================================================

EXPECTED_STAGE_A_SHA = (
    "68e8016fdefce7e166c2ebeb3e70dca4"
    "ed664f25a62e2e45f9497461e800801d"
)

EXPECTED_STAGE_B_SHA = (
    "10ad8d1b925b6d0f568b9ac0823e95b3"
    "56ce5764609b056d71e40ae39c476436"
)

EXPECTED_TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

EXPECTED_VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)

TRAIN_N = 117676
VAL_N = 14667
H_DIM = 768
KP = 200
KC = 50


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def assert_file(path):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


def finite_memmap(path):

    arr = np.load(
        path,
        mmap_mode="r",
    )

    step = 8192

    for start in range(
        0,
        len(arr),
        step,
    ):

        stop = min(
            start + step,
            len(arr),
        )

        if not np.isfinite(
            arr[start:stop]
        ).all():

            return False

    return True


def audit_h(
    architecture,
    split,
    path,
    expected_n,
):

    assert_file(path)

    arr = np.load(
        path,
        mmap_mode="r",
    )

    expected = (
        expected_n,
        H_DIM,
    )

    if tuple(arr.shape) != expected:

        raise RuntimeError(
            f"{architecture} {split}: "
            f"{arr.shape} != {expected}"
        )

    if arr.dtype != np.float32:

        raise RuntimeError(
            f"{architecture} {split}: "
            f"dtype={arr.dtype}, expected float32"
        )

    if not finite_memmap(path):

        raise RuntimeError(
            f"{architecture} {split}: "
            "non-finite H detected"
        )

    return {
        "path":
            str(path),

        "shape":
            list(arr.shape),

        "dtype":
            str(arr.dtype),

        "sha256":
            sha256_file(path),

        "finite":
            True,
    }


def class_audit(
    name,
    labels,
    expected_min,
    expected_max,
):

    if labels.ndim != 1:

        raise RuntimeError(
            f"{name}: labels not 1-D"
        )

    actual_min = int(
        labels.min()
    )

    actual_max = int(
        labels.max()
    )

    if actual_min < expected_min:

        raise RuntimeError(
            f"{name}: min={actual_min}"
        )

    if actual_max > expected_max:

        raise RuntimeError(
            f"{name}: max={actual_max}"
        )

    return {
        "min":
            actual_min,

        "max":
            actual_max,

        "unique":
            int(
                len(
                    np.unique(labels)
                )
            ),
    }


# ============================================================
# SOURCE TRAINER AUDIT
# ============================================================

for p in [
    OLD_STAGE_A,
    OLD_STAGE_B,
]:

    assert_file(p)

stage_a_sha = sha256_file(
    OLD_STAGE_A
)

stage_b_sha = sha256_file(
    OLD_STAGE_B
)

if stage_a_sha != EXPECTED_STAGE_A_SHA:

    raise RuntimeError(
        "Historical Stage-A trainer SHA mismatch."
    )

if stage_b_sha != EXPECTED_STAGE_B_SHA:

    raise RuntimeError(
        "Historical Stage-B trainer SHA mismatch."
    )


# ============================================================
# BUILD FULL LABEL ARRAYS USING CANONICAL PROJECT ORDER
# ============================================================

train_records = stage1.load_records(
    stage1.find_split_file(
        DATA_DIR,
        "train",
    )
)

val_records = stage1.load_records(
    stage1.find_split_file(
        DATA_DIR,
        "val",
    )
)

train_content = (
    stage1.load_content_labels(
        LABELS_DIR,
        "train",
    )
)

val_content = (
    stage1.load_content_labels(
        LABELS_DIR,
        "val",
    )
)

train_dataset = (
    stage1.PersonaContentDataset(
        train_records,
        train_content,
    )
)

val_dataset = (
    stage1.PersonaContentDataset(
        val_records,
        val_content,
    )
)

train_persona = np.asarray(
    train_dataset.persona_labels,
    dtype=np.int64,
)

val_persona = np.asarray(
    val_dataset.persona_labels,
    dtype=np.int64,
)

train_content = np.asarray(
    train_dataset.content_labels,
    dtype=np.int64,
)

val_content = np.asarray(
    val_dataset.content_labels,
    dtype=np.int64,
)


if len(train_persona) != TRAIN_N:

    raise RuntimeError(
        f"Train N mismatch: "
        f"{len(train_persona)} != {TRAIN_N}"
    )

if len(val_persona) != VAL_N:

    raise RuntimeError(
        f"Val N mismatch: "
        f"{len(val_persona)} != {VAL_N}"
    )


persona_train_audit = class_audit(
    "train persona",
    train_persona,
    0,
    KP - 1,
)

persona_val_audit = class_audit(
    "val persona",
    val_persona,
    0,
    KP - 1,
)

content_train_audit = class_audit(
    "train content",
    train_content,
    0,
    KC - 1,
)

content_val_audit = class_audit(
    "val content",
    val_content,
    0,
    KC - 1,
)


if persona_train_audit["unique"] != 200:

    raise RuntimeError(
        "Train persona classes != 200"
    )

if persona_val_audit["unique"] != 200:

    raise RuntimeError(
        "Val persona classes != 200"
    )

if content_train_audit["unique"] != 50:

    raise RuntimeError(
        "Train content classes != 50"
    )

# Historical validation has 49 observed classes.
if content_val_audit["unique"] != 49:

    raise RuntimeError(
        "Val observed content classes != 49"
    )


# ============================================================
# VERIFY EXACT ALIGNMENT AGAINST E9 FIXED-PROBE CACHE
# ============================================================

required_fixed = [
    "train_indices.npy",
    "val_indices.npy",
    "train_persona_labels.npy",
    "val_persona_labels.npy",
    "train_content_labels.npy",
    "val_content_labels.npy",
]

for name in required_fixed:

    assert_file(
        FIXED_REFERENCE
        / name
    )


train_idx_path = (
    FIXED_REFERENCE
    / "train_indices.npy"
)

val_idx_path = (
    FIXED_REFERENCE
    / "val_indices.npy"
)

if (
    sha256_file(
        train_idx_path
    )
    != EXPECTED_TRAIN_INDEX_SHA
):

    raise RuntimeError(
        "Fixed train-index SHA mismatch."
    )

if (
    sha256_file(
        val_idx_path
    )
    != EXPECTED_VAL_INDEX_SHA
):

    raise RuntimeError(
        "Fixed val-index SHA mismatch."
    )


train_idx = np.load(
    train_idx_path
)

val_idx = np.load(
    val_idx_path
)


fixed_train_persona = np.load(
    FIXED_REFERENCE
    / "train_persona_labels.npy"
)

fixed_val_persona = np.load(
    FIXED_REFERENCE
    / "val_persona_labels.npy"
)

fixed_train_content = np.load(
    FIXED_REFERENCE
    / "train_content_labels.npy"
)

fixed_val_content = np.load(
    FIXED_REFERENCE
    / "val_content_labels.npy"
)


checks = {

    "train_persona":
        np.array_equal(
            train_persona[
                train_idx
            ],
            fixed_train_persona,
        ),

    "val_persona":
        np.array_equal(
            val_persona[
                val_idx
            ],
            fixed_val_persona,
        ),

    "train_content":
        np.array_equal(
            train_content[
                train_idx
            ],
            fixed_train_content,
        ),

    "val_content":
        np.array_equal(
            val_content[
                val_idx
            ],
            fixed_val_content,
        ),
}


if not all(
    checks.values()
):

    raise RuntimeError(
        f"E9/E10 label alignment failed: "
        f"{checks}"
    )


# ============================================================
# AUDIT FROZEN REPRESENTATIONS
# ============================================================

architecture_audit = {}

for architecture, paths in (
    ARCH_PATHS.items()
):

    architecture_audit[
        architecture
    ] = {

        "train":
            audit_h(
                architecture,
                "train",
                paths["train"],
                TRAIN_N,
            ),

        "val":
            audit_h(
                architecture,
                "val",
                paths["val"],
                VAL_N,
            ),
    }


# ============================================================
# SAVE CANONICAL E10 LABEL CACHE
# ============================================================

label_paths = {

    "train_persona":
        CACHE_OUT
        / "train_persona.npy",

    "val_persona":
        CACHE_OUT
        / "val_persona.npy",

    "train_content":
        CACHE_OUT
        / "train_content.npy",

    "val_content":
        CACHE_OUT
        / "val_content.npy",
}

np.save(
    label_paths["train_persona"],
    train_persona,
)

np.save(
    label_paths["val_persona"],
    val_persona,
)

np.save(
    label_paths["train_content"],
    train_content,
)

np.save(
    label_paths["val_content"],
    val_content,
)


label_hashes = {
    key:
        sha256_file(path)
    for key, path
    in label_paths.items()
}


# ============================================================
# FREEZE E10 PROTOCOL
# ============================================================

protocol = {

    "experiment":
        "E10_COMPONENT_ABLATION_ARCHITECTURE_GENERALIZATION",

    "version":
        "V001",

    "status":
        "LOCKED_BEFORE_TRAINING",

    "purpose":
        (
            "Replicate the historical clean six-component "
            "DistilBERT ablation on GPT2 decoder-only and "
            "BART encoder-side frozen architecture representations."
        ),

    "architectures": [
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "model_seeds": [
        42,
        43,
        44,
    ],

    "variants": [
        "full",
        "no_adv",
        "no_orth",
        "no_hsic",
        "no_content",
        "no_zc_norm",
    ],

    "representation_input": {

        "dimension":
            768,

        "transform":
            "identity",

        "input_scaling":
            False,

        "l2_normalization_before_projection":
            False,

        "backbone_training":
            False,

        "description":
            (
                "Untouched E9 frozen architecture representation H. "
                "Only disentanglement heads/classifiers/adversaries "
                "are trained in E10."
            ),

        "sources":
            architecture_audit,
    },

    "dimensions": {
        "Kp": 200,
        "Kc": 50,
        "z_p": 128,
        "z_c": 128,
    },

    "projection_head": {
        "input_dim": 768,
        "hidden_dim": 768,
        "activation": "ReLU",
        "output_dim": 128,
    },

    "stage_a": {

        "epochs":
            10,

        "batch_size":
            64,

        "learning_rate":
            2e-5,

        "weight_decay":
            0.01,

        "gradient_clip":
            1.0,

        "hsic_sigma":
            1.0,

        "zc_norm_target":
            1.0,

        "hsic_active":
            False,

        "recipes": {

            "common": {
                "used_by": [
                    "full",
                    "no_adv",
                    "no_hsic",
                ],
                "lambda_content": 0.40,
                "lambda_hsic": 0.0,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_orth": {
                "lambda_content": 0.40,
                "lambda_hsic": 0.0,
                "lambda_orth": 0.0,
                "lambda_zc_norm": 0.010,
            },

            "no_content": {
                "lambda_content": 0.0,
                "lambda_hsic": 0.0,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_zc_norm": {
                "lambda_content": 0.40,
                "lambda_hsic": 0.0,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.0,
            },
        },

        "unique_runs":
            24,
    },

    "stage_b": {

        "epochs":
            6,

        "batch_size":
            64,

        "main_learning_rate":
            1e-5,

        "adversary_learning_rate":
            5e-5,

        "weight_decay":
            0.01,

        "gradient_clip":
            1.0,

        "target_type":
            "prior",

        "hsic_sigma":
            1.0,

        "zc_norm_target":
            1.0,

        "adversaries": {

            "linear": {
                "input_dim": 128,
                "output_dim": 200,
            },

            "mlp": {
                "input_dim": 128,
                "hidden_dim": 128,
                "activation": "ReLU",
                "dropout": 0.10,
                "output_dim": 200,
            },
        },

        "variants": {

            "full": {
                "adversary_steps": 5,
                "lambda_confusion": 0.003,
                "lambda_hsic": 0.005,
                "lambda_content": 0.40,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_adv": {
                "adversary_steps": 0,
                "lambda_confusion": 0.0,
                "lambda_hsic": 0.005,
                "lambda_content": 0.40,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_orth": {
                "adversary_steps": 5,
                "lambda_confusion": 0.003,
                "lambda_hsic": 0.005,
                "lambda_content": 0.40,
                "lambda_orth": 0.0,
                "lambda_zc_norm": 0.010,
            },

            "no_hsic": {
                "adversary_steps": 5,
                "lambda_confusion": 0.003,
                "lambda_hsic": 0.0,
                "lambda_content": 0.40,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_content": {
                "adversary_steps": 5,
                "lambda_confusion": 0.003,
                "lambda_hsic": 0.005,
                "lambda_content": 0.0,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.010,
            },

            "no_zc_norm": {
                "adversary_steps": 5,
                "lambda_confusion": 0.003,
                "lambda_hsic": 0.005,
                "lambda_content": 0.40,
                "lambda_orth": 0.005,
                "lambda_zc_norm": 0.0,
            },
        },

        "final_endpoints":
            36,
    },

    "checkpoint_selection": {

        "rule":
            (
                "ContentAcc(z_c) - PersonaLeakage(z_c) "
                "+ 0.25*(RawLeakage - PersonaLeakage(z_c))"
            ),

        "zc_norm_penalty":
            False,

        "epoch_probe_train_samples":
            5000,

        "epoch_probe_val_samples":
            2000,

        "epoch_probe_seed_offset":
            17,

        "note":
            (
                "Historical selection semantics are preserved. "
                "The same sampled mini-probe population is reused "
                "across epochs within each model seed. These mini-probes "
                "are selection-only and are not the final E10 comparison."
            ),
    },

    "final_external_evaluation": {

        "probe_train_samples":
            30000,

        "probe_val_samples":
            10000,

        "fixed_train_indices_sha256":
            EXPECTED_TRAIN_INDEX_SHA,

        "fixed_val_indices_sha256":
            EXPECTED_VAL_INDEX_SHA,

        "attacker_rng_seed":
            42,

        "attackers": [
            "RIDGE",
            "LOGREG",
            "MLP2",
            "MLP3",
            "KNN5",
        ],

        "P_worst":
            (
                "maximum persona accuracy "
                "across the five fixed attackers"
            ),

        "C_best":
            (
                "maximum content accuracy "
                "across the five fixed attackers"
            ),

        "used_for_training_selection":
            False,
    },

    "label_alignment": {

        "train_n":
            TRAIN_N,

        "val_n":
            VAL_N,

        "fixed_probe_alignment_checks":
            checks,

        "train_persona":
            persona_train_audit,

        "val_persona":
            persona_val_audit,

        "train_content":
            content_train_audit,

        "val_content":
            content_val_audit,

        "label_cache":
            {
                key: {
                    "path":
                        str(
                            label_paths[key]
                        ),
                    "sha256":
                        label_hashes[key],
                }
                for key
                in label_paths
            },
    },

    "historical_source_trainers": {

        "stage_a": {
            "path":
                str(OLD_STAGE_A),
            "sha256":
                stage_a_sha,
        },

        "stage_b": {
            "path":
                str(OLD_STAGE_B),
            "sha256":
                stage_b_sha,
        },
    },

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "post_result_retuning":
        False,

    "legacy_test_used":
        False,

    "historical_test_used_for_new_selection":
        False,
}


LOCK_PATH.write_text(
    json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

lock_sha = sha256_file(
    LOCK_PATH
)

sha_path = (
    LOCK_PATH.parent
    / (
        LOCK_PATH.stem
        + ".sha256"
    )
)

sha_path.write_text(
    f"{lock_sha}  "
    f"{LOCK_PATH.name}\n"
)


# ============================================================
# FINAL AUDIT
# ============================================================

print("=" * 125)
print("E10_00 — DATA ALIGNMENT + PROTOCOL LOCK")
print("=" * 125)

print()
print("Historical Stage-A SHA : PASS")
print("Historical Stage-B SHA : PASS")

print()
print("DATA")
print(
    "  train:",
    len(train_persona),
)
print(
    "  val  :",
    len(val_persona),
)

print()
print("CLASSES")
print(
    "  train persona:",
    persona_train_audit["unique"],
)
print(
    "  val persona  :",
    persona_val_audit["unique"],
)
print(
    "  train content:",
    content_train_audit["unique"],
)
print(
    "  val content  :",
    content_val_audit["unique"],
)

print()
print("E9 FIXED-PROBE LABEL ALIGNMENT")
for key, value in checks.items():

    print(
        f"  {key:18s}:",
        "PASS"
        if value
        else "FAIL",
    )

print()
print("FROZEN H")

for architecture in ARCH_PATHS:

    tr = architecture_audit[
        architecture
    ]["train"]

    va = architecture_audit[
        architecture
    ]["val"]

    print(
        f"  {architecture:26s} "
        f"train={tuple(tr['shape'])} "
        f"val={tuple(va['shape'])} "
        f"| PASS"
    )

print()
print("E10 TRAINING PLAN")
print(
    "  Stage-A unique runs : 24"
)
print(
    "  Stage-B endpoints   : 36"
)
print(
    "  architectures       : GPT2 + BART"
)
print(
    "  seeds               : 42 / 43 / 44"
)
print(
    "  variants            : 6"
)

print()
print(
    "INPUT TRANSFORM       : IDENTITY"
)
print(
    "BACKBONE TRAINING     : FALSE"
)
print(
    "ARCH-SPECIFIC RETUNING: FALSE"
)
print(
    "LEGACY TEST USED      : FALSE"
)

print()
print("LOCK:")
print(LOCK_PATH)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 125)
print(
    "FINAL: E10 DATA ALIGNMENT PASS "
    "+ PROTOCOL FROZEN"
)
print("=" * 125)
