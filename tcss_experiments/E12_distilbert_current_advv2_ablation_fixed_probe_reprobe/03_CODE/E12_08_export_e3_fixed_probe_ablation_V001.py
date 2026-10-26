#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys

import numpy as np
import torch


# =====================================================================
# Paths
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"

E3 = (
    TAI
    / "E3_component_ablations"
)

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

TRAINING = ROOT / "training"

CACHE_ROOT = (
    E12
    / "05_CACHE"
    / "E12_08_E3_FIXED_PROBE_ABLATIONS_V001"
)

REFERENCE_CACHE = (
    E1
    / "cache"
    / "seed42"
)

LOCK_07B = (
    E12
    / "00_PROTOCOL"
    / "E12_07B_EXPORTER_NUMERICAL_EQUIVALENCE_LOCK_V001.json"
)


# =====================================================================
# Frozen provenance
# =====================================================================

EXPECTED_LOCK_07B_SHA = (
    "2566d6bd68280eb35a1b3242fb81abd223ec98336180d4340147823df1267e0e"
)

EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_GATED_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)

EXPECTED_E3_TRAINER_SHA = (
    "8938c9ab9d0efb74dfd10c9867f6bd032baeb974534974476eb4f673a0560673"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


# =====================================================================
# Variants
# =====================================================================

VARIANTS = {
    "NOADV": {
        "e3_name": "no_adv",
        "adaptive_critic": False,
        "adversarial_objective_active": False,
        "gate_trainable": True,
        "effective_lambda_adv": 0.0,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "FIXEDCRITIC": {
        "e3_name": "fixed_critic",
        "adaptive_critic": False,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "NOREF": {
        "e3_name": "no_ref",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.0,
        "effective_lambda_norm": 0.1,
    },

    "FROZENGATE": {
        "e3_name": "frozen_gate",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": False,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "NONORM": {
        "e3_name": "no_norm",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.0,
    },
}

SEEDS = [42, 43, 44]


# =====================================================================
# Utilities
# =====================================================================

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


def load_ckpt(path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def float_equal(a, b):
    return abs(
        float(a) - float(b)
    ) <= 1e-12


def norm_stats(x):
    norms = np.linalg.norm(
        x,
        axis=1,
    )

    return {
        "mean": float(norms.mean()),
        "std": float(norms.std()),
        "min": float(norms.min()),
        "max": float(norms.max()),
        "max_abs_error_from_one": float(
            np.max(
                np.abs(
                    norms - 1.0
                )
            )
        ),
    }


# =====================================================================
# CLI
# =====================================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--variant",
    required=True,
    choices=sorted(VARIANTS.keys()),
)

parser.add_argument(
    "--seed",
    required=True,
    type=int,
    choices=SEEDS,
)

args = parser.parse_args()

variant = args.variant
seed = int(args.seed)

cfg = VARIANTS[
    variant
]

e3_name = cfg[
    "e3_name"
]


# =====================================================================
# Source / protocol locks BEFORE importing project code
# =====================================================================

stage1_source = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

gated_source = (
    TRAINING
    / "train_stage2_gated_teacher.py"
)

e3_trainer = (
    E3
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)


require(
    LOCK_07B.exists(),
    f"Missing E12_07B lock: {LOCK_07B}",
)

require(
    sha256_file(LOCK_07B)
    == EXPECTED_LOCK_07B_SHA,
    "E12_07B lock SHA mismatch.",
)

require(
    sha256_file(stage1_source)
    == EXPECTED_STAGE1_SHA,
    "Stage1 source SHA mismatch.",
)

require(
    sha256_file(gated_source)
    == EXPECTED_GATED_SHA,
    "Gated source SHA mismatch.",
)

require(
    sha256_file(e3_trainer)
    == EXPECTED_E3_TRAINER_SHA,
    "E3 trainer SHA mismatch.",
)


# =====================================================================
# Import exact verified implementation
# =====================================================================

sys.path.insert(
    0,
    str(TRAINING),
)

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


# =====================================================================
# Resolve exactly one selected checkpoint
# =====================================================================

matches = list(
    (E3 / "runs").rglob(
        f"selected_{e3_name}_seed{seed}.pt"
    )
)

require(
    len(matches) == 1,
    (
        f"{variant} S{seed}: expected exactly one "
        f"selected checkpoint, found {len(matches)}:\n"
        + "\n".join(
            str(p)
            for p in matches
        )
    ),
)

checkpoint = matches[0]

checkpoint_sha = sha256_file(
    checkpoint
)

ckpt = load_ckpt(
    checkpoint
)


# =====================================================================
# Checkpoint contract
# =====================================================================

require(
    int(ckpt["seed"]) == seed,
    f"{variant} S{seed}: checkpoint seed mismatch.",
)

require(
    int(ckpt["epoch"]) == 3,
    f"{variant} S{seed}: checkpoint epoch != 3.",
)

require(
    ckpt["ablation_mode"]
    == e3_name,
    (
        f"{variant} S{seed}: ablation_mode mismatch: "
        f"{ckpt['ablation_mode']}"
    ),
)

require(
    "model_state_dict" in ckpt,
    f"{variant} S{seed}: model_state_dict missing.",
)


for key in [
    "adaptive_critic",
    "adversarial_objective_active",
    "gate_trainable",
]:
    require(
        ckpt[key] is cfg[key],
        (
            f"{variant} S{seed}: "
            f"{key}={ckpt[key]} != {cfg[key]}"
        ),
    )


for key in [
    "effective_lambda_adv",
    "effective_lambda_ref",
    "effective_lambda_norm",
]:
    require(
        float_equal(
            ckpt[key],
            cfg[key],
        ),
        (
            f"{variant} S{seed}: "
            f"{key}={ckpt[key]} != {cfg[key]}"
        ),
    )


run_args = ckpt[
    "args"
]


require(
    int(run_args["epochs"]) == 3,
    "Checkpoint args.epochs != 3.",
)

require(
    int(run_args["probe_batch_size"]) == 256,
    "Checkpoint probe_batch_size != 256.",
)

require(
    int(run_args["max_length"]) == 128,
    "Checkpoint max_length != 128.",
)

require(
    int(run_args["critic_steps"]) == 5,
    "Checkpoint critic_steps != 5.",
)

require(
    float_equal(
        run_args["lambda_adv"],
        0.4,
    ),
    "Base lambda_adv changed.",
)

require(
    float_equal(
        run_args["lambda_ref"],
        0.2,
    ),
    "Base lambda_ref changed.",
)

require(
    float_equal(
        run_args["lambda_zc_norm"],
        0.1,
    ),
    "Base lambda_zc_norm changed.",
)


data_dir = Path(
    run_args[
        "data_dir"
    ]
)

labels_dir = Path(
    run_args[
        "labels_dir"
    ]
)

teacher_checkpoint = Path(
    run_args[
        "teacher_checkpoint"
    ]
)

gate_checkpoint = Path(
    run_args[
        "gate_checkpoint"
    ]
)

critic_checkpoint = Path(
    run_args[
        "critic_checkpoint"
    ]
)


for p, label in [
    (data_dir, "data_dir"),
    (labels_dir, "labels_dir"),
    (teacher_checkpoint, "teacher_checkpoint"),
    (gate_checkpoint, "gate_checkpoint"),
    (critic_checkpoint, "critic_checkpoint"),
]:
    require(
        p.exists(),
        f"Missing {label}: {p}",
    )


# =====================================================================
# Fixed corrected E8 population
# =====================================================================

fixed_files = [
    "train_indices.npy",
    "val_indices.npy",
    "train_persona_labels.npy",
    "val_persona_labels.npy",
    "train_content_labels.npy",
    "val_content_labels.npy",
]


for filename in fixed_files:
    require(
        (
            REFERENCE_CACHE
            / filename
        ).exists(),
        (
            "Missing corrected fixed-cache file: "
            f"{filename}"
        ),
    )


require(
    sha256_file(
        REFERENCE_CACHE
        / "train_indices.npy"
    )
    == TRAIN_INDEX_SHA,
    "Fixed train-index SHA mismatch.",
)

require(
    sha256_file(
        REFERENCE_CACHE
        / "val_indices.npy"
    )
    == VAL_INDEX_SHA,
    "Fixed val-index SHA mismatch.",
)


train_indices = np.load(
    REFERENCE_CACHE
    / "train_indices.npy"
)

val_indices = np.load(
    REFERENCE_CACHE
    / "val_indices.npy"
)


require(
    train_indices.shape
    == (30000,),
    f"Train index shape: {train_indices.shape}",
)

require(
    val_indices.shape
    == (10000,),
    f"Val index shape: {val_indices.shape}",
)


# =====================================================================
# Dataset — exact E3 path
# =====================================================================

train_records = stage1.load_records(
    stage1.find_split_file(
        data_dir,
        "train",
    )
)

val_records = stage1.load_records(
    stage1.find_split_file(
        data_dir,
        "val",
    )
)


train_content_labels = (
    stage1.load_content_labels(
        labels_dir,
        "train",
    )
)

val_content_labels = (
    stage1.load_content_labels(
        labels_dir,
        "val",
    )
)


train_dataset = (
    stage1.PersonaContentDataset(
        train_records,
        train_content_labels,
    )
)

val_dataset = (
    stage1.PersonaContentDataset(
        val_records,
        val_content_labels,
    )
)


# =====================================================================
# Fixed-label identity — fail before inference if population differs
# =====================================================================

require(
    np.array_equal(
        train_dataset.persona_labels[
            train_indices
        ],
        np.load(
            REFERENCE_CACHE
            / "train_persona_labels.npy"
        ),
    ),
    "Fixed train persona labels differ.",
)

require(
    np.array_equal(
        val_dataset.persona_labels[
            val_indices
        ],
        np.load(
            REFERENCE_CACHE
            / "val_persona_labels.npy"
        ),
    ),
    "Fixed val persona labels differ.",
)

require(
    np.array_equal(
        np.asarray(
            train_content_labels
        )[train_indices],
        np.load(
            REFERENCE_CACHE
            / "train_content_labels.npy"
        ),
    ),
    "Fixed train content labels differ.",
)

require(
    np.array_equal(
        np.asarray(
            val_content_labels
        )[val_indices],
        np.load(
            REFERENCE_CACHE
            / "val_content_labels.npy"
        ),
    ),
    "Fixed val content labels differ.",
)


# =====================================================================
# Exact tokenizer
# =====================================================================

tokenizer = (
    stage1.AutoTokenizer
    .from_pretrained(
        "distilbert-base-uncased",
        use_fast=True,
    )
)


# =====================================================================
# Exact model reconstruction
# =====================================================================

teacher = stage1.PersonaSubspaceModel(
    model_name=
        "distilbert-base-uncased",
    num_persona_classes=200,
    freeze_layers=4,
    rep_dim=128,
    classifier_hidden=256,
    dropout=0.10,
)


teacher_ckpt = load_ckpt(
    teacher_checkpoint
)

require(
    "model_state_dict"
    in teacher_ckpt,
    "Teacher model_state_dict missing.",
)


teacher.load_state_dict(
    teacher_ckpt[
        "model_state_dict"
    ],
    strict=True,
)


model = gated.Stage2GatedTeacher(
    teacher=teacher,
    num_content_classes=50,
    content_hidden=256,
    rep_dim=128,
    dropout=0.10,
    gate_init=-4.0,
)


# Selected E3 checkpoint contains the complete Stage2GatedTeacher state.
model.load_state_dict(
    ckpt[
        "model_state_dict"
    ],
    strict=True,
)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model.to(
    device
)

model.eval()
model.frozen_eval()


# =====================================================================
# Export
# =====================================================================

print("=" * 120)
print(
    "E12_08 — E3 FIXED-PROBE ABLATION EXPORT"
)
print("=" * 120)

print("VARIANT                      :", variant)
print("E3 MODE                      :", e3_name)
print("SEED                         :", seed)
print("DEVICE                       :", device)
print("CHECKPOINT                   :", checkpoint)
print("CHECKPOINT SHA               :", checkpoint_sha)
print("FIXED TRAIN                  : 30000")
print("FIXED VAL                    : 10000")
print("REPRESENTATION               : z_c_normalized")
print("MODEL TRAINING               : FALSE")
print()


_, _, z_train = (
    gated.extract_representations(
        model=model,
        dataset=train_dataset,
        tokenizer=tokenizer,
        indices=train_indices,
        batch_size=256,
        max_length=128,
        device=device,
    )
)


_, _, z_val = (
    gated.extract_representations(
        model=model,
        dataset=val_dataset,
        tokenizer=tokenizer,
        indices=val_indices,
        batch_size=256,
        max_length=128,
        device=device,
    )
)


# =====================================================================
# Representation validation
# =====================================================================

require(
    z_train.shape
    == (30000, 128),
    (
        "Unexpected train ZC shape: "
        f"{z_train.shape}"
    ),
)

require(
    z_val.shape
    == (10000, 128),
    (
        "Unexpected val ZC shape: "
        f"{z_val.shape}"
    ),
)

require(
    z_train.dtype
    == np.float32,
    (
        "Unexpected train dtype: "
        f"{z_train.dtype}"
    ),
)

require(
    z_val.dtype
    == np.float32,
    (
        "Unexpected val dtype: "
        f"{z_val.dtype}"
    ),
)

require(
    np.isfinite(
        z_train
    ).all(),
    "Non-finite values in train ZC.",
)

require(
    np.isfinite(
        z_val
    ).all(),
    "Non-finite values in val ZC.",
)


train_norm_stats = norm_stats(
    z_train
)

val_norm_stats = norm_stats(
    z_val
)


FLOAT32_EPS = float(
    np.finfo(
        np.float32
    ).eps
)

NORM_TOLERANCE = (
    2.0
    * FLOAT32_EPS
)


require(
    train_norm_stats[
        "max_abs_error_from_one"
    ]
    <= NORM_TOLERANCE,
    (
        "Train normalized-ZC norm error "
        "exceeds 2 float32 eps."
    ),
)

require(
    val_norm_stats[
        "max_abs_error_from_one"
    ]
    <= NORM_TOLERANCE,
    (
        "Val normalized-ZC norm error "
        "exceeds 2 float32 eps."
    ),
)


# =====================================================================
# Write cache only after validation passes
# =====================================================================

cache_dir = (
    CACHE_ROOT
    / variant
    / f"S{seed}"
)

cache_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# Copy the canonical fixed population byte-for-byte.
for filename in fixed_files:

    src = (
        REFERENCE_CACHE
        / filename
    )

    dst = (
        cache_dir
        / filename
    )

    shutil.copy2(
        src,
        dst,
    )

    require(
        sha256_file(src)
        == sha256_file(dst),
        (
            "Fixed-file byte identity failed: "
            f"{filename}"
        ),
    )


ztrain_path = (
    cache_dir
    / "ZC_FINAL_ADVV2_train.npy"
)

zval_path = (
    cache_dir
    / "ZC_FINAL_ADVV2_val.npy"
)


np.save(
    ztrain_path,
    z_train,
)

np.save(
    zval_path,
    z_val,
)


# Re-open persisted files.
persisted_train = np.load(
    ztrain_path,
    mmap_mode="r",
)

persisted_val = np.load(
    zval_path,
    mmap_mode="r",
)


require(
    np.array_equal(
        persisted_train,
        z_train,
    ),
    "Persisted train ZC changed.",
)

require(
    np.array_equal(
        persisted_val,
        z_val,
    ),
    "Persisted val ZC changed.",
)


# =====================================================================
# Cache manifest
# =====================================================================

fixed_sha = {
    filename:
        sha256_file(
            cache_dir
            / filename
        )
    for filename in fixed_files
}


manifest = {

    "experiment":
        "E12",

    "stage":
        "E12_08",

    "configuration":
        "E3_FIXED_PROBE_ABLATION_CACHE_V001",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "variant":
        variant,

    "e3_ablation_mode":
        e3_name,

    "model_seed":
        seed,

    "selected_checkpoint":
        str(
            checkpoint
        ),

    "selected_checkpoint_sha256":
        checkpoint_sha,

    "selected_epoch":
        int(
            ckpt["epoch"]
        ),

    "semantics": {
        "adaptive_critic":
            bool(
                ckpt[
                    "adaptive_critic"
                ]
            ),

        "adversarial_objective_active":
            bool(
                ckpt[
                    "adversarial_objective_active"
                ]
            ),

        "gate_trainable":
            bool(
                ckpt[
                    "gate_trainable"
                ]
            ),

        "effective_lambda_adv":
            float(
                ckpt[
                    "effective_lambda_adv"
                ]
            ),

        "effective_lambda_ref":
            float(
                ckpt[
                    "effective_lambda_ref"
                ]
            ),

        "effective_lambda_norm":
            float(
                ckpt[
                    "effective_lambda_norm"
                ]
            ),
    },

    "warm_start_provenance": {
        "teacher_checkpoint":
            str(
                teacher_checkpoint
            ),

        "teacher_checkpoint_sha256":
            sha256_file(
                teacher_checkpoint
            ),

        "gate_checkpoint":
            str(
                gate_checkpoint
            ),

        "gate_checkpoint_sha256":
            sha256_file(
                gate_checkpoint
            ),

        "critic_checkpoint":
            str(
                critic_checkpoint
            ),

        "critic_checkpoint_sha256":
            sha256_file(
                critic_checkpoint
            ),
    },

    "source_provenance": {
        "stage1_source":
            str(
                stage1_source
            ),

        "stage1_source_sha256":
            EXPECTED_STAGE1_SHA,

        "gated_source":
            str(
                gated_source
            ),

        "gated_source_sha256":
            EXPECTED_GATED_SHA,

        "e3_trainer":
            str(
                e3_trainer
            ),

        "e3_trainer_sha256":
            EXPECTED_E3_TRAINER_SHA,

        "exporter":
            str(
                Path(__file__).resolve()
            ),

        "exporter_sha256":
            sha256_file(
                Path(__file__).resolve()
            ),

        "e12_07b_lock":
            str(
                LOCK_07B
            ),

        "e12_07b_lock_sha256":
            EXPECTED_LOCK_07B_SHA,
    },

    "data": {
        "data_dir":
            str(
                data_dir
            ),

        "labels_dir":
            str(
                labels_dir
            ),

        "test_split_used":
            False,
    },

    "sampling": {
        "train_samples":
            30000,

        "val_samples":
            10000,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

        "fixed_population_reference":
            str(
                REFERENCE_CACHE
            ),
    },

    "fixed_file_sha256":
        fixed_sha,

    "representation":
        "ZC_FINAL_ADVV2",

    "representation_definition":
        (
            "Variant-specific final "
            "L2-normalized z_c produced by "
            "Stage2GatedTeacher.forward and "
            "gated.extract_representations."
        ),

    "representation_shapes": {
        "train":
            list(
                z_train.shape
            ),

        "val":
            list(
                z_val.shape
            ),
    },

    "representation_dtype":
        "float32",

    "representation_sha256": {
        "train":
            sha256_file(
                ztrain_path
            ),

        "val":
            sha256_file(
                zval_path
            ),
    },

    "norm_statistics": {
        "train":
            train_norm_stats,

        "val":
            val_norm_stats,
    },

    "probe_batch_size":
        256,

    "max_length":
        128,

    "model_training":
        False,

    "model_selection":
        False,

    "hyperparameter_retuning":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "e10_used":
        False,

    "status":
        "SUCCESS",
}


manifest_path = (
    cache_dir
    / "cache_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


manifest_sha = sha256_file(
    manifest_path
)


(cache_dir / "cache_manifest.sha256").write_text(
    f"{manifest_sha}  cache_manifest.json\n"
)


print("EXPORT STATUS                : PASS")
print("CACHE                        :", cache_dir)
print("TRAIN ZC SHA                 :", sha256_file(ztrain_path))
print("VAL ZC SHA                   :", sha256_file(zval_path))
print(
    "TRAIN NORM MAX ERR           :",
    train_norm_stats[
        "max_abs_error_from_one"
    ],
)
print(
    "VAL NORM MAX ERR             :",
    val_norm_stats[
        "max_abs_error_from_one"
    ],
)
print("MANIFEST SHA                 :", manifest_sha)

print()
print("=" * 120)
print(
    f"FINAL: E12_08 {variant} S{seed} "
    "FIXED-PROBE EXPORT PASS"
)
print("=" * 120)
