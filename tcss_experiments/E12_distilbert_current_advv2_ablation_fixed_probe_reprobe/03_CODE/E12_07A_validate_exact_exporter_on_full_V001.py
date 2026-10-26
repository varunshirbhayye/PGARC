#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E8 = TAI / "E8_efficiency_reproducibility"
E3 = TAI / "E3_component_ablations"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

TRAINING = ROOT / "training"

sys.path.insert(
    0,
    str(TRAINING),
)

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


OUT = (
    E12
    / "01_PREFLIGHT"
    / "E12_07A_FULL_EXPORTER_VALIDATION_V001.json"
)


SEEDS = [42, 43, 44]

FULL_CKPT = {
    42: (
        ROOT
        / "results/stage2_linear_adv"
        / "selected_linear_adv_seed42.pt"
    ),
    43: (
        ROOT
        / "results/stage2_linear_adv"
        / "selected_linear_adv_seed43.pt"
    ),
    44: (
        ROOT
        / "results/stage2_linear_adv"
        / "selected_linear_adv_seed44.pt"
    ),
}


EXPECTED_FULL_SHA = {
    42:
        "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    43:
        "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    44:
        "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
}


EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_GATED_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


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


def corrected_cache(seed):

    if seed == 42:
        return E1 / "cache" / "seed42"

    return (
        E8
        / "cache"
        / "E8_05_FIXED_S42_V002"
        / f"seed{seed}"
    )


def norm_stats(x):

    norms = np.linalg.norm(
        x,
        axis=1,
    )

    return {
        "mean":
            float(norms.mean()),

        "std":
            float(norms.std()),

        "min":
            float(norms.min()),

        "max":
            float(norms.max()),

        "max_abs_error_from_one":
            float(
                np.max(
                    np.abs(
                        norms - 1.0
                    )
                )
            ),
    }


# ---------------------------------------------------------------------
# Source lock
# ---------------------------------------------------------------------

stage1_source = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

gated_source = (
    TRAINING
    / "train_stage2_gated_teacher.py"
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


# ---------------------------------------------------------------------
# Canonical fixed population
# ---------------------------------------------------------------------

reference_cache = (
    E1
    / "cache"
    / "seed42"
)

train_indices = np.load(
    reference_cache
    / "train_indices.npy"
)

val_indices = np.load(
    reference_cache
    / "val_indices.npy"
)


require(
    sha256_file(
        reference_cache
        / "train_indices.npy"
    )
    == TRAIN_INDEX_SHA,
    "Train-index SHA mismatch.",
)

require(
    sha256_file(
        reference_cache
        / "val_indices.npy"
    )
    == VAL_INDEX_SHA,
    "Val-index SHA mismatch.",
)


require(
    train_indices.shape
    == (30000,),
    "Train indices shape mismatch.",
)

require(
    val_indices.shape
    == (10000,),
    "Val indices shape mismatch.",
)


# ---------------------------------------------------------------------
# Dataset — exact E3 construction
# ---------------------------------------------------------------------

data_dir = (
    ROOT
    / "processed_data"
)

labels_dir = (
    ROOT
    / "content_labels"
)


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


# ---------------------------------------------------------------------
# Fixed-label identity
# ---------------------------------------------------------------------

require(
    np.array_equal(
        train_dataset.persona_labels[
            train_indices
        ],
        np.load(
            reference_cache
            / "train_persona_labels.npy"
        ),
    ),
    "Train persona labels mismatch.",
)

require(
    np.array_equal(
        val_dataset.persona_labels[
            val_indices
        ],
        np.load(
            reference_cache
            / "val_persona_labels.npy"
        ),
    ),
    "Val persona labels mismatch.",
)

require(
    np.array_equal(
        np.asarray(
            train_content_labels
        )[train_indices],
        np.load(
            reference_cache
            / "train_content_labels.npy"
        ),
    ),
    "Train content labels mismatch.",
)

require(
    np.array_equal(
        np.asarray(
            val_content_labels
        )[val_indices],
        np.load(
            reference_cache
            / "val_content_labels.npy"
        ),
    ),
    "Val content labels mismatch.",
)


# ---------------------------------------------------------------------
# Exact tokenizer
# ---------------------------------------------------------------------

tokenizer = (
    stage1.AutoTokenizer
    .from_pretrained(
        "distilbert-base-uncased",
        use_fast=True,
    )
)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("=" * 120)
print("E12_07A — VALIDATE EXACT EXPORTER ON TRUE E3 FULL")
print("=" * 120)

print("DEVICE                       :", device)
print("FIXED TRAIN INDICES          : 30000 PASS")
print("FIXED VAL INDICES            : 10000 PASS")
print("FIXED LABEL IDENTITY         : PASS")
print()


rows = []


for seed in SEEDS:

    print("-" * 120)
    print(f"SEED {seed}")
    print("-" * 120)


    checkpoint = FULL_CKPT[
        seed
    ]

    require(
        checkpoint.exists(),
        f"Missing FULL checkpoint: {checkpoint}",
    )


    require(
        sha256_file(checkpoint)
        == EXPECTED_FULL_SHA[seed],
        f"S{seed}: FULL checkpoint SHA mismatch.",
    )


    ckpt = load_ckpt(
        checkpoint
    )


    require(
        int(ckpt["seed"])
        == seed,
        f"S{seed}: checkpoint seed mismatch.",
    )

    require(
        int(ckpt["epoch"])
        == 3,
        f"S{seed}: checkpoint epoch mismatch.",
    )


    args = ckpt[
        "args"
    ]


    require(
        int(args["probe_batch_size"])
        == 256,
        f"S{seed}: probe batch size mismatch.",
    )

    require(
        int(args["max_length"])
        == 128,
        f"S{seed}: max_length mismatch.",
    )


    # -------------------------------------------------------------
    # Exact E3 architecture reconstruction
    # -------------------------------------------------------------

    teacher = (
        stage1.PersonaSubspaceModel(
            model_name=
                "distilbert-base-uncased",
            num_persona_classes=200,
            freeze_layers=4,
            rep_dim=128,
            classifier_hidden=256,
            dropout=0.10,
        )
    )


    teacher_ckpt_path = Path(
        args[
            "teacher_checkpoint"
        ]
    )


    require(
        teacher_ckpt_path.exists(),
        (
            f"S{seed}: missing teacher checkpoint: "
            f"{teacher_ckpt_path}"
        ),
    )


    teacher_ckpt = load_ckpt(
        teacher_ckpt_path
    )


    teacher.load_state_dict(
        teacher_ckpt[
            "model_state_dict"
        ],
        strict=True,
    )


    model = (
        gated.Stage2GatedTeacher(
            teacher=teacher,
            num_content_classes=50,
            content_hidden=256,
            rep_dim=128,
            dropout=0.10,
            gate_init=-4.0,
        )
    )


    # Important:
    # final checkpoint contains complete model_state_dict.
    # No warm-start checkpoint is substituted here.
    model.load_state_dict(
        ckpt[
            "model_state_dict"
        ],
        strict=True,
    )


    model.to(
        device
    )

    model.eval()
    model.frozen_eval()


    # -------------------------------------------------------------
    # Canonical existing extraction helper
    # -------------------------------------------------------------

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


    require(
        z_train.shape
        == (30000, 128),
        (
            f"S{seed}: train representation "
            f"shape {z_train.shape}"
        ),
    )

    require(
        z_val.shape
        == (10000, 128),
        (
            f"S{seed}: val representation "
            f"shape {z_val.shape}"
        ),
    )


    require(
        np.isfinite(
            z_train
        ).all(),
        f"S{seed}: nonfinite train representation.",
    )

    require(
        np.isfinite(
            z_val
        ).all(),
        f"S{seed}: nonfinite val representation.",
    )


    train_norm = norm_stats(
        z_train
    )

    val_norm = norm_stats(
        z_val
    )


    require(
        train_norm[
            "max_abs_error_from_one"
        ]
        <= 1e-4,
        f"S{seed}: train L2 norm failure.",
    )

    require(
        val_norm[
            "max_abs_error_from_one"
        ]
        <= 1e-4,
        f"S{seed}: val L2 norm failure.",
    )


    # -------------------------------------------------------------
    # Compare with known corrected cache
    # -------------------------------------------------------------

    cache = corrected_cache(
        seed
    )


    existing_train = np.load(
        cache
        / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    existing_val = np.load(
        cache
        / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )


    train_diff = np.abs(
        z_train.astype(
            np.float64
        )
        -
        np.asarray(
            existing_train,
            dtype=np.float64,
        )
    )

    val_diff = np.abs(
        z_val.astype(
            np.float64
        )
        -
        np.asarray(
            existing_val,
            dtype=np.float64,
        )
    )


    train_exact = bool(
        np.array_equal(
            z_train,
            existing_train,
        )
    )

    val_exact = bool(
        np.array_equal(
            z_val,
            existing_val,
        )
    )


    train_max_abs = float(
        train_diff.max()
    )

    val_max_abs = float(
        val_diff.max()
    )


    print(
        "CHECKPOINT SHA               : PASS"
    )

    print(
        "STRICT MODEL LOAD            : PASS"
    )

    print(
        "TRAIN SHAPE                  :",
        z_train.shape,
    )

    print(
        "VAL SHAPE                    :",
        z_val.shape,
    )

    print(
        "TRAIN UNIT NORM MAX ERR      :",
        train_norm[
            "max_abs_error_from_one"
        ],
    )

    print(
        "VAL UNIT NORM MAX ERR        :",
        val_norm[
            "max_abs_error_from_one"
        ],
    )

    print(
        "TRAIN ARRAY EXACT            :",
        train_exact,
    )

    print(
        "VAL ARRAY EXACT              :",
        val_exact,
    )

    print(
        "TRAIN MAX ABS DIFF           :",
        train_max_abs,
    )

    print(
        "VAL MAX ABS DIFF             :",
        val_max_abs,
    )


    rows.append({
        "seed":
            seed,

        "checkpoint":
            str(checkpoint),

        "checkpoint_sha256":
            EXPECTED_FULL_SHA[
                seed
            ],

        "corrected_cache":
            str(cache),

        "train_shape":
            list(
                z_train.shape
            ),

        "val_shape":
            list(
                z_val.shape
            ),

        "train_exact_array_equal":
            train_exact,

        "val_exact_array_equal":
            val_exact,

        "train_max_abs_diff":
            train_max_abs,

        "val_max_abs_diff":
            val_max_abs,

        "train_norm_statistics":
            train_norm,

        "val_norm_statistics":
            val_norm,
    })


    del model
    del teacher
    del z_train
    del z_val

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


audit = {
    "experiment":
        "E12",

    "stage":
        "E12_07A",

    "purpose":
        (
            "Validate exact canonical DistilBERT "
            "representation export implementation "
            "against existing corrected E3 FULL caches."
        ),

    "model_training":
        False,

    "hyperparameter_retuning":
        False,

    "legacy_test_used":
        False,

    "fixed_train_indices_sha256":
        TRAIN_INDEX_SHA,

    "fixed_val_indices_sha256":
        VAL_INDEX_SHA,

    "representation":
        "z_c_normalized",

    "extractor":
        "train_stage2_gated_teacher.extract_representations",

    "rows":
        rows,
}


OUT.write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


print()
print("=" * 120)
print("E12_07A SUMMARY")
print("=" * 120)

for row in rows:

    print(
        f"S{row['seed']} | "
        f"train_exact={row['train_exact_array_equal']} | "
        f"val_exact={row['val_exact_array_equal']} | "
        f"train_maxdiff={row['train_max_abs_diff']:.3e} | "
        f"val_maxdiff={row['val_max_abs_diff']:.3e}"
    )


print()
print("AUDIT:")
print(OUT)

print()
print(
    "FINAL: E12_07A FULL EXPORTER "
    "VALIDATION COMPLETE"
)
