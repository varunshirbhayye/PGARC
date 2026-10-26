#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E9 = (
    TAI
    / "E9_architecture_family_generalization"
)

DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

LABELS_DIR = ROOT / "content_labels"

LOCKED = (
    E9
    / "05_CACHE"
    / "E9_03_LOCKED_LABELS_V001"
)

LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

LOCK_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.sha256"
)

SUMMARY = (
    E9
    / "08_SUMMARY"
    / "E9_03_TRAINING_INPUT_AUDIT_V001.json"
)


REPS = {
    "DISTILBERT_ENCODER_ONLY": (
        E9
        / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "DISTILBERT_ENCODER_ONLY"
    ),

    "GPT2_DECODER_ONLY": (
        E9
        / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "GPT2_DECODER_ONLY"
    ),

    "BART_ENCODER_SIDE": (
        E9
        / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V002"
        / "BART_ENCODER_SIDE"
    ),
}


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


def load_json(path):

    text = path.read_text(
        encoding="utf-8"
    ).strip()

    try:

        obj = json.loads(text)

        if isinstance(obj, list):
            return obj

        if isinstance(obj, dict):

            for key in [
                "data",
                "records",
                "examples",
                "items",
            ]:

                if (
                    key in obj
                    and isinstance(obj[key], list)
                ):

                    return obj[key]

    except json.JSONDecodeError:

        rows = []

        for line in text.splitlines():

            line = line.strip()

            if line:
                rows.append(
                    json.loads(line)
                )

        return rows

    raise RuntimeError(
        f"Unsupported JSON: {path}"
    )


def load_content_labels(path):

    df = pd.read_csv(path)

    cols = [
        c
        for c in df.columns
        if not str(c).startswith("Unnamed")
    ]

    preferred = [
        "content_label",
        "label",
        "cluster",
        "content_cluster",
    ]

    chosen = None

    for c in preferred:

        if c in cols:

            chosen = c
            break

    if chosen is None:

        numeric = [
            c
            for c in cols
            if pd.api.types.is_numeric_dtype(
                df[c]
            )
        ]

        if len(numeric) == 1:
            chosen = numeric[0]

    if chosen is None:

        raise RuntimeError(
            f"Could not determine content-label column. "
            f"Columns={list(df.columns)}"
        )

    y = pd.to_numeric(
        df[chosen],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    return y, chosen


def rep_stats(path):

    x = np.load(
        path,
        mmap_mode="r",
    )

    if x.shape[1:] != (768,):

        raise RuntimeError(
            f"Wrong representation shape: "
            f"{path} -> {x.shape}"
        )

    sumsq = 0.0
    count = 0

    for start in range(
        0,
        x.shape[0],
        4096,
    ):

        z = np.asarray(
            x[
                start:
                min(
                    start + 4096,
                    x.shape[0],
                )
            ],
            dtype=np.float64,
        )

        if not np.isfinite(z).all():

            raise RuntimeError(
                f"Nonfinite values: {path}"
            )

        sumsq += float(
            np.square(z).sum()
        )

        count += int(
            z.size
        )

    rms = float(
        np.sqrt(
            sumsq / count
        )
    )

    if rms <= 0 or not np.isfinite(rms):

        raise RuntimeError(
            f"Invalid RMS: {rms}"
        )

    return {
        "shape":
            list(x.shape),

        "dtype":
            str(x.dtype),

        "sha256":
            sha256(path),

        "rms":
            rms,
    }


# ================================================================
# HARD SAFETY
# ================================================================

if LOCK.exists() or LOCK_SHA.exists():

    raise FileExistsError(
        "Pretraining lock already exists. "
        "Refusing overwrite."
    )

if LOCKED.exists():

    raise FileExistsError(
        "Locked label directory already exists. "
        "Refusing overwrite."
    )

if SUMMARY.exists():

    raise FileExistsError(
        "Training-input summary already exists. "
        "Refusing overwrite."
    )


train_json = DATA / "train.json"
val_json = DATA / "val.json"

content_train_csv = (
    LABELS_DIR
    / "content_labels_train.csv"
)

content_val_csv = (
    LABELS_DIR
    / "content_labels_val.csv"
)


for p in [
    train_json,
    val_json,
    content_train_csv,
    content_val_csv,
]:

    if not p.exists():
        raise FileNotFoundError(p)


# ================================================================
# CANONICAL LABELS
# ================================================================

train_records = load_json(
    train_json
)

val_records = load_json(
    val_json
)


persona_train = np.asarray(
    [
        int(r["label"])
        for r in train_records
    ],
    dtype=np.int64,
)

persona_val = np.asarray(
    [
        int(r["label"])
        for r in val_records
    ],
    dtype=np.int64,
)


content_train, train_column = (
    load_content_labels(
        content_train_csv
    )
)

content_val, val_column = (
    load_content_labels(
        content_val_csv
    )
)


expected = {
    "train": 117676,
    "val": 14667,
}


if len(persona_train) != expected["train"]:
    raise RuntimeError(
        "Train persona count mismatch."
    )

if len(persona_val) != expected["val"]:
    raise RuntimeError(
        "Val persona count mismatch."
    )

if len(content_train) != expected["train"]:
    raise RuntimeError(
        "Train content count mismatch."
    )

if len(content_val) != expected["val"]:
    raise RuntimeError(
        "Val content count mismatch."
    )


for y, name, upper in [
    (
        persona_train,
        "persona_train",
        199,
    ),
    (
        persona_val,
        "persona_val",
        199,
    ),
    (
        content_train,
        "content_train",
        49,
    ),
    (
        content_val,
        "content_val",
        49,
    ),
]:

    if y.min() < 0 or y.max() > upper:

        raise RuntimeError(
            f"{name} range invalid: "
            f"{y.min()}..{y.max()}"
        )


# ================================================================
# REPRESENTATIONS
# ================================================================

rep_summary = {}


for condition, root in REPS.items():

    train_rep = (
        root
        / "H_RAW_train.npy"
    )

    val_rep = (
        root
        / "H_RAW_val.npy"
    )


    if not train_rep.exists():
        raise FileNotFoundError(train_rep)

    if not val_rep.exists():
        raise FileNotFoundError(val_rep)


    train_stats = rep_stats(
        train_rep
    )

    val_stats = rep_stats(
        val_rep
    )


    if train_stats["shape"] != [
        117676,
        768,
    ]:

        raise RuntimeError(
            f"{condition}: bad train shape"
        )


    if val_stats["shape"] != [
        14667,
        768,
    ]:

        raise RuntimeError(
            f"{condition}: bad val shape"
        )


    rep_summary[
        condition
    ] = {
        "train":
            train_stats,

        "val":
            val_stats,

        "frozen_train_rms":
            train_stats[
                "rms"
            ],

        "scaling":
            "h_scaled = h / frozen_train_rms",
    }


# ================================================================
# CROSS-CHECK LABELS AGAINST EXISTING E1 CACHE
# ================================================================

e1 = (
    TAI
    / "E1_external_leakage"
    / "cache"
    / "seed42"
)

crosscheck = {}


for split, yp, yc in [
    (
        "train",
        persona_train,
        content_train,
    ),
    (
        "val",
        persona_val,
        content_val,
    ),
]:

    idx_path = (
        e1
        / f"{split}_indices.npy"
    )

    p_path = (
        e1
        / f"{split}_persona_labels.npy"
    )

    c_path = (
        e1
        / f"{split}_content_labels.npy"
    )


    if (
        idx_path.exists()
        and p_path.exists()
        and c_path.exists()
    ):

        idx = np.load(
            idx_path
        )

        old_p = np.load(
            p_path
        )

        old_c = np.load(
            c_path
        )


        p_match = bool(
            np.array_equal(
                yp[idx],
                old_p,
            )
        )

        c_match = bool(
            np.array_equal(
                yc[idx],
                old_c,
            )
        )


        if not p_match or not c_match:

            raise RuntimeError(
                f"E1 label cross-check failed: {split}"
            )


        crosscheck[
            split
        ] = {
            "performed":
                True,

            "size":
                int(len(idx)),

            "persona_match":
                p_match,

            "content_match":
                c_match,
        }

    else:

        crosscheck[
            split
        ] = {
            "performed":
                False,
        }


# ================================================================
# SAVE LOCKED LABEL ARRAYS
# ================================================================

LOCKED.mkdir(
    parents=True,
    exist_ok=False,
)


arrays = {
    "persona_labels_train.npy":
        persona_train,

    "persona_labels_val.npy":
        persona_val,

    "content_labels_train.npy":
        content_train,

    "content_labels_val.npy":
        content_val,

    "indices_train.npy":
        np.arange(
            117676,
            dtype=np.int64,
        ),

    "indices_val.npy":
        np.arange(
            14667,
            dtype=np.int64,
        ),
}


array_manifest = {}


for filename, arr in arrays.items():

    path = (
        LOCKED
        / filename
    )

    np.save(
        path,
        arr
    )

    array_manifest[
        filename
    ] = {
        "shape":
            list(arr.shape),

        "dtype":
            str(arr.dtype),

        "sha256":
            sha256(path),
    }

    os.chmod(
        path,
        0o444
    )


# ================================================================
# LOCK
# ================================================================

lock = {
    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_PRETRAINING_PROTOCOL_LOCK_V001",

    "status":
        "LOCKED_FOR_TRAINING",

    "scope":
        "TRAIN_VALIDATION_ONLY",

    "legacy_test_used":
        False,

    "prior_e1_e8_modified":
        False,

    "primary_conditions": [
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "representation_summary":
        rep_summary,

    "labels": {
        "labels_dir":
            str(LABELS_DIR),

        "content_train_csv":
            str(content_train_csv),

        "content_train_sha256":
            sha256(content_train_csv),

        "content_train_column":
            train_column,

        "content_val_csv":
            str(content_val_csv),

        "content_val_sha256":
            sha256(content_val_csv),

        "content_val_column":
            val_column,

        "train_json_sha256":
            sha256(train_json),

        "val_json_sha256":
            sha256(val_json),

        "locked_arrays":
            array_manifest,

        "e1_crosscheck":
            crosscheck,
    },

    "stage1": {
        "input_dim": 768,
        "persona_dim": 128,
        "classes": 200,
        "epochs": 4,
        "selected_epoch": 4,
        "selection":
            "FIXED_BEFORE_TRAINING",

        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "grad_clip": 1.0,

        "wp_bias": False,
        "hard_orthogonal_retraction": True,
        "soft_basis_loss": False,

        "seeds": [
            42,
            43,
            44,
        ],
    },

    "stage2_future_frozen_config": {
        "content_dim": 128,
        "lambda_adv": 0.40,
        "lambda_ref": 0.20,
        "lambda_norm": 0.10,
        "critic_steps": 5,
        "target_norm": 1.0,
        "content_lr": 1e-4,
        "gate_lr": 1e-3,
        "critic_lr": 3e-3,
        "batch_size": 64,
        "epochs": 3,
    },

    "failed_prelock_attempts": {
        "V001":
            "aborted before optimization",

        "V002":
            "aborted before optimization; zero artifacts",

        "V003_smoke":
            "launched while required lock was absent",
    },
}


LOCK.write_text(
    json.dumps(
        lock,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


digest = sha256(
    LOCK
)


LOCK_SHA.write_text(
    f"{digest}  {LOCK.name}\n",
    encoding="utf-8",
)


os.chmod(
    LOCK,
    0o444
)

os.chmod(
    LOCK_SHA,
    0o444
)


SUMMARY.write_text(
    json.dumps(
        {
            "status":
                "PASS",

            "representation_summary":
                rep_summary,

            "label_crosscheck":
                crosscheck,

            "legacy_test_used":
                False,

            "lock_sha256":
                digest,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


os.chmod(
    SUMMARY,
    0o444
)


print("=" * 100)
print("E9 PRETRAINING INPUT AUDIT: PASS")
print("=" * 100)

for condition, row in rep_summary.items():

    print()
    print(condition)

    print(
        "train RMS:",
        row[
            "train"
        ][
            "rms"
        ]
    )

    print(
        "val RMS  :",
        row[
            "val"
        ][
            "rms"
        ]
    )

    print(
        "train SHA:",
        row[
            "train"
        ][
            "sha256"
        ]
    )

    print(
        "val SHA  :",
        row[
            "val"
        ][
            "sha256"
        ]
    )


print()
print(
    "E1 CROSSCHECK:",
    crosscheck
)

print(
    "LOCK SHA256:",
    digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 100)
