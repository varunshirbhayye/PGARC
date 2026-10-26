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

LABELS = ROOT / "content_labels"

LOCKED_LABELS = (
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


REPS = {
    "DISTILBERT_ENCODER_ONLY": (
        E9 / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "DISTILBERT_ENCODER_ONLY"
    ),

    "GPT2_DECODER_ONLY": (
        E9 / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "GPT2_DECODER_ONLY"
    ),

    "BART_ENCODER_SIDE": (
        E9 / "05_CACHE"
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


def load_records(path):
    text = path.read_text(
        encoding="utf-8"
    ).strip()

    try:
        obj = json.loads(text)

        if isinstance(obj, list):
            return obj

        if isinstance(obj, dict):
            for k in [
                "data",
                "records",
                "examples",
                "items",
            ]:
                if (
                    k in obj
                    and isinstance(obj[k], list)
                ):
                    return obj[k]

    except json.JSONDecodeError:
        records = []

        for line in text.splitlines():
            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

        return records

    raise RuntimeError(
        f"Unsupported JSON format: {path}"
    )


def load_content(path):

    df = pd.read_csv(path)

    cols = [
        c for c in df.columns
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
            f"Cannot uniquely identify label column "
            f"in {path}; columns={list(df.columns)}"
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

    if x.ndim != 2:
        raise RuntimeError(
            f"Representation is not rank-2: {path}"
        )

    if x.shape[1] != 768:
        raise RuntimeError(
            f"Expected d=768, got {x.shape}"
        )

    sum_sq = 0.0
    n_values = 0

    chunk = 4096

    for start in range(
        0,
        x.shape[0],
        chunk,
    ):

        z = np.asarray(
            x[
                start:
                min(start + chunk, x.shape[0])
            ],
            dtype=np.float64,
        )

        if not np.isfinite(z).all():
            raise RuntimeError(
                f"Non-finite representation: {path}"
            )

        sum_sq += float(
            np.square(z).sum()
        )

        n_values += z.size

    rms = float(
        np.sqrt(
            sum_sq / n_values
        )
    )

    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError(
            f"Invalid RMS {rms}: {path}"
        )

    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "sha256": sha256(path),
        "rms": rms,
    }


# ---------------------------------------------------------
# HARD SAFETY
# ---------------------------------------------------------

if LOCK.exists() or LOCK_SHA.exists():
    raise FileExistsError(
        "Pretraining lock already exists. "
        "Refusing overwrite."
    )

if LOCKED_LABELS.exists():
    raise FileExistsError(
        "Locked-label directory already exists. "
        "Inspect it before proceeding."
    )


train_json = DATA / "train.json"
val_json = DATA / "val.json"

ct_path = (
    LABELS
    / "content_labels_train.csv"
)

cv_path = (
    LABELS
    / "content_labels_val.csv"
)


for path in [
    train_json,
    val_json,
    ct_path,
    cv_path,
]:
    if not path.exists():
        raise FileNotFoundError(path)


# ---------------------------------------------------------
# LOAD CANONICAL LABELS
# ---------------------------------------------------------

train_records = load_records(
    train_json
)

val_records = load_records(
    val_json
)


yp_train = np.asarray(
    [
        int(r["label"])
        for r in train_records
    ],
    dtype=np.int64,
)

yp_val = np.asarray(
    [
        int(r["label"])
        for r in val_records
    ],
    dtype=np.int64,
)


yc_train, ct_col = load_content(
    ct_path
)

yc_val, cv_col = load_content(
    cv_path
)


if len(yp_train) != 117676:
    raise RuntimeError(
        f"Train persona count={len(yp_train)}"
    )

if len(yp_val) != 14667:
    raise RuntimeError(
        f"Val persona count={len(yp_val)}"
    )

if len(yc_train) != 117676:
    raise RuntimeError(
        f"Train content count={len(yc_train)}"
    )

if len(yc_val) != 14667:
    raise RuntimeError(
        f"Val content count={len(yc_val)}"
    )


if yp_train.min() < 0 or yp_train.max() > 199:
    raise RuntimeError(
        "Train persona label range invalid."
    )

if yp_val.min() < 0 or yp_val.max() > 199:
    raise RuntimeError(
        "Val persona label range invalid."
    )

if yc_train.min() < 0 or yc_train.max() > 49:
    raise RuntimeError(
        "Train content label range invalid."
    )

if yc_val.min() < 0 or yc_val.max() > 49:
    raise RuntimeError(
        "Val content label range invalid."
    )


# ---------------------------------------------------------
# REPRESENTATION AUDIT
# ---------------------------------------------------------

rep_summary = {}


for condition, root in REPS.items():

    train_rep = (
        root / "H_RAW_train.npy"
    )

    val_rep = (
        root / "H_RAW_val.npy"
    )

    for p in [
        train_rep,
        val_rep,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)


    tr = rep_stats(
        train_rep
    )

    va = rep_stats(
        val_rep
    )


    if tr["shape"] != [117676, 768]:
        raise RuntimeError(
            f"{condition} train shape {tr['shape']}"
        )

    if va["shape"] != [14667, 768]:
        raise RuntimeError(
            f"{condition} val shape {va['shape']}"
        )


    rep_summary[
        condition
    ] = {
        "train": tr,
        "val": va,
        "frozen_train_rms":
            tr["rms"],
        "scale_rule":
            "h_scaled = h / train_rms",
    }


# ---------------------------------------------------------
# SAVE LOCKED LABEL ARRAYS
# ---------------------------------------------------------

LOCKED_LABELS.mkdir(
    parents=True,
    exist_ok=False,
)


arrays = {
    "persona_labels_train.npy":
        yp_train,

    "persona_labels_val.npy":
        yp_val,

    "content_labels_train.npy":
        yc_train,

    "content_labels_val.npy":
        yc_val,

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


array_hashes = {}


for name, arr in arrays.items():

    p = LOCKED_LABELS / name

    np.save(
        p,
        arr,
    )

    array_hashes[
        name
    ] = {
        "shape":
            list(arr.shape),

        "file_sha256":
            sha256(p),
    }

    os.chmod(
        p,
        0o444,
    )


# ---------------------------------------------------------
# CROSS-CHECK AGAINST EXISTING E1 VALIDATION CACHE
# ---------------------------------------------------------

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
        yp_train,
        yc_train,
    ),
    (
        "val",
        yp_val,
        yc_val,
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
        and
        p_path.exists()
        and
        c_path.exists()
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

        pm = bool(
            np.array_equal(
                yp[idx],
                old_p,
            )
        )

        cm = bool(
            np.array_equal(
                yc[idx],
                old_c,
            )
        )

        if not pm or not cm:
            raise RuntimeError(
                f"E1 label compatibility failed: {split}"
            )

        crosscheck[
            split
        ] = {
            "performed": True,
            "subset_size":
                int(len(idx)),
            "persona_match":
                pm,
            "content_match":
                cm,
        }

    else:

        crosscheck[
            split
        ] = {
            "performed": False,
        }


# ---------------------------------------------------------
# CREATE PRETRAINING LOCK
# ---------------------------------------------------------

lock = {
    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_PRETRAINING_PROTOCOL_LOCK_V001",

    "status":
        "LOCKED_FOR_TRAINING",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "legacy_test_used":
        False,

    "training_started_before_lock":
        False,

    "note_on_failed_attempt": (
        "The earlier Stage1 V001 execution attempt "
        "terminated at the missing-lock guard before "
        "any optimization step; no checkpoint or "
        "validation result was created."
    ),

    "primary_conditions": [
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "representation_summary":
        rep_summary,

    "labels": {
        "canonical_labels_dir":
            str(LABELS),

        "content_train_csv":
            str(ct_path),

        "content_train_csv_sha256":
            sha256(ct_path),

        "content_train_column":
            ct_col,

        "content_val_csv":
            str(cv_path),

        "content_val_csv_sha256":
            sha256(cv_path),

        "content_val_column":
            cv_col,

        "train_json_sha256":
            sha256(train_json),

        "val_json_sha256":
            sha256(val_json),

        "locked_arrays":
            array_hashes,

        "e1_crosscheck":
            crosscheck,
    },

    "stage1_protocol": {
        "input_dim": 768,
        "persona_dim": 128,
        "persona_classes": 200,

        "classifier":
            "128->256->GELU->Dropout(0.1)->200",

        "epochs": 4,
        "selected_epoch": 4,

        "selection_rule":
            "FIXED_BEFORE_TRAINING",

        "batch_size": 64,
        "learning_rate": 1e-3,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,

        "wp_bias": False,
        "wp_initialization":
            "orthogonal",

        "wp_constraint":
            "hard_orthogonal_retraction",

        "soft_basis_loss": False,

        "seeds": [
            42,
            43,
            44,
        ],
    },

    "stage2_frozen_configuration": {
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

    "prior_E1_E8_modified":
        False,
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
    0o444,
)

os.chmod(
    LOCK_SHA,
    0o444,
)


summary = (
    E9
    / "08_SUMMARY"
    / "E9_03_TRAINING_INPUT_AUDIT_V001.json"
)

if summary.exists():
    raise FileExistsError(summary)


summary.write_text(
    json.dumps(
        {
            "status": "PASS",
            "representations":
                rep_summary,
            "label_crosscheck":
                crosscheck,
            "legacy_test_used":
                False,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)

summary.chmod(
    0o444
)


print("=" * 100)
print("E9 TRAINING INPUT AUDIT: PASS")
print("=" * 100)

for k, v in rep_summary.items():

    print()
    print(k)

    print(
        " train RMS:",
        v["train"]["rms"],
    )

    print(
        " val RMS  :",
        v["val"]["rms"],
    )

    print(
        " train SHA:",
        v["train"]["sha256"],
    )

    print(
        " val SHA  :",
        v["val"]["sha256"],
    )


print()
print(
    "E1 compatibility:",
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
