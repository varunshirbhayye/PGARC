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
E9 = TAI / "E9_architecture_family_generalization"

DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

LABELS_DIR = ROOT / "content_labels"

OUT_DIR = (
    E9
    / "05_CACHE"
    / "E9_03_LOCKED_LABELS_V001"
)

SUMMARY_DIR = E9 / "08_SUMMARY"
PROTOCOL_DIR = E9 / "00_PROTOCOL"

LOCK_JSON = (
    PROTOCOL_DIR
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

LOCK_SHA = (
    PROTOCOL_DIR
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.sha256"
)


REPS = {
    "DISTILBERT_ENCODER_ONLY": {
        "train":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_RAW_train.npy",

        "val":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_RAW_val.npy",

        "representation":
            "masked_mean_final_encoder_hidden_state",
    },

    "GPT2_DECODER_ONLY": {
        "train":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_RAW_train.npy",

        "val":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_RAW_val.npy",

        "representation":
            "masked_mean_final_decoder_only_hidden_state",
    },

    "BART_ENCODER_SIDE": {
        "train":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_train.npy",

        "val":
            E9 / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_val.npy",

        "representation":
            "masked_mean_final_encoder_hidden_state",
    },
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


def array_sha256(x):

    x = np.ascontiguousarray(x)

    return hashlib.sha256(
        x.tobytes()
    ).hexdigest()


def load_json_records(path):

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
                    and isinstance(
                        obj[key],
                        list
                    )
                ):

                    return obj[key]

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
        f"Unsupported JSON structure: {path}"
    )


def load_content_labels(path):

    df = pd.read_csv(path)

    meaningful = [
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

    selected = None

    for c in preferred:

        if c in meaningful:

            selected = c
            break

    if selected is None:

        numeric = [
            c
            for c in meaningful
            if pd.api.types.is_numeric_dtype(
                df[c]
            )
        ]

        if len(numeric) == 1:

            selected = numeric[0]

    if selected is None:

        raise RuntimeError(
            f"Could not uniquely identify label column "
            f"in {path}. Columns={list(df.columns)}"
        )

    y = pd.to_numeric(
        df[selected],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    return (
        y,
        selected,
    )


def representation_stats(path):

    x = np.load(
        path,
        mmap_mode="r",
    )

    if (
        x.ndim != 2
        or
        x.shape[1] != 768
    ):

        raise RuntimeError(
            f"Bad representation shape: "
            f"{path} -> {x.shape}"
        )

    chunk = 4096

    sum_sq = 0.0
    total = 0

    row_norm_sum = 0.0
    row_count = 0

    for start in range(
        0,
        x.shape[0],
        chunk,
    ):

        z = np.asarray(
            x[
                start:
                min(
                    start + chunk,
                    x.shape[0],
                )
            ],
            dtype=np.float64,
        )

        if not np.isfinite(z).all():

            raise RuntimeError(
                f"Non-finite values in {path}"
            )

        sum_sq += float(
            np.square(z).sum()
        )

        total += int(
            z.size
        )

        row_norm_sum += float(
            np.linalg.norm(
                z,
                axis=1,
            ).sum()
        )

        row_count += int(
            z.shape[0]
        )

    rms = float(
        np.sqrt(
            sum_sq / total
        )
    )

    mean_row_norm = (
        row_norm_sum
        /
        row_count
    )

    if (
        not np.isfinite(rms)
        or
        rms <= 0
    ):

        raise RuntimeError(
            f"Invalid RMS for {path}: {rms}"
        )

    return {
        "shape":
            list(x.shape),

        "dtype":
            str(x.dtype),

        "rms":
            rms,

        "mean_row_l2_norm":
            float(
                mean_row_norm
            ),

        "sha256":
            sha256(path),

        "readonly":
            not os.access(
                path,
                os.W_OK,
            ),
    }


# =====================================================================
# SAFETY
# =====================================================================

if OUT_DIR.exists():

    raise FileExistsError(
        f"Locked label directory already exists: "
        f"{OUT_DIR}"
    )

if LOCK_JSON.exists() or LOCK_SHA.exists():

    raise FileExistsError(
        "Pretraining lock already exists. "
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


for path in [
    train_json,
    val_json,
    content_train_csv,
    content_val_csv,
]:

    if not path.exists():

        raise FileNotFoundError(path)


for condition, spec in REPS.items():

    for split in [
        "train",
        "val",
    ]:

        if not spec[split].exists():

            raise FileNotFoundError(
                spec[split]
            )


# =====================================================================
# LABELS
# =====================================================================

train_records = load_json_records(
    train_json
)

val_records = load_json_records(
    val_json
)


persona_train = np.array(
    [
        int(r["label"])
        for r in train_records
    ],
    dtype=np.int64,
)

persona_val = np.array(
    [
        int(r["label"])
        for r in val_records
    ],
    dtype=np.int64,
)


content_train, train_col = (
    load_content_labels(
        content_train_csv
    )
)

content_val, val_col = (
    load_content_labels(
        content_val_csv
    )
)


expected = {
    "train": 117676,
    "val": 14667,
}


for split, p, c in [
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

    if len(p) != expected[split]:

        raise RuntimeError(
            f"Persona {split} count mismatch: "
            f"{len(p)}"
        )

    if len(c) != expected[split]:

        raise RuntimeError(
            f"Content {split} count mismatch: "
            f"{len(c)}"
        )

    if p.min() < 0 or p.max() > 199:

        raise RuntimeError(
            f"Persona label range invalid: "
            f"{split} {p.min()}..{p.max()}"
        )

    if c.min() < 0 or c.max() > 49:

        raise RuntimeError(
            f"Content label range invalid: "
            f"{split} {c.min()}..{c.max()}"
        )


# =====================================================================
# OPTIONAL CROSS-CHECK AGAINST EXISTING E1 SUBSETS
# =====================================================================

e1 = (
    TAI
    / "E1_external_leakage"
    / "cache"
    / "seed42"
)

cross_checks = {}


for split, p_full, c_full in [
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
        and
        p_path.exists()
        and
        c_path.exists()
    ):

        idx = np.load(
            idx_path
        )

        p_old = np.load(
            p_path
        )

        c_old = np.load(
            c_path
        )

        persona_match = bool(
            np.array_equal(
                p_full[idx],
                p_old,
            )
        )

        content_match = bool(
            np.array_equal(
                c_full[idx],
                c_old,
            )
        )

        if (
            not persona_match
            or
            not content_match
        ):

            raise RuntimeError(
                f"E1 compatibility failed "
                f"for {split}"
            )

        cross_checks[split] = {
            "performed": True,
            "subset_size":
                int(len(idx)),
            "persona_match":
                persona_match,
            "content_match":
                content_match,
        }

    else:

        cross_checks[split] = {
            "performed": False,
            "reason":
                "E1 subset files not all present",
        }


# =====================================================================
# REPRESENTATION STATS + TRAIN-DERIVED SCALE
# =====================================================================

representation_summary = {}


for condition, spec in REPS.items():

    train_stats = (
        representation_stats(
            spec["train"]
        )
    )

    val_stats = (
        representation_stats(
            spec["val"]
        )
    )

    if (
        train_stats["shape"]
        !=
        [117676, 768]
    ):

        raise RuntimeError(
            f"Bad train shape: {condition}"
        )

    if (
        val_stats["shape"]
        !=
        [14667, 768]
    ):

        raise RuntimeError(
            f"Bad val shape: {condition}"
        )

    representation_summary[
        condition
    ] = {
        "representation":
            spec[
                "representation"
            ],

        "train":
            train_stats,

        "val":
            val_stats,

        "input_scale_rule":
            "h_scaled = h / train_rms",

        "frozen_train_rms":
            train_stats[
                "rms"
            ],
    }


# =====================================================================
# SAVE LOCKED LABEL ARRAYS
# =====================================================================

OUT_DIR.mkdir(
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
            len(
                persona_train
            ),
            dtype=np.int64,
        ),

    "indices_val.npy":
        np.arange(
            len(
                persona_val
            ),
            dtype=np.int64,
        ),
}


array_manifest = {}


for name, arr in arrays.items():

    path = OUT_DIR / name

    np.save(
        path,
        arr,
    )

    os.chmod(
        path,
        0o444,
    )

    array_manifest[name] = {
        "shape":
            list(arr.shape),

        "dtype":
            str(arr.dtype),

        "array_sha256":
            array_sha256(
                arr
            ),

        "file_sha256":
            sha256(
                path
            ),

        "readonly":
            not os.access(
                path,
                os.W_OK,
            ),
    }


# =====================================================================
# FINAL E9 PRETRAINING LOCK
# =====================================================================

lock = {
    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_PRETRAINING_PROTOCOL_LOCK_V001",

    "status":
        "LOCKED_FOR_TRAINING",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "prior_E1_E8_modified":
        False,

    "legacy_test_used":
        False,

    "training_started_before_this_lock":
        False,

    "primary_conditions": [
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "representation_summary":
        representation_summary,

    "common_preprocessing": {
        "pooling":
            "masked_mean",

        "global_scale_control":
            (
                "Each architecture is divided by "
                "its own training-set scalar RMS. "
                "The scalar uses no labels and no "
                "validation/test examples."
            ),

        "hidden_dimension":
            768,

        "max_sequence_length":
            128,
    },

    "labels": {
        "canonical_content_labels_dir":
            str(
                LABELS_DIR
            ),

        "content_train_csv":
            str(
                content_train_csv
            ),

        "content_train_csv_sha256":
            sha256(
                content_train_csv
            ),

        "content_train_column":
            train_col,

        "content_val_csv":
            str(
                content_val_csv
            ),

        "content_val_csv_sha256":
            sha256(
                content_val_csv
            ),

        "content_val_column":
            val_col,

        "train_json":
            str(
                train_json
            ),

        "train_json_sha256":
            sha256(
                train_json
            ),

        "val_json":
            str(
                val_json
            ),

        "val_json_sha256":
            sha256(
                val_json
            ),

        "persona_classes":
            200,

        "content_classes":
            50,

        "array_manifest":
            array_manifest,

        "cross_checks_with_E1":
            cross_checks,
    },

    "stage1_protocol": {
        "persona_dim":
            128,

        "input_dim":
            768,

        "persona_classifier":
            "128->256->GELU->Dropout(0.1)->200",

        "wp_bias":
            False,

        "wp_initialization":
            "orthogonal",

        "wp_constraint":
            "hard orthogonal retraction after every optimizer step",

        "soft_basis_loss":
            False,

        "epochs":
            4,

        "epoch_selection":
            "FIXED_EPOCH_4_NO_VALIDATION_SELECTION",

        "batch_size":
            64,

        "learning_rate":
            1e-3,

        "weight_decay":
            0.01,

        "gradient_clip":
            1.0,

        "seeds": [
            42,
            43,
            44,
        ],
    },

    "future_stage2_frozen_config": {
        "content_dim":
            128,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_norm":
            0.10,

        "critic_steps":
            5,

        "target_norm":
            1.0,

        "content_lr":
            1e-4,

        "gate_lr":
            1e-3,

        "critic_lr":
            3e-3,

        "batch_size":
            64,

        "epochs":
            3,
    },

    "interpretation":
        (
            "E9 supplements E1-E8 and never "
            "replaces the frozen canonical "
            "E1-E8 results."
        ),
}


LOCK_JSON.write_text(
    json.dumps(
        lock,
        indent=2,
    )
    +
    "\n",
    encoding="utf-8",
)


digest = sha256(
    LOCK_JSON
)


LOCK_SHA.write_text(
    f"{digest}  {LOCK_JSON.name}\n",
    encoding="utf-8",
)


os.chmod(
    LOCK_JSON,
    0o444,
)

os.chmod(
    LOCK_SHA,
    0o444,
)


summary_path = (
    SUMMARY_DIR
    / "E9_03_TRAINING_INPUT_AUDIT_V001.json"
)

if summary_path.exists():

    raise FileExistsError(
        summary_path
    )


summary_path.write_text(
    json.dumps(
        {
            "status":
                "PASS",

            "representations":
                representation_summary,

            "cross_checks":
                cross_checks,

            "locked_labels":
                array_manifest,
        },
        indent=2,
    )
    +
    "\n",
    encoding="utf-8",
)


os.chmod(
    summary_path,
    0o444,
)


print("=" * 100)
print("E9 TRAINING INPUT AUDIT: PASS")
print("=" * 100)

for condition, row in (
    representation_summary.items()
):

    print()
    print(condition)

    print(
        " train RMS :",
        row[
            "train"
        ][
            "rms"
        ]
    )

    print(
        " val RMS   :",
        row[
            "val"
        ][
            "rms"
        ]
    )

    print(
        " train SHA :",
        row[
            "train"
        ][
            "sha256"
        ]
    )

    print(
        " val SHA   :",
        row[
            "val"
        ][
            "sha256"
        ]
    )


print()
print(
    "Canonical labels:",
    LABELS_DIR
)

print(
    "E1 cross-checks:",
    cross_checks
)

print(
    "LOCK SHA256:",
    digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 100)
