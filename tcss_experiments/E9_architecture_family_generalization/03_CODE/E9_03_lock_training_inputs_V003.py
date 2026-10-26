#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd


# =====================================================================
# PATHS
# =====================================================================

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

LOCKED_LABELS = (
    E9
    / "05_CACHE"
    / "E9_03_LOCKED_LABELS_V001"
)

LOCK_JSON = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

LOCK_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.sha256"
)

SUMMARY_JSON = (
    E9
    / "08_SUMMARY"
    / "E9_03_TRAINING_INPUT_AUDIT_V002.json"
)


# =====================================================================
# EXACT PRIMARY REPRESENTATIONS
# =====================================================================

REPS = {
    "DISTILBERT_ENCODER_ONLY": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_train.npy"
        ),

        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_val.npy"
        ),

        "expected_train_sha256":
            "903545f67585c2f64d87087b73dc26dffaa2dceba03922bd4c9cf4099dcf07ad",

        "expected_val_sha256":
            "2a3b13b058fb542b2a4989b499e06fdb7f3b9b6860fd06407a117916aa645816",

        "representation":
            "masked_mean_final_encoder_hidden_state",

        "architecture_family":
            "encoder_only",
    },

    "GPT2_DECODER_ONLY": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_train.npy"
        ),

        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_val.npy"
        ),

        "expected_train_sha256":
            "d7a4567251be1a03652034df920c2a00c5cedf27a900c3ebc3db980e4b13ef4b",

        "expected_val_sha256":
            "12ef778200fc770f1b13f7a6d2580b9bb33b7c9748328964d5bcb08c255b44ee",

        "representation":
            "masked_mean_final_decoder_only_hidden_state",

        "architecture_family":
            "decoder_only",
    },

    "BART_ENCODER_SIDE": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_train.npy"
        ),

        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_val.npy"
        ),

        "expected_train_sha256":
            "337fca7047994d6e7c626faa31bfbb4823c479ee8a237d51249c662ae968e647",

        "expected_val_sha256":
            "90293f5fd992d6f45331fa7756eb47f16ba076ca6a959a2f6ed985b9cea767f2",

        "representation":
            "masked_mean_final_encoder_hidden_state",

        "architecture_family":
            "encoder_decoder",
    },
}


# =====================================================================
# HELPERS
# =====================================================================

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

        rows = []

        for line in text.splitlines():

            line = line.strip()

            if line:

                rows.append(
                    json.loads(line)
                )

        return rows

    raise RuntimeError(
        f"Unsupported JSON structure: {path}"
    )


def load_content_labels(path):

    df = pd.read_csv(path)

    columns = [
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

    for col in preferred:

        if col in columns:

            selected = col
            break

    if selected is None:

        numeric = [
            c
            for c in columns
            if pd.api.types.is_numeric_dtype(
                df[c]
            )
        ]

        if len(numeric) == 1:

            selected = numeric[0]

    if selected is None:

        raise RuntimeError(
            f"Could not uniquely identify content-label column "
            f"in {path}. Columns={list(df.columns)}"
        )

    y = pd.to_numeric(
        df[selected],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    return y, selected


def representation_stats(path):

    x = np.load(
        path,
        mmap_mode="r",
    )

    if x.ndim != 2:

        raise RuntimeError(
            f"Expected rank-2 representation: {path}"
        )

    if x.shape[1] != 768:

        raise RuntimeError(
            f"Expected hidden dimension 768: "
            f"{path} -> {x.shape}"
        )

    sum_sq = 0.0
    count = 0

    for start in range(
        0,
        x.shape[0],
        4096,
    ):

        end = min(
            start + 4096,
            x.shape[0],
        )

        z = np.asarray(
            x[start:end],
            dtype=np.float64,
        )

        if not np.isfinite(z).all():

            raise RuntimeError(
                f"Non-finite representation: {path}"
            )

        sum_sq += float(
            np.square(z).sum()
        )

        count += int(
            z.size
        )

    rms = float(
        np.sqrt(
            sum_sq / count
        )
    )

    if (
        not np.isfinite(rms)
        or rms <= 0
    ):

        raise RuntimeError(
            f"Invalid RMS {rms}: {path}"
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


# =====================================================================
# HARD SAFETY
# =====================================================================

if LOCK_JSON.exists() or LOCK_SHA.exists():

    raise FileExistsError(
        "Actual pretraining lock already exists. "
        "Refusing overwrite."
    )

if LOCKED_LABELS.exists():

    raise FileExistsError(
        "Locked-label directory already exists. "
        "Inspect before continuing."
    )

if SUMMARY_JSON.exists():

    raise FileExistsError(
        "V002 input-audit summary already exists."
    )


# =====================================================================
# EXACT REPRESENTATION AUDIT
# =====================================================================

representation_summary = {}


for condition, spec in REPS.items():

    train_path = spec["train"]
    val_path = spec["val"]

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not val_path.exists():
        raise FileNotFoundError(val_path)


    train_stats = representation_stats(
        train_path
    )

    val_stats = representation_stats(
        val_path
    )


    if train_stats["shape"] != [
        117676,
        768,
    ]:

        raise RuntimeError(
            f"{condition}: train shape mismatch "
            f"{train_stats['shape']}"
        )


    if val_stats["shape"] != [
        14667,
        768,
    ]:

        raise RuntimeError(
            f"{condition}: val shape mismatch "
            f"{val_stats['shape']}"
        )


    if (
        train_stats["sha256"]
        != spec[
            "expected_train_sha256"
        ]
    ):

        raise RuntimeError(
            f"{condition}: TRAIN HASH MISMATCH"
        )


    if (
        val_stats["sha256"]
        != spec[
            "expected_val_sha256"
        ]
    ):

        raise RuntimeError(
            f"{condition}: VAL HASH MISMATCH"
        )


    representation_summary[
        condition
    ] = {
        "architecture_family":
            spec[
                "architecture_family"
            ],

        "representation":
            spec[
                "representation"
            ],

        "train_path":
            str(
                train_path
            ),

        "val_path":
            str(
                val_path
            ),

        "train":
            train_stats,

        "val":
            val_stats,

        "frozen_train_rms":
            train_stats[
                "rms"
            ],

        "input_scale_rule":
            "h_scaled = h / frozen_train_rms",
    }


# =====================================================================
# CANONICAL LABELS
# =====================================================================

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


train_records = load_records(
    train_json
)

val_records = load_records(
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


checks = {
    "persona_train_count":
        len(persona_train)
        == 117676,

    "persona_val_count":
        len(persona_val)
        == 14667,

    "content_train_count":
        len(content_train)
        == 117676,

    "content_val_count":
        len(content_val)
        == 14667,

    "persona_train_range":
        (
            persona_train.min() >= 0
            and persona_train.max() <= 199
        ),

    "persona_val_range":
        (
            persona_val.min() >= 0
            and persona_val.max() <= 199
        ),

    "content_train_range":
        (
            content_train.min() >= 0
            and content_train.max() <= 49
        ),

    "content_val_range":
        (
            content_val.min() >= 0
            and content_val.max() <= 49
        ),

    "persona_train_200_classes":
        len(
            np.unique(
                persona_train
            )
        )
        == 200,

    "persona_val_200_classes":
        len(
            np.unique(
                persona_val
            )
        )
        == 200,

    "content_train_50_classes":
        len(
            np.unique(
                content_train
            )
        )
        == 50,

    # Validation need not contain every training class.
    # It must contain only valid classes learned from training.
    "content_val_classes_subset_of_train":
        set(
            np.unique(
                content_val
            ).tolist()
        ).issubset(
            set(
                np.unique(
                    content_train
                ).tolist()
            )
        ),
}


failed = [
    k
    for k, v in checks.items()
    if not v
]


if failed:

    raise RuntimeError(
        "Label checks failed: "
        + ", ".join(
            failed
        )
    )


# =====================================================================
# E1 CROSS-CHECK
# =====================================================================

E1 = (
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
        E1
        / f"{split}_indices.npy"
    )

    p_path = (
        E1
        / f"{split}_persona_labels.npy"
    )

    c_path = (
        E1
        / f"{split}_content_labels.npy"
    )


    if not (
        idx_path.exists()
        and p_path.exists()
        and c_path.exists()
    ):

        crosscheck[
            split
        ] = {
            "performed":
                False,
        }

        continue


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


    if not p_match:

        raise RuntimeError(
            f"E1 persona-label mismatch: {split}"
        )


    if not c_match:

        raise RuntimeError(
            f"E1 content-label mismatch: {split}"
        )


    crosscheck[
        split
    ] = {
        "performed":
            True,

        "subset_size":
            int(
                len(idx)
            ),

        "persona_match":
            p_match,

        "content_match":
            c_match,
    }


# =====================================================================
# LOCK LABEL ARRAYS
# =====================================================================

LOCKED_LABELS.mkdir(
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


for filename, array in arrays.items():

    path = (
        LOCKED_LABELS
        / filename
    )

    np.save(
        path,
        array
    )

    array_manifest[
        filename
    ] = {
        "shape":
            list(
                array.shape
            ),

        "dtype":
            str(
                array.dtype
            ),

        "file_sha256":
            sha256(
                path
            ),
    }

    os.chmod(
        path,
        0o444
    )


# =====================================================================
# CREATE FIRST ACTUAL PRETRAINING LOCK
# =====================================================================

lock = {
    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_PRETRAINING_PROTOCOL_LOCK_V001",

    "builder_version":
        "E9_03_lock_training_inputs_V003",

    "status":
        "LOCKED_FOR_TRAINING",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "legacy_test_used":
        False,

    "prior_E1_E8_modified":
        False,

    "primary_conditions": [
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "representation_summary":
        representation_summary,

    "representation_naming_note": (
        "V001 DistilBERT/GPT2 caches use H_train.npy/H_val.npy. "
        "BART encoder-side V002 uses H_RAW_train.npy/H_RAW_val.npy. "
        "The differing filenames do not indicate differing array semantics."
    ),

    "excluded_primary_representation": {
        "condition":
            "BART_ENCODER_DECODER",

        "status":
            "PRESERVED_SUPPLEMENTARY_NOT_PRIMARY",
    },

    "scaling_protocol": {
        "rule":
            "h_scaled = h / train_rms",

        "fit_data":
            "training representation only",

        "uses_labels":
            False,

        "uses_validation_statistics":
            False,

        "uses_test_statistics":
            False,
    },

    "labels": {
        "canonical_labels_dir":
            str(
                LABELS_DIR
            ),

        "content_train_csv":
            str(
                content_train_csv
            ),

        "content_train_sha256":
            sha256(
                content_train_csv
            ),

        "content_train_column":
            train_col,

        "content_val_csv":
            str(
                content_val_csv
            ),

        "content_val_sha256":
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

        "checks":
            checks,

        "e1_crosscheck":
            crosscheck,

        "locked_array_manifest":
            array_manifest,
    },

    "stage1_protocol": {
        "input_dim":
            768,

        "persona_dim":
            128,

        "persona_classes":
            200,

        "classifier":
            "128->256->GELU->Dropout(0.1)->200",

        "wp_bias":
            False,

        "wp_initialization":
            "orthogonal",

        "wp_constraint":
            "hard_orthogonal_retraction_after_each_optimizer_step",

        "soft_basis_loss":
            False,

        "epochs":
            4,

        "selected_epoch":
            4,

        "selection_rule":
            "FIXED_BEFORE_TRAINING",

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

    "future_stage2_protocol": {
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

    "prelock_attempt_history": {
        "stage1_V001":
            "aborted before optimization because lock absent",

        "stage1_V002":
            "aborted before optimization because lock absent; zero artifacts",

        "stage1_V003_smoke":
            "aborted before optimization because lock absent",

        "experimental_results_from_attempts":
            False,
    },
}


LOCK_JSON.write_text(
    json.dumps(
        lock,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


lock_digest = sha256(
    LOCK_JSON
)


LOCK_SHA.write_text(
    f"{lock_digest}  {LOCK_JSON.name}\n",
    encoding="utf-8",
)


os.chmod(
    LOCK_JSON,
    0o444
)

os.chmod(
    LOCK_SHA,
    0o444
)


# =====================================================================
# SUMMARY
# =====================================================================

SUMMARY_JSON.write_text(
    json.dumps(
        {
            "status":
                "PASS",

            "representation_summary":
                representation_summary,

            "label_checks":
                checks,

            "e1_crosscheck":
                crosscheck,

            "lock_sha256":
                lock_digest,

            "legacy_test_used":
                False,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


os.chmod(
    SUMMARY_JSON,
    0o444
)


# =====================================================================
# TERMINAL
# =====================================================================

print("=" * 110)
print("E9 PRETRAINING INPUT AUDIT: PASS")
print("=" * 110)


for condition, row in representation_summary.items():

    print()
    print(condition)

    print(
        " train path :",
        row["train_path"]
    )

    print(
        " train shape:",
        row["train"]["shape"]
    )

    print(
        " val shape  :",
        row["val"]["shape"]
    )

    print(
        " train RMS  :",
        row["frozen_train_rms"]
    )

    print(
        " train SHA  :",
        row["train"]["sha256"]
    )

    print(
        " val SHA    :",
        row["val"]["sha256"]
    )


print()
print(
    "CONTENT LABEL DIR:",
    LABELS_DIR
)

print(
    "E1 CROSSCHECK:",
    crosscheck
)

print(
    "LOCK SHA256:",
    lock_digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 110)
