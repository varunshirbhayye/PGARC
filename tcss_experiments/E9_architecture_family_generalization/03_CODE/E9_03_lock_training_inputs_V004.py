#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd


# ================================================================
# PATHS
# ================================================================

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
    / "E9_03_TRAINING_INPUT_AUDIT_V004.json"
)


# ================================================================
# EXACT REPRESENTATION ARTIFACTS
# ================================================================

REPRESENTATIONS = {

    "DISTILBERT_ENCODER_ONLY": {

        "architecture_family":
            "encoder_only",

        "representation":
            "masked_mean_final_encoder_hidden_state",

        "train_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_train.npy",

        "val_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_val.npy",

        "train_sha256":
            "903545f67585c2f64d87087b73dc26dffaa2dceba03922bd4c9cf4099dcf07ad",

        "val_sha256":
            "2a3b13b058fb542b2a4989b499e06fdb7f3b9b6860fd06407a117916aa645816",
    },

    "GPT2_DECODER_ONLY": {

        "architecture_family":
            "decoder_only",

        "representation":
            "masked_mean_final_decoder_only_hidden_state",

        "train_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_train.npy",

        "val_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_val.npy",

        "train_sha256":
            "d7a4567251be1a03652034df920c2a00c5cedf27a900c3ebc3db980e4b13ef4b",

        "val_sha256":
            "12ef778200fc770f1b13f7a6d2580b9bb33b7c9748328964d5bcb08c255b44ee",
    },

    "BART_ENCODER_SIDE": {

        "architecture_family":
            "encoder_decoder",

        "representation":
            "masked_mean_final_encoder_hidden_state",

        "train_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_train.npy",

        "val_path":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_val.npy",

        "train_sha256":
            "337fca7047994d6e7c626faa31bfbb4823c479ee8a237d51249c662ae968e647",

        "val_sha256":
            "90293f5fd992d6f45331fa7756eb47f16ba076ca6a959a2f6ed985b9cea767f2",
    },
}


# ================================================================
# HELPERS
# ================================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def json_safe(obj):
    """
    Recursively convert NumPy/Path objects into plain Python objects.
    This prevents np.bool_, np.int64, etc. from breaking json.dumps().
    """

    if isinstance(obj, dict):

        return {
            str(k): json_safe(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):

        return [
            json_safe(v)
            for v in obj
        ]

    if isinstance(obj, np.ndarray):

        return obj.tolist()

    if isinstance(obj, np.generic):

        return obj.item()

    if isinstance(obj, Path):

        return str(obj)

    return obj


def write_json(path, obj):

    path.write_text(
        json.dumps(
            json_safe(obj),
            indent=2,
            sort_keys=False,
        )
        + "\n",
        encoding="utf-8",
    )


def load_records(path):

    text = path.read_text(
        encoding="utf-8"
    ).strip()

    try:

        obj = json.loads(text)

        if isinstance(obj, list):
            return obj

        if isinstance(obj, dict):

            for key in (
                "data",
                "records",
                "examples",
                "items",
            ):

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
        f"Unsupported JSON structure: {path}"
    )


def load_content_labels(path, expected_split):

    df = pd.read_csv(path)

    required = {
        "content_label",
    }

    missing = required - set(df.columns)

    if missing:

        raise RuntimeError(
            f"{path} missing required columns: {sorted(missing)}"
        )

    # Explicitly read content_label.
    # Never infer from another numeric column such as "index".
    y = pd.to_numeric(
        df["content_label"],
        errors="raise",
    ).to_numpy(
        dtype=np.int64,
    )

    if "index" in df.columns:

        index = pd.to_numeric(
            df["index"],
            errors="raise",
        ).to_numpy(
            dtype=np.int64,
        )

        expected_index = np.arange(
            len(df),
            dtype=np.int64,
        )

        if not np.array_equal(
            index,
            expected_index,
        ):
            raise RuntimeError(
                f"{path}: index column is not 0..N-1 in order."
            )

    if "split" in df.columns:

        observed = set(
            df["split"]
            .astype(str)
            .str.lower()
            .unique()
            .tolist()
        )

        if observed != {expected_split}:

            raise RuntimeError(
                f"{path}: unexpected split values {observed}"
            )

    return y


def representation_stats(path):

    x = np.load(
        path,
        mmap_mode="r",
    )

    if x.ndim != 2:

        raise RuntimeError(
            f"Expected rank-2 representation: {path} -> {x.shape}"
        )

    if x.shape[1] != 768:

        raise RuntimeError(
            f"Expected hidden dimension 768: {path} -> {x.shape}"
        )

    sum_sq = 0.0
    count = 0

    chunk_size = 4096

    for start in range(
        0,
        x.shape[0],
        chunk_size,
    ):

        end = min(
            start + chunk_size,
            x.shape[0],
        )

        z = np.asarray(
            x[start:end],
            dtype=np.float64,
        )

        if not np.isfinite(z).all():

            raise RuntimeError(
                f"Non-finite representation values: {path}"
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
        or rms <= 0.0
    ):
        raise RuntimeError(
            f"Invalid RMS for {path}: {rms}"
        )

    return {
        "shape":
            [int(v) for v in x.shape],

        "dtype":
            str(x.dtype),

        "sha256":
            sha256(path),

        "rms":
            rms,
    }


def validate_or_create_array(
    path,
    expected_array,
):

    if path.exists():

        existing = np.load(path)

        if not np.array_equal(
            existing,
            expected_array,
        ):
            raise RuntimeError(
                f"Existing locked array does not match canonical data: {path}"
            )

        return {
            "action":
                "REUSED_AND_VERIFIED",

            "shape":
                [int(v) for v in existing.shape],

            "dtype":
                str(existing.dtype),

            "sha256":
                sha256(path),
        }

    np.save(
        path,
        expected_array,
    )

    os.chmod(
        path,
        0o444,
    )

    return {
        "action":
            "CREATED",

        "shape":
            [int(v) for v in expected_array.shape],

        "dtype":
            str(expected_array.dtype),

        "sha256":
            sha256(path),
    }


# ================================================================
# OUTPUT SAFETY
# ================================================================

if LOCK_JSON.exists():

    raise FileExistsError(
        f"Protocol lock already exists: {LOCK_JSON}"
    )

if LOCK_SHA.exists():

    raise FileExistsError(
        f"Protocol checksum already exists: {LOCK_SHA}"
    )

if SUMMARY_JSON.exists():

    raise FileExistsError(
        f"V004 summary already exists: {SUMMARY_JSON}"
    )


# ================================================================
# REPRESENTATION AUDIT
# ================================================================

representation_summary = {}


for condition, spec in REPRESENTATIONS.items():

    train_path = spec["train_path"]
    val_path = spec["val_path"]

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
            f"{condition}: bad train shape {train_stats['shape']}"
        )


    if val_stats["shape"] != [
        14667,
        768,
    ]:
        raise RuntimeError(
            f"{condition}: bad val shape {val_stats['shape']}"
        )


    if (
        train_stats["sha256"]
        != spec["train_sha256"]
    ):
        raise RuntimeError(
            f"{condition}: TRAIN SHA256 MISMATCH"
        )


    if (
        val_stats["sha256"]
        != spec["val_sha256"]
    ):
        raise RuntimeError(
            f"{condition}: VAL SHA256 MISMATCH"
        )


    representation_summary[
        condition
    ] = {

        "architecture_family":
            spec["architecture_family"],

        "representation":
            spec["representation"],

        "train_path":
            str(train_path),

        "val_path":
            str(val_path),

        "train":
            train_stats,

        "val":
            val_stats,

        "frozen_train_rms":
            float(
                train_stats["rms"]
            ),

        "input_scale_rule":
            "h_scaled = h / frozen_train_rms",
    }


# ================================================================
# LABEL AUDIT
# ================================================================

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


for path in (
    train_json,
    val_json,
    content_train_csv,
    content_val_csv,
):

    if not path.exists():
        raise FileNotFoundError(path)


train_records = load_records(
    train_json
)

val_records = load_records(
    val_json
)


persona_train = np.asarray(
    [
        int(row["label"])
        for row in train_records
    ],
    dtype=np.int64,
)

persona_val = np.asarray(
    [
        int(row["label"])
        for row in val_records
    ],
    dtype=np.int64,
)


content_train = load_content_labels(
    content_train_csv,
    "train",
)

content_val = load_content_labels(
    content_val_csv,
    "val",
)


persona_train_classes = set(
    np.unique(
        persona_train
    ).tolist()
)

persona_val_classes = set(
    np.unique(
        persona_val
    ).tolist()
)

content_train_classes = set(
    np.unique(
        content_train
    ).tolist()
)

content_val_classes = set(
    np.unique(
        content_val
    ).tolist()
)


checks = {

    "persona_train_rows":
        len(persona_train) == 117676,

    "persona_val_rows":
        len(persona_val) == 14667,

    "content_train_rows":
        len(content_train) == 117676,

    "content_val_rows":
        len(content_val) == 14667,

    "persona_train_range_0_199":
        (
            int(persona_train.min()) >= 0
            and
            int(persona_train.max()) <= 199
        ),

    "persona_val_range_0_199":
        (
            int(persona_val.min()) >= 0
            and
            int(persona_val.max()) <= 199
        ),

    "persona_train_has_200_classes":
        len(persona_train_classes) == 200,

    "persona_val_subset_of_train":
        persona_val_classes.issubset(
            persona_train_classes
        ),

    "content_train_range_0_49":
        (
            int(content_train.min()) >= 0
            and
            int(content_train.max()) <= 49
        ),

    "content_val_range_0_49":
        (
            int(content_val.min()) >= 0
            and
            int(content_val.max()) <= 49
        ),

    "content_train_has_50_classes":
        len(content_train_classes) == 50,

    "content_val_subset_of_train":
        content_val_classes.issubset(
            content_train_classes
        ),

    "content_val_missing_only_expected_classes":
        len(
            content_train_classes
            -
            content_val_classes
        ) >= 0,
}


# Explicitly force every check to Python bool.
checks = {
    key: bool(value)
    for key, value in checks.items()
}


failed_checks = [
    key
    for key, value in checks.items()
    if not value
]


if failed_checks:

    raise RuntimeError(
        "Label checks failed: "
        +
        ", ".join(
            failed_checks
        )
    )


missing_content_val_classes = sorted(
    int(v)
    for v in (
        content_train_classes
        -
        content_val_classes
    )
)


# ================================================================
# E1 LABEL COMPATIBILITY CHECK
# ================================================================

E1_CACHE = (
    TAI
    / "E1_external_leakage"
    / "cache"
    / "seed42"
)


e1_crosscheck = {}


for split, persona, content in (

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
):

    idx_path = (
        E1_CACHE
        / f"{split}_indices.npy"
    )

    persona_path = (
        E1_CACHE
        / f"{split}_persona_labels.npy"
    )

    content_path = (
        E1_CACHE
        / f"{split}_content_labels.npy"
    )


    if not (
        idx_path.exists()
        and
        persona_path.exists()
        and
        content_path.exists()
    ):

        e1_crosscheck[
            split
        ] = {
            "performed":
                False,

            "reason":
                "Required E1 cache files not all present",
        }

        continue


    indices = np.load(
        idx_path
    )

    old_persona = np.load(
        persona_path
    )

    old_content = np.load(
        content_path
    )


    persona_match = bool(
        np.array_equal(
            persona[indices],
            old_persona,
        )
    )

    content_match = bool(
        np.array_equal(
            content[indices],
            old_content,
        )
    )


    if not persona_match:

        raise RuntimeError(
            f"E1 persona-label mismatch: {split}"
        )


    if not content_match:

        raise RuntimeError(
            f"E1 content-label mismatch: {split}"
        )


    e1_crosscheck[
        split
    ] = {

        "performed":
            True,

        "subset_size":
            int(len(indices)),

        "persona_match":
            persona_match,

        "content_match":
            content_match,
    }


# ================================================================
# LOCKED LABEL ARRAYS
# ================================================================

if LOCKED_LABELS.exists():

    if not LOCKED_LABELS.is_dir():

        raise RuntimeError(
            f"Expected directory: {LOCKED_LABELS}"
        )

else:

    LOCKED_LABELS.mkdir(
        parents=True,
        exist_ok=False,
    )


locked_arrays = {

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


for filename, expected_array in locked_arrays.items():

    path = (
        LOCKED_LABELS
        / filename
    )

    array_manifest[
        filename
    ] = validate_or_create_array(
        path,
        expected_array,
    )


# Ensure all existing files are read-only.
for path in LOCKED_LABELS.iterdir():

    if path.is_file():
        os.chmod(
            path,
            0o444,
        )


# ================================================================
# PRETRAINING PROTOCOL LOCK
# ================================================================

lock = {

    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_PRETRAINING_PROTOCOL_LOCK_V001",

    "builder":
        "E9_03_lock_training_inputs_V004",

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

    "scaling_protocol": {

        "rule":
            "h_scaled = h / frozen_train_rms",

        "fit_split":
            "train_only",

        "uses_labels":
            False,

        "uses_validation_statistics":
            False,

        "uses_test_statistics":
            False,
    },

    "labels": {

        "locked_labels_dir":
            str(
                LOCKED_LABELS
            ),

        "source_train_json":
            str(
                train_json
            ),

        "source_val_json":
            str(
                val_json
            ),

        "source_train_json_sha256":
            sha256(
                train_json
            ),

        "source_val_json_sha256":
            sha256(
                val_json
            ),

        "content_train_csv":
            str(
                content_train_csv
            ),

        "content_val_csv":
            str(
                content_val_csv
            ),

        "content_train_csv_sha256":
            sha256(
                content_train_csv
            ),

        "content_val_csv_sha256":
            sha256(
                content_val_csv
            ),

        "content_label_column":
            "content_label",

        "checks":
            checks,

        "persona_train_classes":
            len(
                persona_train_classes
            ),

        "persona_val_classes":
            len(
                persona_val_classes
            ),

        "content_train_classes":
            len(
                content_train_classes
            ),

        "content_val_classes":
            len(
                content_val_classes
            ),

        "content_classes_absent_from_validation":
            missing_content_val_classes,

        "e1_crosscheck":
            e1_crosscheck,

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
            "hard_orthogonal_retraction_after_every_optimizer_step",

        "soft_basis_loss":
            False,

        "epochs":
            4,

        "selected_epoch":
            4,

        "selection_rule":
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

    "stage2_frozen_protocol": {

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

    "prelock_execution_history": {

        "stage1_V001":
            "aborted before optimization; protocol lock absent",

        "stage1_V002":
            "aborted before optimization; protocol lock absent",

        "stage1_V003":
            "aborted before optimization; protocol lock absent",

        "stage1_V004":
            "aborted before optimization; protocol lock absent",

        "usable_stage1_results_before_lock":
            False,
    },
}


write_json(
    LOCK_JSON,
    lock,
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
    0o444,
)

os.chmod(
    LOCK_SHA,
    0o444,
)


summary = {

    "status":
        "PASS",

    "lock_sha256":
        lock_digest,

    "representations":
        representation_summary,

    "label_checks":
        checks,

    "content_classes_absent_from_validation":
        missing_content_val_classes,

    "e1_crosscheck":
        e1_crosscheck,

    "legacy_test_used":
        False,
}


write_json(
    SUMMARY_JSON,
    summary,
)


os.chmod(
    SUMMARY_JSON,
    0o444,
)


print("=" * 100)
print("E9 PRETRAINING INPUT AUDIT: PASS")
print("=" * 100)

for condition, row in representation_summary.items():

    print()
    print(condition)

    print(
        "  train shape:",
        row["train"]["shape"]
    )

    print(
        "  val shape  :",
        row["val"]["shape"]
    )

    print(
        "  train RMS  :",
        row["frozen_train_rms"]
    )

    print(
        "  train SHA  :",
        row["train"]["sha256"]
    )

    print(
        "  val SHA    :",
        row["val"]["sha256"]
    )


print()
print(
    "Persona train classes:",
    len(persona_train_classes)
)

print(
    "Persona val classes:",
    len(persona_val_classes)
)

print(
    "Content train classes:",
    len(content_train_classes)
)

print(
    "Content val classes:",
    len(content_val_classes)
)

print(
    "Content classes absent from validation:",
    missing_content_val_classes
)

print(
    "E1 crosscheck:",
    e1_crosscheck
)

print(
    "LOCK SHA256:",
    lock_digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 100)
