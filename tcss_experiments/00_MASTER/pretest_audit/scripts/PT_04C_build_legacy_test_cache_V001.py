#!/usr/bin/env python3

from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import torch


# =====================================================================
# Fixed paths
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

FINAL = MASTER / "final_test"

CACHE_ROOT = (
    FINAL
    / "cache"
    / "PT_04C_V001"
)

MANIFEST_ROOT = (
    FINAL
    / "manifests"
)

SUMMARY_ROOT = (
    FINAL
    / "summary"
)

for p in [
    CACHE_ROOT,
    MANIFEST_ROOT,
    SUMMARY_ROOT,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


SCRIPT_PATH = Path(
    __file__
).resolve()


# =====================================================================
# Immutable protocol files
# =====================================================================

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

TEST_ADDENDUM = (
    MASTER
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

TEST_ADDENDUM_SHA = (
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

PREEXEC_AUDIT = (
    PT
    / "summary"
    / "PT_04C_PREEXECUTION_AUDIT_V001.json"
)


# =====================================================================
# Frozen test artifacts
# =====================================================================

TEST_JSON = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data/test.json"
)

TEST_CONTENT_LABELS = Path(
    "/data/mtech/Varun/Project2/"
    "locked_final_evaluation_phase2f_best_k200/"
    "final_content_labels_phase2c_consistent/"
    "content_labels_test.csv"
)


# =====================================================================
# Exact E1 implementation
# =====================================================================

E1_SOURCE = (
    TAI
    / "E1_external_leakage"
    / "scripts"
    / "E1_00_build_representation_cache.py"
)

STAGE1_SOURCE = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)

CONTENT_SOURCE = (
    ROOT
    / "training"
    / "train_stage2_content_baseline.py"
)

LINEAR_ADV_SOURCE = (
    ROOT
    / "training"
    / "train_stage2_linear_adv.py"
)


# PT_03 verified hashes.
EXPECTED_SOURCE_HASHES = {

    str(E1_SOURCE.resolve()):
        "5a43185a0e07d29d3c2e84b8e00f227"
        "f9169ffb08f450ec7bbcff44927fe08ef",

    str(STAGE1_SOURCE.resolve()):
        "54978e23cb24f1e336a1282d7e2f1d8"
        "3213bd10db9652e799867a0bc999c1120",

    str(CONTENT_SOURCE.resolve()):
        "167b241dbf0c67e0b8097cccbb0587ed"
        "56c946ed6cad56b734205c7659ff6072",

    str(LINEAR_ADV_SOURCE.resolve()):
        "2fb0ec7cfa6c526b8baa559f9e3a2e5"
        "12950b030caf6cabc2be6a26be36a0373",
}


# =====================================================================
# Helpers
# =====================================================================

def sha256_file(
    path,
    block=16 * 1024 * 1024,
):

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


def verify_digest(
    json_path,
    digest_path,
):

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
            f"SHA256 verification failed: "
            f"{json_path}"
        )

    return actual


def import_file(
    name,
    path,
):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


def jsonable(obj):

    if isinstance(
        obj,
        dict,
    ):

        return {
            str(k): jsonable(v)
            for k, v in obj.items()
        }

    if isinstance(
        obj,
        (list, tuple),
    ):

        return [
            jsonable(v)
            for v in obj
        ]

    if isinstance(
        obj,
        np.ndarray,
    ):

        return obj.tolist()

    if isinstance(
        obj,
        np.integer,
    ):

        return int(obj)

    if isinstance(
        obj,
        np.floating,
    ):

        return float(obj)

    if torch.is_tensor(obj):

        if obj.numel() == 1:
            return obj.item()

        return (
            obj.detach()
            .cpu()
            .tolist()
        )

    if isinstance(
        obj,
        Path,
    ):

        return str(obj)

    return obj


def artifact_record(
    path,
):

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


# =====================================================================
# Arguments
# =====================================================================

parser = argparse.ArgumentParser(
    description=(
        "Build frozen Adv-v2 representation cache "
        "for the legacy benchmark test."
    )
)

parser.add_argument(
    "--seed",
    type=int,
    required=True,
    choices=[42, 43, 44],
)

args = parser.parse_args()

SEED = int(
    args.seed
)


# =====================================================================
# PREEXECUTION AUDIT IS REQUIRED
# =====================================================================

if not PREEXEC_AUDIT.exists():

    raise RuntimeError(
        "PT_04C preexecution audit is missing. "
        "Do not run inference."
    )


preexec = json.loads(
    PREEXEC_AUDIT.read_text()
)


if preexec.get(
    "status"
) != "PASS":

    raise RuntimeError(
        "PT_04C preexecution audit did not PASS."
    )


current_script_sha = sha256_file(
    SCRIPT_PATH
)

expected_script_sha = preexec.get(
    "builder_script_sha256"
)


if (
    current_script_sha
    != expected_script_sha
):

    raise RuntimeError(
        "PT_04C builder changed after "
        "static preexecution audit."
    )


# =====================================================================
# Verify all frozen locks
# =====================================================================

final_lock_sha = verify_digest(
    FINAL_LOCK,
    FINAL_LOCK_SHA,
)

test_addendum_sha = verify_digest(
    TEST_ADDENDUM,
    TEST_ADDENDUM_SHA,
)

attack_lock_sha = verify_digest(
    ATTACK_LOCK,
    ATTACK_LOCK_SHA,
)


final_lock = json.loads(
    FINAL_LOCK.read_text()
)

test_addendum = json.loads(
    TEST_ADDENDUM.read_text()
)

attack_lock = json.loads(
    ATTACK_LOCK.read_text()
)


if (
    test_addendum.get(
        "status"
    )
    != "FROZEN"
):

    raise RuntimeError(
        "Test provenance addendum is not FROZEN."
    )


if (
    attack_lock.get(
        "status"
    )
    != "FROZEN"
):

    raise RuntimeError(
        "Attacker-training lock is not FROZEN."
    )


# =====================================================================
# Verify production sources have not changed
# =====================================================================

for p_string, expected_hash in (
    EXPECTED_SOURCE_HASHES.items()
):

    p = Path(
        p_string
    )

    actual = sha256_file(
        p
    )

    if actual != expected_hash:

        raise RuntimeError(
            f"Frozen implementation changed: {p}"
        )


# =====================================================================
# Verify frozen test + content-label artifact
# =====================================================================

expected_test_sha = (
    test_addendum[
        "legacy_test_split"
    ][
        "sha256"
    ]
)

expected_test_n = int(
    test_addendum[
        "legacy_test_split"
    ][
        "records"
    ]
)

expected_content_sha = (
    test_addendum[
        "content_label_artifact"
    ][
        "sha256"
    ]
)


if expected_test_n != 14633:

    raise RuntimeError(
        f"Unexpected locked test size: "
        f"{expected_test_n}"
    )


current_test_sha = sha256_file(
    TEST_JSON
)

current_content_sha = sha256_file(
    TEST_CONTENT_LABELS
)


if current_test_sha != expected_test_sha:

    raise RuntimeError(
        "Legacy benchmark test SHA256 mismatch."
    )


if current_content_sha != expected_content_sha:

    raise RuntimeError(
        "Frozen test content-label SHA256 mismatch."
    )


# =====================================================================
# Exact frozen checkpoints
# =====================================================================

checkpoint_paths = {

    "stage1":
        ROOT
        / "stage1_checkpoints"
        / f"selected_persona_teacher_seed{SEED}.pt",

    "content_only":
        ROOT
        / "results"
        / "stage2_content_baseline"
        / f"selected_content_baseline_seed{SEED}.pt",

    "gate":
        ROOT
        / "results"
        / "stage2_gated_teacher"
        / f"selected_gate_teacher_seed{SEED}.pt",

    "final_advv2":
        ROOT
        / "results"
        / "stage2_linear_adv"
        / f"selected_linear_adv_seed{SEED}.pt",
}


locked_checkpoint_by_path = {

    str(
        Path(
            x["path"]
        ).resolve()
    ):
        x

    for x in final_lock[
        "selected_checkpoint_chain"
    ]
}


checkpoint_records = {}


for name, path in (
    checkpoint_paths.items()
):

    resolved = str(
        path.resolve()
    )

    if resolved not in locked_checkpoint_by_path:

        raise RuntimeError(
            f"Checkpoint not present in "
            f"final protocol lock: {path}"
        )

    locked = locked_checkpoint_by_path[
        resolved
    ]

    current_hash = sha256_file(
        path
    )

    if (
        current_hash
        != locked[
            "sha256"
        ]
    ):

        raise RuntimeError(
            f"Frozen checkpoint SHA256 mismatch: "
            f"{name}"
        )

    checkpoint_records[
        name
    ] = {
        "path":
            resolved,

        "sha256":
            current_hash,

        "size_bytes":
            int(
                path.stat().st_size
            ),
    }


# =====================================================================
# Output directory — never overwrite
# =====================================================================

CACHE_DIR = (
    CACHE_ROOT
    / f"seed{SEED}"
)

BUILD_DIR = (
    CACHE_ROOT
    / f"seed{SEED}__BUILDING"
)


if CACHE_DIR.exists():

    raise RuntimeError(
        f"Completed output already exists: "
        f"{CACHE_DIR}"
    )


if BUILD_DIR.exists():

    raise RuntimeError(
        f"Incomplete prior V001 build exists: "
        f"{BUILD_DIR}. Preserve it and use a "
        f"new version if correction is required."
    )


BUILD_DIR.mkdir(
    parents=True,
    exist_ok=False,
)


# =====================================================================
# Import the EXACT E1 extraction implementation
# =====================================================================

training_dir = str(
    ROOT / "training"
)

if training_dir not in sys.path:

    sys.path.insert(
        0,
        training_dir,
    )


e1 = import_file(
    "pt04c_e1",
    E1_SOURCE,
)


required_e1_symbols = [
    "load_checkpoint",
    "build_teacher",
    "build_content_extractor",
    "build_content_classifier",
    "audit_frozen_stage1_copy",
    "extract_split",
]


for symbol in required_e1_symbols:

    if not hasattr(
        e1,
        symbol,
    ):

        raise RuntimeError(
            f"E1 implementation missing: "
            f"{symbol}"
        )


# =====================================================================
# Load frozen checkpoints
# =====================================================================

stage1_ckpt = e1.load_checkpoint(
    checkpoint_paths[
        "stage1"
    ]
)

content_ckpt = e1.load_checkpoint(
    checkpoint_paths[
        "content_only"
    ]
)

gate_ckpt = e1.load_checkpoint(
    checkpoint_paths[
        "gate"
    ]
)

final_ckpt = e1.load_checkpoint(
    checkpoint_paths[
        "final_advv2"
    ]
)


# =====================================================================
# Verify frozen Stage-1 identity embedded in downstream checkpoints
# =====================================================================

e1.audit_frozen_stage1_copy(
    stage1_ckpt[
        "model_state_dict"
    ],
    content_ckpt[
        "model_state_dict"
    ],
    "content_only",
)

e1.audit_frozen_stage1_copy(
    stage1_ckpt[
        "model_state_dict"
    ],
    gate_ckpt[
        "model_state_dict"
    ],
    "gate",
)

e1.audit_frozen_stage1_copy(
    stage1_ckpt[
        "model_state_dict"
    ],
    final_ckpt[
        "model_state_dict"
    ],
    "final_advv2",
)


# =====================================================================
# Build exact frozen modules
# =====================================================================

teacher = e1.build_teacher(
    stage1_ckpt
)

content_only_extractor = (
    e1.build_content_extractor(
        content_ckpt[
            "model_state_dict"
        ]
    )
)

gate_extractor = (
    e1.build_content_extractor(
        gate_ckpt[
            "model_state_dict"
        ]
    )
)

final_extractor = (
    e1.build_content_extractor(
        final_ckpt[
            "model_state_dict"
        ]
    )
)


content_only_classifier = (
    e1.build_content_classifier(
        content_ckpt[
            "model_state_dict"
        ]
    )
)

gate_classifier = (
    e1.build_content_classifier(
        gate_ckpt[
            "model_state_dict"
        ]
    )
)

final_classifier = (
    e1.build_content_classifier(
        final_ckpt[
            "model_state_dict"
        ]
    )
)


final_critic = (
    e1.linear_adv.LinearPersonaCritic(
        input_dim=128,
        num_persona_classes=200,
    )
)

final_critic.load_state_dict(
    final_ckpt[
        "critic_state_dict"
    ],
    strict=True,
)

final_critic.eval()


gate_alpha = torch.sigmoid(
    gate_ckpt[
        "model_state_dict"
    ][
        "gate_logits"
    ]
)

final_alpha = torch.sigmoid(
    final_ckpt[
        "model_state_dict"
    ][
        "gate_logits"
    ]
)


# =====================================================================
# Frozen Stage-1 metadata
# =====================================================================

s1_args = stage1_ckpt[
    "args"
]

model_name = str(
    s1_args[
        "model_name"
    ]
)

max_length = int(
    s1_args[
        "max_length"
    ]
)


if model_name != "distilbert-base-uncased":

    raise RuntimeError(
        f"Unexpected model: {model_name}"
    )


if max_length != 128:

    raise RuntimeError(
        f"Unexpected max_length: {max_length}"
    )


# =====================================================================
# Build legacy-test dataset from frozen artifacts
# =====================================================================

test_records = (
    e1.stage1.load_records(
        TEST_JSON
    )
)


frame = pd.read_csv(
    TEST_CONTENT_LABELS
)


if "content_label" in frame.columns:

    content_column = (
        "content_label"
    )

elif "label" in frame.columns:

    content_column = "label"

else:

    raise RuntimeError(
        "Frozen content-label artifact "
        "has no recognized label column."
    )


if "index" not in frame.columns:

    raise RuntimeError(
        "Frozen content-label artifact "
        "has no index column."
    )


ordered = (
    frame
    .sort_values(
        "index"
    )
    .reset_index(
        drop=True
    )
)


expected_indices = np.arange(
    expected_test_n,
    dtype=np.int64,
)


if not np.array_equal(
    ordered[
        "index"
    ].to_numpy(
        dtype=np.int64
    ),
    expected_indices,
):

    raise RuntimeError(
        "Frozen test content-label indices "
        "do not cover exactly 0..14632."
    )


test_content = (
    ordered[
        content_column
    ]
    .to_numpy(
        dtype=np.int64
    )
)


if len(test_records) != expected_test_n:

    raise RuntimeError(
        f"Test record count mismatch: "
        f"{len(test_records)}"
    )


if len(test_content) != expected_test_n:

    raise RuntimeError(
        f"Test content-label count mismatch: "
        f"{len(test_content)}"
    )


if (
    test_content.min() < 0
    or
    test_content.max() >= 50
):

    raise RuntimeError(
        "Test content-label range invalid."
    )


test_dataset = (
    e1.stage1.PersonaContentDataset(
        test_records,
        test_content,
    )
)


if len(test_dataset) != 14633:

    raise RuntimeError(
        "Legacy test dataset must contain "
        "exactly 14,633 examples."
    )


test_indices = np.arange(
    len(test_dataset),
    dtype=np.int64,
)


# =====================================================================
# Save locked evaluation identities BEFORE model forward pass
# =====================================================================

np.save(
    BUILD_DIR
    / "test_indices.npy",
    test_indices,
)

np.save(
    BUILD_DIR
    / "test_persona_labels.npy",
    test_dataset.persona_labels,
)

np.save(
    BUILD_DIR
    / "test_content_labels.npy",
    test_dataset.content_labels,
)


# =====================================================================
# Device + eval mode
# =====================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


teacher.to(device)

content_only_extractor.to(
    device
)

gate_extractor.to(
    device
)

final_extractor.to(
    device
)

content_only_classifier.to(
    device
)

gate_classifier.to(
    device
)

final_classifier.to(
    device
)

final_critic.to(
    device
)

gate_alpha = gate_alpha.to(
    device
)

final_alpha = final_alpha.to(
    device
)


teacher.eval()

content_only_extractor.eval()
gate_extractor.eval()
final_extractor.eval()

content_only_classifier.eval()
gate_classifier.eval()
final_classifier.eval()

final_critic.eval()


# =====================================================================
# Tokenizer
# =====================================================================

tokenizer = (
    e1.AutoTokenizer
    .from_pretrained(
        model_name,
        use_fast=True,
    )
)


# =====================================================================
# FIRST ADV-v2 MODEL INFERENCE ON LEGACY BENCHMARK
#
# IMPORTANT:
#   - full 14,633 examples
#   - no sampling
#   - no training
#   - no model selection
#   - exact E1 extract_split()
# =====================================================================

print()
print("=" * 110)
print(
    f"PT_04C — LEGACY TEST EXTRACTION — SEED {SEED}"
)
print("=" * 110)

print(
    "DEVICE                     :",
    device
)

print(
    "TEST EXAMPLES              :",
    len(test_indices)
)

print(
    "TEST SUBSAMPLING           : FALSE"
)

print(
    "MODEL NAME                 :",
    model_name
)

print(
    "MAX LENGTH                 :",
    max_length
)

print(
    "E1 EXTRACTION SOURCE SHA   :",
    sha256_file(
        E1_SOURCE
    )
)

print("=" * 110)
print()


(
    test_reps,
    native_metrics,
) = e1.extract_split(
    split_name="LEGACY_TEST",
    dataset=test_dataset,
    indices=test_indices,
    tokenizer=tokenizer,
    max_length=max_length,
    device=device,
    teacher=teacher,
    content_only_extractor=
        content_only_extractor,
    gate_extractor=
        gate_extractor,
    final_extractor=
        final_extractor,
    content_only_classifier=
        content_only_classifier,
    gate_classifier=
        gate_classifier,
    final_classifier=
        final_classifier,
    final_critic=
        final_critic,
    gate_alpha=
        gate_alpha,
    final_alpha=
        final_alpha,
)


# =====================================================================
# Only freeze representations needed for final Adv-v2 evaluation
# =====================================================================

required_rep_keys = [
    "ZC_FINAL_ADVV2_RAW",
    "ZC_FINAL_ADVV2",
]


for key in required_rep_keys:

    if key not in test_reps:

        raise RuntimeError(
            f"E1 extraction did not return {key}"
        )


zc_raw = np.asarray(
    test_reps[
        "ZC_FINAL_ADVV2_RAW"
    ],
    dtype=np.float32,
)

zc = np.asarray(
    test_reps[
        "ZC_FINAL_ADVV2"
    ],
    dtype=np.float32,
)


if zc_raw.shape != (
    14633,
    128,
):

    raise RuntimeError(
        f"Unexpected raw zc shape: "
        f"{zc_raw.shape}"
    )


if zc.shape != (
    14633,
    128,
):

    raise RuntimeError(
        f"Unexpected normalized zc shape: "
        f"{zc.shape}"
    )


if not np.isfinite(
    zc
).all():

    raise RuntimeError(
        "Non-finite final normalized zc."
    )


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
        f"Final zc normalization failure: "
        f"{max_norm_error}"
    )


np.save(
    BUILD_DIR
    / "ZC_FINAL_ADVV2_RAW_test.npy",
    zc_raw,
)

np.save(
    BUILD_DIR
    / "ZC_FINAL_ADVV2_test.npy",
    zc,
)


# Free transient representation families.
del test_reps


# =====================================================================
# Artifact provenance
# =====================================================================

artifact_files = {

    "test_indices":
        BUILD_DIR
        / "test_indices.npy",

    "test_persona_labels":
        BUILD_DIR
        / "test_persona_labels.npy",

    "test_content_labels":
        BUILD_DIR
        / "test_content_labels.npy",

    "zc_final_advv2_raw_test":
        BUILD_DIR
        / "ZC_FINAL_ADVV2_RAW_test.npy",

    "zc_final_advv2_test":
        BUILD_DIR
        / "ZC_FINAL_ADVV2_test.npy",
}


artifacts = {

    name:
        artifact_record(path)

    for name, path in (
        artifact_files.items()
    )
}


# =====================================================================
# Manifest
# =====================================================================

manifest = {

    "artifact":
        "PT_04C_LEGACY_TEST_REPRESENTATION_CACHE",

    "version":
        "V001",

    "status":
        "PASS",

    "seed":
        SEED,

    "evaluation_role":
        "LEGACY_BENCHMARK_TEST",

    "builder_script": {
        "path":
            str(
                SCRIPT_PATH
            ),

        "sha256":
            current_script_sha,
    },

    "protocol": {
        "final_protocol_lock_sha256":
            final_lock_sha,

        "test_provenance_addendum_sha256":
            test_addendum_sha,

        "fixed_attacker_train_lock_sha256":
            attack_lock_sha,
    },

    "source": {
        "e1_representation_builder": {
            "path":
                str(
                    E1_SOURCE.resolve()
                ),

            "sha256":
                sha256_file(
                    E1_SOURCE
                ),
        },

        "stage1": {
            "path":
                str(
                    STAGE1_SOURCE.resolve()
                ),

            "sha256":
                sha256_file(
                    STAGE1_SOURCE
                ),
        },

        "content_baseline": {
            "path":
                str(
                    CONTENT_SOURCE.resolve()
                ),

            "sha256":
                sha256_file(
                    CONTENT_SOURCE
                ),
        },

        "linear_adv": {
            "path":
                str(
                    LINEAR_ADV_SOURCE.resolve()
                ),

            "sha256":
                sha256_file(
                    LINEAR_ADV_SOURCE
                ),
        },
    },

    "checkpoints":
        checkpoint_records,

    "test_data": {
        "path":
            str(
                TEST_JSON.resolve()
            ),

        "sha256":
            current_test_sha,

        "records":
            14633,

        "subsampled":
            False,
    },

    "test_content_labels": {
        "path":
            str(
                TEST_CONTENT_LABELS.resolve()
            ),

        "sha256":
            current_content_sha,

        "records":
            14633,

        "unique_labels":
            int(
                np.unique(
                    test_dataset
                    .content_labels
                ).size
            ),
    },

    "test_persona_labels": {
        "records":
            14633,

        "unique_labels":
            int(
                np.unique(
                    test_dataset
                    .persona_labels
                ).size
            ),
    },

    "model": {
        "model_name":
            model_name,

        "max_length":
            max_length,

        "device":
            str(
                device
            ),

        "gate_alpha_mean":
            float(
                gate_alpha
                .detach()
                .mean()
                .cpu()
                .item()
            ),

        "final_alpha_mean":
            float(
                final_alpha
                .detach()
                .mean()
                .cpu()
                .item()
            ),

        "final_alpha_max":
            float(
                final_alpha
                .detach()
                .max()
                .cpu()
                .item()
            ),
    },

    "artifacts":
        artifacts,

    "normalization": {
        "mean_norm":
            float(
                norms.mean()
            ),

        "min_norm":
            float(
                norms.min()
            ),

        "max_norm":
            float(
                norms.max()
            ),

        "max_abs_norm_error":
            max_norm_error,
    },

    "native_model_diagnostics":
        jsonable(
            native_metrics
        ),

    "external_attacker_training":
        False,

    "external_attacker_test_evaluation":
        False,

    "test_model_inference":
        True,

    "test_representations_computed":
        True,

    "test_native_diagnostics_computed":
        True,

    "model_retrained":
        False,

    "model_parameters_updated":
        False,

    "protocol_retuned":
        False,

    "test_driven_selection":
        False,
}


manifest_path = (
    BUILD_DIR
    / "cache_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


# =====================================================================
# Completed directory is created only after all checks succeed
# =====================================================================

BUILD_DIR.rename(
    CACHE_DIR
)


final_manifest = (
    CACHE_DIR
    / "cache_manifest.json"
)


# =====================================================================
# Console
# =====================================================================

print()
print("=" * 110)

print(
    f"PT_04C SEED {SEED} — COMPLETE"
)

print("=" * 110)

print(
    "TEST EXAMPLES              : 14633"
)

print(
    "TEST SUBSAMPLING           : FALSE"
)

print(
    "FINAL ZC SHAPE             :",
    zc.shape
)

print(
    "FINAL ZC MAX NORM ERROR    :",
    max_norm_error
)

print(
    "FINAL ZC SHA256            :",
    sha256_file(
        CACHE_DIR
        / "ZC_FINAL_ADVV2_test.npy"
    )
)

print(
    "TEST PERSONA LABEL SHA256  :",
    sha256_file(
        CACHE_DIR
        / "test_persona_labels.npy"
    )
)

print(
    "TEST CONTENT LABEL SHA256  :",
    sha256_file(
        CACHE_DIR
        / "test_content_labels.npy"
    )
)

print(
    "EXTERNAL ATTACKERS RUN     : FALSE"
)

print(
    "MODEL RETRAINED            : FALSE"
)

print(
    "MODEL PARAMETERS UPDATED   : FALSE"
)

print(
    "PROTOCOL RETUNED           : FALSE"
)

print(
    "PT_04C STATUS              : PASS"
)

print("=" * 110)

print()
print(
    "CACHE   :",
    CACHE_DIR
)

print(
    "MANIFEST:",
    final_manifest
)


# =====================================================================
# Cleanup
# =====================================================================

del zc
del zc_raw

del teacher
del content_only_extractor
del gate_extractor
del final_extractor

del content_only_classifier
del gate_classifier
del final_classifier
del final_critic

gc.collect()

if torch.cuda.is_available():

    torch.cuda.empty_cache()
