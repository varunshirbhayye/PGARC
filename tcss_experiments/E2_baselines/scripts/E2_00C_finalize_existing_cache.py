#!/usr/bin/env python3

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

CACHE = (
    TAI / "E2_baselines"
    / "cache"
    / "full_raw_h"
)

E1 = (
    TAI / "E1_external_leakage"
    / "cache"
)

ATOL = 2e-5
RTOL = 1e-6


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n"
    )


def load_checkpoint(path):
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


def encoder_state(checkpoint):
    result = {}

    for key, value in (
        checkpoint["model_state_dict"].items()
    ):
        if key.startswith("encoder."):
            result[
                key[len("encoder."):]
            ] = value

    if not result:
        raise RuntimeError(
            "No encoder tensors found."
        )

    return result


def hash_state(state):
    h = hashlib.sha256()

    for name in sorted(state):
        x = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(name.encode())
        h.update(
            str(tuple(x.shape)).encode()
        )
        h.update(str(x.dtype).encode())
        h.update(x.numpy().tobytes())

    return h.hexdigest()


def finite_memmap(x, chunk=4096):
    for start in range(
        0,
        len(x),
        chunk,
    ):
        end = min(
            len(x),
            start + chunk,
        )

        if not np.isfinite(
            x[start:end]
        ).all():
            return False

    return True


def compare_split(
    full,
    indices,
    reference,
    chunk=2048,
):
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    count = 0

    cosine_sum = 0.0
    cosine_count = 0
    cosine_min = float("inf")

    passed = True

    for start in range(
        0,
        len(indices),
        chunk,
    ):
        end = min(
            len(indices),
            start + chunk,
        )

        idx = indices[start:end]

        a = np.asarray(
            full[idx],
            dtype=np.float64,
        )

        b = np.asarray(
            reference[start:end],
            dtype=np.float64,
        )

        diff = a - b
        abs_diff = np.abs(diff)

        max_abs = max(
            max_abs,
            float(abs_diff.max()),
        )

        sum_abs += float(
            abs_diff.sum()
        )

        sum_sq += float(
            np.square(diff).sum()
        )

        count += diff.size

        tolerance = (
            ATOL
            + RTOL * np.abs(b)
        )

        if not np.all(
            abs_diff <= tolerance
        ):
            passed = False

        numerator = np.sum(
            a * b,
            axis=1,
        )

        denominator = (
            np.linalg.norm(
                a,
                axis=1,
            )
            *
            np.linalg.norm(
                b,
                axis=1,
            )
        )

        cosine = (
            numerator
            / np.maximum(
                denominator,
                1e-30,
            )
        )

        cosine_sum += float(
            cosine.sum()
        )

        cosine_count += len(
            cosine
        )

        cosine_min = min(
            cosine_min,
            float(cosine.min()),
        )

    mean_abs = (
        sum_abs / count
    )

    rmse = (
        sum_sq / count
    ) ** 0.5

    return {
        "passed":
            bool(passed),

        "max_abs_diff":
            float(max_abs),

        "mean_abs_diff":
            float(mean_abs),

        "rmse":
            float(rmse),

        "cosine_mean":
            float(
                cosine_sum
                / cosine_count
            ),

        "cosine_min":
            float(cosine_min),

        "atol":
            ATOL,

        "rtol":
            RTOL,
    }


print("=" * 90)
print("E2_00C — FINALIZE EXISTING FULL RAW-H CACHE")
print("=" * 90)

train_h = np.load(
    CACHE / "H_RAW_FULL_train.npy",
    mmap_mode="r",
)

val_h = np.load(
    CACHE / "H_RAW_FULL_val.npy",
    mmap_mode="r",
)

if train_h.shape != (
    117676,
    768,
):
    raise RuntimeError(
        f"Bad train shape: {train_h.shape}"
    )

if val_h.shape != (
    14667,
    768,
):
    raise RuntimeError(
        f"Bad val shape: {val_h.shape}"
    )

if train_h.dtype != np.float32:
    raise RuntimeError(
        f"Bad train dtype: {train_h.dtype}"
    )

if val_h.dtype != np.float32:
    raise RuntimeError(
        f"Bad val dtype: {val_h.dtype}"
    )

print(
    "Train shape:",
    train_h.shape,
)

print(
    "Val shape:",
    val_h.shape,
)

print(
    "Checking finiteness..."
)

if not finite_memmap(train_h):
    raise RuntimeError(
        "Non-finite value in train H."
    )

if not finite_memmap(val_h):
    raise RuntimeError(
        "Non-finite value in val H."
    )

print(
    "Finiteness: PASS"
)

# ------------------------------------------------------------
# Full labels
# ------------------------------------------------------------

full_persona_train = np.load(
    CACHE / "train_persona_labels.npy"
)

full_persona_val = np.load(
    CACHE / "val_persona_labels.npy"
)

full_content_train = np.load(
    CACHE / "train_content_labels.npy"
)

full_content_val = np.load(
    CACHE / "val_content_labels.npy"
)

if len(full_persona_train) != 117676:
    raise RuntimeError(
        "Bad full train persona labels."
    )

if len(full_persona_val) != 14667:
    raise RuntimeError(
        "Bad full val persona labels."
    )

# ------------------------------------------------------------
# Recheck Stage-1 frozen encoder identity.
# ------------------------------------------------------------

encoder_hashes = {}
checkpoint_paths = {}

for seed in [42, 43, 44]:

    matches = list(
        ROOT.rglob(
            f"selected_persona_teacher_seed{seed}.pt"
        )
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Seed {seed}: expected exactly one "
            f"Stage1 checkpoint, got {len(matches)}"
        )

    checkpoint_paths[
        str(seed)
    ] = str(matches[0])

    ckpt = load_checkpoint(
        matches[0]
    )

    state = encoder_state(
        ckpt
    )

    encoder_hashes[
        str(seed)
    ] = hash_state(
        state
    )

if len(
    set(
        encoder_hashes.values()
    )
) != 1:
    raise RuntimeError(
        "Frozen encoder weights differ "
        "across seeds."
    )

print(
    "Cross-seed frozen encoder identity: PASS"
)

# ------------------------------------------------------------
# E1 numerical alignment.
# ------------------------------------------------------------

alignment = {}

for seed in [42, 43, 44]:

    base = E1 / f"seed{seed}"

    train_idx = np.load(
        base / "train_indices.npy"
    )

    val_idx = np.load(
        base / "val_indices.npy"
    )

    old_train = np.load(
        base / "H_RAW_train.npy",
        mmap_mode="r",
    )

    old_val = np.load(
        base / "H_RAW_val.npy",
        mmap_mode="r",
    )

    train_result = compare_split(
        train_h,
        train_idx,
        old_train,
    )

    val_result = compare_split(
        val_h,
        val_idx,
        old_val,
    )

    labels = {
        "train_persona":
            bool(
                np.array_equal(
                    full_persona_train[
                        train_idx
                    ],
                    np.load(
                        base
                        / "train_persona_labels.npy"
                    ),
                )
            ),

        "val_persona":
            bool(
                np.array_equal(
                    full_persona_val[
                        val_idx
                    ],
                    np.load(
                        base
                        / "val_persona_labels.npy"
                    ),
                )
            ),

        "train_content":
            bool(
                np.array_equal(
                    full_content_train[
                        train_idx
                    ],
                    np.load(
                        base
                        / "train_content_labels.npy"
                    ),
                )
            ),

        "val_content":
            bool(
                np.array_equal(
                    full_content_val[
                        val_idx
                    ],
                    np.load(
                        base
                        / "val_content_labels.npy"
                    ),
                )
            ),
    }

    passed = (
        train_result["passed"]
        and val_result["passed"]
        and all(labels.values())
    )

    alignment[
        str(seed)
    ] = {
        "train":
            train_result,

        "val":
            val_result,

        "label_alignment":
            labels,

        "passed":
            bool(passed),
    }

    print()
    print(
        f"seed{seed}:",
        "PASS"
        if passed
        else "FAIL"
    )

    print(
        "  train max diff:",
        f"{train_result['max_abs_diff']:.12e}"
    )

    print(
        "  val   max diff:",
        f"{val_result['max_abs_diff']:.12e}"
    )

    print(
        "  train cosine min:",
        f"{train_result['cosine_min']:.12f}"
    )

    print(
        "  val   cosine min:",
        f"{val_result['cosine_min']:.12f}"
    )

if not all(
    x["passed"]
    for x in alignment.values()
):
    raise RuntimeError(
        "E1 numerical alignment failed."
    )

print()
print(
    "E1 numerical equivalence: PASS"
)

manifest = {
    "experiment":
        "E2",

    "subexperiment":
        "E2_00C",

    "status":
        "SUCCESS",

    "model_name":
        "distilbert-base-uncased",

    "pooling":
        "last_hidden_state[:,0]",

    "max_length":
        128,

    "dtype":
        "float32",

    "train_shape":
        list(train_h.shape),

    "val_shape":
        list(val_h.shape),

    "train_examples":
        117676,

    "val_examples":
        14667,

    "cross_seed_encoder_identity":
        True,

    "encoder_hashes":
        encoder_hashes,

    "stage1_checkpoints":
        checkpoint_paths,

    "alignment_type":
        "float32_numerical_equivalence",

    "alignment_atol":
        ATOL,

    "alignment_rtol":
        RTOL,

    "bitwise_identity_required":
        False,

    "e1_alignment":
        alignment,

    "test_split_used":
        False,

    "files": {
        "train_h":
            str(
                CACHE
                / "H_RAW_FULL_train.npy"
            ),

        "val_h":
            str(
                CACHE
                / "H_RAW_FULL_val.npy"
            ),
    },
}

save_json(
    CACHE / "cache_manifest.json",
    manifest,
)

save_json(
    CACHE / "status.json",
    {
        "experiment":
            "E2",

        "subexperiment":
            "E2_00C",

        "status":
            "SUCCESS",

        "results_verified":
            True,

        "cross_seed_encoder_identity":
            True,

        "e1_numerical_equivalence":
            True,

        "alignment_atol":
            ATOL,

        "alignment_rtol":
            RTOL,

        "train_shape":
            list(train_h.shape),

        "val_shape":
            list(val_h.shape),

        "test_split_used":
            False,
    },
)

summary_dir = (
    TAI / "E2_baselines"
    / "summary"
)

summary_dir.mkdir(
    parents=True,
    exist_ok=True,
)

summary = """# E2_00C — Canonical Full Raw-H Cache

Status: DONE

Model:
- distilbert-base-uncased
- CLS / first-token representation
- hidden dimension 768
- max length 128
- float32

Dataset:
- Full training split: 117,676
- Full validation split: 14,667
- Test split: not used

Verification:
- Frozen encoder identical across seeds 42/43/44
- Full cache shapes verified
- No NaN/Inf values
- Persona labels exactly aligned with E1
- Content labels exactly aligned with E1
- E1 sampled H_RAW representations numerically equivalent

Numerical-equivalence tolerance:
- atol = 2e-5
- rtol = 1e-6

The independently generated float32 forward passes are not
required to be bitwise identical. The observed discrepancies
are at normal floating-point numerical precision and all
alignment checks pass.
"""

(
    summary_dir
    / "E2_00C_FINAL_SUMMARY.md"
).write_text(summary)

print()
print("=" * 90)
print("E2_00C FINALIZATION SUCCESS")
print("=" * 90)

print(
    CACHE / "status.json"
)

