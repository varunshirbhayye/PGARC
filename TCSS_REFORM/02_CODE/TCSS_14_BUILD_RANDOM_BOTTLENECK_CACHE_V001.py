#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

FIXED_PROBE_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_18_EXTERNAL_FIXED_PROBE_LOCK_V001.json"
)

RB_LOCK = (
    ROOT
    / "TCSS_REFORM"
    / "00_PROTOCOL"
    / "TCSS_14_RANDOM_BOTTLENECK_LOCK_V001.json"
)

EXPECTED_FIXED_PROBE_LOCK_SHA = (
    "9075c9fa0eff25ce617b1b8a6cf93f9c"
    "37485cc56ee766409a1156f64df8833c"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)

RANDOM_TEACHER_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "RANDOM_WP_TEACHER"
)

CACHE_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_PROBE_CACHE"
    / "RANDOM_BOTTLENECK"
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


@torch.inference_mode()
def project(
    H,
    indices,
    scale,
    projection,
    device,
    batch_size=2048,
):

    projection.eval()

    raw_chunks = []
    normalized_chunks = []

    for start in range(
        0,
        len(indices),
        batch_size,
    ):

        idx = indices[
            start:start + batch_size
        ]

        h_np = np.array(
            H[idx],
            dtype=np.float32,
            copy=True,
        )

        h = (
            torch.from_numpy(h_np)
            .to(
                device,
                non_blocking=True,
            )
            / scale
        )

        z_raw = projection(h)

        z = F.normalize(
            z_raw,
            p=2,
            dim=1,
            eps=1e-12,
        )

        if not torch.isfinite(
            z
        ).all():
            raise RuntimeError(
                "Non-finite random-bottleneck representation."
            )

        raw_chunks.append(
            z_raw.cpu().numpy().astype(
                np.float32,
                copy=False,
            )
        )

        normalized_chunks.append(
            z.cpu().numpy().astype(
                np.float32,
                copy=False,
            )
        )

    return (
        np.concatenate(
            raw_chunks,
            axis=0,
        ),
        np.concatenate(
            normalized_chunks,
            axis=0,
        ),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=ARCHES,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=SEEDS,
    )

    args = parser.parse_args()

    if (
        sha256(FIXED_PROBE_LOCK)
        != EXPECTED_FIXED_PROBE_LOCK_SHA
    ):
        raise RuntimeError(
            "E9 fixed-probe lock changed."
        )

    rb_lock_sha = sha256(
        RB_LOCK
    )

    pretrain = json.loads(
        PRETRAIN_LOCK.read_text()
    )

    fixed_lock = json.loads(
        FIXED_PROBE_LOCK.read_text()
    )

    rep = (
        pretrain[
            "representation_summary"
        ][args.condition]
    )

    train_h_path = Path(
        rep["train_path"]
    )

    val_h_path = Path(
        rep["val_path"]
    )

    if (
        sha256(train_h_path)
        != rep["train"]["sha256"]
    ):
        raise RuntimeError(
            "Train representation SHA mismatch."
        )

    if (
        sha256(val_h_path)
        != rep["val"]["sha256"]
    ):
        raise RuntimeError(
            "Val representation SHA mismatch."
        )

    H_train = np.load(
        train_h_path,
        mmap_mode="r",
    )

    H_val = np.load(
        val_h_path,
        mmap_mode="r",
    )

    scale = float(
        rep[
            "frozen_train_rms"
        ]
    )

    reference_dir = Path(
        fixed_lock[
            "probe_population"
        ][
            "reference_directory"
        ]
    )

    train_ref = (
        reference_dir
        / "train_indices.npy"
    )

    val_ref = (
        reference_dir
        / "val_indices.npy"
    )

    if sha256(
        train_ref
    ) != TRAIN_INDEX_SHA:
        raise RuntimeError(
            "Train-index SHA mismatch."
        )

    if sha256(
        val_ref
    ) != VAL_INDEX_SHA:
        raise RuntimeError(
            "Val-index SHA mismatch."
        )

    train_indices = np.load(
        train_ref
    )

    val_indices = np.load(
        val_ref
    )

    if train_indices.shape != (30000,):
        raise RuntimeError(
            "Bad train probe indices."
        )

    if val_indices.shape != (10000,):
        raise RuntimeError(
            "Bad val probe indices."
        )

    label_root = Path(
        pretrain[
            "labels"
        ][
            "locked_labels_dir"
        ]
    )

    yp_train_all = np.load(
        label_root
        / "persona_labels_train.npy",
        mmap_mode="r",
    )

    yp_val_all = np.load(
        label_root
        / "persona_labels_val.npy",
        mmap_mode="r",
    )

    yc_train_all = np.load(
        label_root
        / "content_labels_train.npy",
        mmap_mode="r",
    )

    yc_val_all = np.load(
        label_root
        / "content_labels_val.npy",
        mmap_mode="r",
    )

    yp_train = np.array(
        yp_train_all[train_indices],
        dtype=np.int64,
        copy=True,
    )

    yp_val = np.array(
        yp_val_all[val_indices],
        dtype=np.int64,
        copy=True,
    )

    yc_train = np.array(
        yc_train_all[train_indices],
        dtype=np.int64,
        copy=True,
    )

    yc_val = np.array(
        yc_val_all[val_indices],
        dtype=np.int64,
        copy=True,
    )

    # ============================================================
    # Audited fixed random orthonormal projection.
    # ============================================================

    teacher_manifest_path = (
        RANDOM_TEACHER_ROOT
        / args.condition
        / f"S{args.seed}"
        / "run_manifest.json"
    )

    teacher_manifest = json.loads(
        teacher_manifest_path.read_text()
    )

    if (
        teacher_manifest["status"]
        != "PASS"
    ):
        raise RuntimeError(
            "Random-WP teacher not PASS."
        )

    if (
        teacher_manifest[
            "legacy_test_used"
        ]
        is not False
    ):
        raise RuntimeError(
            "Random-WP teacher legacy flag TRUE."
        )

    teacher_path = Path(
        teacher_manifest[
            "checkpoint"
        ]
    )

    if (
        sha256(teacher_path)
        != teacher_manifest[
            "checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Random-WP teacher checkpoint SHA mismatch."
        )

    teacher = torch.load(
        teacher_path,
        map_location="cpu",
        weights_only=False,
    )

    projection = nn.Linear(
        768,
        128,
        bias=False,
    )

    projection.load_state_dict(
        teacher[
            "random_wp_state_dict"
        ],
        strict=True,
    )

    # Numerical orthogonality audit.
    W = (
        projection.weight.detach()
        .cpu()
        .double()
    )

    gram = (
        W
        @ W.T
    )

    eye = torch.eye(
        128,
        dtype=torch.float64,
    )

    ortho_fro = float(
        torch.linalg.norm(
            gram - eye,
            ord="fro",
        ).item()
    )

    if ortho_fro > 1e-3:
        raise RuntimeError(
            f"Random projection not orthonormal: "
            f"{ortho_fro}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    projection.to(device)

    for p in projection.parameters():
        p.requires_grad = False

    projection.eval()

    zraw_train, z_train = project(
        H_train,
        train_indices,
        scale,
        projection,
        device,
    )

    zraw_val, z_val = project(
        H_val,
        val_indices,
        scale,
        projection,
        device,
    )

    if z_train.shape != (
        30000,
        128,
    ):
        raise RuntimeError(
            f"Bad train shape: {z_train.shape}"
        )

    if z_val.shape != (
        10000,
        128,
    ):
        raise RuntimeError(
            f"Bad val shape: {z_val.shape}"
        )

    train_norms = np.linalg.norm(
        z_train,
        axis=1,
    )

    val_norms = np.linalg.norm(
        z_val,
        axis=1,
    )

    train_norm_err = float(
        np.max(
            np.abs(
                train_norms - 1.0
            )
        )
    )

    val_norm_err = float(
        np.max(
            np.abs(
                val_norms - 1.0
            )
        )
    )

    if train_norm_err > 1e-4:
        raise RuntimeError(
            "Train unit-norm check failed."
        )

    if val_norm_err > 1e-4:
        raise RuntimeError(
            "Val unit-norm check failed."
        )

    out_dir = (
        CACHE_ROOT
        / args.condition
        / f"S{args.seed}"
    )

    done_path = (
        out_dir
        / "DONE.json"
    )

    if done_path.exists():
        print(
            "[SKIP] completed cache:",
            args.condition,
            args.seed,
        )
        return

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve historical probe-index bytes.
    shutil.copyfile(
        train_ref,
        out_dir
        / "train_indices.npy",
    )

    shutil.copyfile(
        val_ref,
        out_dir
        / "val_indices.npy",
    )

    np.save(
        out_dir
        / "train_persona_labels.npy",
        yp_train,
    )

    np.save(
        out_dir
        / "val_persona_labels.npy",
        yp_val,
    )

    np.save(
        out_dir
        / "train_content_labels.npy",
        yc_train,
    )

    np.save(
        out_dir
        / "val_content_labels.npy",
        yc_val,
    )

    # Historical wrapper-compatible names.
    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_RAW_train.npy",
        zraw_train,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_RAW_val.npy",
        zraw_val,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_train.npy",
        z_train,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_val.npy",
        z_val,
    )

    if (
        sha256(
            out_dir
            / "train_indices.npy"
        )
        != TRAIN_INDEX_SHA
    ):
        raise RuntimeError(
            "Saved train-index SHA changed."
        )

    if (
        sha256(
            out_dir
            / "val_indices.npy"
        )
        != VAL_INDEX_SHA
    ):
        raise RuntimeError(
            "Saved val-index SHA changed."
        )

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "control":
            "RANDOM_BOTTLENECK",

        "stage":
            "FIXED_PROBE_CACHE",

        "version":
            "V001",

        "condition":
            args.condition,

        "model_seed":
            args.seed,

        "representation_definition":
            "L2-normalized fixed random orthonormal 128-D projection of scaled frozen backbone h",

        "projection_source":
            str(teacher_path),

        "projection_source_sha256":
            sha256(teacher_path),

        "projection_trainable":
            False,

        "persona_labels_used_to_train_projection":
            False,

        "content_labels_used_to_train_projection":
            False,

        "orthogonality_fro_error":
            ortho_fro,

        "input_transform":
            "divide",

        "input_scale":
            scale,

        "fixed_probe_lock":
            str(FIXED_PROBE_LOCK),

        "fixed_probe_lock_sha256":
            EXPECTED_FIXED_PROBE_LOCK_SHA,

        "random_bottleneck_lock":
            str(RB_LOCK),

        "random_bottleneck_lock_sha256":
            rb_lock_sha,

        "train_size":
            30000,

        "val_size":
            10000,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

        "zc_train_shape":
            list(z_train.shape),

        "zc_val_shape":
            list(z_val.shape),

        "zc_train_sha256":
            sha256(
                out_dir
                / "ZC_FINAL_ADVV2_train.npy"
            ),

        "zc_val_sha256":
            sha256(
                out_dir
                / "ZC_FINAL_ADVV2_val.npy"
            ),

        "train_norm_mean":
            float(
                train_norms.mean()
            ),

        "val_norm_mean":
            float(
                val_norms.mean()
            ),

        "train_norm_max_abs_error":
            train_norm_err,

        "val_norm_max_abs_error":
            val_norm_err,

        "attacker_seed":
            42,

        "validation_used_for_model_selection":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "legacy_test_used":
            False,

        "post_test_retuning":
            False
    }

    (
        out_dir
        / "cache_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    (
        out_dir
        / "DONE.json"
    ).write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "control":
                    "RANDOM_BOTTLENECK",

                "condition":
                    args.condition,

                "seed":
                    args.seed,

                "legacy_test_used":
                    False
            },
            indent=2,
        )
        + "\n"
    )

    print("=" * 105)
    print(
        "FINAL: PASS | RANDOM_BOTTLENECK |",
        args.condition,
        "|",
        f"S{args.seed}",
    )
    print(
        "Ortho error:",
        f"{ortho_fro:.3e}",
    )
    print(
        "Train norm:",
        f"{train_norms.mean():.9f}",
    )
    print(
        "Val norm  :",
        f"{val_norms.mean():.9f}",
    )
    print(
        "LEGACY TEST USED: FALSE"
    )
    print("=" * 105)


if __name__ == "__main__":
    main()
