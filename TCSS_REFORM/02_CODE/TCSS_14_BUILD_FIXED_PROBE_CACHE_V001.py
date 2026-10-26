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

EXPECTED_LOCK_SHA = (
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

FINAL_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FINAL_STAGE"
)

CACHE_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FIXED_PROBE_CACHE"
)


ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

CONTROLS = [
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
]


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 128),
        )

    def forward(self, h):
        return self.net(h)


def get_alpha(
    ckpt,
    device,
):

    gate_type = ckpt["gate_type"]

    if gate_type == "vector128":

        logits = (
            ckpt["gate_logits"]
            .detach()
            .to(
                device=device,
                dtype=torch.float32,
            )
        )

        if tuple(logits.shape) != (128,):
            raise RuntimeError(
                f"Bad vector gate shape: "
                f"{tuple(logits.shape)}"
            )

        return (
            gate_type,
            torch.sigmoid(logits),
        )

    if gate_type == "scalar":

        logits = (
            ckpt["gate_logits"]
            .detach()
            .to(
                device=device,
                dtype=torch.float32,
            )
            .reshape(())
        )

        return (
            gate_type,
            torch.sigmoid(logits),
        )

    if gate_type == "fixed_one":

        if not np.isclose(
            float(ckpt["alpha_fixed"]),
            1.0,
        ):
            raise RuntimeError(
                "fixed_one checkpoint "
                "does not contain alpha=1."
            )

        return (
            gate_type,
            torch.tensor(
                1.0,
                dtype=torch.float32,
                device=device,
            ),
        )

    raise RuntimeError(
        f"Unknown gate type: {gate_type}"
    )


@torch.inference_mode()
def extract_zc(
    H,
    indices,
    scale,
    wp,
    content_extractor,
    alpha,
    device,
    batch_size=2048,
):

    wp.eval()
    content_extractor.eval()

    raw_chunks = []
    norm_chunks = []

    for start in range(
        0,
        len(indices),
        batch_size,
    ):

        idx = indices[
            start:
            start + batch_size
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
        )

        # Exact E9 transform.
        h = h / scale

        z_p = wp(h)

        h_c = (
            h
            -
            (
                z_p * alpha
            )
            @ wp.weight
        )

        z_raw = content_extractor(
            h_c
        )

        z_norm = F.normalize(
            z_raw,
            p=2,
            dim=1,
            eps=1e-12,
        )

        if not torch.isfinite(
            z_raw
        ).all():
            raise RuntimeError(
                "Non-finite raw z_c."
            )

        if not torch.isfinite(
            z_norm
        ).all():
            raise RuntimeError(
                "Non-finite normalized z_c."
            )

        raw_chunks.append(
            z_raw.detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        norm_chunks.append(
            z_norm.detach()
            .cpu()
            .numpy()
            .astype(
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
            norm_chunks,
            axis=0,
        ),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control",
        required=True,
        choices=CONTROLS,
    )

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

    # ============================================================
    # Fixed-probe lock
    # ============================================================

    if sha256(
        FIXED_PROBE_LOCK
    ) != EXPECTED_LOCK_SHA:

        raise RuntimeError(
            "E9_18 fixed-probe lock changed."
        )

    probe_lock = json.loads(
        FIXED_PROBE_LOCK.read_text()
    )

    reference = Path(
        probe_lock[
            "probe_population"
        ][
            "reference_directory"
        ]
    )

    train_ref = (
        reference
        / "train_indices.npy"
    )

    val_ref = (
        reference
        / "val_indices.npy"
    )

    if sha256(
        train_ref
    ) != TRAIN_INDEX_SHA:

        raise RuntimeError(
            "Frozen train-index SHA mismatch."
        )

    if sha256(
        val_ref
    ) != VAL_INDEX_SHA:

        raise RuntimeError(
            "Frozen val-index SHA mismatch."
        )

    train_indices = np.load(
        train_ref
    ).astype(
        np.int64,
        copy=False,
    )

    val_indices = np.load(
        val_ref
    ).astype(
        np.int64,
        copy=False,
    )

    if train_indices.shape != (
        30000,
    ):
        raise RuntimeError(
            "Bad fixed train indices."
        )

    if val_indices.shape != (
        10000,
    ):
        raise RuntimeError(
            "Bad fixed val indices."
        )

    if len(
        np.unique(train_indices)
    ) != 30000:
        raise RuntimeError(
            "Duplicate train indices."
        )

    if len(
        np.unique(val_indices)
    ) != 10000:
        raise RuntimeError(
            "Duplicate val indices."
        )

    # ============================================================
    # Locked representations / labels
    # ============================================================

    pretrain = json.loads(
        PRETRAIN_LOCK.read_text()
    )

    rep = (
        pretrain[
            "representation_summary"
        ][
            args.condition
        ]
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
            "Train H SHA mismatch."
        )

    if (
        sha256(val_h_path)
        != rep["val"]["sha256"]
    ):
        raise RuntimeError(
            "Val H SHA mismatch."
        )

    H_train = np.load(
        train_h_path,
        mmap_mode="r",
    )

    H_val = np.load(
        val_h_path,
        mmap_mode="r",
    )

    if H_train.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad H_train shape: "
            f"{H_train.shape}"
        )

    if H_val.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad H_val shape: "
            f"{H_val.shape}"
        )

    if (
        train_indices.min() < 0
        or train_indices.max()
        >= len(H_train)
    ):
        raise RuntimeError(
            "Train index out of range."
        )

    if (
        val_indices.min() < 0
        or val_indices.max()
        >= len(H_val)
    ):
        raise RuntimeError(
            "Val index out of range."
        )

    label_root = Path(
        pretrain[
            "labels"
        ][
            "locked_labels_dir"
        ]
    )

    persona_train_all = np.load(
        label_root
        / "persona_labels_train.npy",
        mmap_mode="r",
    )

    persona_val_all = np.load(
        label_root
        / "persona_labels_val.npy",
        mmap_mode="r",
    )

    content_train_all = np.load(
        label_root
        / "content_labels_train.npy",
        mmap_mode="r",
    )

    content_val_all = np.load(
        label_root
        / "content_labels_val.npy",
        mmap_mode="r",
    )

    yp_train = np.array(
        persona_train_all[
            train_indices
        ],
        dtype=np.int64,
        copy=True,
    )

    yp_val = np.array(
        persona_val_all[
            val_indices
        ],
        dtype=np.int64,
        copy=True,
    )

    yc_train = np.array(
        content_train_all[
            train_indices
        ],
        dtype=np.int64,
        copy=True,
    )

    yc_val = np.array(
        content_val_all[
            val_indices
        ],
        dtype=np.int64,
        copy=True,
    )

    # ============================================================
    # Exact Stage-D checkpoint
    # ============================================================

    final_manifest_path = (
        FINAL_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
        / "run_manifest.json"
    )

    if not final_manifest_path.exists():
        raise FileNotFoundError(
            final_manifest_path
        )

    final_manifest = json.loads(
        final_manifest_path.read_text()
    )

    if final_manifest[
        "status"
    ] != "PASS":
        raise RuntimeError(
            "Final run is not PASS."
        )

    if int(
        final_manifest[
            "selected_epoch"
        ]
    ) != 3:
        raise RuntimeError(
            "Final checkpoint is not "
            "fixed epoch 3."
        )

    if (
        final_manifest[
            "validation_used_for_selection"
        ]
        is not False
    ):
        raise RuntimeError(
            "Validation selection flag TRUE."
        )

    if (
        final_manifest[
            "legacy_test_used"
        ]
        is not False
    ):
        raise RuntimeError(
            "Legacy test flag TRUE."
        )

    checkpoint_path = Path(
        final_manifest[
            "checkpoint"
        ]
    )

    checkpoint_sha = sha256(
        checkpoint_path
    )

    if (
        checkpoint_sha
        != final_manifest[
            "checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Final checkpoint SHA mismatch."
        )

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if ckpt[
        "control"
    ] != args.control:
        raise RuntimeError(
            "Checkpoint control mismatch."
        )

    if ckpt[
        "condition"
    ] != args.condition:
        raise RuntimeError(
            "Checkpoint condition mismatch."
        )

    if int(
        ckpt["seed"]
    ) != args.seed:
        raise RuntimeError(
            "Checkpoint seed mismatch."
        )

    if int(
        ckpt["epoch"]
    ) != 3:
        raise RuntimeError(
            "Checkpoint epoch mismatch."
        )

    if (
        ckpt[
            "input_transform"
        ]
        != "divide"
    ):
        raise RuntimeError(
            "Expected divide transform."
        )

    scale = float(
        ckpt[
            "input_scale"
        ]
    )

    locked_scale = float(
        rep[
            "frozen_train_rms"
        ]
    )

    if not np.isclose(
        scale,
        locked_scale,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Checkpoint/pretrain "
            "scale mismatch."
        )

    # ============================================================
    # Reconstruct final representation function
    # ============================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    wp = nn.Linear(
        768,
        128,
        bias=False,
    ).to(device)

    content_extractor = (
        ContentExtractor()
        .to(device)
    )

    wp.load_state_dict(
        ckpt[
            "wp_state_dict"
        ],
        strict=True,
    )

    content_extractor.load_state_dict(
        ckpt[
            "content_extractor_state_dict"
        ],
        strict=True,
    )

    for module in (
        wp,
        content_extractor,
    ):
        for p in module.parameters():
            p.requires_grad = False
        module.eval()

    gate_type, alpha = get_alpha(
        ckpt,
        device,
    )

    # ============================================================
    # Fixed 30k / 10k cache
    # ============================================================

    print("=" * 115)
    print(
        "TCSS-14 FIXED-PROBE CACHE V001"
    )
    print("=" * 115)
    print("Control   :", args.control)
    print("Condition :", args.condition)
    print("Seed      :", args.seed)
    print("Gate type :", gate_type)
    print("Scale     :", scale)
    print("Train     : 30000 FIXED")
    print("Val       : 10000 FIXED")
    print("Legacy    : FALSE")
    print("=" * 115)

    zraw_train, z_train = (
        extract_zc(
            H_train,
            train_indices,
            scale,
            wp,
            content_extractor,
            alpha,
            device,
        )
    )

    zraw_val, z_val = (
        extract_zc(
            H_val,
            val_indices,
            scale,
            wp,
            content_extractor,
            alpha,
            device,
        )
    )

    if z_train.shape != (
        30000,
        128,
    ):
        raise RuntimeError(
            f"Bad train ZC: "
            f"{z_train.shape}"
        )

    if z_val.shape != (
        10000,
        128,
    ):
        raise RuntimeError(
            f"Bad val ZC: "
            f"{z_val.shape}"
        )

    train_norms = np.linalg.norm(
        z_train,
        axis=1,
    )

    val_norms = np.linalg.norm(
        z_val,
        axis=1,
    )

    train_max_err = float(
        np.max(
            np.abs(
                train_norms - 1.0
            )
        )
    )

    val_max_err = float(
        np.max(
            np.abs(
                val_norms - 1.0
            )
        )
    )

    if train_max_err > 1e-4:
        raise RuntimeError(
            "Train unit-norm check failed."
        )

    if val_max_err > 1e-4:
        raise RuntimeError(
            "Val unit-norm check failed."
        )

    # ============================================================
    # Output
    # ============================================================

    out_dir = (
        CACHE_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
    )

    done_path = (
        out_dir
        / "DONE.json"
    )

    if done_path.exists():
        print(
            "[SKIP] Existing completed cache."
        )
        return

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Copy index files byte-for-byte so their SHA values
    # remain exactly the historical fixed-probe hashes.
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

    saved_train_index_sha = sha256(
        out_dir
        / "train_indices.npy"
    )

    saved_val_index_sha = sha256(
        out_dir
        / "val_indices.npy"
    )

    if (
        saved_train_index_sha
        != TRAIN_INDEX_SHA
    ):
        raise RuntimeError(
            "Saved train-index SHA changed."
        )

    if (
        saved_val_index_sha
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

        "stage":
            "FIXED_PROBE_CACHE",

        "version":
            "V001",

        "control":
            args.control,

        "condition":
            args.condition,

        "model_seed":
            args.seed,

        "final_checkpoint":
            str(checkpoint_path),

        "final_checkpoint_sha256":
            checkpoint_sha,

        "fixed_probe_lock":
            str(FIXED_PROBE_LOCK),

        "fixed_probe_lock_sha256":
            EXPECTED_LOCK_SHA,

        "input_transform":
            "divide",

        "input_scale":
            scale,

        "gate_type":
            gate_type,

        "train_size":
            30000,

        "val_size":
            10000,

        "train_indices_sha256":
            saved_train_index_sha,

        "val_indices_sha256":
            saved_val_index_sha,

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
            float(train_norms.mean()),

        "val_norm_mean":
            float(val_norms.mean()),

        "train_norm_max_abs_error":
            train_max_err,

        "val_norm_max_abs_error":
            val_max_err,

        "attacker_seed":
            42,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,
    }

    manifest_path = (
        out_dir
        / "cache_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    done_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "control": args.control,
                "condition": args.condition,
                "seed": args.seed,
                "legacy_test_used": False,
            },
            indent=2,
        )
        + "\n"
    )

    print(
        "Train norm mean:",
        f"{train_norms.mean():.9f}",
    )

    print(
        "Val norm mean  :",
        f"{val_norms.mean():.9f}",
    )

    print(
        "Train index SHA:",
        saved_train_index_sha,
    )

    print(
        "Val index SHA  :",
        saved_val_index_sha,
    )

    print(
        "FINAL: PASS"
    )


if __name__ == "__main__":
    main()
