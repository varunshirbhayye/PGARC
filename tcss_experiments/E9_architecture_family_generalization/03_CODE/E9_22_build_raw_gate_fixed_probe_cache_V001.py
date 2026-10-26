#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

E9_16_PATH = (
    E9
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

GATE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_11_GATE_ONLY_V002"
)

FINAL_ROOT = (
    E9
    / "04_RUNS"
    / "E9_16_ADAPTIVE_ADV_V001"
)

OUT_ROOT = (
    E9
    / "05_CACHE"
    / "E9_22_RAW_GATE_FIXED_PROBE_V001"
)

REFERENCE = (
    ROOT
    / "tai_experiments"
    / "E8_efficiency_reproducibility"
    / "cache"
    / "E8_05_FIXED_S42"
    / "seed43"
)

LOCK_PATH = (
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

CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

BATCH_SIZE = 512


# ======================================================================
# UTILITIES
# ======================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_e9_16():

    spec = importlib.util.spec_from_file_location(
        "e9_16",
        E9_16_PATH,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def get_stage1_state_dict(
    checkpoint,
):

    preferred = [
        "wp_state_dict",
        "model_state_dict",
        "state_dict",
    ]

    for key in preferred:

        value = checkpoint.get(
            key
        )

        if isinstance(
            value,
            dict,
        ):
            return value

    raise RuntimeError(
        "Could not locate Stage-1 state_dict."
    )


# ======================================================================
# GATE REPRESENTATION
# ======================================================================

@torch.no_grad()
def extract_split(
    h_path,
    indices,
    scale,
    wp,
    content_extractor,
    gate_logits,
    device,
):

    h_mem = np.load(
        h_path,
        mmap_mode="r",
    )

    if h_mem.ndim != 2:

        raise RuntimeError(
            f"Invalid H shape: {h_mem.shape}"
        )

    if h_mem.shape[1] != 768:

        raise RuntimeError(
            f"Expected H dimension 768; "
            f"got {h_mem.shape}"
        )

    if int(
        indices.max()
    ) >= len(h_mem):

        raise RuntimeError(
            "Probe index outside frozen H cache."
        )

    h_raw_chunks = []
    z_gate_raw_chunks = []
    z_gate_chunks = []

    alpha = torch.sigmoid(
        gate_logits
    )

    for start in range(
        0,
        len(indices),
        BATCH_SIZE,
    ):

        idx = indices[
            start:start + BATCH_SIZE
        ]

        # ----------------------------------------------------------
        # H_RAW:
        # untouched frozen backbone representation.
        # ----------------------------------------------------------

        raw_np = np.array(
            h_mem[idx],
            dtype=np.float32,
            copy=True,
        )

        h_raw_chunks.append(
            raw_np
        )

        # ----------------------------------------------------------
        # Gate-stage input:
        # exact E9_11 training preprocessing.
        # ----------------------------------------------------------

        h = (
            torch.from_numpy(
                raw_np
            )
            .to(device)
        )

        h = (
            h / scale
        )

        # ----------------------------------------------------------
        # Exact gate-only forward:
        #
        # z_p = W_p(h)
        # alpha = sigmoid(gate_logits)
        # removed = (alpha * z_p) W_p
        # h_c = h - removed
        # z_c = content_extractor(h_c)
        # ----------------------------------------------------------

        z_p = wp(
            h
        )

        removed_zp = (
            z_p
            * alpha.unsqueeze(0)
        )

        removed_h = (
            removed_zp
            @ wp.weight
        )

        h_c = (
            h
            - removed_h
        )

        z_gate_raw = (
            content_extractor(
                h_c
            )
        )

        z_gate = F.normalize(
            z_gate_raw,
            p=2,
            dim=1,
            eps=1e-12,
        )

        z_gate_raw_chunks.append(
            z_gate_raw
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        z_gate_chunks.append(
            z_gate
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

    return (
        np.concatenate(
            h_raw_chunks,
            axis=0,
        ),
        np.concatenate(
            z_gate_raw_chunks,
            axis=0,
        ),
        np.concatenate(
            z_gate_chunks,
            axis=0,
        ),
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print(
        "=" * 135
    )

    print(
        "E9_22 — RAW + GATE FIXED-PROBE CACHE"
    )

    print(
        "=" * 135
    )

    # ------------------------------------------------------------------
    # Fixed protocol
    # ------------------------------------------------------------------

    if not LOCK_PATH.exists():

        raise FileNotFoundError(
            LOCK_PATH
        )

    if (
        sha256_file(
            LOCK_PATH
        )
        != EXPECTED_LOCK_SHA
    ):

        raise RuntimeError(
            "E9_18 protocol lock SHA mismatch."
        )

    train_ref = (
        REFERENCE
        / "train_indices.npy"
    )

    val_ref = (
        REFERENCE
        / "val_indices.npy"
    )

    if (
        sha256_file(
            train_ref
        )
        != TRAIN_INDEX_SHA
    ):

        raise RuntimeError(
            "Train-index SHA mismatch."
        )

    if (
        sha256_file(
            val_ref
        )
        != VAL_INDEX_SHA
    ):

        raise RuntimeError(
            "Val-index SHA mismatch."
        )

    train_indices = (
        np.load(
            train_ref
        )
        .astype(
            np.int64,
            copy=False,
        )
    )

    val_indices = (
        np.load(
            val_ref
        )
        .astype(
            np.int64,
            copy=False,
        )
    )

    if train_indices.shape != (
        30000,
    ):

        raise RuntimeError(
            "Unexpected train-index shape."
        )

    if val_indices.shape != (
        10000,
    ):

        raise RuntimeError(
            "Unexpected val-index shape."
        )

    # ------------------------------------------------------------------
    # E9 implementation / labels
    # ------------------------------------------------------------------

    e9 = load_e9_16()

    (
        yp_train_all,
        yc_train_all,
        yp_val_all,
        yc_val_all,
    ) = e9.build_labels()

    yp_train = (
        yp_train_all[
            train_indices
        ]
    )

    yc_train = (
        yc_train_all[
            train_indices
        ]
    )

    yp_val = (
        yp_val_all[
            val_indices
        ]
    )

    yc_val = (
        yc_val_all[
            val_indices
        ]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device        :",
        device,
    )

    print(
        "Probe train   : 30000 FIXED"
    )

    print(
        "Probe val     : 10000 FIXED"
    )

    print(
        "H_RAW         : untouched frozen H"
    )

    print(
        "ZC_GATE input : H / scale"
    )

    print(
        "ZC_GATE       : L2 normalized"
    )

    print(
        "Legacy test   : FALSE"
    )

    print(
        "=" * 135
    )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = []

    for condition in CONDITIONS:

        for seed in SEEDS:

            print(
                f"[{condition} | S{seed}]"
            )

            # ----------------------------------------------------------
            # Gate checkpoint
            # ----------------------------------------------------------

            gate_path = (
                GATE_ROOT
                / condition
                / f"S{seed}"
                / "selected_gate_epoch04.pt"
            )

            if not gate_path.exists():

                raise FileNotFoundError(
                    gate_path
                )

            gate_ckpt = torch.load(
                gate_path,
                map_location="cpu",
                weights_only=False,
            )

            if (
                gate_ckpt.get(
                    "condition"
                )
                != condition
            ):

                raise RuntimeError(
                    "Gate condition mismatch."
                )

            if int(
                gate_ckpt.get(
                    "seed"
                )
            ) != seed:

                raise RuntimeError(
                    "Gate seed mismatch."
                )

            if int(
                gate_ckpt.get(
                    "epoch"
                )
            ) != 4:

                raise RuntimeError(
                    "Expected canonical gate epoch 4."
                )

            if gate_ckpt.get(
                "legacy_test_used",
                False,
            ):

                raise RuntimeError(
                    "Gate checkpoint used legacy test."
                )

            # ----------------------------------------------------------
            # Exact upstream Stage-1 + content checkpoints
            # ----------------------------------------------------------

            stage1_path = Path(
                gate_ckpt[
                    "stage1_checkpoint"
                ]
            )

            content_path = Path(
                gate_ckpt[
                    "content_checkpoint"
                ]
            )

            if not stage1_path.exists():

                raise FileNotFoundError(
                    stage1_path
                )

            if not content_path.exists():

                raise FileNotFoundError(
                    content_path
                )

            expected_stage1_sha = (
                gate_ckpt.get(
                    "stage1_checkpoint_sha256"
                )
            )

            if (
                expected_stage1_sha
                and
                sha256_file(
                    stage1_path
                )
                != expected_stage1_sha
            ):

                raise RuntimeError(
                    "Stage-1 checkpoint SHA mismatch."
                )

            expected_content_sha = (
                gate_ckpt.get(
                    "content_checkpoint_sha256"
                )
            )

            if (
                expected_content_sha
                and
                sha256_file(
                    content_path
                )
                != expected_content_sha
            ):

                raise RuntimeError(
                    "Content checkpoint SHA mismatch."
                )

            stage1_ckpt = torch.load(
                stage1_path,
                map_location="cpu",
                weights_only=False,
            )

            content_ckpt = torch.load(
                content_path,
                map_location="cpu",
                weights_only=False,
            )

            # ----------------------------------------------------------
            # Scale provenance
            #
            # E9_16 stores the exact recovered frozen-representation
            # preprocessing. We only use it as preprocessing metadata.
            # ----------------------------------------------------------

            final_path = (
                FINAL_ROOT
                / condition
                / f"S{seed}"
                / "selected_adaptive_epoch03.pt"
            )

            if not final_path.exists():

                raise FileNotFoundError(
                    final_path
                )

            final_ckpt = torch.load(
                final_path,
                map_location="cpu",
                weights_only=False,
            )

            if (
                final_ckpt.get(
                    "input_transform"
                )
                != "divide"
            ):

                raise RuntimeError(
                    "Expected canonical input_transform=divide."
                )

            scale = float(
                e9.scalarize_scale(
                    final_ckpt[
                        "input_scale"
                    ]
                )
            )

            if not np.isfinite(
                float(scale)
            ):

                raise RuntimeError(
                    "Non-finite input scale."
                )

            if float(scale) <= 0:

                raise RuntimeError(
                    "Invalid input scale."
                )

            # ----------------------------------------------------------
            # Build frozen Wp
            # ----------------------------------------------------------

            wp = torch.nn.Linear(
                768,
                128,
                bias=False,
            )

            stage1_state = (
                get_stage1_state_dict(
                    stage1_ckpt
                )
            )

            e9.load_by_unique_shape(
                wp,
                stage1_state,
                "Wp",
            )

            # ----------------------------------------------------------
            # Build frozen content extractor
            # ----------------------------------------------------------

            content_extractor = (
                e9.ContentExtractor()
            )

            if (
                "content_extractor_state_dict"
                not in content_ckpt
            ):

                raise RuntimeError(
                    "Content checkpoint missing "
                    "content_extractor_state_dict."
                )

            content_extractor.load_state_dict(
                content_ckpt[
                    "content_extractor_state_dict"
                ],
                strict=True,
            )

            gate_logits = (
                gate_ckpt[
                    "gate_logits"
                ]
                .detach()
                .clone()
                .float()
            )

            if tuple(
                gate_logits.shape
            ) != (128,):

                raise RuntimeError(
                    "Unexpected gate-logit shape."
                )

            wp = wp.to(
                device
            )

            content_extractor = (
                content_extractor
                .to(device)
            )

            gate_logits = (
                gate_logits
                .to(device)
            )

            wp.eval()
            content_extractor.eval()

            for p in wp.parameters():
                p.requires_grad = False

            for p in (
                content_extractor.parameters()
            ):
                p.requires_grad = False

            # ----------------------------------------------------------
            # Architecture-specific frozen H
            # ----------------------------------------------------------

            h_train_path = (
                e9.CACHE_PATHS[
                    condition
                ]["train"]
            )

            h_val_path = (
                e9.CACHE_PATHS[
                    condition
                ]["val"]
            )

            if not h_train_path.exists():

                raise FileNotFoundError(
                    h_train_path
                )

            if not h_val_path.exists():

                raise FileNotFoundError(
                    h_val_path
                )

            # ----------------------------------------------------------
            # Extract
            # ----------------------------------------------------------

            (
                h_raw_train,
                z_gate_raw_train,
                z_gate_train,
            ) = extract_split(
                h_train_path,
                train_indices,
                scale,
                wp,
                content_extractor,
                gate_logits,
                device,
            )

            (
                h_raw_val,
                z_gate_raw_val,
                z_gate_val,
            ) = extract_split(
                h_val_path,
                val_indices,
                scale,
                wp,
                content_extractor,
                gate_logits,
                device,
            )

            # ----------------------------------------------------------
            # Shape checks
            # ----------------------------------------------------------

            expected_shapes = {

                "H_RAW_train":
                    (
                        h_raw_train,
                        (30000, 768),
                    ),

                "H_RAW_val":
                    (
                        h_raw_val,
                        (10000, 768),
                    ),

                "ZC_GATE_RAW_train":
                    (
                        z_gate_raw_train,
                        (30000, 128),
                    ),

                "ZC_GATE_RAW_val":
                    (
                        z_gate_raw_val,
                        (10000, 128),
                    ),

                "ZC_GATE_train":
                    (
                        z_gate_train,
                        (30000, 128),
                    ),

                "ZC_GATE_val":
                    (
                        z_gate_val,
                        (10000, 128),
                    ),
            }

            for name, (
                arr,
                expected,
            ) in expected_shapes.items():

                if tuple(
                    arr.shape
                ) != expected:

                    raise RuntimeError(
                        f"{name}: "
                        f"{arr.shape} != {expected}"
                    )

                if not np.all(
                    np.isfinite(
                        arr
                    )
                ):

                    raise RuntimeError(
                        f"{name}: non-finite values"
                    )

            # ----------------------------------------------------------
            # Unit norm check
            # ----------------------------------------------------------

            train_norm = (
                np.linalg.norm(
                    z_gate_train,
                    axis=1,
                )
            )

            val_norm = (
                np.linalg.norm(
                    z_gate_val,
                    axis=1,
                )
            )

            max_train_err = float(
                np.max(
                    np.abs(
                        train_norm - 1.0
                    )
                )
            )

            max_val_err = float(
                np.max(
                    np.abs(
                        val_norm - 1.0
                    )
                )
            )

            if max_train_err > 1e-4:

                raise RuntimeError(
                    "Train ZC_GATE failed "
                    "unit-norm check."
                )

            if max_val_err > 1e-4:

                raise RuntimeError(
                    "Val ZC_GATE failed "
                    "unit-norm check."
                )

            # ----------------------------------------------------------
            # Save cache
            # ----------------------------------------------------------

            out_dir = (
                OUT_ROOT
                / condition
                / f"S{seed}"
            )

            out_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.save(
                out_dir
                / "train_indices.npy",
                train_indices,
            )

            np.save(
                out_dir
                / "val_indices.npy",
                val_indices,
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
                / "H_RAW_train.npy",
                h_raw_train,
            )

            np.save(
                out_dir
                / "H_RAW_val.npy",
                h_raw_val,
            )

            np.save(
                out_dir
                / "ZC_GATE_RAW_train.npy",
                z_gate_raw_train,
            )

            np.save(
                out_dir
                / "ZC_GATE_RAW_val.npy",
                z_gate_raw_val,
            )

            np.save(
                out_dir
                / "ZC_GATE_train.npy",
                z_gate_train,
            )

            np.save(
                out_dir
                / "ZC_GATE_val.npy",
                z_gate_val,
            )

            # ----------------------------------------------------------
            # Reconfirm fixed population hashes
            # ----------------------------------------------------------

            if (
                sha256_file(
                    out_dir
                    / "train_indices.npy"
                )
                != TRAIN_INDEX_SHA
            ):

                raise RuntimeError(
                    "Saved train-index hash mismatch."
                )

            if (
                sha256_file(
                    out_dir
                    / "val_indices.npy"
                )
                != VAL_INDEX_SHA
            ):

                raise RuntimeError(
                    "Saved val-index hash mismatch."
                )

            alpha = (
                torch.sigmoid(
                    gate_logits
                )
                .detach()
                .cpu()
                .numpy()
            )

            manifest = {

                "experiment":
                    "E9_22_RAW_GATE_FIXED_PROBE",

                "version":
                    "V001",

                "condition":
                    condition,

                "model_seed":
                    seed,

                "raw_semantics":
                    (
                        "untouched frozen backbone "
                        "representation h"
                    ),

                "gate_input_semantics":
                    "h / input_scale",

                "gate_output_semantics":
                    (
                        "L2-normalized output of frozen "
                        "content extractor after gated "
                        "persona-subspace subtraction"
                    ),

                "stage1_checkpoint":
                    str(
                        stage1_path
                    ),

                "stage1_checkpoint_sha256":
                    sha256_file(
                        stage1_path
                    ),

                "content_checkpoint":
                    str(
                        content_path
                    ),

                "content_checkpoint_sha256":
                    sha256_file(
                        content_path
                    ),

                "gate_checkpoint":
                    str(
                        gate_path
                    ),

                "gate_checkpoint_sha256":
                    sha256_file(
                        gate_path
                    ),

                "gate_selected_epoch":
                    4,

                "input_transform":
                    "divide",

                "input_scale":
                    float(scale),

                "gate_alpha_mean":
                    float(
                        alpha.mean()
                    ),

                "train_size":
                    30000,

                "val_size":
                    10000,

                "train_indices_sha256":
                    TRAIN_INDEX_SHA,

                "val_indices_sha256":
                    VAL_INDEX_SHA,

                "H_RAW_train_shape":
                    list(
                        h_raw_train.shape
                    ),

                "H_RAW_val_shape":
                    list(
                        h_raw_val.shape
                    ),

                "ZC_GATE_train_shape":
                    list(
                        z_gate_train.shape
                    ),

                "ZC_GATE_val_shape":
                    list(
                        z_gate_val.shape
                    ),

                "ZC_GATE_train_norm_mean":
                    float(
                        train_norm.mean()
                    ),

                "ZC_GATE_val_norm_mean":
                    float(
                        val_norm.mean()
                    ),

                "validation_used_for_selection":
                    False,

                "legacy_test_used":
                    False,

                "post_test_retuning":
                    False,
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

            print(
                "  PASS | "
                f"scale={float(scale):.6g} | "
                f"alpha={alpha.mean():.4f} | "
                f"H={h_raw_train.shape}/"
                f"{h_raw_val.shape} | "
                f"ZG={z_gate_train.shape}/"
                f"{z_gate_val.shape} | "
                f"norm="
                f"{train_norm.mean():.6f}/"
                f"{val_norm.mean():.6f}"
            )

            completed.append(
                (
                    condition,
                    seed,
                )
            )

            del (
                wp,
                content_extractor,
                gate_logits,
                h_raw_train,
                h_raw_val,
                z_gate_raw_train,
                z_gate_raw_val,
                z_gate_train,
                z_gate_val,
            )

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Final audit
    # ------------------------------------------------------------------

    print()
    print(
        "=" * 135
    )

    print(
        "E9_22 FINAL AUDIT"
    )

    print(
        "=" * 135
    )

    for condition, seed in completed:

        print(
            f"{condition:28s} "
            f"S{seed} | PASS"
        )

    print(
        "=" * 135
    )

    print(
        "FINAL:",
        (
            "ALL 9 RAW + GATE "
            "FIXED-PROBE CACHES PASS"
        )
        if len(completed) == 9
        else "FAILED"
    )

    print(
        "H_RAW SEMANTICS: "
        "UNTOUCHED FROZEN BACKBONE H"
    )

    print(
        "ZC_GATE SEMANTICS: "
        "NORMALIZED GATE-ONLY CONTENT REPRESENTATION"
    )

    print(
        "GATE SELECTED EPOCH: 4 FIXED"
    )

    print(
        "PROBE TRAIN: 30000 FIXED"
    )

    print(
        "PROBE VAL: 10000 FIXED"
    )

    print(
        "VALIDATION USED FOR NEW SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print(
        "=" * 135
    )


if __name__ == "__main__":
    main()
