#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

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

TRAINER_PATH = (
    E9
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

ADAPTIVE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_16_ADAPTIVE_ADV_V001"
)

CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_19_FIXED_PROBE_FINAL_ZC_V001"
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

REFERENCE = (
    ROOT
    / "tai_experiments"
    / "E8_efficiency_reproducibility"
    / "cache"
    / "E8_05_FIXED_S42"
    / "seed43"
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

SEEDS = [42, 43, 44]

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
        "e9_16_module",
        TRAINER_PATH,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def transform_h(
    h,
    mode,
    input_scale,
):

    h = np.asarray(
        h,
        dtype=np.float32,
    )

    if mode == "raw":
        return h

    if mode == "divide":
        return (
            h / input_scale
        ).astype(
            np.float32,
            copy=False,
        )

    if mode == "multiply":
        return (
            h * input_scale
        ).astype(
            np.float32,
            copy=False,
        )

    raise RuntimeError(
        f"Unknown input transform: {mode}"
    )


# ======================================================================
# REPRESENTATION EXTRACTION
# ======================================================================

@torch.no_grad()
def extract_zc(
    h_path,
    indices,
    mode,
    input_scale,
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
            f"Invalid H cache shape: "
            f"{h_mem.shape}"
        )

    if int(indices.min()) < 0:
        raise RuntimeError(
            "Negative fixed-probe index."
        )

    if int(indices.max()) >= len(h_mem):
        raise RuntimeError(
            "Fixed-probe index exceeds H cache."
        )

    raw_chunks = []
    norm_chunks = []

    alpha = torch.sigmoid(
        gate_logits
    )

    for start in range(
        0,
        len(indices),
        BATCH_SIZE,
    ):

        batch_idx = indices[
            start:start + BATCH_SIZE
        ]

        h_np = np.array(
            h_mem[batch_idx],
            dtype=np.float32,
            copy=True,
        )

        h_np = transform_h(
            h_np,
            mode,
            input_scale,
        )

        h = torch.from_numpy(
            h_np
        ).to(
            device
        )

        # --------------------------------------------------------------
        # Exact final E9 representation flow
        # --------------------------------------------------------------

        z_p = wp(h)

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

        z_c_raw = (
            content_extractor(
                h_c
            )
        )

        z_c = F.normalize(
            z_c_raw,
            p=2,
            dim=1,
        )

        raw_chunks.append(
            z_c_raw
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        norm_chunks.append(
            z_c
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


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 130)
    print("E9_19 — BUILD FIXED-PROBE FINAL ZC CACHE")
    print("=" * 130)

    # ------------------------------------------------------------------
    # Protocol lock
    # ------------------------------------------------------------------

    if not LOCK_PATH.exists():
        raise FileNotFoundError(
            LOCK_PATH
        )

    lock_sha = sha256_file(
        LOCK_PATH
    )

    if lock_sha != EXPECTED_LOCK_SHA:

        raise RuntimeError(
            "E9_18 protocol lock SHA mismatch.\n"
            f"expected={EXPECTED_LOCK_SHA}\n"
            f"actual  ={lock_sha}"
        )

    # ------------------------------------------------------------------
    # Exact fixed indices
    # ------------------------------------------------------------------

    train_ref = (
        REFERENCE
        / "train_indices.npy"
    )

    val_ref = (
        REFERENCE
        / "val_indices.npy"
    )

    if not train_ref.exists():
        raise FileNotFoundError(
            train_ref
        )

    if not val_ref.exists():
        raise FileNotFoundError(
            val_ref
        )

    if sha256_file(
        train_ref
    ) != TRAIN_INDEX_SHA:

        raise RuntimeError(
            "Frozen train-index SHA mismatch."
        )

    if sha256_file(
        val_ref
    ) != VAL_INDEX_SHA:

        raise RuntimeError(
            "Frozen validation-index SHA mismatch."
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

    if train_indices.shape != (30000,):
        raise RuntimeError(
            f"Unexpected train indices: "
            f"{train_indices.shape}"
        )

    if val_indices.shape != (10000,):
        raise RuntimeError(
            f"Unexpected val indices: "
            f"{val_indices.shape}"
        )

    if len(
        np.unique(
            train_indices
        )
    ) != 30000:

        raise RuntimeError(
            "Train indices not unique."
        )

    if len(
        np.unique(
            val_indices
        )
    ) != 10000:

        raise RuntimeError(
            "Val indices not unique."
        )

    # ------------------------------------------------------------------
    # Reuse exact E9 model implementation
    # ------------------------------------------------------------------

    e9 = load_e9_16()

    (
        yp_train_all,
        yc_train_all,
        yp_val_all,
        yc_val_all,
    ) = e9.build_labels()

    yp_train = yp_train_all[
        train_indices
    ]

    yc_train = yc_train_all[
        train_indices
    ]

    yp_val = yp_val_all[
        val_indices
    ]

    yc_val = yc_val_all[
        val_indices
    ]

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    print(
        "Fixed train n:",
        len(train_indices),
    )

    print(
        "Fixed val n:",
        len(val_indices),
    )

    print(
        "Train index SHA:",
        TRAIN_INDEX_SHA,
    )

    print(
        "Val index SHA:",
        VAL_INDEX_SHA,
    )

    print()

    CACHE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    completed = []

    for condition in CONDITIONS:

        for seed in SEEDS:

            print(
                f"[{condition} | S{seed}]"
            )

            out_dir = (
                CACHE_ROOT
                / condition
                / f"S{seed}"
            )

            out_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            checkpoint_path = (
                ADAPTIVE_ROOT
                / condition
                / f"S{seed}"
                / "selected_adaptive_epoch03.pt"
            )

            if not checkpoint_path.exists():

                raise FileNotFoundError(
                    checkpoint_path
                )

            ckpt = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )

            if (
                ckpt["condition"]
                != condition
            ):
                raise RuntimeError(
                    "Checkpoint condition mismatch."
                )

            if int(
                ckpt["seed"]
            ) != seed:
                raise RuntimeError(
                    "Checkpoint seed mismatch."
                )

            if int(
                ckpt["epoch"]
            ) != 3:
                raise RuntimeError(
                    "Expected fixed epoch 3."
                )

            if ckpt.get(
                "legacy_test_used",
                False,
            ):
                raise RuntimeError(
                    "Legacy test flag TRUE."
                )

            if (
                ckpt.get(
                    "adaptive_protocol_lock_sha256"
                )
                !=
                "ad171ad143dcc591f9c0325492f624bc7"
                "c6a8d0b2f17312c3d27d93483806501"
            ):
                raise RuntimeError(
                    "Adaptive protocol provenance mismatch."
                )

            # ----------------------------------------------------------
            # Exact model state
            # ----------------------------------------------------------

            wp = torch.nn.Linear(
                768,
                128,
                bias=False,
            )

            content_extractor = (
                e9.ContentExtractor()
            )

            e9.load_by_unique_shape(
                wp,
                ckpt[
                    "wp_state_dict"
                ],
                "Wp",
            )

            e9.load_by_unique_shape(
                content_extractor,
                ckpt[
                    "content_extractor_state_dict"
                ],
                "ContentExtractor",
            )

            gate_logits = (
                ckpt[
                    "gate_logits"
                ]
                .detach()
                .clone()
                .float()
                .to(device)
            )

            wp.to(
                device
            )

            content_extractor.to(
                device
            )

            wp.eval()
            content_extractor.eval()

            for p in wp.parameters():
                p.requires_grad = False

            for p in (
                content_extractor.parameters()
            ):
                p.requires_grad = False

            mode = ckpt[
                "input_transform"
            ]

            input_scale = (
                e9.scalarize_scale(
                    ckpt[
                        "input_scale"
                    ]
                )
            )

            # ----------------------------------------------------------
            # Exact architecture-specific frozen H cache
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
            # Extract final z_c
            # ----------------------------------------------------------

            zraw_train, z_train = (
                extract_zc(
                    h_train_path,
                    train_indices,
                    mode,
                    input_scale,
                    wp,
                    content_extractor,
                    gate_logits,
                    device,
                )
            )

            zraw_val, z_val = (
                extract_zc(
                    h_val_path,
                    val_indices,
                    mode,
                    input_scale,
                    wp,
                    content_extractor,
                    gate_logits,
                    device,
                )
            )

            if z_train.shape != (
                30000,
                128,
            ):
                raise RuntimeError(
                    f"Bad train ZC shape: "
                    f"{z_train.shape}"
                )

            if z_val.shape != (
                10000,
                128,
            ):
                raise RuntimeError(
                    f"Bad val ZC shape: "
                    f"{z_val.shape}"
                )

            if not np.all(
                np.isfinite(
                    z_train
                )
            ):
                raise RuntimeError(
                    "Non-finite train ZC."
                )

            if not np.all(
                np.isfinite(
                    z_val
                )
            ):
                raise RuntimeError(
                    "Non-finite val ZC."
                )

            train_norms = (
                np.linalg.norm(
                    z_train,
                    axis=1,
                )
            )

            val_norms = (
                np.linalg.norm(
                    z_val,
                    axis=1,
                )
            )

            if (
                np.max(
                    np.abs(
                        train_norms
                        - 1.0
                    )
                )
                > 1e-4
            ):
                raise RuntimeError(
                    "Train normalized ZC "
                    "failed unit-norm check."
                )

            if (
                np.max(
                    np.abs(
                        val_norms
                        - 1.0
                    )
                )
                > 1e-4
            ):
                raise RuntimeError(
                    "Val normalized ZC "
                    "failed unit-norm check."
                )

            # ----------------------------------------------------------
            # Save E8-compatible final representation cache
            # ----------------------------------------------------------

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

            # ----------------------------------------------------------
            # Re-check index identity after saving
            # ----------------------------------------------------------

            saved_train_sha = (
                sha256_file(
                    out_dir
                    / "train_indices.npy"
                )
            )

            saved_val_sha = (
                sha256_file(
                    out_dir
                    / "val_indices.npy"
                )
            )

            if (
                saved_train_sha
                != TRAIN_INDEX_SHA
            ):
                raise RuntimeError(
                    "Saved train-index SHA changed."
                )

            if (
                saved_val_sha
                != VAL_INDEX_SHA
            ):
                raise RuntimeError(
                    "Saved val-index SHA changed."
                )

            manifest = {

                "experiment":
                    "E9_19_FIXED_PROBE_FINAL_ZC",

                "version":
                    "V001",

                "condition":
                    condition,

                "model_seed":
                    seed,

                "adaptive_checkpoint":
                    str(
                        checkpoint_path
                    ),

                "adaptive_checkpoint_sha256":
                    sha256_file(
                        checkpoint_path
                    ),

                "fixed_probe_lock":
                    str(
                        LOCK_PATH
                    ),

                "fixed_probe_lock_sha256":
                    lock_sha,

                "input_transform":
                    mode,

                "train_size":
                    30000,

                "val_size":
                    10000,

                "train_indices_sha256":
                    saved_train_sha,

                "val_indices_sha256":
                    saved_val_sha,

                "zc_train_shape":
                    list(
                        z_train.shape
                    ),

                "zc_val_shape":
                    list(
                        z_val.shape
                    ),

                "zc_train_sha256":
                    sha256_file(
                        out_dir
                        / "ZC_FINAL_ADVV2_train.npy"
                    ),

                "zc_val_sha256":
                    sha256_file(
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
                f"transform={mode} | "
                f"train={z_train.shape} | "
                f"val={z_val.shape} | "
                f"norm="
                f"{train_norms.mean():.6f}/"
                f"{val_norms.mean():.6f}"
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
                zraw_train,
                zraw_val,
                z_train,
                z_val,
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print()
    print("=" * 130)

    for condition, seed in completed:

        print(
            f"{condition:28s} "
            f"S{seed} | PASS"
        )

    print("=" * 130)
    print(
        "FINAL:",
        "ALL 9 FIXED-PROBE CACHES PASS"
        if len(completed) == 9
        else "FAILED"
    )
    print(
        "FIXED TRAIN INDICES: 30000"
    )
    print(
        "FIXED VAL INDICES  : 10000"
    )
    print(
        "FINAL REPRESENTATION: NORMALIZED ZC"
    )
    print(
        "VALIDATION USED FOR SELECTION: FALSE"
    )
    print(
        "LEGACY TEST USED: FALSE"
    )
    print("=" * 130)


if __name__ == "__main__":
    main()
