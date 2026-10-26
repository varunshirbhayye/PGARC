#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import torch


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

E10 = (
    ROOT
    / "tai_experiments"
    / "E10_component_ablation_architecture_generalization"
)

LOCK = (
    E10
    / "00_PROTOCOL"
    / "E10_00_COMPONENT_ABLATION_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "4aaf98d4ed0c148ab67c935db5f981fb"
    "ff2657c51c305753f50bf7bc39bc28a5"
)

STAGE_B_ROOT = (
    E10
    / "04_RUNS"
    / "E10_03_STAGE_B_FROZEN_REP_V001"
)

TRAINER = (
    E10
    / "03_CODE"
    / "E10_03_train_stage_b_frozen_rep_V001.py"
)

LABEL_ROOT = (
    E10
    / "05_CACHE"
    / "E10_00_ALIGNED_LABELS_V001"
)

OUT_ROOT = (
    E10
    / "05_CACHE"
    / "E10_05_FIXED_PROBE_SELECTED_ZC_V001"
)

FIXED_REF = (
    E9
    / "05_CACHE"
    / "E9_22_RAW_GATE_FIXED_PROBE_V001"
    / "DISTILBERT_ENCODER_ONLY"
    / "S42"
)


ARCH_PATHS = {

    "GPT2_DECODER_ONLY": {
        "train":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_train.npy"
            ),

        "val":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_val.npy"
            ),
    },

    "BART_ENCODER_SIDE": {
        "train":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_train.npy"
            ),

        "val":
            (
                E9
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_val.npy"
            ),
    },
}


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "full",
    "no_adv",
    "no_orth",
    "no_hsic",
    "no_content",
    "no_zc_norm",
]


EXPECTED_TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

EXPECTED_VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


# ======================================================================
# HELPERS
# ======================================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_trainer():

    spec = importlib.util.spec_from_file_location(
        "e10_stage_b",
        TRAINER,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


@torch.no_grad()
def extract_zc(
    model,
    h_array,
    indices,
    device,
    batch_size=2048,
):

    model.eval()

    parts = []

    for start in range(
        0,
        len(indices),
        batch_size,
    ):

        idx = indices[
            start:
            start + batch_size
        ]

        h_np = np.asarray(
            h_array[idx],
            dtype=np.float32,
        )

        h = torch.from_numpy(
            h_np
        ).to(
            device
        )

        out = model.forward_base(
            h
        )

        zc = (
            out[
                "z_c_normalized"
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        parts.append(
            zc
        )

    return np.concatenate(
        parts,
        axis=0,
    )


def audit_norms(x):

    norms = np.linalg.norm(
        x,
        axis=1,
    )

    return {
        "mean":
            float(
                norms.mean()
            ),

        "std":
            float(
                norms.std()
            ),

        "min":
            float(
                norms.min()
            ),

        "max":
            float(
                norms.max()
            ),
    }


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 150)
    print(
        "E10_05 — FIXED-PROBE SELECTED NORMALIZED ZC CACHE"
    )
    print("=" * 150)

    # ------------------------------------------------------------------
    # Protocol lock
    # ------------------------------------------------------------------

    if not LOCK.exists():

        raise FileNotFoundError(
            LOCK
        )

    if sha256_file(
        LOCK
    ) != EXPECTED_LOCK_SHA:

        raise RuntimeError(
            "E10 protocol lock SHA mismatch."
        )

    # ------------------------------------------------------------------
    # Fixed index population
    # ------------------------------------------------------------------

    train_idx_path = (
        FIXED_REF
        / "train_indices.npy"
    )

    val_idx_path = (
        FIXED_REF
        / "val_indices.npy"
    )

    if (
        sha256_file(
            train_idx_path
        )
        != EXPECTED_TRAIN_INDEX_SHA
    ):

        raise RuntimeError(
            "Fixed train-index SHA mismatch."
        )

    if (
        sha256_file(
            val_idx_path
        )
        != EXPECTED_VAL_INDEX_SHA
    ):

        raise RuntimeError(
            "Fixed val-index SHA mismatch."
        )

    train_idx = np.load(
        train_idx_path
    )

    val_idx = np.load(
        val_idx_path
    )

    if tuple(
        train_idx.shape
    ) != (30000,):

        raise RuntimeError(
            "Train probe size != 30000"
        )

    if tuple(
        val_idx.shape
    ) != (10000,):

        raise RuntimeError(
            "Val probe size != 10000"
        )

    # ------------------------------------------------------------------
    # Full label arrays
    # ------------------------------------------------------------------

    full_train_persona = np.load(
        LABEL_ROOT
        / "train_persona.npy",
        mmap_mode="r",
    )

    full_val_persona = np.load(
        LABEL_ROOT
        / "val_persona.npy",
        mmap_mode="r",
    )

    full_train_content = np.load(
        LABEL_ROOT
        / "train_content.npy",
        mmap_mode="r",
    )

    full_val_content = np.load(
        LABEL_ROOT
        / "val_content.npy",
        mmap_mode="r",
    )

    probe_train_persona = np.asarray(
        full_train_persona[
            train_idx
        ],
        dtype=np.int64,
    )

    probe_val_persona = np.asarray(
        full_val_persona[
            val_idx
        ],
        dtype=np.int64,
    )

    probe_train_content = np.asarray(
        full_train_content[
            train_idx
        ],
        dtype=np.int64,
    )

    probe_val_content = np.asarray(
        full_val_content[
            val_idx
        ],
        dtype=np.int64,
    )

    # ------------------------------------------------------------------
    # Verify labels against existing E9 fixed-probe population
    # ------------------------------------------------------------------

    checks = {

        "train_persona":
            np.array_equal(
                probe_train_persona,
                np.load(
                    FIXED_REF
                    / "train_persona_labels.npy"
                ),
            ),

        "val_persona":
            np.array_equal(
                probe_val_persona,
                np.load(
                    FIXED_REF
                    / "val_persona_labels.npy"
                ),
            ),

        "train_content":
            np.array_equal(
                probe_train_content,
                np.load(
                    FIXED_REF
                    / "train_content_labels.npy"
                ),
            ),

        "val_content":
            np.array_equal(
                probe_val_content,
                np.load(
                    FIXED_REF
                    / "val_content_labels.npy"
                ),
            ),
    }

    if not all(
        checks.values()
    ):

        raise RuntimeError(
            f"Fixed-probe label mismatch: {checks}"
        )

    # ------------------------------------------------------------------
    # Load exact E10 Stage-B architecture implementation
    # ------------------------------------------------------------------

    trainer = load_trainer()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device          :",
        device,
    )

    print(
        "Probe train     : 30000 FIXED"
    )

    print(
        "Probe val       : 10000 FIXED"
    )

    print(
        "Representation  : selected normalized z_c"
    )

    print(
        "Dimension       : 128"
    )

    print(
        "Input transform : IDENTITY"
    )

    print(
        "Backbone train  : FALSE"
    )

    print(
        "Legacy test     : FALSE"
    )

    print("=" * 150)

    statuses = []

    for architecture in ARCHITECTURES:

        train_h = np.load(
            ARCH_PATHS[
                architecture
            ]["train"],
            mmap_mode="r",
        )

        val_h = np.load(
            ARCH_PATHS[
                architecture
            ]["val"],
            mmap_mode="r",
        )

        for seed in SEEDS:

            for variant in VARIANTS:

                run_dir = (
                    STAGE_B_ROOT
                    / architecture
                    / f"S{seed}"
                    / variant
                )

                checkpoint_path = (
                    run_dir
                    / "best_tradeoff_model.pt"
                )

                summary_path = (
                    run_dir
                    / "summary.json"
                )

                if not checkpoint_path.exists():

                    raise FileNotFoundError(
                        checkpoint_path
                    )

                if not summary_path.exists():

                    raise FileNotFoundError(
                        summary_path
                    )

                summary = json.loads(
                    summary_path.read_text()
                )

                if (
                    summary.get(
                        "architecture"
                    )
                    != architecture
                ):

                    raise RuntimeError(
                        "Summary architecture mismatch."
                    )

                if int(
                    summary.get(
                        "seed"
                    )
                ) != seed:

                    raise RuntimeError(
                        "Summary seed mismatch."
                    )

                if (
                    summary.get(
                        "variant"
                    )
                    != variant
                ):

                    raise RuntimeError(
                        "Summary variant mismatch."
                    )

                if (
                    summary.get(
                        "legacy_test_used"
                    )
                    is not False
                ):

                    raise RuntimeError(
                        "Legacy-test provenance violation."
                    )

                checkpoint = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                )

                if (
                    checkpoint.get(
                        "protocol_lock_sha256"
                    )
                    != EXPECTED_LOCK_SHA
                ):

                    raise RuntimeError(
                        "Checkpoint protocol SHA mismatch."
                    )

                if (
                    checkpoint.get(
                        "architecture"
                    )
                    != architecture
                ):

                    raise RuntimeError(
                        "Checkpoint architecture mismatch."
                    )

                if int(
                    checkpoint.get(
                        "seed"
                    )
                ) != seed:

                    raise RuntimeError(
                        "Checkpoint seed mismatch."
                    )

                if (
                    checkpoint.get(
                        "variant"
                    )
                    != variant
                ):

                    raise RuntimeError(
                        "Checkpoint variant mismatch."
                    )

                if (
                    checkpoint.get(
                        "input_transform"
                    )
                    != "identity"
                ):

                    raise RuntimeError(
                        "Input transform is not identity."
                    )

                if (
                    checkpoint.get(
                        "backbone_training"
                    )
                    is not False
                ):

                    raise RuntimeError(
                        "Unexpected backbone training."
                    )

                model = (
                    trainer
                    .FrozenRepresentationStageB(
                        input_dim=768,
                        rep_dim=128,
                        kp=200,
                        kc=50,
                    )
                    .to(device)
                )

                model.load_state_dict(
                    checkpoint[
                        "model_state_dict"
                    ],
                    strict=True,
                )

                model.eval()

                zc_train = extract_zc(
                    model,
                    train_h,
                    train_idx,
                    device,
                )

                zc_val = extract_zc(
                    model,
                    val_h,
                    val_idx,
                    device,
                )

                if tuple(
                    zc_train.shape
                ) != (
                    30000,
                    128,
                ):

                    raise RuntimeError(
                        "Unexpected zc train shape."
                    )

                if tuple(
                    zc_val.shape
                ) != (
                    10000,
                    128,
                ):

                    raise RuntimeError(
                        "Unexpected zc val shape."
                    )

                if not np.isfinite(
                    zc_train
                ).all():

                    raise RuntimeError(
                        "Non-finite train zc."
                    )

                if not np.isfinite(
                    zc_val
                ).all():

                    raise RuntimeError(
                        "Non-finite val zc."
                    )

                train_norm = audit_norms(
                    zc_train
                )

                val_norm = audit_norms(
                    zc_val
                )

                if abs(
                    train_norm[
                        "mean"
                    ]
                    - 1.0
                ) > 1e-5:

                    raise RuntimeError(
                        "Train zc is not normalized."
                    )

                if abs(
                    val_norm[
                        "mean"
                    ]
                    - 1.0
                ) > 1e-5:

                    raise RuntimeError(
                        "Val zc is not normalized."
                    )

                out_dir = (
                    OUT_ROOT
                    / architecture
                    / f"S{seed}"
                    / variant
                )

                out_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                # --------------------------------------------------
                # Canonical E10 names
                # --------------------------------------------------

                np.save(
                    out_dir
                    / "ZC_E10_train.npy",
                    zc_train,
                )

                np.save(
                    out_dir
                    / "ZC_E10_val.npy",
                    zc_val,
                )

                # --------------------------------------------------
                # Fixed labels / indices
                # --------------------------------------------------

                np.save(
                    out_dir
                    / "train_indices.npy",
                    train_idx,
                )

                np.save(
                    out_dir
                    / "val_indices.npy",
                    val_idx,
                )

                np.save(
                    out_dir
                    / "train_persona_labels.npy",
                    probe_train_persona,
                )

                np.save(
                    out_dir
                    / "val_persona_labels.npy",
                    probe_val_persona,
                )

                np.save(
                    out_dir
                    / "train_content_labels.npy",
                    probe_train_content,
                )

                np.save(
                    out_dir
                    / "val_content_labels.npy",
                    probe_val_content,
                )

                manifest = {

                    "experiment":
                        "E10",

                    "stage":
                        "E10_05_FIXED_PROBE_SELECTED_ZC",

                    "version":
                        "V001",

                    "architecture":
                        architecture,

                    "model_seed":
                        seed,

                    "variant":
                        variant,

                    "selected_stage_b_epoch":
                        checkpoint.get(
                            "best_epoch"
                        ),

                    "selected_stage_b_score":
                        checkpoint.get(
                            "best_score"
                        ),

                    "source_checkpoint":
                        str(
                            checkpoint_path
                        ),

                    "source_checkpoint_sha256":
                        sha256_file(
                            checkpoint_path
                        ),

                    "representation":
                        "ZC_E10",

                    "representation_semantics":
                        (
                            "L2-normalized selected Stage-B "
                            "content representation"
                        ),

                    "dimension":
                        128,

                    "input_transform":
                        "identity",

                    "backbone_training":
                        False,

                    "probe_train_n":
                        30000,

                    "probe_val_n":
                        10000,

                    "train_indices_sha256":
                        sha256_file(
                            out_dir
                            / "train_indices.npy"
                        ),

                    "val_indices_sha256":
                        sha256_file(
                            out_dir
                            / "val_indices.npy"
                        ),

                    "zc_train_sha256":
                        sha256_file(
                            out_dir
                            / "ZC_E10_train.npy"
                        ),

                    "zc_val_sha256":
                        sha256_file(
                            out_dir
                            / "ZC_E10_val.npy"
                        ),

                    "train_norm":
                        train_norm,

                    "val_norm":
                        val_norm,

                    "protocol_lock_sha256":
                        EXPECTED_LOCK_SHA,

                    "validation_used_for_new_selection":
                        False,

                    "legacy_test_used":
                        False,
                }

                (
                    out_dir
                    / "manifest.json"
                ).write_text(
                    json.dumps(
                        manifest,
                        indent=2,
                    )
                    + "\n"
                )

                statuses.append({
                    "architecture":
                        architecture,

                    "seed":
                        seed,

                    "variant":
                        variant,

                    "epoch":
                        checkpoint.get(
                            "best_epoch"
                        ),

                    "train_norm":
                        train_norm[
                            "mean"
                        ],

                    "val_norm":
                        val_norm[
                            "mean"
                        ],

                    "status":
                        "PASS",
                })

                print(
                    f"PASS | "
                    f"{architecture:26s} | "
                    f"S{seed} | "
                    f"{variant:10s} | "
                    f"epoch="
                    f"{checkpoint.get('best_epoch')} | "
                    f"Z="
                    f"{tuple(zc_train.shape)}/"
                    f"{tuple(zc_val.shape)} | "
                    f"norm="
                    f"{train_norm['mean']:.6f}/"
                    f"{val_norm['mean']:.6f}",
                    flush=True,
                )

                del model
                del zc_train
                del zc_val

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Final audit
    # ------------------------------------------------------------------

    expected = (
        len(ARCHITECTURES)
        * len(SEEDS)
        * len(VARIANTS)
    )

    okay = (
        len(statuses)
        == expected
        and
        all(
            row["status"]
            == "PASS"
            for row in statuses
        )
    )

    (
        OUT_ROOT
        / "E10_05_status.json"
    ).write_text(
        json.dumps(
            statuses,
            indent=2,
        )
        + "\n"
    )

    print()
    print("=" * 150)
    print(
        "E10_05 FINAL AUDIT"
    )
    print("=" * 150)

    for architecture in ARCHITECTURES:

        for seed in SEEDS:

            subset = [
                row
                for row in statuses
                if (
                    row[
                        "architecture"
                    ]
                    == architecture
                    and
                    row[
                        "seed"
                    ]
                    == seed
                )
            ]

            print(
                f"{architecture:26s} "
                f"S{seed} | "
                f"{'PASS' if len(subset)==6 else 'FAIL'} "
                f"| variants={len(subset)}/6"
            )

    print("=" * 150)

    print(
        "FINAL:",
        (
            "ALL 36 FIXED-PROBE ZC CACHES PASS"
            if okay
            else "FAILED"
        ),
    )

    print(
        "PROBE TRAIN: 30000 FIXED"
    )

    print(
        "PROBE VAL: 10000 FIXED"
    )

    print(
        "REPRESENTATION: NORMALIZED ZC"
    )

    print(
        "DIMENSION: 128"
    )

    print(
        "INPUT TRANSFORM: IDENTITY"
    )

    print(
        "VALIDATION USED FOR NEW SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 150)

    if not okay:
        raise RuntimeError(
            "E10_05 final audit failed."
        )


if __name__ == "__main__":
    main()
