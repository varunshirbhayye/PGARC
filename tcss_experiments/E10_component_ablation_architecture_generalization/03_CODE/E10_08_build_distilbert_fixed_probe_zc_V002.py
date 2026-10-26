#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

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

OLD_ROOT = Path(
    "/data/mtech/Varun/Project2/"
    "final_selected_model_component_ablation_distilbert_k200"
)

OLD_STAGE_B = (
    OLD_ROOT
    / "training"
    / "train_stage_b.py"
)

EXPECTED_STAGE_B_SHA = (
    "10ad8d1b925b6d0f568b9ac0823e95b3"
    "56ce5764609b056d71e40ae39c476436"
)

FIXED_REF = (
    E9
    / "05_CACHE"
    / "E9_22_RAW_GATE_FIXED_PROBE_V001"
    / "DISTILBERT_ENCODER_ONLY"
    / "S42"
)

OUT_ROOT = (
    E10
    / "05_CACHE"
    / "E10_08_DISTILBERT_FIXED_PROBE_ZC_V001"
)

LOCK_PATH = (
    E10
    / "00_PROTOCOL"
    / "E10_08_DISTILBERT_REPROBE_LOCK_V001.json"
)


EXPECTED_TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

EXPECTED_VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


VARIANTS = [
    "full",
    "no_adv",
    "no_orth",
    "no_hsic",
    "no_content",
    "no_zc_norm",
]

SEEDS = [
    42,
    43,
    44,
]


# ======================================================================
# HELPERS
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


def torch_load(path):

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


def load_historical():

    spec = importlib.util.spec_from_file_location(
        "historical_distilbert_stage_b",
        OLD_STAGE_B,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def is_stage_b_checkpoint(
    ckpt,
):

    state = ckpt.get(
        "model_state_dict"
    )

    if not isinstance(
        state,
        dict,
    ):
        return False

    keys = set(
        state.keys()
    )

    has_mlp_adv = any(
        key.startswith(
            "mlp_adversary."
        )
        for key in keys
    )

    has_linear_adv = any(
        key.startswith(
            "linear_adversary."
        )
        for key in keys
    )

    if not (
        has_mlp_adv
        and
        has_linear_adv
    ):
        return False

    # Additional semantic confirmation.
    args = ckpt.get(
        "args",
        {},
    )

    if not isinstance(
        args,
        dict,
    ):

        try:
            args = vars(args)
        except Exception:
            args = {}

    stage_b_fields = {
        "lambda_confusion",
        "adversary_steps",
        "adv_learning_rate",
        "main_learning_rate",
    }

    if not (
        stage_b_fields
        & set(args.keys())
    ):
        return False

    return True


def locate_checkpoint(
    variant,
    seed,
):

    search_roots = [
        Path(
            "/data/mtech/Varun/Project2"
        ),
        ROOT,
    ]

    candidates = []

    rejected_non_stage_b = []

    seen = set()

    for search_root in search_roots:

        if not search_root.exists():
            continue

        for p in search_root.rglob(
            "best_tradeoff_model.pt"
        ):

            rp = str(
                p.resolve()
            )

            if rp in seen:
                continue

            seen.add(rp)

            try:

                ckpt = torch_load(
                    p
                )

            except Exception:
                continue

            args = ckpt.get(
                "args",
                {},
            )

            if not isinstance(
                args,
                dict,
            ):

                try:
                    args = vars(args)
                except Exception:
                    args = {}

            ckpt_variant = (
                ckpt.get("variant")
                or args.get("variant")
            )

            ckpt_seed = (
                ckpt.get("seed")
                or args.get("seed")
            )

            model_name = (
                ckpt.get("model_name")
                or args.get("model_name")
            )

            try:
                ckpt_seed = int(
                    ckpt_seed
                )
            except Exception:
                continue

            if not (
                ckpt_variant == variant
                and
                ckpt_seed == seed
                and
                model_name
                == "distilbert-base-uncased"
            ):
                continue

            if is_stage_b_checkpoint(
                ckpt
            ):

                candidates.append(
                    p
                )

            else:

                rejected_non_stage_b.append(
                    p
                )

    if len(candidates) != 1:

        raise RuntimeError(
            "\nCould not uniquely locate "
            f"historical STAGE-B checkpoint "
            f"for {variant} S{seed}.\n"
            f"Stage-B candidates={candidates}\n"
            f"Rejected Stage-A/non-Stage-B="
            f"{rejected_non_stage_b}"
        )

    selected = candidates[0]

    print(
        f"CHECKPOINT RESOLVED | "
        f"{variant:10s} | "
        f"S{seed} | "
        f"STAGE_B | "
        f"{selected}"
    )

    return selected


def selected_args(checkpoint):

    args = checkpoint.get(
        "args"
    )

    if args is None:

        raise RuntimeError(
            "Historical checkpoint has no args."
        )

    if not isinstance(
        args,
        dict,
    ):

        args = vars(args)

    return args


def norm_audit(x):

    norms = np.linalg.norm(
        x,
        axis=1,
    )

    return {
        "mean":
            float(norms.mean()),

        "std":
            float(norms.std()),

        "min":
            float(norms.min()),

        "max":
            float(norms.max()),
    }


# ======================================================================
# START
# ======================================================================

print("=" * 150)
print(
    "E10_08 — DISTILBERT HISTORICAL ABLATION "
    "FIXED-PROBE RE-EVALUATION CACHE"
)
print("=" * 150)

if not OLD_STAGE_B.exists():

    raise FileNotFoundError(
        OLD_STAGE_B
    )

if (
    sha256_file(
        OLD_STAGE_B
    )
    != EXPECTED_STAGE_B_SHA
):

    raise RuntimeError(
        "Historical Stage-B trainer SHA mismatch."
    )


historical = load_historical()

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
        "Fixed train index SHA mismatch."
    )


if (
    sha256_file(
        val_idx_path
    )
    != EXPECTED_VAL_INDEX_SHA
):

    raise RuntimeError(
        "Fixed val index SHA mismatch."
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
        "Train probe N != 30000."
    )


if tuple(
    val_idx.shape
) != (10000,):

    raise RuntimeError(
        "Val probe N != 10000."
    )


fixed_train_persona = np.load(
    FIXED_REF
    / "train_persona_labels.npy"
)

fixed_val_persona = np.load(
    FIXED_REF
    / "val_persona_labels.npy"
)

fixed_train_content = np.load(
    FIXED_REF
    / "train_content_labels.npy"
)

fixed_val_content = np.load(
    FIXED_REF
    / "val_content_labels.npy"
)


# ======================================================================
# LOCATE + AUDIT ALL 18 HISTORICAL CHECKPOINTS
# ======================================================================

checkpoint_table = []

for variant in VARIANTS:

    for seed in SEEDS:

        path = locate_checkpoint(
            variant,
            seed,
        )

        ckpt = torch_load(
            path
        )

        args = selected_args(
            ckpt
        )

        checkpoint_table.append({

            "variant":
                variant,

            "seed":
                seed,

            "path":
                str(path),

            "sha256":
                sha256_file(path),

            "best_epoch":
                ckpt.get(
                    "best_epoch"
                ),

            "best_score":
                ckpt.get(
                    "best_score"
                ),

            "model_name":
                args.get(
                    "model_name"
                ),

            "k":
                int(
                    args.get(
                        "k",
                        200,
                    )
                ),

            "num_content_classes":
                int(
                    args.get(
                        "num_content_classes",
                        50,
                    )
                ),

            "freeze_layers":
                int(
                    args.get(
                        "freeze_layers",
                        4,
                    )
                ),

            "data_dir":
                str(
                    args.get(
                        "data_dir"
                    )
                ),

            "labels_dir":
                str(
                    args.get(
                        "labels_dir"
                    )
                ),

            "max_length":
                int(
                    args.get(
                        "max_length",
                        128,
                    )
                ),
        })


if len(
    checkpoint_table
) != 18:

    raise RuntimeError(
        "Expected 18 historical checkpoints."
    )


# ======================================================================
# VERIFY ALL CHECKPOINTS USE THE SAME CANONICAL DATA/MODEL CONFIG
# ======================================================================

model_names = {
    x[
        "model_name"
    ]
    for x in checkpoint_table
}

data_dirs = {
    x[
        "data_dir"
    ]
    for x in checkpoint_table
}

labels_dirs = {
    x[
        "labels_dir"
    ]
    for x in checkpoint_table
}

freeze_layers = {
    x[
        "freeze_layers"
    ]
    for x in checkpoint_table
}


if len(model_names) != 1:

    raise RuntimeError(
        f"Multiple model names: {model_names}"
    )

if len(data_dirs) != 1:

    raise RuntimeError(
        f"Multiple data dirs: {data_dirs}"
    )

if len(labels_dirs) != 1:

    raise RuntimeError(
        f"Multiple labels dirs: {labels_dirs}"
    )

if len(freeze_layers) != 1:

    raise RuntimeError(
        f"Multiple freeze-layer settings: "
        f"{freeze_layers}"
    )


model_name = next(
    iter(model_names)
)

data_dir = Path(
    next(
        iter(data_dirs)
    )
)

labels_dir = Path(
    next(
        iter(labels_dirs)
    )
)

freeze_layers_value = next(
    iter(freeze_layers)
)


if model_name != "distilbert-base-uncased":

    raise RuntimeError(
        f"Unexpected model: {model_name}"
    )


# ======================================================================
# BUILD HISTORICAL DATASET IN EXACT ORIGINAL ORDER
# ======================================================================

train_records = (
    historical.load_records(
        historical.find_split_file(
            data_dir,
            "train",
        )
    )
)

val_records = (
    historical.load_records(
        historical.find_split_file(
            data_dir,
            "val",
        )
    )
)

train_content = (
    historical.load_content_labels(
        labels_dir,
        "train",
    )
)

val_content = (
    historical.load_content_labels(
        labels_dir,
        "val",
    )
)

train_dataset = (
    historical.PersonaContentDataset(
        train_records,
        train_content,
    )
)

val_dataset = (
    historical.PersonaContentDataset(
        val_records,
        val_content,
    )
)


if len(
    train_dataset
) != 117676:

    raise RuntimeError(
        f"Historical train N={len(train_dataset)}"
    )


if len(
    val_dataset
) != 14667:

    raise RuntimeError(
        f"Historical val N={len(val_dataset)}"
    )


train_persona_full = np.asarray(
    train_dataset.persona_labels,
    dtype=np.int64,
)

val_persona_full = np.asarray(
    val_dataset.persona_labels,
    dtype=np.int64,
)

train_content_full = np.asarray(
    train_dataset.content_labels,
    dtype=np.int64,
)

val_content_full = np.asarray(
    val_dataset.content_labels,
    dtype=np.int64,
)


alignment = {

    "train_persona":
        np.array_equal(
            train_persona_full[
                train_idx
            ],
            fixed_train_persona,
        ),

    "val_persona":
        np.array_equal(
            val_persona_full[
                val_idx
            ],
            fixed_val_persona,
        ),

    "train_content":
        np.array_equal(
            train_content_full[
                train_idx
            ],
            fixed_train_content,
        ),

    "val_content":
        np.array_equal(
            val_content_full[
                val_idx
            ],
            fixed_val_content,
        ),
}


if not all(
    alignment.values()
):

    raise RuntimeError(
        f"Historical DistilBERT data "
        f"alignment failed: {alignment}"
    )


# ======================================================================
# FREEZE RE-PROBE PROTOCOL BEFORE EXTRACTION
# ======================================================================

LOCK_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

protocol = {

    "experiment":
        "E10",

    "stage":
        "E10_08_DISTILBERT_FIXED_REPROBE",

    "version":
        "V002",

    "purpose":
        (
            "Re-evaluate already-selected historical "
            "DistilBERT six-component ablation checkpoints "
            "under the same fixed external-probe protocol "
            "used for E10 GPT2 and BART."
        ),

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "variants":
        VARIANTS,

    "seeds":
        SEEDS,

    "checkpoint_count":
        18,

    "checkpoint_selection":
        "historical_selected_checkpoint_only",

    "retraining":
        False,

    "new_checkpoint_selection":
        False,

    "post_result_retuning":
        False,

    "probe_train_n":
        30000,

    "probe_val_n":
        10000,

    "train_indices_sha256":
        EXPECTED_TRAIN_INDEX_SHA,

    "val_indices_sha256":
        EXPECTED_VAL_INDEX_SHA,

    "attacker_rng_seed":
        42,

    "attackers": [
        "RIDGE",
        "LOGREG",
        "MLP2",
        "MLP3",
        "KNN5",
    ],

    "representation":
        "historical selected normalized z_c",

    "representation_dim":
        128,

    "model_name":
        model_name,

    "freeze_layers":
        freeze_layers_value,

    "historical_stage_b_trainer":
        str(
            OLD_STAGE_B
        ),

    "historical_stage_b_sha256":
        EXPECTED_STAGE_B_SHA,

    "label_alignment":
        alignment,

    "checkpoints":
        checkpoint_table,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "legacy_test_used":
        False,
}


LOCK_PATH.write_text(
    json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

lock_sha = sha256_file(
    LOCK_PATH
)

(
    LOCK_PATH.parent
    / (
        LOCK_PATH.stem
        + ".sha256"
    )
).write_text(
    f"{lock_sha}  "
    f"{LOCK_PATH.name}\n"
)


# ======================================================================
# TOKENIZER
# ======================================================================

tokenizer = (
    historical.AutoTokenizer
    .from_pretrained(
        model_name
    )
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print(
    "Device               :",
    device,
)

print(
    "Historical checkpoints:",
    18,
)

print(
    "Fixed train          : 30000"
)

print(
    "Fixed val            : 10000"
)

print(
    "New training         : FALSE"
)

print(
    "New model selection  : FALSE"
)

print(
    "Legacy test          : FALSE"
)

print(
    "Re-probe lock SHA    :",
    lock_sha,
)

print("=" * 150)


# ======================================================================
# EXTRACT 18 SELECTED REPRESENTATIONS
# ======================================================================

statuses = []

for row in checkpoint_table:

    variant = row[
        "variant"
    ]

    seed = row[
        "seed"
    ]

    checkpoint_path = Path(
        row[
            "path"
        ]
    )

    out_dir = (
        OUT_ROOT
        / "DISTILBERT_ENCODER_ONLY"
        / f"S{seed}"
        / variant
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        out_dir
        / "manifest.json"
    )

    z_train_path = (
        out_dir
        / "ZC_E10_train.npy"
    )

    z_val_path = (
        out_dir
        / "ZC_E10_val.npy"
    )

    # ----------------------------------------------------------
    # Resume completed valid cache
    # ----------------------------------------------------------

    if (
        manifest_path.exists()
        and
        z_train_path.exists()
        and
        z_val_path.exists()
    ):

        try:

            existing = json.loads(
                manifest_path.read_text()
            )

            zt = np.load(
                z_train_path,
                mmap_mode="r",
            )

            zv = np.load(
                z_val_path,
                mmap_mode="r",
            )

            if (
                existing.get(
                    "source_checkpoint_sha256"
                )
                == row["sha256"]
                and
                tuple(zt.shape)
                == (30000, 128)
                and
                tuple(zv.shape)
                == (10000, 128)
                and
                existing.get(
                    "legacy_test_used"
                )
                is False
            ):

                print(
                    f"REUSE | "
                    f"S{seed} | "
                    f"{variant:10s} | "
                    f"epoch={row['best_epoch']}"
                )

                statuses.append({
                    "seed":
                        seed,

                    "variant":
                        variant,

                    "status":
                        "REUSED",
                })

                continue

        except Exception:
            pass

    # ----------------------------------------------------------
    # Instantiate exact historical Stage-B architecture
    # ----------------------------------------------------------

    checkpoint = torch_load(
        checkpoint_path
    )

    args = selected_args(
        checkpoint
    )

    model = (
        historical
        .ProbeAlignedAdvFTModel(
            model_name=model_name,
            num_persona_classes=200,
            num_content_classes=50,
            freeze_layers=int(
                args.get(
                    "freeze_layers",
                    4,
                )
            ),
            rep_dim=128,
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

    # ----------------------------------------------------------
    # Exact historical extraction helper.
    # This helper returns raw h and normalized z_c.
    # ----------------------------------------------------------

    _, zc_train = (
        historical
        .extract_representations(
            model,
            train_dataset,
            tokenizer,
            train_idx,
            128,
            int(
                args.get(
                    "max_length",
                    128,
                )
            ),
            device,
        )
    )

    _, zc_val = (
        historical
        .extract_representations(
            model,
            val_dataset,
            tokenizer,
            val_idx,
            128,
            int(
                args.get(
                    "max_length",
                    128,
                )
            ),
            device,
        )
    )

    zc_train = np.asarray(
        zc_train,
        dtype=np.float32,
    )

    zc_val = np.asarray(
        zc_val,
        dtype=np.float32,
    )


    if tuple(
        zc_train.shape
    ) != (30000, 128):

        raise RuntimeError(
            f"{variant} S{seed}: "
            f"bad train shape "
            f"{zc_train.shape}"
        )


    if tuple(
        zc_val.shape
    ) != (10000, 128):

        raise RuntimeError(
            f"{variant} S{seed}: "
            f"bad val shape "
            f"{zc_val.shape}"
        )


    if not np.isfinite(
        zc_train
    ).all():

        raise RuntimeError(
            f"{variant} S{seed}: "
            "non-finite train zc"
        )


    if not np.isfinite(
        zc_val
    ).all():

        raise RuntimeError(
            f"{variant} S{seed}: "
            "non-finite val zc"
        )


    train_norm = norm_audit(
        zc_train
    )

    val_norm = norm_audit(
        zc_val
    )


    if abs(
        train_norm[
            "mean"
        ]
        - 1.0
    ) > 1e-5:

        raise RuntimeError(
            f"{variant} S{seed}: "
            f"train zc not normalized: "
            f"{train_norm}"
        )


    if abs(
        val_norm[
            "mean"
        ]
        - 1.0
    ) > 1e-5:

        raise RuntimeError(
            f"{variant} S{seed}: "
            f"val zc not normalized: "
            f"{val_norm}"
        )


    np.save(
        z_train_path,
        zc_train,
    )

    np.save(
        z_val_path,
        zc_val,
    )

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
        fixed_train_persona,
    )

    np.save(
        out_dir
        / "val_persona_labels.npy",
        fixed_val_persona,
    )

    np.save(
        out_dir
        / "train_content_labels.npy",
        fixed_train_content,
    )

    np.save(
        out_dir
        / "val_content_labels.npy",
        fixed_val_content,
    )


    manifest = {

        "experiment":
            "E10",

        "stage":
            "E10_08_DISTILBERT_FIXED_REPROBE",

        "version":
            "V001",

        "architecture":
            "DISTILBERT_ENCODER_ONLY",

        "model_seed":
            seed,

        "variant":
            variant,

        "source_checkpoint":
            str(
                checkpoint_path
            ),

        "source_checkpoint_sha256":
            row[
                "sha256"
            ],

        "historical_best_epoch":
            row[
                "best_epoch"
            ],

        "historical_best_score":
            row[
                "best_score"
            ],

        "representation":
            "ZC_E10",

        "representation_semantics":
            (
                "L2-normalized z_c from the "
                "historically selected DistilBERT "
                "Stage-B ablation checkpoint"
            ),

        "dimension":
            128,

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
                z_train_path
            ),

        "zc_val_sha256":
            sha256_file(
                z_val_path
            ),

        "train_norm":
            train_norm,

        "val_norm":
            val_norm,

        "reprobe_lock_sha256":
            lock_sha,

        "retraining":
            False,

        "new_checkpoint_selection":
            False,

        "architecture_specific_retuning":
            False,

        "seed_specific_retuning":
            False,

        "legacy_test_used":
            False,
    }


    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )


    print(
        f"PASS  | "
        f"S{seed} | "
        f"{variant:10s} | "
        f"epoch={row['best_epoch']} | "
        f"Z="
        f"{tuple(zc_train.shape)}/"
        f"{tuple(zc_val.shape)} | "
        f"norm="
        f"{train_norm['mean']:.6f}/"
        f"{val_norm['mean']:.6f}",
        flush=True,
    )


    statuses.append({

        "seed":
            seed,

        "variant":
            variant,

        "historical_best_epoch":
            row[
                "best_epoch"
            ],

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


    del model
    del checkpoint
    del zc_train
    del zc_val

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================
# FINAL AUDIT
# ======================================================================

(
    OUT_ROOT
    / "E10_08_status.json"
).write_text(
    json.dumps(
        statuses,
        indent=2,
    )
    + "\n"
)


okay = (
    len(statuses)
    == 18
    and
    all(
        x[
            "status"
        ]
        in {
            "PASS",
            "REUSED",
        }
        for x in statuses
    )
)


print()
print("=" * 150)
print(
    "E10_08 FINAL DISTILBERT CACHE AUDIT"
)
print("=" * 150)

for seed in SEEDS:

    subset = [
        x
        for x in statuses
        if x[
            "seed"
        ] == seed
    ]

    print(
        f"DISTILBERT_ENCODER_ONLY "
        f"S{seed} | "
        f"{'PASS' if len(subset)==6 else 'FAIL'} "
        f"| variants={len(subset)}/6"
    )

print("=" * 150)

print(
    "FINAL:",
    (
        "ALL 18 DISTILBERT FIXED-PROBE "
        "ZC CACHES PASS"
        if okay
        else "FAILED"
    ),
)

print(
    "HISTORICAL CHECKPOINTS RETRAINED : FALSE"
)

print(
    "NEW CHECKPOINT SELECTION         : FALSE"
)

print(
    "PROBE TRAIN                      : 30000 FIXED"
)

print(
    "PROBE VAL                        : 10000 FIXED"
)

print(
    "REPRESENTATION                   : NORMALIZED ZC"
)

print(
    "DIMENSION                        : 128"
)

print(
    "ATTACKER RNG FOR NEXT STAGE      : 42 FIXED"
)

print(
    "ARCHITECTURE-SPECIFIC RETUNING   : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING           : FALSE"
)

print(
    "LEGACY TEST USED                 : FALSE"
)

print()
print(
    "REPROBE LOCK:"
)

print(
    LOCK_PATH
)

print()
print(
    "REPROBE LOCK SHA256:"
)

print(
    lock_sha
)

print("=" * 150)

if not okay:
    raise RuntimeError(
        "E10_08 final audit failed."
    )
