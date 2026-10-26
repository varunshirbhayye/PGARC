#!/usr/bin/env python3

import os

os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG",
    ":4096:8",
)

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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

LOCK_PATH = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

LABEL_ROOT = (
    E9
    / "05_CACHE"
    / "E9_03_LOCKED_LABELS_V001"
)


# =====================================================================
# FROZEN STAGE1 CONFIG
# =====================================================================

INPUT_DIM = 768
PERSONA_DIM = 128
NUM_PERSONAS = 200

EPOCHS = 4

BATCH_SIZE = 64
VAL_BATCH_SIZE = 2048

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01

GRAD_CLIP = 1.0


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


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PersonaClassifier(
    nn.Module
):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                PERSONA_DIM,
                256,
            ),

            nn.GELU(),

            nn.Dropout(
                0.1
            ),

            nn.Linear(
                256,
                NUM_PERSONAS,
            ),
        )

    def forward(self, z):

        return self.net(
            z
        )


def retract_rows(weight):

    with torch.no_grad():

        q, _ = torch.linalg.qr(
            weight.T,
            mode="reduced",
        )

        weight.copy_(
            q.T
        )


def orthogonality_stats(weight):

    with torch.no_grad():

        identity = torch.eye(
            weight.shape[0],
            device=weight.device,
            dtype=weight.dtype,
        )

        delta = (
            weight
            @ weight.T
            -
            identity
        )

        fro = float(
            torch.linalg.norm(
                delta,
                ord="fro",
            ).item()
        )

        max_abs = float(
            delta.abs()
            .max()
            .item()
        )

    return (
        fro,
        max_abs,
    )


def evaluate(
    H,
    y,
    scale,
    wp,
    classifier,
    device,
):

    wp.eval()
    classifier.eval()

    correct = 0
    total = 0
    loss_sum = 0.0


    with torch.inference_mode():

        for start in range(
            0,
            len(y),
            VAL_BATCH_SIZE,
        ):

            end = min(
                start + VAL_BATCH_SIZE,
                len(y),
            )


            h_np = np.asarray(
                H[start:end],
                dtype=np.float32,
            )


            h = torch.from_numpy(
                h_np
            ).to(
                device
            )


            h = (
                h
                /
                scale
            )


            target = torch.from_numpy(
                np.asarray(
                    y[start:end],
                    dtype=np.int64,
                )
            ).to(
                device
            )


            z_p = wp(
                h
            )


            logits = classifier(
                z_p
            )


            loss = F.cross_entropy(
                logits,
                target,
                reduction="sum",
            )


            prediction = logits.argmax(
                dim=1
            )


            correct += int(
                (
                    prediction
                    ==
                    target
                )
                .sum()
                .item()
            )


            total += int(
                target.numel()
            )


            loss_sum += float(
                loss.item()
            )


    return {
        "loss":
            loss_sum / total,

        "accuracy":
            correct / total,
    }


# =====================================================================
# ARGS
# =====================================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--condition",
    required=True,
    choices=[
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],
)

parser.add_argument(
    "--seed",
    type=int,
    required=True,
    choices=[
        42,
        43,
        44,
    ],
)

args = parser.parse_args()


# =====================================================================
# LOAD + VERIFY LOCK
# =====================================================================

if not LOCK_PATH.exists():

    raise FileNotFoundError(
        LOCK_PATH
    )


lock = json.loads(
    LOCK_PATH.read_text(
        encoding="utf-8"
    )
)


if (
    lock.get("status")
    !=
    "LOCKED_FOR_TRAINING"
):

    raise RuntimeError(
        "Pretraining protocol is not locked."
    )


if args.condition not in (
    lock[
        "primary_conditions"
    ]
):

    raise RuntimeError(
        "Condition not present in locked protocol."
    )


info = (
    lock[
        "representation_summary"
    ][
        args.condition
    ]
)


train_path = Path(
    info[
        "train_path"
    ]
)

val_path = Path(
    info[
        "val_path"
    ]
)


if not train_path.exists():

    raise FileNotFoundError(
        train_path
    )


if not val_path.exists():

    raise FileNotFoundError(
        val_path
    )


if (
    sha256(train_path)
    !=
    info["train"]["sha256"]
):

    raise RuntimeError(
        "Train representation hash mismatch."
    )


if (
    sha256(val_path)
    !=
    info["val"]["sha256"]
):

    raise RuntimeError(
        "Validation representation hash mismatch."
    )


scale = float(
    info[
        "frozen_train_rms"
    ]
)


# =====================================================================
# DATA
# =====================================================================

H_train = np.load(
    train_path,
    mmap_mode="r",
)

H_val = np.load(
    val_path,
    mmap_mode="r",
)


y_train_path = (
    LABEL_ROOT
    / "persona_labels_train.npy"
)

y_val_path = (
    LABEL_ROOT
    / "persona_labels_val.npy"
)


if not y_train_path.exists():
    raise FileNotFoundError(
        y_train_path
    )

if not y_val_path.exists():
    raise FileNotFoundError(
        y_val_path
    )


y_train = np.load(
    y_train_path
)

y_val = np.load(
    y_val_path
)


if H_train.shape != (
    117676,
    768,
):

    raise RuntimeError(
        f"Train representation shape mismatch: "
        f"{H_train.shape}"
    )


if H_val.shape != (
    14667,
    768,
):

    raise RuntimeError(
        f"Val representation shape mismatch: "
        f"{H_val.shape}"
    )


if y_train.shape != (
    117676,
):

    raise RuntimeError(
        f"Train persona shape mismatch: "
        f"{y_train.shape}"
    )


if y_val.shape != (
    14667,
):

    raise RuntimeError(
        f"Val persona shape mismatch: "
        f"{y_val.shape}"
    )


# =====================================================================
# OUTPUT SAFETY
# =====================================================================

run_dir = (
    E9
    / "04_RUNS"
    / "E9_04_STAGE1_V004"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        f"Run already exists; refusing overwrite: "
        f"{run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


# =====================================================================
# MODEL
# =====================================================================

seed_everything(
    args.seed
)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else
    "cpu"
)


wp = nn.Linear(
    INPUT_DIM,
    PERSONA_DIM,
    bias=False,
).to(
    device
)


persona_classifier = (
    PersonaClassifier()
    .to(
        device
    )
)


with torch.no_grad():

    nn.init.orthogonal_(
        wp.weight
    )


retract_rows(
    wp.weight
)


parameters = (
    list(
        wp.parameters()
    )
    +
    list(
        persona_classifier.parameters()
    )
)


optimizer = torch.optim.AdamW(
    parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


shuffle_rng = (
    np.random.default_rng(
        args.seed
    )
)


history = []


print("=" * 110)
print("E9 STAGE1 V004")
print("=" * 110)

print(
    "Condition:",
    args.condition
)

print(
    "Seed     :",
    args.seed
)

print(
    "Train    :",
    train_path
)

print(
    "Val      :",
    val_path
)

print(
    "Scale    :",
    scale
)

print(
    "Device   :",
    device
)

print(
    "Epoch selection: FIXED EPOCH 4"
)

print(
    "Legacy test used: FALSE"
)

print("=" * 110)


# =====================================================================
# TRAIN
# =====================================================================

for epoch in range(
    1,
    EPOCHS + 1,
):

    wp.train()
    persona_classifier.train()


    permutation = (
        shuffle_rng.permutation(
            len(y_train)
        )
    )


    permutation_sha = hashlib.sha256(
        np.ascontiguousarray(
            permutation.astype(
                np.int64
            )
        ).tobytes()
    ).hexdigest()


    train_correct = 0
    train_total = 0
    train_loss_sum = 0.0


    for start in range(
        0,
        len(permutation),
        BATCH_SIZE,
    ):

        idx = permutation[
            start:
            start + BATCH_SIZE
        ]


        h_np = np.asarray(
            H_train[idx],
            dtype=np.float32,
        )


        h = torch.from_numpy(
            h_np
        ).to(
            device
        )


        h = (
            h
            /
            scale
        )


        target = torch.from_numpy(
            np.asarray(
                y_train[idx],
                dtype=np.int64,
            )
        ).to(
            device
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        z_p = wp(
            h
        )


        logits = (
            persona_classifier(
                z_p
            )
        )


        loss = F.cross_entropy(
            logits,
            target,
        )


        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                "Non-finite Stage1 loss."
            )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            parameters,
            GRAD_CLIP,
        )


        optimizer.step()


        retract_rows(
            wp.weight
        )


        prediction = logits.argmax(
            dim=1
        )


        batch_n = int(
            target.numel()
        )


        train_correct += int(
            (
                prediction
                ==
                target
            )
            .sum()
            .item()
        )


        train_total += batch_n


        train_loss_sum += (
            float(
                loss.item()
            )
            *
            batch_n
        )


    val_metrics = evaluate(
        H_val,
        y_val,
        scale,
        wp,
        persona_classifier,
        device,
    )


    ortho_fro, ortho_max = (
        orthogonality_stats(
            wp.weight
        )
    )


    row = {
        "epoch":
            epoch,

        "train_loss":
            train_loss_sum
            /
            train_total,

        "train_accuracy":
            train_correct
            /
            train_total,

        "val_loss":
            val_metrics[
                "loss"
            ],

        "val_accuracy":
            val_metrics[
                "accuracy"
            ],

        "wp_orthogonality_fro":
            ortho_fro,

        "wp_orthogonality_max_abs":
            ortho_max,

        "train_permutation_sha256":
            permutation_sha,
    }


    history.append(
        row
    )


    checkpoint = {
        "experiment":
            "E9",

        "stage":
            "stage1",

        "execution_version":
            "V004",

        "condition":
            args.condition,

        "seed":
            args.seed,

        "epoch":
            epoch,

        "input_scale":
            scale,

        "wp_state_dict":
            wp.state_dict(),

        "persona_classifier_state_dict":
            persona_classifier.state_dict(),

        "history":
            history,

        "config": {
            "input_dim":
                INPUT_DIM,

            "persona_dim":
                PERSONA_DIM,

            "num_personas":
                NUM_PERSONAS,

            "epochs":
                EPOCHS,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "gradient_clip":
                GRAD_CLIP,

            "epoch_selection":
                "FIXED_EPOCH_4",
        },
    }


    checkpoint_path = (
        run_dir
        /
        f"epoch_{epoch:02d}_model.pt"
    )


    torch.save(
        checkpoint,
        checkpoint_path,
    )


    print(
        f"Epoch {epoch:02d} | "
        f"TrainLoss="
        f"{row['train_loss']:.6f} | "
        f"TrainAcc="
        f"{100*row['train_accuracy']:.4f}% | "
        f"ValLoss="
        f"{row['val_loss']:.6f} | "
        f"ValAcc="
        f"{100*row['val_accuracy']:.4f}% | "
        f"OrthoFro="
        f"{ortho_fro:.3e}"
    )


# =====================================================================
# SAVE HISTORY
# =====================================================================

history_path = (
    run_dir
    / "history.csv"
)


with history_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            history[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        history
    )


# =====================================================================
# FIXED EPOCH-4 SELECTION
# =====================================================================

selected_source = (
    run_dir
    / "epoch_04_model.pt"
)

selected_checkpoint = (
    run_dir
    / "selected_stage1_epoch04.pt"
)


if selected_checkpoint.exists():

    raise FileExistsError(
        selected_checkpoint
    )


selected_checkpoint.write_bytes(
    selected_source.read_bytes()
)


# =====================================================================
# MANIFEST
# =====================================================================

manifest = {
    "status":
        "PASS",

    "experiment":
        "E9",

    "stage":
        "Stage1",

    "execution_version":
        "V004",

    "condition":
        args.condition,

    "seed":
        args.seed,

    "selected_epoch":
        4,

    "selection_rule":
        "FIXED_BEFORE_TRAINING",

    "validation_used_for_epoch_selection":
        False,

    "input_scale":
        scale,

    "train_representation":
        str(
            train_path
        ),

    "train_representation_sha256":
        sha256(
            train_path
        ),

    "val_representation":
        str(
            val_path
        ),

    "val_representation_sha256":
        sha256(
            val_path
        ),

    "selected_checkpoint":
        str(
            selected_checkpoint
        ),

    "selected_checkpoint_sha256":
        sha256(
            selected_checkpoint
        ),

    "epoch4_train_accuracy":
        history[-1][
            "train_accuracy"
        ],

    "epoch4_val_accuracy":
        history[-1][
            "val_accuracy"
        ],

    "epoch4_val_loss":
        history[-1][
            "val_loss"
        ],

    "epoch4_wp_orthogonality_fro":
        history[-1][
            "wp_orthogonality_fro"
        ],

    "epoch4_wp_orthogonality_max_abs":
        history[-1][
            "wp_orthogonality_max_abs"
        ],

    "legacy_test_used":
        False,

    "prior_E1_E8_modified":
        False,
}


manifest_path = (
    run_dir
    / "run_manifest.json"
)


manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


# =====================================================================
# READ-ONLY FINALIZATION
# =====================================================================

for p in run_dir.iterdir():

    if p.is_file():

        os.chmod(
            p,
            0o444
        )


print()
print("=" * 110)
print("STAGE1 V004 COMPLETE")
print("=" * 110)

print(
    "Condition:",
    args.condition
)

print(
    "Seed:",
    args.seed
)

print(
    "Selected epoch: 4"
)

print(
    "Val accuracy:",
    history[-1][
        "val_accuracy"
    ]
)

print(
    "WP orthogonality Fro:",
    history[-1][
        "wp_orthogonality_fro"
    ]
)

print(
    "Checkpoint SHA256:",
    manifest[
        "selected_checkpoint_sha256"
    ]
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 110)
