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

LOCK_PATH = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

LOCK_SHA_PATH = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.sha256"
)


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

    if torch.cuda.is_available():

        torch.backends.cuda.matmul.allow_tf32 = False


class PersonaClassifier(nn.Module):

    def __init__(
        self,
        persona_dim,
        num_personas,
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                persona_dim,
                256,
            ),

            nn.GELU(),

            nn.Dropout(
                0.1
            ),

            nn.Linear(
                256,
                num_personas,
            ),
        )


    def forward(
        self,
        z,
    ):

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

        eye = torch.eye(
            weight.shape[0],
            dtype=weight.dtype,
            device=weight.device,
        )

        error = (
            weight
            @ weight.T
            -
            eye
        )

        fro = float(
            torch.linalg.norm(
                error,
                ord="fro",
            ).item()
        )

        max_abs = float(
            error.abs()
            .max()
            .item()
        )

    return fro, max_abs


def evaluate(
    H,
    y,
    scale,
    wp,
    classifier,
    device,
    batch_size,
):

    wp.eval()
    classifier.eval()

    loss_sum = 0.0
    correct = 0
    total = 0


    with torch.inference_mode():

        for start in range(
            0,
            len(y),
            batch_size,
        ):

            end = min(
                start + batch_size,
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


            loss_sum += float(
                loss.item()
            )

            correct += int(
                (
                    prediction
                    ==
                    target
                ).sum().item()
            )

            total += int(
                target.numel()
            )


    return {

        "loss":
            loss_sum / total,

        "accuracy":
            correct / total,
    }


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
    required=True,
    type=int,
    choices=[
        42,
        43,
        44,
    ],
)

args = parser.parse_args()


# ================================================================
# VERIFY LOCK
# ================================================================

if not LOCK_PATH.exists():
    raise FileNotFoundError(
        LOCK_PATH
    )

if not LOCK_SHA_PATH.exists():
    raise FileNotFoundError(
        LOCK_SHA_PATH
    )


lock = json.loads(
    LOCK_PATH.read_text(
        encoding="utf-8"
    )
)


if lock["status"] != "LOCKED_FOR_TRAINING":

    raise RuntimeError(
        "Protocol is not LOCKED_FOR_TRAINING."
    )


if lock["legacy_test_used"] is not False:

    raise RuntimeError(
        "Protocol unexpectedly indicates test use."
    )


if args.condition not in lock["primary_conditions"]:

    raise RuntimeError(
        f"Condition not locked: {args.condition}"
    )


# ================================================================
# CONFIG FROM LOCK
# ================================================================

cfg = lock["stage1_protocol"]

INPUT_DIM = int(
    cfg["input_dim"]
)

PERSONA_DIM = int(
    cfg["persona_dim"]
)

NUM_PERSONAS = int(
    cfg["persona_classes"]
)

EPOCHS = int(
    cfg["epochs"]
)

SELECTED_EPOCH = int(
    cfg["selected_epoch"]
)

BATCH_SIZE = int(
    cfg["batch_size"]
)

LEARNING_RATE = float(
    cfg["learning_rate"]
)

WEIGHT_DECAY = float(
    cfg["weight_decay"]
)

GRAD_CLIP = float(
    cfg["gradient_clip"]
)

VAL_BATCH_SIZE = 2048


if SELECTED_EPOCH != EPOCHS:

    raise RuntimeError(
        "Expected fixed final epoch selection."
    )


# ================================================================
# REPRESENTATION INPUTS
# ================================================================

rep = (
    lock[
        "representation_summary"
    ][
        args.condition
    ]
)


train_path = Path(
    rep["train_path"]
)

val_path = Path(
    rep["val_path"]
)


if not train_path.exists():
    raise FileNotFoundError(
        train_path
    )

if not val_path.exists():
    raise FileNotFoundError(
        val_path
    )


if sha256(train_path) != rep["train"]["sha256"]:

    raise RuntimeError(
        "Train representation SHA256 mismatch."
    )


if sha256(val_path) != rep["val"]["sha256"]:

    raise RuntimeError(
        "Val representation SHA256 mismatch."
    )


scale = float(
    rep[
        "frozen_train_rms"
    ]
)


H_train = np.load(
    train_path,
    mmap_mode="r",
)

H_val = np.load(
    val_path,
    mmap_mode="r",
)


if H_train.shape != (
    117676,
    INPUT_DIM,
):

    raise RuntimeError(
        f"Unexpected train shape: {H_train.shape}"
    )


if H_val.shape != (
    14667,
    INPUT_DIM,
):

    raise RuntimeError(
        f"Unexpected val shape: {H_val.shape}"
    )


# ================================================================
# PERSONA LABELS
# ================================================================

label_root = Path(
    lock[
        "labels"
    ][
        "locked_labels_dir"
    ]
)


train_label_path = (
    label_root
    / "persona_labels_train.npy"
)

val_label_path = (
    label_root
    / "persona_labels_val.npy"
)


if not train_label_path.exists():
    raise FileNotFoundError(
        train_label_path
    )

if not val_label_path.exists():
    raise FileNotFoundError(
        val_label_path
    )


y_train = np.load(
    train_label_path
)

y_val = np.load(
    val_label_path
)


if y_train.shape != (117676,):

    raise RuntimeError(
        f"Bad train-label shape: {y_train.shape}"
    )


if y_val.shape != (14667,):

    raise RuntimeError(
        f"Bad val-label shape: {y_val.shape}"
    )


# ================================================================
# OUTPUT
# ================================================================

run_dir = (
    E9
    / "04_RUNS"
    / "E9_04_STAGE1_V005"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        f"Run directory already exists: {run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


# ================================================================
# MODEL
# ================================================================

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


classifier = PersonaClassifier(
    PERSONA_DIM,
    NUM_PERSONAS,
).to(
    device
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
        classifier.parameters()
    )
)


optimizer = torch.optim.AdamW(
    parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


shuffle_rng = np.random.default_rng(
    args.seed
)


history = []


print("=" * 100)
print("E9 STAGE1 V005")
print("=" * 100)

print("Condition :", args.condition)
print("Seed      :", args.seed)
print("Device    :", device)
print("Scale     :", scale)
print("Train rep :", train_path)
print("Val rep   :", val_path)
print("Epochs    :", EPOCHS)
print("Selection : FIXED EPOCH", SELECTED_EPOCH)
print("Test used : FALSE")

print("=" * 100)


# ================================================================
# TRAIN
# ================================================================

for epoch in range(
    1,
    EPOCHS + 1,
):

    wp.train()
    classifier.train()


    permutation = shuffle_rng.permutation(
        len(y_train)
    )


    permutation_sha = hashlib.sha256(
        np.ascontiguousarray(
            permutation.astype(
                np.int64
            )
        ).tobytes()
    ).hexdigest()


    epoch_loss_sum = 0.0
    epoch_correct = 0
    epoch_total = 0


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


        logits = classifier(
            z_p
        )


        loss = F.cross_entropy(
            logits,
            target,
        )


        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}."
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


        n = int(
            target.numel()
        )


        epoch_loss_sum += (
            float(
                loss.item()
            )
            *
            n
        )


        epoch_correct += int(
            (
                prediction
                ==
                target
            ).sum().item()
        )


        epoch_total += n


    validation = evaluate(
        H_val,
        y_val,
        scale,
        wp,
        classifier,
        device,
        VAL_BATCH_SIZE,
    )


    ortho_fro, ortho_max = (
        orthogonality_stats(
            wp.weight
        )
    )


    row = {

        "epoch":
            int(epoch),

        "train_loss":
            epoch_loss_sum
            /
            epoch_total,

        "train_accuracy":
            epoch_correct
            /
            epoch_total,

        "val_loss":
            validation[
                "loss"
            ],

        "val_accuracy":
            validation[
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
            "Stage1",

        "execution_version":
            "V005",

        "condition":
            args.condition,

        "seed":
            int(
                args.seed
            ),

        "epoch":
            int(
                epoch
            ),

        "input_scale":
            scale,

        "wp_state_dict":
            wp.state_dict(),

        "persona_classifier_state_dict":
            classifier.state_dict(),

        "history":
            history,

        "config":
            cfg,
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
        f"TrainLoss={row['train_loss']:.6f} | "
        f"TrainAcc={100.0 * row['train_accuracy']:.4f}% | "
        f"ValLoss={row['val_loss']:.6f} | "
        f"ValAcc={100.0 * row['val_accuracy']:.4f}% | "
        f"OrthoFro={row['wp_orthogonality_fro']:.3e}"
    )


# ================================================================
# HISTORY
# ================================================================

history_path = (
    run_dir
    / "history.csv"
)


with history_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=list(
            history[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        history
    )


# ================================================================
# FIXED EPOCH-4 SELECTION
# ================================================================

source_checkpoint = (
    run_dir
    /
    f"epoch_{SELECTED_EPOCH:02d}_model.pt"
)


selected_checkpoint = (
    run_dir
    / "selected_stage1_epoch04.pt"
)


if selected_checkpoint.exists():

    raise FileExistsError(
        selected_checkpoint
    )


shutil.copyfile(
    source_checkpoint,
    selected_checkpoint,
)


# ================================================================
# MANIFEST
# ================================================================

manifest = {

    "status":
        "PASS",

    "experiment":
        "E9",

    "stage":
        "Stage1",

    "execution_version":
        "V005",

    "condition":
        args.condition,

    "seed":
        int(
            args.seed
        ),

    "selected_epoch":
        SELECTED_EPOCH,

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

    "protocol_lock":
        str(
            LOCK_PATH
        ),

    "protocol_lock_sha256":
        sha256(
            LOCK_PATH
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
        float(
            history[-1][
                "train_accuracy"
            ]
        ),

    "epoch4_val_accuracy":
        float(
            history[-1][
                "val_accuracy"
            ]
        ),

    "epoch4_val_loss":
        float(
            history[-1][
                "val_loss"
            ]
        ),

    "epoch4_wp_orthogonality_fro":
        float(
            history[-1][
                "wp_orthogonality_fro"
            ]
        ),

    "epoch4_wp_orthogonality_max_abs":
        float(
            history[-1][
                "wp_orthogonality_max_abs"
            ]
        ),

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


# ================================================================
# FREEZE RUN
# ================================================================

for path in run_dir.iterdir():

    if path.is_file():

        os.chmod(
            path,
            0o444,
        )


print()
print("=" * 100)
print("E9 STAGE1 V005 COMPLETE")
print("=" * 100)

print(
    "Condition:",
    args.condition
)

print(
    "Seed:",
    args.seed
)

print(
    "Epoch-4 val accuracy:",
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
    "Selected checkpoint SHA256:",
    manifest[
        "selected_checkpoint_sha256"
    ]
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 100)
