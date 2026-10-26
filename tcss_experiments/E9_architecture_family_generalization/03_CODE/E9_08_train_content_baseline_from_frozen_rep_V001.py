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


# ================================================================
# PATHS
# ================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

STAGE2_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
)

STAGE2_LOCK_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.sha256"
)

PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)


# ================================================================
# HELPERS
# ================================================================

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
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False


def verify_sha_file(
    data_path,
    sha_path,
):

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    if not sha_path.exists():
        raise FileNotFoundError(sha_path)

    line = sha_path.read_text(
        encoding="utf-8"
    ).strip()

    expected = line.split()[0]

    actual = sha256(
        data_path
    )

    if expected != actual:
        raise RuntimeError(
            f"SHA256 verification failed:\n"
            f"{data_path}\n"
            f"expected={expected}\n"
            f"actual={actual}"
        )

    return actual


# ================================================================
# MODEL
# ================================================================

class ContentExtractor(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        content_dim,
        dropout,
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim,
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                content_dim,
            ),
        )


    def forward(
        self,
        h,
    ):

        return self.net(
            h
        )


class ContentClassifier(nn.Module):

    def __init__(
        self,
        content_dim,
        num_classes,
    ):

        super().__init__()

        self.linear = nn.Linear(
            content_dim,
            num_classes,
        )


    def forward(
        self,
        z_normalized,
    ):

        return self.linear(
            z_normalized
        )


def zc_norm_loss(
    z,
    target,
):

    norms = torch.linalg.vector_norm(
        z,
        ord=2,
        dim=1,
    )

    return torch.mean(
        (
            norms
            -
            target
        ) ** 2
    )


def evaluate(
    H,
    labels,
    scale,
    extractor,
    classifier,
    device,
    batch_size,
    lambda_norm,
    norm_target,
):

    extractor.eval()
    classifier.eval()

    total = 0

    content_loss_sum = 0.0
    norm_loss_sum = 0.0
    total_loss_sum = 0.0

    correct = 0
    norm_sum = 0.0


    with torch.inference_mode():

        for start in range(
            0,
            len(labels),
            batch_size,
        ):

            end = min(
                start + batch_size,
                len(labels),
            )


            # copy=True prevents the read-only memmap warning.
            h_np = np.array(
                H[start:end],
                dtype=np.float32,
                copy=True,
            )

            y_np = np.array(
                labels[start:end],
                dtype=np.int64,
                copy=True,
            )


            h = torch.from_numpy(
                h_np
            ).to(
                device,
                non_blocking=True,
            )

            target = torch.from_numpy(
                y_np
            ).to(
                device,
                non_blocking=True,
            )


            h = h / scale


            z_c = extractor(
                h
            )


            z_c_normalized = F.normalize(
                z_c,
                p=2,
                dim=1,
                eps=1e-12,
            )


            logits = classifier(
                z_c_normalized
            )


            content_ce = F.cross_entropy(
                logits,
                target,
            )


            norm_loss = zc_norm_loss(
                z_c,
                norm_target,
            )


            loss = (
                content_ce
                +
                lambda_norm
                *
                norm_loss
            )


            n = int(
                target.numel()
            )


            content_loss_sum += (
                float(
                    content_ce.item()
                )
                *
                n
            )


            norm_loss_sum += (
                float(
                    norm_loss.item()
                )
                *
                n
            )


            total_loss_sum += (
                float(
                    loss.item()
                )
                *
                n
            )


            correct += int(
                (
                    logits.argmax(dim=1)
                    ==
                    target
                )
                .sum()
                .item()
            )


            norm_sum += float(
                torch.linalg.vector_norm(
                    z_c,
                    ord=2,
                    dim=1,
                )
                .sum()
                .item()
            )


            total += n


    return {

        "content_ce":
            content_loss_sum
            /
            total,

        "norm_loss":
            norm_loss_sum
            /
            total,

        "total_loss":
            total_loss_sum
            /
            total,

        "content_accuracy":
            correct
            /
            total,

        "zc_norm_mean":
            norm_sum
            /
            total,
    }


# ================================================================
# ARGUMENTS
# ================================================================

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
# LOCK VERIFICATION
# ================================================================

stage2_lock_sha = verify_sha_file(
    STAGE2_LOCK,
    STAGE2_LOCK_SHA,
)


stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


pretrain = json.loads(
    PRETRAIN_LOCK.read_text(
        encoding="utf-8"
    )
)


if (
    stage2["status"]
    !=
    "STAGE2_PROTOCOL_FROZEN"
):
    raise RuntimeError(
        "Stage2 protocol is not frozen."
    )


if stage2["legacy_test_used"] is not False:
    raise RuntimeError(
        "Stage2 protocol indicates test use."
    )


if args.condition not in stage2["conditions"]:
    raise RuntimeError(
        f"Condition not permitted: {args.condition}"
    )


if args.seed not in stage2["seeds"]:
    raise RuntimeError(
        f"Seed not permitted: {args.seed}"
    )


# ================================================================
# CONFIG — READ FROM FROZEN LOCK
# ================================================================

cfg = stage2[
    "content_baseline"
]


INPUT_DIM = 768
HIDDEN_DIM = 256
CONTENT_DIM = 128
NUM_CONTENT_CLASSES = 50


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

LAMBDA_NORM = float(
    cfg["lambda_zc_norm"]
)

NORM_TARGET = float(
    cfg["zc_norm_target"]
)

DROPOUT = 0.10

VAL_BATCH_SIZE = 2048


if EPOCHS != 5:
    raise RuntimeError(
        f"Expected frozen 5 epochs, got {EPOCHS}"
    )


if SELECTED_EPOCH != 5:
    raise RuntimeError(
        f"Expected fixed epoch 5, got {SELECTED_EPOCH}"
    )


# ================================================================
# INPUT REPRESENTATION
# ================================================================

rep = (
    pretrain[
        "representation_summary"
    ][
        args.condition
    ]
)


train_rep_path = Path(
    rep["train_path"]
)

val_rep_path = Path(
    rep["val_path"]
)


if not train_rep_path.exists():
    raise FileNotFoundError(
        train_rep_path
    )


if not val_rep_path.exists():
    raise FileNotFoundError(
        val_rep_path
    )


if (
    sha256(train_rep_path)
    !=
    rep["train"]["sha256"]
):
    raise RuntimeError(
        "Train representation SHA mismatch."
    )


if (
    sha256(val_rep_path)
    !=
    rep["val"]["sha256"]
):
    raise RuntimeError(
        "Validation representation SHA mismatch."
    )


scale = float(
    rep[
        "frozen_train_rms"
    ]
)


H_train = np.load(
    train_rep_path,
    mmap_mode="r",
)

H_val = np.load(
    val_rep_path,
    mmap_mode="r",
)


if H_train.shape != (
    117676,
    768,
):
    raise RuntimeError(
        f"Unexpected H_train shape: {H_train.shape}"
    )


if H_val.shape != (
    14667,
    768,
):
    raise RuntimeError(
        f"Unexpected H_val shape: {H_val.shape}"
    )


# ================================================================
# CONTENT LABELS
# ================================================================

label_root = Path(
    pretrain[
        "labels"
    ][
        "locked_labels_dir"
    ]
)


train_labels_path = (
    label_root
    / "content_labels_train.npy"
)

val_labels_path = (
    label_root
    / "content_labels_val.npy"
)


if not train_labels_path.exists():
    raise FileNotFoundError(
        train_labels_path
    )


if not val_labels_path.exists():
    raise FileNotFoundError(
        val_labels_path
    )


y_train = np.load(
    train_labels_path,
    mmap_mode="r",
)

y_val = np.load(
    val_labels_path,
    mmap_mode="r",
)


if y_train.shape != (
    117676,
):
    raise RuntimeError(
        f"Unexpected y_train shape: {y_train.shape}"
    )


if y_val.shape != (
    14667,
):
    raise RuntimeError(
        f"Unexpected y_val shape: {y_val.shape}"
    )


if (
    int(y_train.min()) < 0
    or
    int(y_train.max()) > 49
):
    raise RuntimeError(
        "Invalid training content-label range."
    )


if (
    int(y_val.min()) < 0
    or
    int(y_val.max()) > 49
):
    raise RuntimeError(
        "Invalid validation content-label range."
    )


# ================================================================
# OUTPUT SAFETY
# ================================================================

run_dir = (
    E9
    / "04_RUNS"
    / "E9_08_CONTENT_BASELINE_V001"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        f"Run directory already exists; refusing overwrite:\n"
        f"{run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


# ================================================================
# REPRODUCIBILITY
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


# ================================================================
# MODEL
# ================================================================

extractor = ContentExtractor(
    input_dim=INPUT_DIM,
    hidden_dim=HIDDEN_DIM,
    content_dim=CONTENT_DIM,
    dropout=DROPOUT,
).to(
    device
)


classifier = ContentClassifier(
    content_dim=CONTENT_DIM,
    num_classes=NUM_CONTENT_CLASSES,
).to(
    device
)


params = (
    list(
        extractor.parameters()
    )
    +
    list(
        classifier.parameters()
    )
)


optimizer = torch.optim.AdamW(
    params,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


rng = np.random.default_rng(
    args.seed
)


history = []


print("=" * 105)
print("E9 CONTENT BASELINE V001")
print("=" * 105)

print(
    "Condition     :",
    args.condition
)

print(
    "Seed          :",
    args.seed
)

print(
    "Device        :",
    device
)

print(
    "Input scale   :",
    scale
)

print(
    "Epochs        :",
    EPOCHS
)

print(
    "Selected epoch:",
    SELECTED_EPOCH,
    "(FIXED)"
)

print(
    "LR            :",
    LEARNING_RATE
)

print(
    "lambda_norm   :",
    LAMBDA_NORM
)

print(
    "norm target   :",
    NORM_TARGET
)

print(
    "Test used     : FALSE"
)

print("=" * 105)


# ================================================================
# TRAINING
# ================================================================

for epoch in range(
    1,
    EPOCHS + 1,
):

    extractor.train()
    classifier.train()


    permutation = rng.permutation(
        len(y_train)
    )


    permutation_sha = hashlib.sha256(
        np.ascontiguousarray(
            permutation.astype(
                np.int64
            )
        ).tobytes()
    ).hexdigest()


    total = 0
    correct = 0

    ce_sum = 0.0
    norm_loss_sum = 0.0
    total_loss_sum = 0.0
    norm_sum = 0.0


    for start in range(
        0,
        len(permutation),
        BATCH_SIZE,
    ):

        idx = permutation[
            start:
            start + BATCH_SIZE
        ]


        # Explicit writable copies.
        h_np = np.array(
            H_train[idx],
            dtype=np.float32,
            copy=True,
        )

        y_np = np.array(
            y_train[idx],
            dtype=np.int64,
            copy=True,
        )


        h = torch.from_numpy(
            h_np
        ).to(
            device,
            non_blocking=True,
        )

        target = torch.from_numpy(
            y_np
        ).to(
            device,
            non_blocking=True,
        )


        h = h / scale


        optimizer.zero_grad(
            set_to_none=True
        )


        z_c = extractor(
            h
        )


        z_c_normalized = F.normalize(
            z_c,
            p=2,
            dim=1,
            eps=1e-12,
        )


        logits = classifier(
            z_c_normalized
        )


        content_ce = F.cross_entropy(
            logits,
            target,
        )


        norm_loss = zc_norm_loss(
            z_c,
            NORM_TARGET,
        )


        loss = (
            content_ce
            +
            LAMBDA_NORM
            *
            norm_loss
        )


        if not torch.isfinite(
            loss
        ):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}."
            )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            params,
            GRAD_CLIP,
        )


        optimizer.step()


        n = int(
            target.numel()
        )


        total += n


        correct += int(
            (
                logits.argmax(dim=1)
                ==
                target
            )
            .sum()
            .item()
        )


        ce_sum += (
            float(
                content_ce.item()
            )
            *
            n
        )


        norm_loss_sum += (
            float(
                norm_loss.item()
            )
            *
            n
        )


        total_loss_sum += (
            float(
                loss.item()
            )
            *
            n
        )


        norm_sum += float(
            torch.linalg.vector_norm(
                z_c.detach(),
                ord=2,
                dim=1,
            )
            .sum()
            .item()
        )


    validation = evaluate(
        H=H_val,
        labels=y_val,
        scale=scale,
        extractor=extractor,
        classifier=classifier,
        device=device,
        batch_size=VAL_BATCH_SIZE,
        lambda_norm=LAMBDA_NORM,
        norm_target=NORM_TARGET,
    )


    row = {

        "epoch":
            int(epoch),

        "train_content_ce":
            ce_sum
            /
            total,

        "train_norm_loss":
            norm_loss_sum
            /
            total,

        "train_total_loss":
            total_loss_sum
            /
            total,

        "train_content_accuracy":
            correct
            /
            total,

        "train_zc_norm_mean":
            norm_sum
            /
            total,

        "val_content_ce":
            validation[
                "content_ce"
            ],

        "val_norm_loss":
            validation[
                "norm_loss"
            ],

        "val_total_loss":
            validation[
                "total_loss"
            ],

        "val_content_accuracy":
            validation[
                "content_accuracy"
            ],

        "val_zc_norm_mean":
            validation[
                "zc_norm_mean"
            ],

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
            "content_baseline",

        "version":
            "V001",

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

        "content_extractor_state_dict":
            extractor.state_dict(),

        "content_classifier_state_dict":
            classifier.state_dict(),

        "epoch_metrics":
            row,

        "history":
            history,

        "config": {
            "input_dim":
                INPUT_DIM,

            "content_hidden":
                HIDDEN_DIM,

            "content_dim":
                CONTENT_DIM,

            "content_classes":
                NUM_CONTENT_CLASSES,

            "dropout":
                DROPOUT,

            "epochs":
                EPOCHS,

            "selected_epoch":
                SELECTED_EPOCH,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "grad_clip":
                GRAD_CLIP,

            "lambda_zc_norm":
                LAMBDA_NORM,

            "zc_norm_target":
                NORM_TARGET,
        },

        "stage2_protocol_lock_sha256":
            stage2_lock_sha,

        "legacy_test_used":
            False,
    }


    checkpoint_path = (
        run_dir
        /
        f"epoch_{epoch:02d}_content_baseline.pt"
    )


    torch.save(
        checkpoint,
        checkpoint_path,
    )


    print(
        f"Epoch {epoch:02d} | "
        f"TrainContent="
        f"{100.0*row['train_content_accuracy']:.4f}% | "
        f"ValContent="
        f"{100.0*row['val_content_accuracy']:.4f}% | "
        f"ValCE="
        f"{row['val_content_ce']:.6f} | "
        f"ValNorm="
        f"{row['val_zc_norm_mean']:.4f}"
    )


# ================================================================
# HISTORY CSV
# ================================================================

history_path = (
    run_dir
    / "training_history.csv"
)


with history_path.open(
    "x",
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
# FIXED EPOCH-5 SELECTION
# ================================================================

source_checkpoint = (
    run_dir
    / "epoch_05_content_baseline.pt"
)

selected_checkpoint = (
    run_dir
    / "selected_content_epoch05.pt"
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
        "content_baseline",

    "version":
        "V001",

    "condition":
        args.condition,

    "seed":
        int(
            args.seed
        ),

    "selected_epoch":
        5,

    "selection_rule":
        "FIXED_BEFORE_STAGE2_TRAINING",

    "validation_used_for_epoch_selection":
        False,

    "train_representation":
        str(
            train_rep_path
        ),

    "train_representation_sha256":
        sha256(
            train_rep_path
        ),

    "val_representation":
        str(
            val_rep_path
        ),

    "val_representation_sha256":
        sha256(
            val_rep_path
        ),

    "input_scale":
        scale,

    "stage2_protocol_lock":
        str(
            STAGE2_LOCK
        ),

    "stage2_protocol_lock_sha256":
        stage2_lock_sha,

    "selected_checkpoint":
        str(
            selected_checkpoint
        ),

    "selected_checkpoint_sha256":
        sha256(
            selected_checkpoint
        ),

    "epoch5_train_content_accuracy":
        float(
            history[-1][
                "train_content_accuracy"
            ]
        ),

    "epoch5_val_content_accuracy":
        float(
            history[-1][
                "val_content_accuracy"
            ]
        ),

    "epoch5_val_content_ce":
        float(
            history[-1][
                "val_content_ce"
            ]
        ),

    "epoch5_val_zc_norm_mean":
        float(
            history[-1][
                "val_zc_norm_mean"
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
# FINALIZE READ-ONLY
# ================================================================

for path in run_dir.iterdir():

    if path.is_file():
        os.chmod(
            path,
            0o444,
        )


print()
print("=" * 105)
print("E9 CONTENT BASELINE V001 COMPLETE")
print("=" * 105)

print(
    "Condition:",
    args.condition
)

print(
    "Seed:",
    args.seed
)

print(
    "Selected epoch: 5"
)

print(
    "Epoch-5 val content accuracy:",
    history[-1][
        "val_content_accuracy"
    ]
)

print(
    "Epoch-5 zc norm:",
    history[-1][
        "val_zc_norm_mean"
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

print("=" * 105)
