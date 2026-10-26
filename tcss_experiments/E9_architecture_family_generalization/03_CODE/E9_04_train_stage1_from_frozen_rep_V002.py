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


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
E9 = TAI / "E9_architecture_family_generalization"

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


REP_PATHS = {
    "DISTILBERT_ENCODER_ONLY":
        E9 / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "DISTILBERT_ENCODER_ONLY",

    "GPT2_DECODER_ONLY":
        E9 / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V001"
        / "GPT2_DECODER_ONLY",

    "BART_ENCODER_SIDE":
        E9 / "05_CACHE"
        / "E9_02_FROZEN_BACKBONE_REP_V002"
        / "BART_ENCODER_SIDE",
}


INPUT_DIM = 768
PERSONA_DIM = 128
NUM_PERSONAS = 200

EPOCHS = 4
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

VAL_BATCH = 2048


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


class PersonaClassifier(nn.Module):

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

        return self.net(z)


def retract_rows(W):

    with torch.no_grad():

        q, _ = torch.linalg.qr(
            W.T,
            mode="reduced",
        )

        W.copy_(
            q.T
        )


def orthogonality_stats(W):

    with torch.no_grad():

        eye = torch.eye(
            W.shape[0],
            device=W.device,
            dtype=W.dtype,
        )

        gram = W @ W.T

        diff = gram - eye

        fro = torch.linalg.norm(
            diff,
            ord="fro",
        ).item()

        max_abs = (
            diff.abs()
            .max()
            .item()
        )

    return (
        float(fro),
        float(max_abs),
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
            VAL_BATCH,
        ):

            end = min(
                start + VAL_BATCH,
                len(y),
            )

            h_np = np.asarray(
                H[start:end],
                dtype=np.float32,
            )

            h = torch.from_numpy(
                h_np
            ).to(device)

            h = h / scale

            target = torch.from_numpy(
                np.asarray(
                    y[start:end],
                    dtype=np.int64,
                )
            ).to(device)

            zp = wp(h)

            logits = classifier(
                zp
            )

            loss = F.cross_entropy(
                logits,
                target,
                reduction="sum",
            )

            pred = logits.argmax(
                dim=1
            )

            correct += int(
                (
                    pred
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


parser = argparse.ArgumentParser()

parser.add_argument(
    "--condition",
    required=True,
    choices=sorted(
        REP_PATHS.keys()
    ),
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


if not LOCK_PATH.exists():

    raise FileNotFoundError(
        LOCK_PATH
    )


lock = json.loads(
    LOCK_PATH.read_text(
        encoding="utf-8"
    )
)


condition_info = (
    lock[
        "representation_summary"
    ][
        args.condition
    ]
)


scale = float(
    condition_info[
        "frozen_train_rms"
    ]
)


rep_root = REP_PATHS[
    args.condition
]


train_path = (
    rep_root
    / "H_RAW_train.npy"
)

val_path = (
    rep_root
    / "H_RAW_val.npy"
)


# Verify locked representation hashes.

if (
    sha256(train_path)
    !=
    condition_info[
        "train"
    ][
        "sha256"
    ]
):

    raise RuntimeError(
        "Train representation hash mismatch."
    )


if (
    sha256(val_path)
    !=
    condition_info[
        "val"
    ][
        "sha256"
    ]
):

    raise RuntimeError(
        "Validation representation hash mismatch."
    )


H_train = np.load(
    train_path,
    mmap_mode="r",
)

H_val = np.load(
    val_path,
    mmap_mode="r",
)


y_train = np.load(
    LABEL_ROOT
    / "persona_labels_train.npy",
)

y_val = np.load(
    LABEL_ROOT
    / "persona_labels_val.npy",
)


if H_train.shape != (
    117676,
    INPUT_DIM,
):

    raise RuntimeError(
        H_train.shape
    )


if H_val.shape != (
    14667,
    INPUT_DIM,
):

    raise RuntimeError(
        H_val.shape
    )


if len(y_train) != len(H_train):

    raise RuntimeError(
        "Train label mismatch."
    )


if len(y_val) != len(H_val):

    raise RuntimeError(
        "Val label mismatch."
    )


run_dir = (
    E9
    / "04_RUNS"
    / "E9_04_STAGE1_V002"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        f"Run already exists: {run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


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
).to(device)


classifier = (
    PersonaClassifier()
    .to(device)
)


with torch.no_grad():

    nn.init.orthogonal_(
        wp.weight
    )


retract_rows(
    wp.weight
)


params = (
    list(
        wp.parameters()
    )
    +
    list(
        classifier.parameters()
    )
)


optimizer = torch.optim.AdamW(
    params,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)


rng = np.random.default_rng(
    args.seed
)


history = []


print("=" * 100)

print(
    "E9 STAGE1"
)

print(
    "Condition:",
    args.condition
)

print(
    "Seed     :",
    args.seed
)

print(
    "Scale    :",
    scale
)

print(
    "Device   :",
    device
)

print("=" * 100)


for epoch in range(
    1,
    EPOCHS + 1,
):

    wp.train()
    classifier.train()

    permutation = rng.permutation(
        len(y_train)
    )


    perm_sha = hashlib.sha256(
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


        h = h / scale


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


        zp = wp(h)

        logits = classifier(
            zp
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
            params,
            GRAD_CLIP,
        )


        optimizer.step()


        # Hard orthogonal retraction.
        retract_rows(
            wp.weight
        )


        pred = logits.argmax(
            dim=1
        )


        batch_n = int(
            target.numel()
        )


        train_correct += int(
            (
                pred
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
        classifier,
        device,
    )


    fro,
    max_abs = (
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
            fro,

        "wp_orthogonality_max_abs":
            max_abs,

        "train_permutation_sha256":
            perm_sha,
    }


    history.append(
        row
    )


    checkpoint = {
        "experiment":
            "E9",

        "stage":
            "stage1",

        "version":
            "V002",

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
            classifier.state_dict(),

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

            "lr":
                LR,

            "weight_decay":
                WEIGHT_DECAY,

            "grad_clip":
                GRAD_CLIP,

            "epoch_selection":
                "FIXED_EPOCH_4",
        },
    }


    ckpt_path = (
        run_dir
        /
        f"epoch_{epoch:02d}_model.pt"
    )


    torch.save(
        checkpoint,
        ckpt_path,
    )


    print(
        f"Epoch {epoch:02d} | "
        f"train_acc="
        f"{100*row['train_accuracy']:.4f}% | "
        f"val_acc="
        f"{100*row['val_accuracy']:.4f}% | "
        f"ortho_fro={fro:.3e}"
    )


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


selected_src = (
    run_dir
    / "epoch_04_model.pt"
)

selected_dst = (
    run_dir
    / "selected_stage1_epoch04.pt"
)


if selected_dst.exists():

    raise FileExistsError(
        selected_dst
    )


selected_dst.write_bytes(
    selected_src.read_bytes()
)


manifest = {
    "status":
        "PASS",

    "condition":
        args.condition,

    "seed":
        args.seed,

    "selected_epoch":
        4,

    "selection_rule":
        "FIXED_BEFORE_TRAINING",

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
            selected_dst
        ),

    "selected_checkpoint_sha256":
        sha256(
            selected_dst
        ),

    "final_val_accuracy":
        history[-1][
            "val_accuracy"
        ],

    "final_wp_orthogonality_fro":
        history[-1][
            "wp_orthogonality_fro"
        ],

    "legacy_test_used":
        False,

    "validation_used_for_epoch_selection":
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
    +
    "\n",
    encoding="utf-8",
)


for path in run_dir.iterdir():

    if path.is_file():

        os.chmod(
            path,
            0o444,
        )


print()
print("=" * 100)
print("STAGE1 COMPLETE")
print(
    "Selected: FIXED EPOCH 4"
)
print(
    "Checkpoint SHA:",
    manifest[
        "selected_checkpoint_sha256"
    ]
)
print(
    "TEST USED: FALSE"
)
print("=" * 100)
