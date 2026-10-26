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

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)


# =================================================================
# PATHS
# =================================================================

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

GATE_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_GATE_LOCK_V002.json"
)

GATE_LOCK_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_GATE_LOCK_V002.sha256"
)


# =================================================================
# HELPERS
# =================================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def verify_checksum_file(
    data_path,
    checksum_path,
):

    if not data_path.exists():
        raise FileNotFoundError(
            data_path
        )

    if not checksum_path.exists():
        raise FileNotFoundError(
            checksum_path
        )

    expected = (
        checksum_path
        .read_text(
            encoding="utf-8"
        )
        .split()[0]
    )

    actual = sha256(
        data_path
    )

    if actual != expected:

        raise RuntimeError(
            f"SHA mismatch:\n"
            f"{data_path}\n"
            f"expected={expected}\n"
            f"actual={actual}"
        )

    return actual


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


# =================================================================
# ARCHITECTURE
# =================================================================

class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                768,
                256,
            ),

            nn.GELU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                256,
                128,
            ),
        )


    def forward(
        self,
        h,
    ):

        return self.net(
            h
        )


class MLPPersonaCritic(nn.Module):

    def __init__(
        self,
        input_dim=128,
        num_persona_classes=200,
        hidden_dim=256,
    ):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                num_persona_classes,
            ),
        )

    def forward(self, z):

        return self.net(z)

# =================================================================
# FIXED z_c EXTRACTION
# =================================================================

def extract_fixed_zc(
    H,
    scale,
    wp,
    content_extractor,
    gate_logits,
    device,
    batch_size=2048,
):

    wp.eval()
    content_extractor.eval()


    if content_extractor.training:

        raise RuntimeError(
            "Frozen content extractor "
            "must remain in eval mode."
        )


    alpha = torch.sigmoid(
        gate_logits
    )


    output = np.empty(
        (
            H.shape[0],
            128,
        ),
        dtype=np.float32,
    )


    with torch.inference_mode():

        for start in range(
            0,
            H.shape[0],
            batch_size,
        ):

            end = min(
                start + batch_size,
                H.shape[0],
            )


            h_np = np.array(
                H[start:end],
                dtype=np.float32,
                copy=True,
            )


            h = torch.from_numpy(
                h_np
            ).to(
                device,
                non_blocking=True,
            )


            # E9-specific frozen train-RMS normalization.
            h = (
                h
                /
                scale
            )


            z_p = wp(
                h
            )


            removed_zp = (
                z_p
                *
                alpha.unsqueeze(0)
            )


            # wp.weight has shape:
            # [128, 768]
            removed_h = (
                removed_zp
                @
                wp.weight
            )


            h_c = (
                h
                -
                removed_h
            )


            z_c = content_extractor(
                h_c
            )


            z_c_normalized = F.normalize(
                z_c,
                p=2,
                dim=1,
                eps=1e-12,
            )


            if not torch.isfinite(
                z_c_normalized
            ).all():

                raise RuntimeError(
                    "Non-finite normalized z_c."
                )


            output[
                start:end
            ] = (
                z_c_normalized
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )


    return output


# =================================================================
# CRITIC EVALUATION
# =================================================================

def evaluate_critic(
    critic,
    loader,
    device,
):

    critic.eval()


    total = 0
    correct = 0
    ce_sum = 0.0


    with torch.inference_mode():

        for z, y in loader:

            z = z.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )


            logits = critic(
                z
            )


            ce = F.cross_entropy(
                logits,
                y,
            )


            n = int(
                y.numel()
            )


            total += n


            correct += int(
                (
                    logits.argmax(1)
                    ==
                    y
                )
                .sum()
                .item()
            )


            ce_sum += (
                float(
                    ce.item()
                )
                *
                n
            )


    return {

        "ce":
            ce_sum
            /
            total,

        "accuracy":
            correct
            /
            total,
    }


# =================================================================
# ARGUMENTS
# =================================================================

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

# ----------------------------------------------------------
# TCSS-18 frozen intervention lock
# ----------------------------------------------------------

task18_lock = (
    ROOT
    / "TCSS_REFORM"
    / "00_PROTOCOL"
    / "TCSS_18_MLP_CRITIC_LOCK_V001.json"
)

if not task18_lock.exists():
    raise FileNotFoundError(
        task18_lock
    )

_task18_hasher = hashlib.sha256()

with task18_lock.open("rb") as _f:
    for _chunk in iter(
        lambda: _f.read(1024 * 1024),
        b"",
    ):
        _task18_hasher.update(
            _chunk
        )

_task18_sha = (
    _task18_hasher.hexdigest()
)

if _task18_sha != "eabd1c0f6763440014e8c3b492c08f373383b1135a4b05318f8478381982a0d6":
    raise RuntimeError(
        "TCSS-18 protocol lock SHA mismatch: "
        + _task18_sha
    )

print(
    "TCSS-18 protocol lock: PASS"
)



# =================================================================
# LOCK PREFLIGHT
# =================================================================

for path in (
    PRETRAIN_LOCK,
    STAGE2_LOCK,
    STAGE2_LOCK_SHA,
    GATE_LOCK,
    GATE_LOCK_SHA,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


stage2_sha = verify_checksum_file(
    STAGE2_LOCK,
    STAGE2_LOCK_SHA,
)


gate_lock_sha = verify_checksum_file(
    GATE_LOCK,
    GATE_LOCK_SHA,
)


pretrain = json.loads(
    PRETRAIN_LOCK.read_text(
        encoding="utf-8"
    )
)


stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


gate_lock = json.loads(
    GATE_LOCK.read_text(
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


if (
    gate_lock["status"]
    !=
    "GATE_FROZEN"
):

    raise RuntimeError(
        "Gate is not frozen."
    )


if (
    gate_lock[
        "canonical_gate_execution"
    ]
    !=
    "E9_11_GATE_ONLY_V002"
):

    raise RuntimeError(
        "Unexpected canonical gate execution."
    )


if (
    stage2["legacy_test_used"]
    is not False
    or
    gate_lock["legacy_test_used"]
    is not False
):

    raise RuntimeError(
        "Unexpected legacy-test use."
    )


# =================================================================
# FIXED CRITIC CONFIG FROM LOCK
# =================================================================

cfg = stage2[
    "linear_critic_warmstart"
]


CRITIC_EPOCHS = int(
    cfg["epochs"]
)


SELECTED_EPOCH = int(
    cfg["selected_epoch"]
)


CRITIC_BATCH_SIZE = int(
    cfg["critic_batch_size"]
)


CRITIC_LR = float(
    cfg[
        "critic_learning_rate"
    ]
)


WEIGHT_DECAY = float(
    cfg[
        "weight_decay"
    ]
)


if CRITIC_EPOCHS != 10:

    raise RuntimeError(
        f"Frozen critic epochs must be 10, "
        f"got {CRITIC_EPOCHS}."
    )


if SELECTED_EPOCH != 10:

    raise RuntimeError(
        f"Frozen selected critic epoch "
        f"must be 10, got {SELECTED_EPOCH}."
    )


if CRITIC_BATCH_SIZE != 1024:

    raise RuntimeError(
        "Unexpected critic batch size."
    )


if abs(
    CRITIC_LR
    -
    0.003
) > 1e-12:

    raise RuntimeError(
        "Unexpected critic learning rate."
    )


if abs(
    WEIGHT_DECAY
    -
    0.01
) > 1e-12:

    raise RuntimeError(
        "Unexpected critic weight decay."
    )


# =================================================================
# REPRESENTATION INPUTS
# =================================================================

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
    sha256(
        train_rep_path
    )
    !=
    rep["train"]["sha256"]
):

    raise RuntimeError(
        "Train representation SHA mismatch."
    )


if (
    sha256(
        val_rep_path
    )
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
        f"Unexpected H_train shape: "
        f"{H_train.shape}"
    )


if H_val.shape != (
    14667,
    768,
):

    raise RuntimeError(
        f"Unexpected H_val shape: "
        f"{H_val.shape}"
    )


# =================================================================
# PERSONA LABELS
# =================================================================

label_root = Path(
    pretrain[
        "labels"
    ][
        "locked_labels_dir"
    ]
)


persona_train_path = (
    label_root
    / "persona_labels_train.npy"
)


persona_val_path = (
    label_root
    / "persona_labels_val.npy"
)


for path in (
    persona_train_path,
    persona_val_path,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


persona_train = np.load(
    persona_train_path,
    mmap_mode="r",
)


persona_val = np.load(
    persona_val_path,
    mmap_mode="r",
)


if persona_train.shape != (
    117676,
):

    raise RuntimeError(
        "Unexpected train persona-label shape."
    )


if persona_val.shape != (
    14667,
):

    raise RuntimeError(
        "Unexpected val persona-label shape."
    )


if (
    int(
        persona_train.min()
    ) < 0
    or
    int(
        persona_train.max()
    ) >= 200
):

    raise RuntimeError(
        "Invalid train persona labels."
    )


if (
    int(
        persona_val.min()
    ) < 0
    or
    int(
        persona_val.max()
    ) >= 200
):

    raise RuntimeError(
        "Invalid validation persona labels."
    )


# =================================================================
# MATCHED CANONICAL GATE CHECKPOINT
# =================================================================

gate_entry = (
    gate_lock[
        "checkpoints"
    ][
        args.condition
    ][
        f"S{args.seed}"
    ]
)


gate_path = Path(
    gate_entry[
        "checkpoint"
    ]
)


if not gate_path.exists():

    raise FileNotFoundError(
        gate_path
    )


gate_sha = sha256(
    gate_path
)


if (
    gate_sha
    !=
    gate_entry[
        "checkpoint_sha256"
    ]
):

    raise RuntimeError(
        "Canonical gate checkpoint SHA mismatch."
    )


gate_ckpt = torch.load(
    gate_path,
    map_location="cpu",
    weights_only=False,
)


if (
    gate_ckpt.get(
        "version"
    )
    !=
    "V002"
):

    raise RuntimeError(
        "Gate checkpoint is not canonical V002."
    )


if (
    int(
        gate_ckpt[
            "epoch"
        ]
    )
    !=
    4
):

    raise RuntimeError(
        "Gate checkpoint is not fixed epoch 4."
    )


if (
    gate_ckpt[
        "condition"
    ]
    !=
    args.condition
):

    raise RuntimeError(
        "Gate condition mismatch."
    )


if (
    int(
        gate_ckpt[
            "seed"
        ]
    )
    !=
    args.seed
):

    raise RuntimeError(
        "Gate seed mismatch."
    )


# =================================================================
# MATCHED STAGE1 + CONTENT DEPENDENCIES
# =================================================================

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


for path in (
    stage1_path,
    content_path,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


if (
    sha256(
        stage1_path
    )
    !=
    gate_ckpt[
        "stage1_checkpoint_sha256"
    ]
):

    raise RuntimeError(
        "Stage1 dependency SHA mismatch."
    )


if (
    sha256(
        content_path
    )
    !=
    gate_ckpt[
        "content_checkpoint_sha256"
    ]
):

    raise RuntimeError(
        "Content dependency SHA mismatch."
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


# =================================================================
# DEVICE + UPSTREAM FIXED MODEL
# =================================================================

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
    768,
    128,
    bias=False,
).to(
    device
)


content_extractor = (
    ContentExtractor()
    .to(
        device
    )
)


wp.load_state_dict(
    stage1_ckpt[
        "wp_state_dict"
    ]
)


content_extractor.load_state_dict(
    content_ckpt[
        "content_extractor_state_dict"
    ]
)


for module in (
    wp,
    content_extractor,
):

    for parameter in module.parameters():

        parameter.requires_grad = False


wp.eval()

content_extractor.eval()


gate_logits = (
    gate_ckpt[
        "gate_logits"
    ]
    .detach()
    .to(
        device=device,
        dtype=torch.float32,
    )
    .clone()
)


if gate_logits.shape != (
    128,
):

    raise RuntimeError(
        f"Unexpected gate shape: "
        f"{tuple(gate_logits.shape)}"
    )


# =================================================================
# SMALL FORWARD PREFLIGHT BEFORE CREATING RUN DIRECTORY
# =================================================================

with torch.inference_mode():

    h_test = torch.from_numpy(
        np.array(
            H_train[:8],
            dtype=np.float32,
            copy=True,
        )
    ).to(
        device
    )


    h_test = (
        h_test
        /
        scale
    )


    z_p_test = wp(
        h_test
    )


    alpha_test = torch.sigmoid(
        gate_logits
    )


    h_c_test = (
        h_test
        -
        (
            z_p_test
            *
            alpha_test.unsqueeze(0)
        )
        @
        wp.weight
    )


    z_test = F.normalize(
        content_extractor(
            h_c_test
        ),
        p=2,
        dim=1,
        eps=1e-12,
    )


    if z_test.shape != (
        8,
        128,
    ):

        raise RuntimeError(
            f"Fixed z_c preflight shape failure: "
            f"{tuple(z_test.shape)}"
        )


    if not torch.isfinite(
        z_test
    ).all():

        raise RuntimeError(
            "Fixed z_c preflight contains "
            "non-finite values."
        )


# =================================================================
# OUTPUT SAFETY
# =================================================================

run_dir = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "CRITIC_STAGE"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        "Run directory already exists; "
        "refusing overwrite:\n"
        f"{run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


# =================================================================
# CACHE FIXED NORMALIZED z_c
# =================================================================

print("=" * 110)
print("E9 FIXED MLP CRITIC V001")
print("=" * 110)

print(
    "Condition       :",
    args.condition
)

print(
    "Seed            :",
    args.seed
)

print(
    "Device          :",
    device
)

print(
    "Canonical gate  :",
    gate_path
)

print(
    "Gate epoch      : 4"
)

print(
    "Input scale     :",
    scale
)

print(
    "Critic          : MLP(128 -> 256 -> GELU -> 200)"
)

print(
    "Optimizer       : AdamW"
)

print(
    "Critic LR       :",
    CRITIC_LR
)

print(
    "Weight decay    :",
    WEIGHT_DECAY
)

print(
    "Critic batch    :",
    CRITIC_BATCH_SIZE
)

print(
    "Epochs          :",
    CRITIC_EPOCHS
)

print(
    "Selected epoch  : 10 (FIXED)"
)

print(
    "Val selection   : FALSE"
)

print(
    "Legacy test     : FALSE"
)

print("=" * 110)


print(
    "\nExtracting fixed normalized train z_c..."
)


z_train = extract_fixed_zc(
    H=H_train,
    scale=scale,
    wp=wp,
    content_extractor=
        content_extractor,
    gate_logits=gate_logits,
    device=device,
)


print(
    "Extracting fixed normalized val z_c..."
)


z_val = extract_fixed_zc(
    H=H_val,
    scale=scale,
    wp=wp,
    content_extractor=
        content_extractor,
    gate_logits=gate_logits,
    device=device,
)


if z_train.shape != (
    117676,
    128,
):

    raise RuntimeError(
        f"Unexpected train z_c shape: "
        f"{z_train.shape}"
    )


if z_val.shape != (
    14667,
    128,
):

    raise RuntimeError(
        f"Unexpected val z_c shape: "
        f"{z_val.shape}"
    )


# Every row should be approximately unit norm.
train_norm_mean = float(
    np.linalg.norm(
        z_train,
        axis=1,
    ).mean()
)


val_norm_mean = float(
    np.linalg.norm(
        z_val,
        axis=1,
    ).mean()
)


if abs(
    train_norm_mean
    -
    1.0
) > 1e-4:

    raise RuntimeError(
        "Train normalized z_c is not unit norm."
    )


if abs(
    val_norm_mean
    -
    1.0
) > 1e-4:

    raise RuntimeError(
        "Validation normalized z_c is not unit norm."
    )


z_train_path = (
    run_dir
    / "ZC_NORMALIZED_train.npy"
)


z_val_path = (
    run_dir
    / "ZC_NORMALIZED_val.npy"
)


np.save(
    z_train_path,
    z_train,
)


np.save(
    z_val_path,
    z_val,
)


z_train_sha = sha256(
    z_train_path
)


z_val_sha = sha256(
    z_val_path
)


print(
    "Train z_c shape:",
    z_train.shape
)

print(
    "Val z_c shape  :",
    z_val.shape
)

print(
    "Train norm mean:",
    train_norm_mean
)

print(
    "Val norm mean  :",
    val_norm_mean
)


# =================================================================
# CRITIC DATA
# =================================================================

y_train_np = np.array(
    persona_train,
    dtype=np.int64,
    copy=True,
)


y_val_np = np.array(
    persona_val,
    dtype=np.int64,
    copy=True,
)


train_dataset = TensorDataset(

    torch.from_numpy(
        z_train
    ),

    torch.from_numpy(
        y_train_np
    ),
)


val_dataset = TensorDataset(

    torch.from_numpy(
        z_val
    ),

    torch.from_numpy(
        y_val_np
    ),
)


shuffle_generator = torch.Generator()

shuffle_generator.manual_seed(
    args.seed
)


pin_memory = (
    device.type
    ==
    "cuda"
)


train_loader = DataLoader(
    train_dataset,
    batch_size=
        CRITIC_BATCH_SIZE,
    shuffle=True,
    generator=
        shuffle_generator,
    num_workers=0,
    pin_memory=
        pin_memory,
    drop_last=False,
)


val_loader = DataLoader(
    val_dataset,
    batch_size=
        CRITIC_BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=
        pin_memory,
    drop_last=False,
)


# =================================================================
# CRITIC
# =================================================================

# Reset RNG here so critic initialization is explicitly tied
# to the experiment seed rather than z_c extraction.
seed_everything(
    args.seed
)


critic = MLPPersonaCritic(
    input_dim=128,
    num_persona_classes=200,
).to(
    device
)


optimizer = torch.optim.AdamW(
    critic.parameters(),
    lr=CRITIC_LR,
    weight_decay=
        WEIGHT_DECAY,
)


history = []


# =================================================================
# FIXED 10-EPOCH TRAINING
# =================================================================

for epoch in range(
    1,
    CRITIC_EPOCHS + 1,
):

    critic.train()


    total = 0
    correct = 0
    ce_sum = 0.0


    for z, y in train_loader:

        z = z.to(
            device,
            non_blocking=True,
        )

        y = y.to(
            device,
            non_blocking=True,
        )


        optimizer.zero_grad(
            set_to_none=True,
        )


        logits = critic(
            z
        )


        ce = F.cross_entropy(
            logits,
            y,
        )


        if not torch.isfinite(
            ce
        ):

            raise RuntimeError(
                f"Non-finite critic CE "
                f"at epoch {epoch}."
            )


        ce.backward()


        optimizer.step()


        n = int(
            y.numel()
        )


        total += n


        correct += int(
            (
                logits.argmax(1)
                ==
                y
            )
            .sum()
            .item()
        )


        ce_sum += (
            float(
                ce.item()
            )
            *
            n
        )


    train_ce = (
        ce_sum
        /
        total
    )


    train_accuracy = (
        correct
        /
        total
    )


    validation = evaluate_critic(
        critic,
        val_loader,
        device,
    )


    row = {

        "epoch":
            int(
                epoch
            ),

        "train_ce":
            float(
                train_ce
            ),

        "train_accuracy":
            float(
                train_accuracy
            ),

        "val_ce":
            float(
                validation[
                    "ce"
                ]
            ),

        "val_accuracy":
            float(
                validation[
                    "accuracy"
                ]
            ),
    }


    history.append(
        row
    )


    checkpoint = {

        "experiment":
            "E9",

        "stage":
            "linear_critic_warmstart",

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

        # Historical-compatible field.
        "model_state_dict":
            critic.state_dict(),

        "val_metrics": {
            "ce":
                float(
                    validation[
                        "ce"
                    ]
                ),

            "accuracy":
                float(
                    validation[
                        "accuracy"
                    ]
                ),
        },

        "config": {

            "input_dim":
                128,

            "num_persona_classes":
                200,

            "critic_batch_size":
                CRITIC_BATCH_SIZE,

            "critic_epochs":
                CRITIC_EPOCHS,

            "critic_lr":
                CRITIC_LR,

            "weight_decay":
                WEIGHT_DECAY,

            "selected_epoch":
                SELECTED_EPOCH,

            "selection_rule":
                "FIXED_BEFORE_CRITIC_TRAINING",

            "optimizer":
                "AdamW",
        },

        "gate_checkpoint":
            str(
                gate_path
            ),

        "gate_checkpoint_sha256":
            gate_sha,

        "gate_lock_sha256":
            gate_lock_sha,

        "stage2_protocol_lock_sha256":
            stage2_sha,

        "zc_train_sha256":
            z_train_sha,

        "zc_val_sha256":
            z_val_sha,

        "legacy_test_used":
            False,
    }


    checkpoint_path = (
        run_dir
        /
        f"epoch_{epoch:02d}_mlp_critic.pt"
    )


    torch.save(
        checkpoint,
        checkpoint_path,
    )


    print(
        f"Epoch {epoch:02d} | "
        f"train_acc="
        f"{100.0*train_accuracy:.4f}% | "
        f"train_ce="
        f"{train_ce:.6f} | "
        f"val_acc="
        f"{100.0*validation['accuracy']:.4f}% | "
        f"val_ce="
        f"{validation['ce']:.6f}"
    )


# =================================================================
# HISTORY
# =================================================================

history_path = (
    run_dir
    / "mlp_critic_history.csv"
)


with history_path.open(
    "x",
    newline="",
    encoding="utf-8",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=[
            "epoch",
            "train_ce",
            "train_accuracy",
            "val_ce",
            "val_accuracy",
        ],
    )

    writer.writeheader()

    writer.writerows(
        history
    )


# =================================================================
# FIXED EPOCH-10 SELECTION
# =================================================================

source_checkpoint = (
    run_dir
    / "epoch_10_mlp_critic.pt"
)


selected_checkpoint = (
    run_dir
    / "selected_critic_epoch10.pt"
)


if not source_checkpoint.exists():

    raise FileNotFoundError(
        source_checkpoint
    )


if selected_checkpoint.exists():

    raise FileExistsError(
        selected_checkpoint
    )


shutil.copyfile(
    source_checkpoint,
    selected_checkpoint,
)


selected = torch.load(
    selected_checkpoint,
    map_location="cpu",
    weights_only=False,
)


if int(
    selected[
        "epoch"
    ]
) != 10:

    raise RuntimeError(
        "Selected critic is not epoch 10."
    )


selected_sha = sha256(
    selected_checkpoint
)


# =================================================================
# MANIFEST
# =================================================================

manifest = {

    "status":
        "PASS",

    "experiment":
        "E9",

    "stage":
        "linear_critic_warmstart",

    "version":
        "V001",

    "condition":
        args.condition,

    "seed":
        int(
            args.seed
        ),

    "architecture":
        "Linear(128,200)",

    "optimizer":
        "AdamW",

    "critic_epochs":
        10,

    "selected_epoch":
        10,

    "selection_rule":
        "FIXED_BEFORE_CRITIC_TRAINING",

    "validation_used_for_epoch_selection":
        False,

    "critic_batch_size":
        CRITIC_BATCH_SIZE,

    "critic_learning_rate":
        CRITIC_LR,

    "weight_decay":
        WEIGHT_DECAY,

    "gradient_diagnostic_in_this_stage":
        False,

    "gradient_diagnostic_note":
        (
            "Historical gradient_batches=20 diagnostic "
            "occurs after critic fitting and does not "
            "affect the E9 fixed epoch-10 warm-start."
        ),

    "gate_checkpoint":
        str(
            gate_path
        ),

    "gate_checkpoint_sha256":
        gate_sha,

    "gate_lock":
        str(
            GATE_LOCK
        ),

    "gate_lock_sha256":
        gate_lock_sha,

    "stage1_checkpoint":
        str(
            stage1_path
        ),

    "stage1_checkpoint_sha256":
        sha256(
            stage1_path
        ),

    "content_checkpoint":
        str(
            content_path
        ),

    "content_checkpoint_sha256":
        sha256(
            content_path
        ),

    "input_train_representation":
        str(
            train_rep_path
        ),

    "input_train_representation_sha256":
        sha256(
            train_rep_path
        ),

    "input_val_representation":
        str(
            val_rep_path
        ),

    "input_val_representation_sha256":
        sha256(
            val_rep_path
        ),

    "input_scale":
        scale,

    "zc_normalized_train":
        str(
            z_train_path
        ),

    "zc_normalized_train_sha256":
        z_train_sha,

    "zc_normalized_val":
        str(
            z_val_path
        ),

    "zc_normalized_val_sha256":
        z_val_sha,

    "train_zc_norm_mean":
        train_norm_mean,

    "val_zc_norm_mean":
        val_norm_mean,

    "selected_checkpoint":
        str(
            selected_checkpoint
        ),

    "selected_checkpoint_sha256":
        selected_sha,

    "epoch10_train_ce":
        float(
            history[-1][
                "train_ce"
            ]
        ),

    "epoch10_train_accuracy":
        float(
            history[-1][
                "train_accuracy"
            ]
        ),

    "epoch10_val_ce":
        float(
            history[-1][
                "val_ce"
            ]
        ),

    "epoch10_val_accuracy":
        float(
            history[-1][
                "val_accuracy"
            ]
        ),

    "stage2_protocol_lock":
        str(
            STAGE2_LOCK
        ),

    "stage2_protocol_lock_sha256":
        stage2_sha,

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


# =================================================================
# FINAL IMMUTABILITY
# =================================================================

for path in run_dir.iterdir():

    if path.is_file():

        os.chmod(
            path,
            0o444,
        )


print()
print("=" * 110)
print("E9 FIXED MLP CRITIC V001 COMPLETE")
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
    "Selected epoch: 10 (FIXED)"
)

print(
    "Epoch-10 train accuracy:",
    history[-1][
        "train_accuracy"
    ]
)

print(
    "Epoch-10 val accuracy:",
    history[-1][
        "val_accuracy"
    ]
)

print(
    "Epoch-10 val CE:",
    history[-1][
        "val_ce"
    ]
)

print(
    "Selected checkpoint SHA256:",
    selected_sha
)

print(
    "VALIDATION USED FOR SELECTION: FALSE"
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 110)
