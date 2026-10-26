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

PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

CONTENT_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.json"
)

CONTENT_LOCK_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.sha256"
)

STAGE2_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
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

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():

        torch.backends.cuda.matmul.allow_tf32 = False


def reference_prior_kl(
    logits,
    persona_prior,
    eps=1e-8,
):

    log_q = F.log_softmax(
        logits,
        dim=1,
    )

    q = torch.exp(
        log_q
    )

    log_prior = torch.log(
        persona_prior.clamp_min(
            eps
        )
    )

    return torch.sum(
        q
        *
        (
            log_q
            -
            log_prior.unsqueeze(0)
        ),
        dim=1,
    ).mean()


def zc_norm_loss(
    z_c,
    target,
):

    norms = torch.linalg.vector_norm(
        z_c,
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


# ================================================================
# COMPONENTS
# ================================================================

class PersonaClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                128,
                256,
            ),

            nn.GELU(),

            nn.Dropout(
                0.10
            ),

            nn.Linear(
                256,
                200,
            ),
        )


    def forward(
        self,
        x,
    ):

        return self.net(
            x
        )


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
        x,
    ):

        return self.net(
            x
        )


class ContentClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.linear = nn.Linear(
            128,
            50,
        )


    def forward(
        self,
        x,
    ):

        return self.linear(
            x
        )


def forward_gate(
    h,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    gate_logits,
):

    # Stage-1 persona projection is frozen.
    with torch.no_grad():

        z_p = wp(
            h
        )


    alpha = torch.sigmoid(
        gate_logits
    )


    removed_zp = (
        z_p
        *
        alpha.unsqueeze(0)
    )


    # Wp shape = 128 x 768.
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


    residual_zp = (
        z_p
        *
        (
            1.0
            -
            alpha
        ).unsqueeze(0)
    )


    # Do NOT use torch.no_grad here.
    # Classifier weights are frozen, but gradients must
    # propagate through residual_zp to the gate.
    ref_persona_logits = (
        persona_classifier(
            residual_zp
        )
    )


    # Same for the frozen content pathway: gradients must
    # propagate from content/norm losses through h_c to gate.
    z_c = content_extractor(
        h_c
    )


    z_c_normalized = F.normalize(
        z_c,
        p=2,
        dim=1,
        eps=1e-12,
    )


    content_logits = (
        content_classifier(
            z_c_normalized
        )
    )


    return {

        "z_p":
            z_p,

        "alpha":
            alpha,

        "h_c":
            h_c,

        "residual_zp":
            residual_zp,

        "ref_persona_logits":
            ref_persona_logits,

        "z_c":
            z_c,

        "z_c_normalized":
            z_c_normalized,

        "content_logits":
            content_logits,
    }


def evaluate(
    H,
    persona_labels,
    content_labels,
    scale,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    gate_logits,
    persona_prior,
    lambda_ref,
    lambda_norm,
    norm_target,
    device,
    batch_size,
):

    wp.eval()
    persona_classifier.eval()
    content_extractor.eval()
    content_classifier.eval()


    total = 0

    content_ce_sum = 0.0
    ref_kl_sum = 0.0
    norm_loss_sum = 0.0
    total_loss_sum = 0.0

    content_correct = 0
    reference_correct = 0

    zc_norm_sum = 0.0


    with torch.no_grad():

        for start in range(
            0,
            len(content_labels),
            batch_size,
        ):

            end = min(
                start + batch_size,
                len(content_labels),
            )


            h_np = np.array(
                H[start:end],
                dtype=np.float32,
                copy=True,
            )

            p_np = np.array(
                persona_labels[start:end],
                dtype=np.int64,
                copy=True,
            )

            c_np = np.array(
                content_labels[start:end],
                dtype=np.int64,
                copy=True,
            )


            h = torch.from_numpy(
                h_np
            ).to(
                device
            )


            p_target = torch.from_numpy(
                p_np
            ).to(
                device
            )


            c_target = torch.from_numpy(
                c_np
            ).to(
                device
            )


            h = h / scale


            out = forward_gate(
                h,
                wp,
                persona_classifier,
                content_extractor,
                content_classifier,
                gate_logits,
            )


            content_ce = F.cross_entropy(
                out[
                    "content_logits"
                ],
                c_target,
            )


            ref_loss = reference_prior_kl(
                out[
                    "ref_persona_logits"
                ],
                persona_prior,
            )


            norm_loss = zc_norm_loss(
                out["z_c"],
                norm_target,
            )


            loss = (
                content_ce
                +
                lambda_ref
                *
                ref_loss
                +
                lambda_norm
                *
                norm_loss
            )


            n = int(
                c_target.numel()
            )


            total += n


            content_ce_sum += (
                float(
                    content_ce.item()
                )
                *
                n
            )


            ref_kl_sum += (
                float(
                    ref_loss.item()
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


            content_correct += int(
                (
                    out[
                        "content_logits"
                    ].argmax(1)
                    ==
                    c_target
                )
                .sum()
                .item()
            )


            reference_correct += int(
                (
                    out[
                        "ref_persona_logits"
                    ].argmax(1)
                    ==
                    p_target
                )
                .sum()
                .item()
            )


            zc_norm_sum += float(
                torch.linalg.vector_norm(
                    out["z_c"],
                    ord=2,
                    dim=1,
                )
                .sum()
                .item()
            )


    alpha = torch.sigmoid(
        gate_logits.detach()
    )


    return {

        "content_ce":
            content_ce_sum
            /
            total,

        "content_accuracy":
            content_correct
            /
            total,

        "reference_kl":
            ref_kl_sum
            /
            total,

        "reference_accuracy":
            reference_correct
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

        "zc_norm_mean":
            zc_norm_sum
            /
            total,

        "alpha_mean":
            float(
                alpha.mean().item()
            ),

        "alpha_std":
            float(
                alpha.std().item()
            ),

        "alpha_min":
            float(
                alpha.min().item()
            ),

        "alpha_max":
            float(
                alpha.max().item()
            ),
    }


# ================================================================
# ARGS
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
# LOCKS
# ================================================================

for path in (
    PRETRAIN_LOCK,
    STAGE1_LOCK,
    CONTENT_LOCK,
    CONTENT_LOCK_SHA,
    STAGE2_LOCK,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )


pretrain = json.loads(
    PRETRAIN_LOCK.read_text(
        encoding="utf-8"
    )
)

stage1_lock = json.loads(
    STAGE1_LOCK.read_text(
        encoding="utf-8"
    )
)

content_lock = json.loads(
    CONTENT_LOCK.read_text(
        encoding="utf-8"
    )
)

stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


if (
    stage1_lock["status"]
    !=
    "STAGE1_FROZEN"
):

    raise RuntimeError(
        "Stage1 is not frozen."
    )


if (
    content_lock["status"]
    !=
    "CONTENT_BASELINE_FROZEN"
):

    raise RuntimeError(
        "Content baseline is not frozen."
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
    stage1_lock["legacy_test_used"]
    is not False
    or
    content_lock["legacy_test_used"]
    is not False
    or
    stage2["legacy_test_used"]
    is not False
):

    raise RuntimeError(
        "Unexpected test use in dependency locks."
    )


expected_content_lock_sha = (
    CONTENT_LOCK_SHA
    .read_text(
        encoding="utf-8"
    )
    .split()[0]
)


actual_content_lock_sha = sha256(
    CONTENT_LOCK
)


if (
    expected_content_lock_sha
    !=
    actual_content_lock_sha
):

    raise RuntimeError(
        "Content lock SHA mismatch."
    )


# ================================================================
# FROZEN CONFIG
# ================================================================

cfg = stage2[
    "gate_only"
]


EPOCHS = int(
    cfg["epochs"]
)

SELECTED_EPOCH = int(
    cfg["selected_epoch"]
)

BATCH_SIZE = int(
    cfg["batch_size"]
)

GATE_INIT = float(
    cfg["gate_initialization"]
)

GATE_LR = float(
    cfg[
        "gate_learning_rate"
    ]
)

LAMBDA_REF = float(
    cfg[
        "lambda_ref"
    ]
)

LAMBDA_NORM = float(
    cfg[
        "lambda_zc_norm"
    ]
)

NORM_TARGET = float(
    cfg[
        "zc_norm_target"
    ]
)

VAL_BATCH_SIZE = 2048


if EPOCHS != 4:
    raise RuntimeError(
        f"Expected 4 gate epochs, got {EPOCHS}"
    )


if SELECTED_EPOCH != 4:
    raise RuntimeError(
        f"Expected selected epoch 4, got {SELECTED_EPOCH}"
    )


# ================================================================
# REPRESENTATIONS + LABELS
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
        "Val representation SHA mismatch."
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


label_root = Path(
    pretrain[
        "labels"
    ][
        "locked_labels_dir"
    ]
)


persona_train = np.load(
    label_root
    / "persona_labels_train.npy",
    mmap_mode="r",
)

persona_val = np.load(
    label_root
    / "persona_labels_val.npy",
    mmap_mode="r",
)

content_train = np.load(
    label_root
    / "content_labels_train.npy",
    mmap_mode="r",
)

content_val = np.load(
    label_root
    / "content_labels_val.npy",
    mmap_mode="r",
)


if H_train.shape != (
    117676,
    768,
):
    raise RuntimeError(
        f"Bad train representation shape: {H_train.shape}"
    )


if H_val.shape != (
    14667,
    768,
):
    raise RuntimeError(
        f"Bad val representation shape: {H_val.shape}"
    )


# ================================================================
# PERSONA PRIOR — TRAIN ONLY
# ================================================================

counts = np.bincount(
    np.asarray(
        persona_train,
        dtype=np.int64,
    ),
    minlength=200,
).astype(
    np.float64
)


counts += 1e-8


prior_np = (
    counts
    /
    counts.sum()
)


# ================================================================
# MATCHED STAGE1 + CONTENT CHECKPOINTS
# ================================================================

stage1_entry = (
    stage1_lock[
        "checkpoints"
    ][
        args.condition
    ][
        f"S{args.seed}"
    ]
)


content_entry = (
    content_lock[
        "checkpoints"
    ][
        args.condition
    ][
        f"S{args.seed}"
    ]
)


stage1_path = Path(
    stage1_entry[
        "checkpoint"
    ]
)

content_path = Path(
    content_entry[
        "checkpoint"
    ]
)


if (
    sha256(stage1_path)
    !=
    stage1_entry[
        "checkpoint_sha256"
    ]
):

    raise RuntimeError(
        "Stage1 checkpoint SHA mismatch."
    )


if (
    sha256(content_path)
    !=
    content_entry[
        "checkpoint_sha256"
    ]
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


# ================================================================
# MODEL
# ================================================================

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


persona_classifier = (
    PersonaClassifier()
    .to(
        device
    )
)


content_extractor = (
    ContentExtractor()
    .to(
        device
    )
)


content_classifier = (
    ContentClassifier()
    .to(
        device
    )
)


wp.load_state_dict(
    stage1_ckpt[
        "wp_state_dict"
    ]
)


persona_classifier.load_state_dict(
    stage1_ckpt[
        "persona_classifier_state_dict"
    ]
)


content_extractor.load_state_dict(
    content_ckpt[
        "content_extractor_state_dict"
    ]
)


content_classifier.load_state_dict(
    content_ckpt[
        "content_classifier_state_dict"
    ]
)


for module in (
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
):

    for parameter in module.parameters():

        parameter.requires_grad = False


wp.eval()
persona_classifier.eval()
content_classifier.eval()


gate_logits = nn.Parameter(
    torch.full(
        (128,),
        GATE_INIT,
        dtype=torch.float32,
        device=device,
    )
)


persona_prior = torch.tensor(
    prior_np,
    dtype=torch.float32,
    device=device,
)


# Exact production gate-only optimizer: Adam.
optimizer = torch.optim.Adam(
    [
        gate_logits
    ],
    lr=GATE_LR,
)


seed_everything(
    args.seed
)


rng = np.random.default_rng(
    args.seed
)


# ================================================================
# OUTPUT SAFETY
# ================================================================

run_dir = (
    E9
    / "04_RUNS"
    / "E9_11_GATE_ONLY_V002"
    / args.condition
    / f"S{args.seed}"
)


if run_dir.exists():

    raise FileExistsError(
        f"Run exists; refusing overwrite:\n"
        f"{run_dir}"
    )


run_dir.mkdir(
    parents=True,
    exist_ok=False,
)


history = []


print("=" * 105)
print("E9 GATE-ONLY V002")
print("=" * 105)

print(
    "Condition      :",
    args.condition
)

print(
    "Seed           :",
    args.seed
)

print(
    "Device         :",
    device
)

print(
    "Stage1         :",
    stage1_path
)

print(
    "Content        :",
    content_path
)

print(
    "Input scale    :",
    scale
)

print(
    "Gate init      :",
    GATE_INIT
)

print(
    "Initial alpha  :",
    float(
        torch.sigmoid(
            torch.tensor(
                GATE_INIT
            )
        ).item()
    )
)

print(
    "Optimizer      : Adam"
)

print(
    "Gate LR        :",
    GATE_LR
)

print(
    "lambda_ref     :",
    LAMBDA_REF
)

print(
    "lambda_norm    :",
    LAMBDA_NORM
)

print(
    "Selected epoch : 4 (FIXED)"
)

print(
    "Legacy test    : FALSE"
)

print("=" * 105)


# ================================================================
# TRAINING
# ================================================================

for epoch in range(
    1,
    EPOCHS + 1,
):

    # Canonical gate-only behavior:
    # frozen content pathway remains in evaluation mode.
    # Parameters stay frozen, but gradients still propagate
    # through the deterministic content mapping to gate_logits.
    content_extractor.eval()
    content_classifier.eval()

    if content_extractor.training:
        raise RuntimeError(
            "Frozen content extractor unexpectedly entered train mode."
        )

    if content_classifier.training:
        raise RuntimeError(
            "Frozen content classifier unexpectedly entered train mode."
        )

    wp.eval()
    persona_classifier.eval()
    content_classifier.eval()


    permutation = rng.permutation(
        len(content_train)
    )


    permutation_sha = hashlib.sha256(
        np.ascontiguousarray(
            permutation.astype(
                np.int64
            )
        ).tobytes()
    ).hexdigest()


    total = 0

    content_correct = 0
    reference_correct = 0

    content_ce_sum = 0.0
    ref_kl_sum = 0.0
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
            start
            +
            BATCH_SIZE
        ]


        h_np = np.array(
            H_train[idx],
            dtype=np.float32,
            copy=True,
        )

        p_np = np.array(
            persona_train[idx],
            dtype=np.int64,
            copy=True,
        )

        c_np = np.array(
            content_train[idx],
            dtype=np.int64,
            copy=True,
        )


        h = torch.from_numpy(
            h_np
        ).to(
            device
        )


        p_target = torch.from_numpy(
            p_np
        ).to(
            device
        )


        c_target = torch.from_numpy(
            c_np
        ).to(
            device
        )


        h = h / scale


        optimizer.zero_grad(
            set_to_none=True
        )


        out = forward_gate(
            h,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            gate_logits,
        )


        content_ce = F.cross_entropy(
            out[
                "content_logits"
            ],
            c_target,
        )


        ref_loss = reference_prior_kl(
            out[
                "ref_persona_logits"
            ],
            persona_prior,
        )


        norm_loss = zc_norm_loss(
            out[
                "z_c"
            ],
            NORM_TARGET,
        )


        loss = (
            content_ce
            +
            LAMBDA_REF
            *
            ref_loss
            +
            LAMBDA_NORM
            *
            norm_loss
        )


        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(
                f"Non-finite gate loss "
                f"at epoch {epoch}."
            )


        loss.backward()


        if gate_logits.grad is None:

            raise RuntimeError(
                "Gate gradient is missing."
            )


        if not torch.isfinite(
            gate_logits.grad
        ).all():

            raise RuntimeError(
                "Non-finite gate gradient."
            )


        optimizer.step()


        n = int(
            c_target.numel()
        )


        total += n


        content_ce_sum += (
            float(
                content_ce.item()
            )
            *
            n
        )


        ref_kl_sum += (
            float(
                ref_loss.item()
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


        content_correct += int(
            (
                out[
                    "content_logits"
                ].argmax(1)
                ==
                c_target
            )
            .sum()
            .item()
        )


        reference_correct += int(
            (
                out[
                    "ref_persona_logits"
                ].argmax(1)
                ==
                p_target
            )
            .sum()
            .item()
        )


        norm_sum += float(
            torch.linalg.vector_norm(
                out[
                    "z_c"
                ].detach(),
                ord=2,
                dim=1,
            )
            .sum()
            .item()
        )


    validation = evaluate(
        H=H_val,
        persona_labels=persona_val,
        content_labels=content_val,
        scale=scale,
        wp=wp,
        persona_classifier=persona_classifier,
        content_extractor=content_extractor,
        content_classifier=content_classifier,
        gate_logits=gate_logits,
        persona_prior=persona_prior,
        lambda_ref=LAMBDA_REF,
        lambda_norm=LAMBDA_NORM,
        norm_target=NORM_TARGET,
        device=device,
        batch_size=VAL_BATCH_SIZE,
    )


    alpha = torch.sigmoid(
        gate_logits.detach()
    )


    row = {

        "epoch":
            int(
                epoch
            ),

        "train_content_ce":
            content_ce_sum
            /
            total,

        "train_content_accuracy":
            content_correct
            /
            total,

        "train_reference_kl":
            ref_kl_sum
            /
            total,

        "train_reference_accuracy":
            reference_correct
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

        "train_zc_norm_mean":
            norm_sum
            /
            total,

        "val_content_ce":
            validation[
                "content_ce"
            ],

        "val_content_accuracy":
            validation[
                "content_accuracy"
            ],

        "val_reference_kl":
            validation[
                "reference_kl"
            ],

        "val_reference_accuracy":
            validation[
                "reference_accuracy"
            ],

        "val_norm_loss":
            validation[
                "norm_loss"
            ],

        "val_total_loss":
            validation[
                "total_loss"
            ],

        "val_zc_norm_mean":
            validation[
                "zc_norm_mean"
            ],

        "alpha_mean":
            float(
                alpha.mean().item()
            ),

        "alpha_std":
            float(
                alpha.std().item()
            ),

        "alpha_min":
            float(
                alpha.min().item()
            ),

        "alpha_max":
            float(
                alpha.max().item()
            ),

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
            "gate_only",

        "version":
            "V002",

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

        "gate_logits":
            gate_logits.detach()
            .cpu()
            .clone(),

        "epoch_metrics":
            row,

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

        "content_baseline_lock_sha256":
            actual_content_lock_sha,

        "config": {

            "epochs":
                EPOCHS,

            "selected_epoch":
                SELECTED_EPOCH,

            "batch_size":
                BATCH_SIZE,

            "gate_init":
                GATE_INIT,

            "gate_learning_rate":
                GATE_LR,

            "lambda_ref":
                LAMBDA_REF,

            "lambda_zc_norm":
                LAMBDA_NORM,

            "zc_norm_target":
                NORM_TARGET,

            "optimizer":
                "Adam",
        },

        "legacy_test_used":
            False,
    }


    checkpoint_path = (
        run_dir
        /
        f"epoch_{epoch:02d}_gate_only.pt"
    )


    torch.save(
        checkpoint,
        checkpoint_path,
    )


    print(
        f"Epoch {epoch:02d} | "
        f"ValContent="
        f"{100.0 * row['val_content_accuracy']:.4f}% | "
        f"RefKL="
        f"{row['val_reference_kl']:.6f} | "
        f"RefAcc="
        f"{100.0 * row['val_reference_accuracy']:.4f}% | "
        f"zcNorm="
        f"{row['val_zc_norm_mean']:.4f} | "
        f"alpha="
        f"{row['alpha_mean']:.4f} | "
        f"alphaMax="
        f"{row['alpha_max']:.4f}"
    )


# ================================================================
# HISTORY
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
# FIXED EPOCH 4
# ================================================================

source_checkpoint = (
    run_dir
    / "epoch_04_gate_only.pt"
)

selected_checkpoint = (
    run_dir
    / "selected_gate_epoch04.pt"
)


shutil.copyfile(
    source_checkpoint,
    selected_checkpoint,
)


manifest = {

    "status":
        "PASS",

    "experiment":
        "E9",

    "stage":
        "gate_only",

    "version":
        "V002",

    "condition":
        args.condition,

    "seed":
        int(
            args.seed
        ),

    "selected_epoch":
        4,

    "selection_rule":
        "FIXED_BEFORE_GATE_TRAINING",

    "validation_used_for_epoch_selection":
        False,

    "optimizer":
        "Adam",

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

    "content_baseline_lock":
        str(
            CONTENT_LOCK
        ),

    "content_baseline_lock_sha256":
        actual_content_lock_sha,

    "selected_checkpoint":
        str(
            selected_checkpoint
        ),

    "selected_checkpoint_sha256":
        sha256(
            selected_checkpoint
        ),

    "epoch4_val_content_accuracy":
        float(
            history[-1][
                "val_content_accuracy"
            ]
        ),

    "epoch4_val_reference_kl":
        float(
            history[-1][
                "val_reference_kl"
            ]
        ),

    "epoch4_val_reference_accuracy":
        float(
            history[-1][
                "val_reference_accuracy"
            ]
        ),

    "epoch4_val_zc_norm_mean":
        float(
            history[-1][
                "val_zc_norm_mean"
            ]
        ),

    "epoch4_alpha_mean":
        float(
            history[-1][
                "alpha_mean"
            ]
        ),

    "epoch4_alpha_max":
        float(
            history[-1][
                "alpha_max"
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


for path in run_dir.iterdir():

    if path.is_file():

        os.chmod(
            path,
            0o444,
        )


print()
print("=" * 105)
print("E9 GATE-ONLY V002 COMPLETE")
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
    "Selected epoch: 4"
)

print(
    "Val content accuracy:",
    history[-1][
        "val_content_accuracy"
    ]
)

print(
    "Reference KL:",
    history[-1][
        "val_reference_kl"
    ]
)

print(
    "Alpha mean:",
    history[-1][
        "alpha_mean"
    ]
)

print(
    "Alpha max:",
    history[-1][
        "alpha_max"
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

print("=" * 105)
