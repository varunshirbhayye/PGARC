#!/usr/bin/env python3
import os

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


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

DATA_DIR = ROOT / "processed_data"
LABELS_DIR = ROOT / "content_labels"

PROTOCOL_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_15_ADAPTIVE_ADV_LOCK_V001.json"
)

EXPECTED_PROTOCOL_SHA = (
    "ad171ad143dcc591f9c0325492f624bc7"
    "c6a8d0b2f17312c3d27d93483806501"
)

sys.path.insert(
    0,
    str(ROOT / "training"),
)

import train_stage1_persona_subspace as stage1


# ======================================================================
# CANONICAL E9 CONFIG
# ======================================================================

VALID_CONDITIONS = {
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
}

VALID_SEEDS = {
    42,
    43,
    44,
}

EPOCHS = 3
BATCH_SIZE = 64

CRITIC_STEPS = 5

GATE_LR = 0.001
CONTENT_LR = 0.0001
CRITIC_LR = 0.003

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

LAMBDA_ADV = 0.40
LAMBDA_REF = 0.20
LAMBDA_ZC_NORM = 0.10


# ======================================================================
# E11 CURRENT ADV-v2 COMPONENT ABLATION
# Generated mechanically from canonical E9 source.
#
# Component semantics authority:
#   Project3 E3 canonical component ablation.
#
# Architecture substrate:
#   Project3 E9 frozen-representation architecture trainer.
#
# This is intentionally controlled by one environment variable so the
# original E9 argparse/model-loading interface remains otherwise intact.
# ======================================================================

E11_ABLATION = os.environ.get(
    "E11_ABLATION",
    "",
).strip().upper()

E11_ALLOWED_ABLATIONS = {
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
}

if E11_ABLATION not in E11_ALLOWED_ABLATIONS:

    raise RuntimeError(
        "E11_ABLATION must be exactly one of "
        f"{sorted(E11_ALLOWED_ABLATIONS)}; "
        f"received {E11_ABLATION!r}"
    )


# Preserve canonical E9 FULL values before applying one component switch.
E11_FULL_CRITIC_STEPS = CRITIC_STEPS
E11_FULL_LAMBDA_ADV = LAMBDA_ADV
E11_FULL_LAMBDA_REF = LAMBDA_REF
E11_FULL_LAMBDA_ZC_NORM = LAMBDA_ZC_NORM


if E11_ABLATION == "NOADV":

    # Canonical E3 semantics:
    #   - no adaptive critic update
    #   - no adversarial representation objective
    CRITIC_STEPS = 0
    LAMBDA_ADV = 0.0


elif E11_ABLATION == "FIXEDCRITIC":

    # Canonical E3 semantics:
    #   - critic remains fixed
    #   - adversarial objective remains active
    CRITIC_STEPS = 0


elif E11_ABLATION == "NOREF":

    LAMBDA_REF = 0.0


elif E11_ABLATION == "FROZENGATE":

    # gate_logits itself is frozen after loading below.
    pass


elif E11_ABLATION == "NONORM":

    LAMBDA_ZC_NORM = 0.0


E11_SEMANTIC_LOCK_SHA256 = (
    "bb8b355b84b93cc0271d17e10044c7e61fbc88f9c2e700edf3d3c87a0dff8b42"
)

E11_ARTIFACT_MANIFEST_SHA256 = (
    "5c40a2698d92aafc88a3c36d02cdd32aa293a010f14fba1df24f7eb67a64fe10"
)

E11_PARENT_E9_SHA256 = (
    "8d3ff3d1b4ba2dff08bae84cec89e95e6ebf48a327832f4f887d1cde6e243fe3"
)


E11_ZERO_STEP_CRITIC_DIAGNOSTICS = (
    "frozen_main_forward_only"
)


ZC_NORM_TARGET = 1.0

NUM_PERSONA = 200
NUM_CONTENT = 50

H_DIM = 768
REP_DIM = 128
HIDDEN_DIM = 256
DROPOUT = 0.10


# ======================================================================
# CACHE PATHS
# ======================================================================

CACHE_PATHS = {

    "DISTILBERT_ENCODER_ONLY": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_train.npy"
        ),
        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / "H_val.npy"
        ),
    },

    "GPT2_DECODER_ONLY": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_train.npy"
        ),
        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_val.npy"
        ),
    },

    "BART_ENCODER_SIDE": {
        "train": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_train.npy"
        ),
        "val": (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_val.npy"
        ),
    },
}


# ======================================================================
# UTILITIES
# ======================================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):

    path = Path(path)

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_checkpoint(path):

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def verify_hash(path, expected, name):

    if expected is None:
        return

    actual = sha256_file(path)

    if actual != expected:

        raise RuntimeError(
            f"{name} SHA mismatch\n"
            f"expected={expected}\n"
            f"actual  ={actual}"
        )


def scalarize_scale(value):

    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()

    arr = np.asarray(
        value,
        dtype=np.float32,
    )

    if not np.all(np.isfinite(arr)):
        raise RuntimeError(
            "input_scale contains non-finite values."
        )

    if np.any(arr == 0):
        raise RuntimeError(
            "input_scale contains zero."
        )

    return arr


def find_numeric_metric(
    payload,
    preferred,
):

    if not isinstance(
        payload,
        dict,
    ):
        return None

    for key in preferred:

        if key in payload:

            try:
                return float(
                    payload[key]
                )
            except Exception:
                pass

    return None


# ======================================================================
# MODULES
# ======================================================================

class PersonaClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                REP_DIM,
                HIDDEN_DIM,
            ),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                HIDDEN_DIM,
                NUM_PERSONA,
            ),
        )

    def forward(self, z):

        return self.net(z)


class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                H_DIM,
                HIDDEN_DIM,
            ),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                HIDDEN_DIM,
                REP_DIM,
            ),
        )

    def forward(self, h):

        return self.net(h)


class ContentClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(
            REP_DIM,
            NUM_CONTENT,
        )

    def forward(self, z):

        return self.classifier(z)


class LinearPersonaCritic(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(
            REP_DIM,
            NUM_PERSONA,
        )

    def forward(self, z):

        return self.classifier(z)


# ======================================================================
# SHAPE-STRICT CHECKPOINT LOADING
# ======================================================================

def load_by_unique_shape(
    module,
    source_state,
    name,
):

    if not isinstance(
        source_state,
        dict,
    ):
        raise RuntimeError(
            f"{name} source is not a state dict."
        )

    target_state = (
        module.state_dict()
    )

    source_items = [
        (key, value)
        for key, value
        in source_state.items()
        if torch.is_tensor(value)
    ]

    used = set()
    mapped = {}

    for target_key, target_value \
            in target_state.items():

        matches = []

        for i, (
            source_key,
            source_value,
        ) in enumerate(source_items):

            if i in used:
                continue

            if (
                tuple(source_value.shape)
                ==
                tuple(target_value.shape)
            ):
                matches.append(
                    (
                        i,
                        source_key,
                        source_value,
                    )
                )

        if len(matches) != 1:

            raise RuntimeError(
                f"{name}: expected exactly one "
                f"source tensor with shape "
                f"{tuple(target_value.shape)} "
                f"for {target_key}; "
                f"found {len(matches)}"
            )

        i, _, value = matches[0]

        used.add(i)

        mapped[target_key] = (
            value.detach().clone()
        )

    module.load_state_dict(
        mapped,
        strict=True,
    )


# ======================================================================
# DATA
# ======================================================================

class FrozenRepresentationDataset(Dataset):

    def __init__(
        self,
        h_path,
        persona_labels,
        content_labels,
        transform_mode,
        input_scale,
    ):

        self.h = np.load(
            h_path,
            mmap_mode="r",
        )

        self.persona = np.asarray(
            persona_labels,
            dtype=np.int64,
        )

        self.content = np.asarray(
            content_labels,
            dtype=np.int64,
        )

        self.transform_mode = (
            transform_mode
        )

        self.input_scale = (
            input_scale
        )

        if self.h.ndim != 2:
            raise RuntimeError(
                f"Expected 2-D H cache: "
                f"{self.h.shape}"
            )

        if self.h.shape[1] != H_DIM:
            raise RuntimeError(
                f"Expected H dim={H_DIM}, "
                f"got {self.h.shape}"
            )

        if not (
            len(self.h)
            == len(self.persona)
            == len(self.content)
        ):
            raise RuntimeError(
                "H/label length mismatch: "
                f"H={len(self.h)}, "
                f"P={len(self.persona)}, "
                f"C={len(self.content)}"
            )

    def __len__(self):

        return len(self.h)

    def transform(self, h):

        if self.transform_mode == "raw":
            return h

        if self.transform_mode == "divide":
            return (
                h / self.input_scale
            )

        if self.transform_mode == "multiply":
            return (
                h * self.input_scale
            )

        raise RuntimeError(
            f"Unknown transform mode: "
            f"{self.transform_mode}"
        )

    def __getitem__(self, index):

        h = np.array(
            self.h[index],
            dtype=np.float32,
            copy=True,
        )

        h = self.transform(h)

        return {
            "h": torch.from_numpy(
                np.asarray(
                    h,
                    dtype=np.float32,
                )
            ),
            "persona_label":
                torch.tensor(
                    self.persona[index],
                    dtype=torch.long,
                ),
            "content_label":
                torch.tensor(
                    self.content[index],
                    dtype=torch.long,
                ),
        }


def build_labels():

    train_records = (
        stage1.load_records(
            stage1.find_split_file(
                DATA_DIR,
                "train",
            )
        )
    )

    val_records = (
        stage1.load_records(
            stage1.find_split_file(
                DATA_DIR,
                "val",
            )
        )
    )

    train_content = (
        stage1.load_content_labels(
            LABELS_DIR,
            "train",
        )
    )

    val_content = (
        stage1.load_content_labels(
            LABELS_DIR,
            "val",
        )
    )

    train_dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content,
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content,
        )
    )

    return (
        np.asarray(
            train_dataset.persona_labels,
            dtype=np.int64,
        ),
        np.asarray(
            train_dataset.content_labels,
            dtype=np.int64,
        ),
        np.asarray(
            val_dataset.persona_labels,
            dtype=np.int64,
        ),
        np.asarray(
            val_dataset.content_labels,
            dtype=np.int64,
        ),
    )


# ======================================================================
# ADV-v2 REPRESENTATION FLOW
# ======================================================================

def forward_model(
    h,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    gate_logits,
):

    # Frozen persona coordinates.
    z_p = wp(h)

    alpha = torch.sigmoid(
        gate_logits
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

    residual_zp = (
        z_p
        * (
            1.0
            - alpha
        ).unsqueeze(0)
    )

    # Persona classifier weights are frozen,
    # but this must retain gradient to alpha.
    ref_persona_logits = (
        persona_classifier(
            residual_zp
        )
    )

    z_c = (
        content_extractor(
            h_c
        )
    )

    z_c_normalized = (
        F.normalize(
            z_c,
            p=2,
            dim=1,
        )
    )

    content_logits = (
        content_classifier(
            z_c_normalized
        )
    )

    return {
        "z_p": z_p,
        "alpha": alpha,
        "h_c": h_c,
        "residual_zp":
            residual_zp,
        "ref_persona_logits":
            ref_persona_logits,
        "z_c": z_c,
        "z_c_normalized":
            z_c_normalized,
        "content_logits":
            content_logits,
    }


# ======================================================================
# LOSSES
# ======================================================================

def zc_norm_loss(
    z_c,
    target=1.0,
):

    norms = torch.norm(
        z_c,
        p=2,
        dim=1,
    )

    return torch.mean(
        (
            norms
            - target
        ) ** 2
    )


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
        * (
            log_q
            - log_prior.unsqueeze(0)
        ),
        dim=1,
    ).mean()


# ======================================================================
# EVALUATION
# ======================================================================

@torch.no_grad()
def evaluate(
    loader,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    gate_logits,
    critic,
    persona_prior,
    device,
):

    wp.eval()
    persona_classifier.eval()
    content_extractor.eval()
    content_classifier.eval()
    critic.eval()

    total = 0

    content_correct = 0
    ref_correct = 0
    critic_correct = 0

    sums = {
        "content_ce": 0.0,
        "norm_loss": 0.0,
        "reference_kl": 0.0,
        "critic_ce": 0.0,
        "main_loss": 0.0,
        "zc_norm": 0.0,
    }

    for batch in loader:

        h = batch["h"].to(
            device,
            non_blocking=True,
        )

        yp = batch[
            "persona_label"
        ].to(
            device,
            non_blocking=True,
        )

        yc = batch[
            "content_label"
        ].to(
            device,
            non_blocking=True,
        )

        out = forward_model(
            h,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            gate_logits,
        )

        content_ce = (
            F.cross_entropy(
                out["content_logits"],
                yc,
            )
        )

        norm_loss = (
            zc_norm_loss(
                out["z_c"],
                ZC_NORM_TARGET,
            )
        )

        ref_loss = (
            reference_prior_kl(
                out[
                    "ref_persona_logits"
                ],
                persona_prior,
            )
        )

        critic_logits = critic(
            out[
                "z_c_normalized"
            ]
        )

        critic_ce = (
            F.cross_entropy(
                critic_logits,
                yp,
            )
        )

        main_loss = (
            content_ce
            + LAMBDA_ZC_NORM
            * norm_loss
            + LAMBDA_REF
            * ref_loss
            - LAMBDA_ADV
            * critic_ce
        )

        n = yp.size(0)

        total += n

        content_correct += (
            (
                out[
                    "content_logits"
                ].argmax(1)
                == yc
            )
            .sum()
            .item()
        )

        ref_correct += (
            (
                out[
                    "ref_persona_logits"
                ].argmax(1)
                == yp
            )
            .sum()
            .item()
        )

        critic_correct += (
            (
                critic_logits.argmax(1)
                == yp
            )
            .sum()
            .item()
        )

        sums[
            "content_ce"
        ] += (
            content_ce.item()
            * n
        )

        sums[
            "norm_loss"
        ] += (
            norm_loss.item()
            * n
        )

        sums[
            "reference_kl"
        ] += (
            ref_loss.item()
            * n
        )

        sums[
            "critic_ce"
        ] += (
            critic_ce.item()
            * n
        )

        sums[
            "main_loss"
        ] += (
            main_loss.item()
            * n
        )

        sums[
            "zc_norm"
        ] += (
            torch.norm(
                out["z_c"],
                p=2,
                dim=1,
            )
            .sum()
            .item()
        )

    alpha = torch.sigmoid(
        gate_logits.detach()
    )

    return {
        "content_accuracy":
            content_correct / total,

        "content_ce":
            sums["content_ce"] / total,

        "reference_accuracy":
            ref_correct / total,

        "reference_kl":
            sums["reference_kl"] / total,

        "critic_accuracy":
            critic_correct / total,

        "critic_ce":
            sums["critic_ce"] / total,

        "main_loss":
            sums["main_loss"] / total,

        "zc_norm_mean":
            sums["zc_norm"] / total,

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


# ======================================================================
# INPUT SCALE RECOVERY
# ======================================================================

def recover_scale_mode(
    h_val_path,
    yp_val,
    yc_val,
    input_scale,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    gate_logits,
    critic,
    persona_prior,
    critic_ckpt,
    gate_ckpt,
    device,
):

    target_critic = (
        find_numeric_metric(
            critic_ckpt.get(
                "val_metrics",
                {},
            ),
            [
                "accuracy",
                "critic_accuracy",
                "val_accuracy",
                "val_critic_accuracy",
            ],
        )
    )

    target_content = (
        find_numeric_metric(
            gate_ckpt.get(
                "epoch_metrics",
                {},
            ),
            [
                "val_content_accuracy",
                "content_accuracy",
            ],
        )
    )

    candidates = []

    for mode in [
        "raw",
        "divide",
        "multiply",
    ]:

        ds = (
            FrozenRepresentationDataset(
                h_val_path,
                yp_val,
                yc_val,
                mode,
                input_scale,
            )
        )

        loader = DataLoader(
            ds,
            batch_size=256,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )

        metrics = evaluate(
            loader,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            gate_logits,
            critic,
            persona_prior,
            device,
        )

        score = 0.0

        if target_critic is not None:

            score += abs(
                metrics[
                    "critic_accuracy"
                ]
                - target_critic
            )

        if target_content is not None:

            score += abs(
                metrics[
                    "content_accuracy"
                ]
                - target_content
            )

        candidates.append(
            (
                score,
                mode,
                metrics,
            )
        )

    candidates.sort(
        key=lambda x: x[0]
    )

    best_score, best_mode, \
        best_metrics = candidates[0]

    print(
        "\nINPUT-SCALE CONSISTENCY"
    )

    for score, mode, metrics \
            in candidates:

        print(
            f"  {mode:8s} | "
            f"critic="
            f"{100*metrics['critic_accuracy']:.4f}% | "
            f"content="
            f"{100*metrics['content_accuracy']:.4f}% | "
            f"score={score:.8f}"
        )

    if target_critic is not None:

        critic_diff = abs(
            best_metrics[
                "critic_accuracy"
            ]
            - target_critic
        )

        if critic_diff > 1e-4:

            raise RuntimeError(
                "Could not reproduce E9_14 "
                "critic validation accuracy. "
                "ABORTING before adaptive training. "
                f"best difference={critic_diff}"
            )

    print(
        f"  SELECTED TRANSFORM: "
        f"{best_mode}"
    )

    return (
        best_mode,
        best_metrics,
    )


# ======================================================================
# HISTORY
# ======================================================================

def write_history(
    path,
    rows,
):

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


# ======================================================================
# MAIN
# ======================================================================

def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--condition",
        required=True,
        choices=sorted(
            VALID_CONDITIONS
        ),
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=sorted(
            VALID_SEEDS
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()


    print(
        "=" * 110
    )

    print(
        "E11 current Adv-v2 component ablation"
    )

    print(
        "Ablation:",
        E11_ABLATION,
    )

    print(
        "Effective critic steps:",
        CRITIC_STEPS,
    )

    print(
        "Effective lambda_adv:",
        LAMBDA_ADV,
    )

    print(
        "Effective lambda_ref:",
        LAMBDA_REF,
    )

    print(
        "Effective lambda_zc_norm:",
        LAMBDA_ZC_NORM,
    )

    print(
        "Semantic authority: E3"
    )

    print(
        "Architecture substrate: E9"
    )

    print(
        "Project2 used: FALSE"
    )

    print(
        "=" * 110
    )


    set_seed(
        args.seed
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------------------
    # Locked protocol
    # ----------------------------------------------------------

    if not PROTOCOL_LOCK.exists():

        raise FileNotFoundError(
            PROTOCOL_LOCK
        )

    actual_lock_sha = (
        sha256_file(
            PROTOCOL_LOCK
        )
    )

    if (
        actual_lock_sha
        != EXPECTED_PROTOCOL_SHA
    ):

        raise RuntimeError(
            "E9_15 protocol lock changed.\n"
            f"expected="
            f"{EXPECTED_PROTOCOL_SHA}\n"
            f"actual={actual_lock_sha}"
        )

    # ----------------------------------------------------------
    # Chain
    # ----------------------------------------------------------

    critic_path = (
        E9
        / "04_RUNS"
        / "E9_14_LINEAR_CRITIC_V001"
        / args.condition
        / f"S{args.seed}"
        / "selected_critic_epoch10.pt"
    )

    critic_ckpt = (
        load_checkpoint(
            critic_path
        )
    )

    gate_path = Path(
        critic_ckpt[
            "gate_checkpoint"
        ]
    )

    gate_ckpt = (
        load_checkpoint(
            gate_path
        )
    )

    content_path = Path(
        gate_ckpt[
            "content_checkpoint"
        ]
    )

    stage1_path = Path(
        gate_ckpt[
            "stage1_checkpoint"
        ]
    )

    content_ckpt = (
        load_checkpoint(
            content_path
        )
    )

    stage1_ckpt = (
        load_checkpoint(
            stage1_path
        )
    )

    # ----------------------------------------------------------
    # Chain audits
    # ----------------------------------------------------------

    if int(
        critic_ckpt["epoch"]
    ) != 10:
        raise RuntimeError(
            "Critic must be epoch 10."
        )

    if int(
        gate_ckpt["epoch"]
    ) != 4:
        raise RuntimeError(
            "Gate must be epoch 4."
        )

    if int(
        content_ckpt["epoch"]
    ) != 5:
        raise RuntimeError(
            "Content must be epoch 5."
        )

    if int(
        stage1_ckpt["epoch"]
    ) != 4:
        raise RuntimeError(
            "Stage1 must be epoch 4."
        )

    for name, ckpt in [
        ("critic", critic_ckpt),
        ("gate", gate_ckpt),
        ("content", content_ckpt),
        ("stage1", stage1_ckpt),
    ]:

        if (
            ckpt.get(
                "condition"
            )
            != args.condition
        ):
            raise RuntimeError(
                f"{name}: condition mismatch"
            )

        if int(
            ckpt.get(
                "seed"
            )
        ) != args.seed:
            raise RuntimeError(
                f"{name}: seed mismatch"
            )

        if ckpt.get(
            "legacy_test_used",
            False,
        ):
            raise RuntimeError(
                f"{name}: legacy test flag TRUE"
            )

    if (
        "E9_11_GATE_ONLY_V002"
        not in str(gate_path)
    ):
        raise RuntimeError(
            "Canonical E9 gate must be V002."
        )

    verify_hash(
        gate_path,
        critic_ckpt.get(
            "gate_checkpoint_sha256"
        ),
        "gate",
    )

    verify_hash(
        content_path,
        gate_ckpt.get(
            "content_checkpoint_sha256"
        ),
        "content",
    )

    verify_hash(
        stage1_path,
        gate_ckpt.get(
            "stage1_checkpoint_sha256"
        ),
        "stage1",
    )

    # ----------------------------------------------------------
    # Input scale
    # ----------------------------------------------------------

    scale_stage1 = scalarize_scale(
        stage1_ckpt[
            "input_scale"
        ]
    )

    scale_content = scalarize_scale(
        content_ckpt[
            "input_scale"
        ]
    )

    if not np.allclose(
        scale_stage1,
        scale_content,
        rtol=1e-6,
        atol=1e-8,
    ):

        raise RuntimeError(
            "Stage1/content input_scale mismatch."
        )

    input_scale = (
        scale_content
    )

    # ----------------------------------------------------------
    # Labels
    # ----------------------------------------------------------

    (
        yp_train,
        yc_train,
        yp_val,
        yc_val,
    ) = build_labels()

    # ----------------------------------------------------------
    # Cache
    # ----------------------------------------------------------

    h_train_path = (
        CACHE_PATHS[
            args.condition
        ]["train"]
    )

    h_val_path = (
        CACHE_PATHS[
            args.condition
        ]["val"]
    )

    for p in [
        h_train_path,
        h_val_path,
    ]:

        if not p.exists():

            raise FileNotFoundError(
                p
            )

    # ----------------------------------------------------------
    # Modules
    # ----------------------------------------------------------

    wp = nn.Linear(
        H_DIM,
        REP_DIM,
        bias=False,
    )

    persona_classifier = (
        PersonaClassifier()
    )

    content_extractor = (
        ContentExtractor()
    )

    content_classifier = (
        ContentClassifier()
    )

    critic = (
        LinearPersonaCritic()
    )

    load_by_unique_shape(
        wp,
        stage1_ckpt[
            "wp_state_dict"
        ],
        "Wp",
    )

    load_by_unique_shape(
        persona_classifier,
        stage1_ckpt[
            "persona_classifier_state_dict"
        ],
        "PersonaClassifier",
    )

    load_by_unique_shape(
        content_extractor,
        content_ckpt[
            "content_extractor_state_dict"
        ],
        "ContentExtractor",
    )

    load_by_unique_shape(
        content_classifier,
        content_ckpt[
            "content_classifier_state_dict"
        ],
        "ContentClassifier",
    )

    load_by_unique_shape(
        critic,
        critic_ckpt[
            "model_state_dict"
        ],
        "LinearPersonaCritic",
    )

    gate_logits = nn.Parameter(
        gate_ckpt[
            "gate_logits"
        ]
        .detach()
        .clone()
        .float()
    )

    if tuple(
        gate_logits.shape
    ) != (REP_DIM,):

        raise RuntimeError(
            "Expected 128 gate logits."
        )

    # Stage-1 is frozen.
    for p in wp.parameters():
        p.requires_grad = False

    for p in (
        persona_classifier.parameters()
    ):
        p.requires_grad = False

    # ----------------------------------------------------------
    # Device
    # ----------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    wp.to(device)
    persona_classifier.to(device)
    content_extractor.to(device)
    content_classifier.to(device)
    critic.to(device)

    gate_logits = nn.Parameter(
        gate_logits.to(device)
    )


    # ----------------------------------------------------------
    # E11 FROZENGATE component switch.
    #
    # Keeping the parameter in an optimizer parameter group is
    # harmless when requires_grad=False; it receives no gradient
    # and therefore no optimizer update.
    # ----------------------------------------------------------

    if E11_ABLATION == "FROZENGATE":

        gate_logits.requires_grad_(
            False
        )

    else:

        gate_logits.requires_grad_(
            True
        )


    wp.eval()
    persona_classifier.eval()

    # ----------------------------------------------------------
    # Prior
    # ----------------------------------------------------------

    counts = np.bincount(
        yp_train,
        minlength=NUM_PERSONA,
    ).astype(
        np.float64
    )

    counts += 1e-8

    prior_np = (
        counts
        / counts.sum()
    )

    persona_prior = torch.tensor(
        prior_np,
        dtype=torch.float32,
        device=device,
    )

    # ----------------------------------------------------------
    # Recover exact E9 frozen-representation scaling
    # ----------------------------------------------------------

    transform_mode, \
        initial_val = (
            recover_scale_mode(
                h_val_path,
                yp_val,
                yc_val,
                input_scale,
                wp,
                persona_classifier,
                content_extractor,
                content_classifier,
                gate_logits,
                critic,
                persona_prior,
                critic_ckpt,
                gate_ckpt,
                device,
            )
        )

    # ----------------------------------------------------------
    # Final loaders
    # ----------------------------------------------------------

    train_dataset = (
        FrozenRepresentationDataset(
            h_train_path,
            yp_train,
            yc_train,
            transform_mode,
            input_scale,
        )
    )

    val_dataset = (
        FrozenRepresentationDataset(
            h_val_path,
            yp_val,
            yc_val,
            transform_mode,
            input_scale,
        )
    )

    generator = (
        torch.Generator()
    )

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # ----------------------------------------------------------
    # Trainability
    # ----------------------------------------------------------

    if any(
        p.requires_grad
        for p in wp.parameters()
    ):
        raise RuntimeError(
            "Wp unexpectedly trainable."
        )

    if any(
        p.requires_grad
        for p in
        persona_classifier.parameters()
    ):
        raise RuntimeError(
            "Persona teacher unexpectedly trainable."
        )

    # ----------------------------------------------------------
    # E11 gate-trainability invariant
    #
    # FULL-like variants require a trainable gate.
    # FROZENGATE deliberately requires a frozen gate.
    # ----------------------------------------------------------

    if E11_ABLATION == "FROZENGATE":

        if gate_logits.requires_grad:

            raise RuntimeError(
                "FROZENGATE gate unexpectedly trainable."
            )

    else:

        if not gate_logits.requires_grad:

            raise RuntimeError(
                "Gate unexpectedly frozen."
            )

    # ----------------------------------------------------------
    # Optimizers
    # ----------------------------------------------------------

    # ----------------------------------------------------------
    # E11 ablation-aware main optimizer
    #
    # Canonical FROZENGATE semantics:
    #   gate is frozen and excluded from optimization,
    #   while content extractor/classifier remain trainable.
    # ----------------------------------------------------------

    if E11_ABLATION == "FROZENGATE":

        gate_params = []

    else:

        gate_params = [
            gate_logits
        ]


    content_params = [
        *list(
            content_extractor.parameters()
        ),
        *list(
            content_classifier.parameters()
        ),
    ]


    if not content_params:

        raise RuntimeError(
            "No trainable content parameters."
        )


    main_params = (
        gate_params
        + content_params
    )


    main_optimizer_groups = []


    if gate_params:

        main_optimizer_groups.append(
            {
                "params":
                    gate_params,

                "lr":
                    GATE_LR,
            }
        )


    main_optimizer_groups.append(
        {
            "params":
                content_params,

            "lr":
                CONTENT_LR,
        }
    )


    main_optimizer = (
        torch.optim.AdamW(
            main_optimizer_groups,
            weight_decay=
                WEIGHT_DECAY,
        )
    )

    critic_optimizer = (
        torch.optim.AdamW(
            critic.parameters(),
            lr=CRITIC_LR,
            weight_decay=
                WEIGHT_DECAY,
        )
    )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "E9_16 ADAPTIVE ADV "
        "FROM FROZEN REPRESENTATIONS"
    )

    print(
        "=" * 110
    )

    print(
        "Condition:",
        args.condition,
    )

    print(
        "Seed:",
        args.seed,
    )

    print(
        "Device:",
        device,
    )

    print(
        "Transform:",
        transform_mode,
    )

    print(
        "Epochs:",
        EPOCHS,
        "FIXED",
    )

    print(
        "Critic steps:",
        CRITIC_STEPS,
    )

    print(
        "lambda_adv:",
        LAMBDA_ADV,
    )

    print(
        "lambda_ref:",
        LAMBDA_REF,
    )

    print(
        "lambda_zc_norm:",
        LAMBDA_ZC_NORM,
    )

    print(
        "Validation selection: FALSE"
    )

    print(
        "Legacy test used: FALSE"
    )

    print(
        "=" * 110
    )

    print(
        "Initial | "
        f"C={100*initial_val['content_accuracy']:.4f}% | "
        f"Critic={100*initial_val['critic_accuracy']:.4f}% | "
        f"CE={initial_val['critic_ce']:.6f} | "
        f"RefKL={initial_val['reference_kl']:.6f} | "
        f"zNorm={initial_val['zc_norm_mean']:.4f} | "
        f"alpha={initial_val['alpha_mean']:.4f}"
    )

    # ----------------------------------------------------------
    # Training
    # ----------------------------------------------------------

    history = []

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        totals = {
            "n": 0,
            "content_ce": 0.0,
            "content_acc": 0,
            "ref_kl": 0.0,
            "ref_acc": 0,
            "critic_ce": 0.0,
            "critic_acc": 0,
            "main_loss": 0.0,
            "zc_norm": 0.0,
        }

        for batch in train_loader:

            h = batch["h"].to(
                device,
                non_blocking=True,
            )

            yp = batch[
                "persona_label"
            ].to(
                device,
                non_blocking=True,
            )

            yc = batch[
                "content_label"
            ].to(
                device,
                non_blocking=True,
            )

            # ==================================================
            # STEP A — ADAPTIVE CRITIC
            # ==================================================

            content_extractor.train()
            content_classifier.train()

            critic.train()

            for p in critic.parameters():
                p.requires_grad = True

            critic_ce = None
            critic_logits = None

            for _ in range(
                CRITIC_STEPS
            ):

                critic_optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.no_grad():

                    critic_out = (
                        forward_model(
                            h,
                            wp,
                            persona_classifier,
                            content_extractor,
                            content_classifier,
                            gate_logits,
                        )
                    )

                    z_detached = (
                        critic_out[
                            "z_c_normalized"
                        ].detach()
                    )

                critic_logits = (
                    critic(
                        z_detached
                    )
                )

                critic_ce = (
                    F.cross_entropy(
                        critic_logits,
                        yp,
                    )
                )

                critic_ce.backward()

                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    GRAD_CLIP,
                )

                critic_optimizer.step()

            # ==================================================
            # STEP B — REPRESENTATION / MAIN MODEL
            # ==================================================

            content_extractor.train()
            content_classifier.train()

            critic.eval()

            for p in critic.parameters():
                p.requires_grad = False

            main_optimizer.zero_grad(
                set_to_none=True
            )

            out = forward_model(
                h,
                wp,
                persona_classifier,
                content_extractor,
                content_classifier,
                gate_logits,
            )

            content_ce = (
                F.cross_entropy(
                    out[
                        "content_logits"
                    ],
                    yc,
                )
            )

            norm_loss = (
                zc_norm_loss(
                    out["z_c"],
                    ZC_NORM_TARGET,
                )
            )

            ref_loss = (
                reference_prior_kl(
                    out[
                        "ref_persona_logits"
                    ],
                    persona_prior,
                )
            )

            adv_logits = (
                critic(
                    out[
                        "z_c_normalized"
                    ]
                )
            )

            adv_ce = (
                F.cross_entropy(
                    adv_logits,
                    yp,
                )
            )

            # ==================================================
            # E11 ZERO-STEP CRITIC DIAGNOSTICS
            #
            # Canonical E3 semantics require both NOADV and
            # FIXEDCRITIC to perform zero critic optimizer steps.
            #
            # The parent E9 logger expects critic_logits and
            # critic_ce to have been produced by the adaptive
            # critic-update loop. With CRITIC_STEPS == 0 that
            # loop is intentionally skipped.
            #
            # Reuse the frozen critic forward already computed
            # above ONLY for reporting metrics. No critic
            # optimizer step is performed here.
            # ==================================================

            if CRITIC_STEPS == 0:

                critic_logits = (
                    adv_logits.detach()
                )

                critic_ce = (
                    adv_ce.detach()
                )

            main_loss = (
                content_ce
                + LAMBDA_ZC_NORM
                * norm_loss
                + LAMBDA_REF
                * ref_loss
                - LAMBDA_ADV
                * adv_ce
            )

            main_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                GRAD_CLIP,
            )

            main_optimizer.step()

            for p in critic.parameters():
                p.requires_grad = True

            # ==================================================
            # LOGGING
            # ==================================================

            n = yp.size(0)

            totals["n"] += n

            totals[
                "content_ce"
            ] += (
                content_ce.item()
                * n
            )

            totals[
                "content_acc"
            ] += (
                (
                    out[
                        "content_logits"
                    ].argmax(1)
                    == yc
                )
                .sum()
                .item()
            )

            totals[
                "ref_kl"
            ] += (
                ref_loss.item()
                * n
            )

            totals[
                "ref_acc"
            ] += (
                (
                    out[
                        "ref_persona_logits"
                    ].argmax(1)
                    == yp
                )
                .sum()
                .item()
            )

            totals[
                "critic_ce"
            ] += (
                critic_ce.item()
                * n
            )

            totals[
                "critic_acc"
            ] += (
                (
                    critic_logits.argmax(1)
                    == yp
                )
                .sum()
                .item()
            )

            totals[
                "main_loss"
            ] += (
                main_loss.item()
                * n
            )

            totals[
                "zc_norm"
            ] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        # ------------------------------------------------------
        # Validation is monitoring only.
        # ------------------------------------------------------

        val = evaluate(
            val_loader,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            gate_logits,
            critic,
            persona_prior,
            device,
        )

        n_total = totals["n"]

        alpha = torch.sigmoid(
            gate_logits.detach()
        )

        row = {
            "epoch": epoch,
            "condition":
                args.condition,
            "seed":
                args.seed,

            "train_content_accuracy":
                totals[
                    "content_acc"
                ] / n_total,

            "train_content_ce":
                totals[
                    "content_ce"
                ] / n_total,

            "train_reference_accuracy":
                totals[
                    "ref_acc"
                ] / n_total,

            "train_reference_kl":
                totals[
                    "ref_kl"
                ] / n_total,

            "train_critic_accuracy":
                totals[
                    "critic_acc"
                ] / n_total,

            "train_critic_ce":
                totals[
                    "critic_ce"
                ] / n_total,

            "train_main_loss":
                totals[
                    "main_loss"
                ] / n_total,

            "train_zc_norm":
                totals[
                    "zc_norm"
                ] / n_total,

            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_content_ce":
                val[
                    "content_ce"
                ],

            "val_reference_accuracy":
                val[
                    "reference_accuracy"
                ],

            "val_reference_kl":
                val[
                    "reference_kl"
                ],

            "val_critic_accuracy":
                val[
                    "critic_accuracy"
                ],

            "val_critic_ce":
                val[
                    "critic_ce"
                ],

            "val_main_loss":
                val[
                    "main_loss"
                ],

            "val_zc_norm":
                val[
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
        }

        history.append(row)

        write_history(
            args.output_dir
            / "training_history_adaptive_adv.csv",
            history,
        )

        checkpoint_payload = {

            "experiment":
                "E9_16_ADAPTIVE_ADV",

            "version":
                "V001",

            "stage":
                "adaptive_adversarial_refinement",

            "condition":
                args.condition,

            "seed":
                args.seed,

            "epoch":
                epoch,

            "input_transform":
                transform_mode,

            "input_scale":
                input_scale,

            "wp_state_dict":
                wp.state_dict(),

            "persona_classifier_state_dict":
                persona_classifier.state_dict(),

            "gate_logits":
                gate_logits.detach().cpu(),

            "content_extractor_state_dict":
                content_extractor.state_dict(),

            "content_classifier_state_dict":
                content_classifier.state_dict(),

            "critic_state_dict":
                critic.state_dict(),

            "epoch_metrics":
                row,

            "initial_validation":
                initial_val,

            "stage1_checkpoint":
                str(stage1_path),

            "stage1_checkpoint_sha256":
                sha256_file(
                    stage1_path
                ),

            "content_checkpoint":
                str(content_path),

            "content_checkpoint_sha256":
                sha256_file(
                    content_path
                ),

            "gate_checkpoint":
                str(gate_path),

            "gate_checkpoint_sha256":
                sha256_file(
                    gate_path
                ),

            "critic_checkpoint":
                str(critic_path),

            "critic_checkpoint_sha256":
                sha256_file(
                    critic_path
                ),

            "adaptive_protocol_lock":
                str(PROTOCOL_LOCK),

            "adaptive_protocol_lock_sha256":
                actual_lock_sha,

            "config": {
                "epochs":
                    EPOCHS,
                "batch_size":
                    BATCH_SIZE,
                "critic_steps":
                    CRITIC_STEPS,
                "gate_lr":
                    GATE_LR,
                "content_lr":
                    CONTENT_LR,
                "critic_lr":
                    CRITIC_LR,
                "weight_decay":
                    WEIGHT_DECAY,
                "grad_clip":
                    GRAD_CLIP,
                "lambda_adv":
                    LAMBDA_ADV,
                "lambda_ref":
                    LAMBDA_REF,
                "lambda_zc_norm":
                    LAMBDA_ZC_NORM,
                "zc_norm_target":
                    ZC_NORM_TARGET,
            },

            "validation_used_for_selection":
                False,

            "legacy_test_used":
                False,

            "post_test_retuning":
                False,
        }


        # ------------------------------------------------------
        # E11 explicit provenance / semantic metadata
        # ------------------------------------------------------

        checkpoint_payload[
            "experiment"
        ] = (
            "E11_CURRENT_ADVV2_COMPONENT_ABLATION"
        )

        checkpoint_payload[
            "e11_ablation"
        ] = E11_ABLATION

        checkpoint_payload[
            "e11_semantic_lock_sha256"
        ] = E11_SEMANTIC_LOCK_SHA256

        checkpoint_payload[
            "e11_artifact_manifest_sha256"
        ] = E11_ARTIFACT_MANIFEST_SHA256

        checkpoint_payload[
            "e11_parent_e9_trainer_sha256"
        ] = E11_PARENT_E9_SHA256

        checkpoint_payload[
            "e11_full_reference_retrained"
        ] = False


        checkpoint_payload[
            "e11_zero_step_critic_diagnostics"
        ] = E11_ZERO_STEP_CRITIC_DIAGNOSTICS


        checkpoint_payload[
            "e11_gate_in_optimizer"
        ] = bool(
            len(gate_params) > 0
        )

        checkpoint_payload[
            "e11_content_parameter_count"
        ] = int(
            len(content_params)
        )

        checkpoint_payload[
            "e11_project2_used"
        ] = False

        checkpoint_payload[
            "e11_old_e10_used"
        ] = False

        checkpoint_payload[
            "e11_effective_semantics"
        ] = {
            "critic_steps":
                CRITIC_STEPS,

            "lambda_adv":
                LAMBDA_ADV,

            "lambda_ref":
                LAMBDA_REF,

            "lambda_zc_norm":
                LAMBDA_ZC_NORM,

            "gate_trainable":
                bool(
                    gate_logits.requires_grad
                ),
        }


        epoch_path = (
            args.output_dir
            / (
                f"epoch_{epoch:02d}"
                "_adaptive_adv.pt"
            )
        )

        torch.save(
            checkpoint_payload,
            epoch_path,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"ValC="
            f"{100*row['val_content_accuracy']:.4f}% | "
            f"ValCritic="
            f"{100*row['val_critic_accuracy']:.4f}% | "
            f"CriticCE="
            f"{row['val_critic_ce']:.6f} | "
            f"RefKL="
            f"{row['val_reference_kl']:.6f} | "
            f"zNorm="
            f"{row['val_zc_norm']:.4f} | "
            f"alpha="
            f"{row['alpha_mean']:.4f}"
        )

    # ----------------------------------------------------------
    # Fixed epoch-3 final checkpoint.
    # NOT validation selected.
    # ----------------------------------------------------------

    final_source = (
        args.output_dir
        / "epoch_03_adaptive_adv.pt"
    )

    final_path = (
        args.output_dir
        / "selected_adaptive_epoch03.pt"
    )

    shutil.copy2(
        final_source,
        final_path,
    )

    final_sha = sha256_file(
        final_path
    )

    summary = {

        "experiment":
            "E9_16_ADAPTIVE_ADV",

        "version":
            "V001",

        "condition":
            args.condition,

        "seed":
            args.seed,

        "fixed_selected_epoch":
            3,

        "validation_used_for_selection":
            False,

        "legacy_test_used":
            False,

        "input_transform":
            transform_mode,

        "initial_validation":
            initial_val,

        "final_validation":
            history[-1],

        "final_checkpoint":
            str(final_path),

        "final_checkpoint_sha256":
            final_sha,

        "protocol_lock_sha256":
            actual_lock_sha,
    }


    summary[
        "experiment"
    ] = (
        "E11_CURRENT_ADVV2_COMPONENT_ABLATION"
    )

    summary[
        "e11_ablation"
    ] = E11_ABLATION

    summary[
        "e11_semantic_lock_sha256"
    ] = E11_SEMANTIC_LOCK_SHA256

    summary[
        "e11_artifact_manifest_sha256"
    ] = E11_ARTIFACT_MANIFEST_SHA256

    summary[
        "e11_parent_e9_trainer_sha256"
    ] = E11_PARENT_E9_SHA256

    summary[
        "e11_effective_critic_steps"
    ] = CRITIC_STEPS

    summary[
        "e11_effective_lambda_adv"
    ] = LAMBDA_ADV

    summary[
        "e11_effective_lambda_ref"
    ] = LAMBDA_REF

    summary[
        "e11_effective_lambda_zc_norm"
    ] = LAMBDA_ZC_NORM

    summary[
        "e11_gate_trainable"
    ] = bool(
        gate_logits.requires_grad
    )

    summary[
        "project2_used"
    ] = False

    summary[
        "old_e10_used"
    ] = False


    (
        args.output_dir
        / "adaptive_adv_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    print(
        "=" * 110
    )

    print(
        "RUN COMPLETE | "
        f"{args.condition} | "
        f"S{args.seed} | "
        "FIXED EPOCH 3"
    )

    print(
        "Final checkpoint:",
        final_path,
    )

    print(
        "SHA:",
        final_sha,
    )

    print(
        "VALIDATION USED FOR SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print(
        "=" * 110
    )


if __name__ == "__main__":
    main()
