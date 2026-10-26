#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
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

OLD_STAGE_B = Path(
    "/data/mtech/Varun/Project2/"
    "final_selected_model_component_ablation_distilbert_k200/"
    "training/train_stage_b.py"
)

EXPECTED_OLD_STAGE_B_SHA = (
    "10ad8d1b925b6d0f568b9ac0823e95b3"
    "56ce5764609b056d71e40ae39c476436"
)

STAGE_A_ROOT = (
    E10
    / "04_RUNS"
    / "E10_01_STAGE_A_FROZEN_REP_V001"
)

LABEL_ROOT = (
    E10
    / "05_CACHE"
    / "E10_00_ALIGNED_LABELS_V001"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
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


VARIANTS = {

    "full": {
        "stage_a_recipe": "common",
        "adversary_steps": 5,
        "lambda_confusion": 0.003,
        "lambda_hsic": 0.005,
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_adv": {
        "stage_a_recipe": "common",
        "adversary_steps": 0,
        "lambda_confusion": 0.0,
        "lambda_hsic": 0.005,
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_orth": {
        "stage_a_recipe": "no_orth",
        "adversary_steps": 5,
        "lambda_confusion": 0.003,
        "lambda_hsic": 0.005,
        "lambda_content": 0.40,
        "lambda_orth": 0.0,
        "lambda_zc_norm": 0.010,
    },

    "no_hsic": {
        "stage_a_recipe": "common",
        "adversary_steps": 5,
        "lambda_confusion": 0.003,
        "lambda_hsic": 0.0,
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_content": {
        "stage_a_recipe": "no_content",
        "adversary_steps": 5,
        "lambda_confusion": 0.003,
        "lambda_hsic": 0.005,
        "lambda_content": 0.0,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_zc_norm": {
        "stage_a_recipe": "no_zc_norm",
        "adversary_steps": 5,
        "lambda_confusion": 0.003,
        "lambda_hsic": 0.005,
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.0,
    },
}


# ============================================================
# BASIC UTILITIES
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_historical_stage_b():

    spec = importlib.util.spec_from_file_location(
        "historical_stage_b",
        OLD_STAGE_B,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# DATA
# ============================================================

class FrozenRepDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        h_path,
        persona_path,
        content_path,
    ):

        self.h = np.load(
            h_path,
            mmap_mode="r",
        )

        self.persona = np.load(
            persona_path,
            mmap_mode="r",
        )

        self.content = np.load(
            content_path,
            mmap_mode="r",
        )

        if not (
            len(self.h)
            == len(self.persona)
            == len(self.content)
        ):
            raise RuntimeError(
                "Frozen H / label alignment mismatch."
            )

    def __len__(self):
        return len(self.h)

    def __getitem__(self, i):

        return {
            "h":
                torch.tensor(
                    self.h[i],
                    dtype=torch.float32,
                ),

            "persona":
                torch.tensor(
                    int(self.persona[i]),
                    dtype=torch.long,
                ),

            "content":
                torch.tensor(
                    int(self.content[i]),
                    dtype=torch.long,
                ),
        }


# ============================================================
# EXACT HEAD ARCHITECTURE
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim,
    ):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                input_dim,
            ),
            nn.ReLU(),
            nn.Linear(
                input_dim,
                output_dim,
            ),
        )

    def forward(self, x):
        return self.net(x)


class MLPAdversary(nn.Module):

    def __init__(
        self,
        dim,
        num_classes,
    ):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(
                dim,
                num_classes,
            ),
        )

    def forward(self, x):
        return self.net(x)


class LinearAdversary(nn.Module):

    def __init__(
        self,
        dim,
        num_classes,
    ):

        super().__init__()

        self.net = nn.Linear(
            dim,
            num_classes,
        )

    def forward(self, x):
        return self.net(x)


class FrozenRepresentationStageB(nn.Module):

    def __init__(
        self,
        input_dim=768,
        rep_dim=128,
        kp=200,
        kc=50,
    ):

        super().__init__()

        self.persona_proj = ProjectionHead(
            input_dim,
            rep_dim,
        )

        self.content_proj = ProjectionHead(
            input_dim,
            rep_dim,
        )

        self.persona_classifier = nn.Linear(
            rep_dim,
            kp,
        )

        self.content_classifier = nn.Linear(
            rep_dim,
            kc,
        )

        self.mlp_adversary = MLPAdversary(
            rep_dim,
            kp,
        )

        self.linear_adversary = LinearAdversary(
            rep_dim,
            kp,
        )

    def forward_base(self, h):

        z_p = self.persona_proj(h)

        z_c = self.content_proj(h)

        z_c_normalized = F.normalize(
            z_c,
            p=2,
            dim=1,
            eps=1e-12,
        )

        return {
            "h":
                h,

            "z_p":
                z_p,

            "z_c":
                z_c,

            "z_c_normalized":
                z_c_normalized,

            "persona_logits":
                self.persona_classifier(
                    z_p
                ),

            "content_logits":
                self.content_classifier(
                    z_c_normalized
                ),
        }

    def forward(self, h):
        return self.forward_base(h)

    def adversary_logits(
        self,
        z_c_normalized,
    ):

        return {
            "mlp":
                self.mlp_adversary(
                    z_c_normalized
                ),

            "linear":
                self.linear_adversary(
                    z_c_normalized
                ),
        }


def set_adversary_requires_grad(
    model,
    value,
):

    for p in (
        model
        .mlp_adversary
        .parameters()
    ):
        p.requires_grad = value

    for p in (
        model
        .linear_adversary
        .parameters()
    ):
        p.requires_grad = value


# ============================================================
# WARM START
# ============================================================

EXPECTED_ADV_MISSING = {
    "mlp_adversary.net.0.weight",
    "mlp_adversary.net.0.bias",
    "mlp_adversary.net.3.weight",
    "mlp_adversary.net.3.bias",
    "linear_adversary.net.weight",
    "linear_adversary.net.bias",
}


def load_warm_start(
    model,
    path,
    architecture,
    seed,
    recipe,
):

    ckpt = torch.load(
        path,
        map_location="cpu",
    )

    if (
        ckpt.get("architecture")
        != architecture
    ):
        raise RuntimeError(
            "Warm-start architecture mismatch."
        )

    if int(
        ckpt.get("seed")
    ) != seed:
        raise RuntimeError(
            "Warm-start seed mismatch."
        )

    if (
        ckpt.get("recipe")
        != recipe
    ):
        raise RuntimeError(
            "Warm-start recipe mismatch."
        )

    if (
        ckpt.get(
            "protocol_lock_sha256"
        )
        != EXPECTED_LOCK_SHA
    ):
        raise RuntimeError(
            "Warm-start protocol SHA mismatch."
        )

    state = ckpt[
        "model_state_dict"
    ]

    missing, unexpected = (
        model.load_state_dict(
            state,
            strict=False,
        )
    )

    if set(missing) != EXPECTED_ADV_MISSING:
        raise RuntimeError(
            "Unexpected warm-start missing keys: "
            f"{missing}"
        )

    if unexpected:
        raise RuntimeError(
            "Unexpected warm-start keys: "
            f"{unexpected}"
        )

    return ckpt


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    device,
    config,
    prior_probs,
    historical,
):

    model.eval()

    sums = {
        "persona_loss": 0.0,
        "content_loss": 0.0,
        "adv_predict_loss": 0.0,
        "adv_confusion_loss": 0.0,
        "hsic_loss": 0.0,
        "orth_loss": 0.0,
        "zc_norm_loss": 0.0,
        "total_loss": 0.0,
        "zc_norm_sum": 0.0,
    }

    persona_correct = 0
    content_correct = 0
    total = 0

    for batch in loader:

        h = batch["h"].to(
            device,
            non_blocking=True,
        )

        y_p = batch["persona"].to(
            device,
            non_blocking=True,
        )

        y_c = batch["content"].to(
            device,
            non_blocking=True,
        )

        out = model.forward_base(h)

        adv_logits = (
            model.adversary_logits(
                out[
                    "z_c_normalized"
                ]
            )
        )

        persona_loss = F.cross_entropy(
            out["persona_logits"],
            y_p,
        )

        content_loss = F.cross_entropy(
            out["content_logits"],
            y_c,
        )

        adv_predict = (
            historical
            .adversary_prediction_loss(
                adv_logits,
                y_p,
            )
        )

        adv_confusion = (
            historical
            .adversary_confusion_loss(
                adv_logits,
                prior_probs,
            )
        )

        hsic = (
            historical
            .normalized_hsic_rbf_delta(
                out[
                    "z_c_normalized"
                ],
                y_p,
                sigma=1.0,
            )
        )

        orth = (
            historical
            .orthogonality_loss(
                out["z_p"],
                out["z_c"],
            )
        )

        norm = (
            historical
            .zc_norm_loss(
                out["z_c"],
                1.0,
            )
        )

        total_loss = (
            persona_loss
            + config[
                "lambda_content"
            ] * content_loss
            + config[
                "lambda_confusion"
            ] * adv_confusion
            + config[
                "lambda_hsic"
            ] * hsic
            + config[
                "lambda_orth"
            ] * orth
            + config[
                "lambda_zc_norm"
            ] * norm
        )

        bs = h.size(0)

        total += bs

        persona_correct += (
            out[
                "persona_logits"
            ]
            .argmax(dim=1)
            .eq(y_p)
            .sum()
            .item()
        )

        content_correct += (
            out[
                "content_logits"
            ]
            .argmax(dim=1)
            .eq(y_c)
            .sum()
            .item()
        )

        values = {
            "persona_loss":
                persona_loss,

            "content_loss":
                content_loss,

            "adv_predict_loss":
                adv_predict,

            "adv_confusion_loss":
                adv_confusion,

            "hsic_loss":
                hsic,

            "orth_loss":
                orth,

            "zc_norm_loss":
                norm,

            "total_loss":
                total_loss,
        }

        for key, value in values.items():

            sums[key] += (
                float(
                    value.item()
                )
                * bs
            )

        sums[
            "zc_norm_sum"
        ] += (
            torch.norm(
                out["z_c"],
                p=2,
                dim=1,
            )
            .sum()
            .item()
        )

    result = {
        key:
            value
            / max(total, 1)
        for key, value
        in sums.items()
    }

    result[
        "persona_accuracy"
    ] = (
        persona_correct
        / max(total, 1)
    )

    result[
        "content_accuracy"
    ] = (
        content_correct
        / max(total, 1)
    )

    result[
        "zc_norm_mean"
    ] = result.pop(
        "zc_norm_sum"
    )

    return result


# ============================================================
# REPRESENTATION EXTRACTION + MINI PROBES
# ============================================================

@torch.no_grad()
def extract_subset(
    model,
    h_array,
    indices,
    device,
    batch_size=512,
):

    model.eval()

    h_parts = []
    zc_parts = []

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

        h = torch.tensor(
            h_np,
            dtype=torch.float32,
            device=device,
        )

        out = model.forward_base(h)

        h_parts.append(
            h.detach()
            .cpu()
            .numpy()
        )

        zc_parts.append(
            out[
                "z_c_normalized"
            ]
            .detach()
            .cpu()
            .numpy()
        )

    return (
        np.concatenate(
            h_parts,
            axis=0,
        ),
        np.concatenate(
            zc_parts,
            axis=0,
        ),
    )


def run_epoch_external(
    model,
    train_h,
    val_h,
    train_persona,
    val_persona,
    train_content,
    val_content,
    train_idx,
    val_idx,
    historical,
    device,
):

    raw_train, zc_train = (
        extract_subset(
            model,
            train_h,
            train_idx,
            device,
        )
    )

    raw_val, zc_val = (
        extract_subset(
            model,
            val_h,
            val_idx,
            device,
        )
    )

    raw_persona = (
        historical.run_probe_suite(
            raw_train,
            train_persona[
                train_idx
            ],
            raw_val,
            val_persona[
                val_idx
            ],
        )
    )

    zc_persona = (
        historical.run_probe_suite(
            zc_train,
            train_persona[
                train_idx
            ],
            zc_val,
            val_persona[
                val_idx
            ],
        )
    )

    zc_content = (
        historical.run_probe_suite(
            zc_train,
            train_content[
                train_idx
            ],
            zc_val,
            val_content[
                val_idx
            ],
        )
    )

    raw_leak = float(
        raw_persona[
            "MaxAccuracy"
        ]
    )

    zc_leak = float(
        zc_persona[
            "MaxAccuracy"
        ]
    )

    zc_content_acc = float(
        zc_content[
            "MaxAccuracy"
        ]
    )

    reduction = (
        raw_leak
        - zc_leak
    )

    score = (
        zc_content_acc
        - zc_leak
        + 0.25 * reduction
    )

    return {
        "raw_encoder_leakage_accuracy":
            raw_leak,

        "normalized_zc_leakage_accuracy":
            zc_leak,

        "normalized_zc_content_accuracy":
            zc_content_acc,

        "leakage_reduction_vs_raw":
            reduction,

        "score":
            score,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--architecture",
        required=True,
        choices=[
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

    parser.add_argument(
        "--variant",
        required=True,
        choices=list(
            VARIANTS.keys()
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOCK AUDIT
    # ========================================================

    if sha256_file(
        LOCK
    ) != EXPECTED_LOCK_SHA:

        raise RuntimeError(
            "E10 protocol lock SHA mismatch."
        )

    if sha256_file(
        OLD_STAGE_B
    ) != EXPECTED_OLD_STAGE_B_SHA:

        raise RuntimeError(
            "Historical Stage-B SHA mismatch."
        )

    config = VARIANTS[
        args.variant
    ]

    warm_recipe = config[
        "stage_a_recipe"
    ]

    warm_path = (
        STAGE_A_ROOT
        / args.architecture
        / f"S{args.seed}"
        / warm_recipe
        / "best_tradeoff_model.pt"
    )

    if not warm_path.exists():

        raise FileNotFoundError(
            warm_path
        )

    set_seed(
        args.seed
    )

    historical = (
        load_historical_stage_b()
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    arch_paths = ARCH_PATHS[
        args.architecture
    ]

    train_persona_path = (
        LABEL_ROOT
        / "train_persona.npy"
    )

    val_persona_path = (
        LABEL_ROOT
        / "val_persona.npy"
    )

    train_content_path = (
        LABEL_ROOT
        / "train_content.npy"
    )

    val_content_path = (
        LABEL_ROOT
        / "val_content.npy"
    )

    train_dataset = FrozenRepDataset(
        arch_paths["train"],
        train_persona_path,
        train_content_path,
    )

    val_dataset = FrozenRepDataset(
        arch_paths["val"],
        val_persona_path,
        val_content_path,
    )

    train_persona = np.load(
        train_persona_path,
        mmap_mode="r",
    )

    val_persona = np.load(
        val_persona_path,
        mmap_mode="r",
    )

    train_content = np.load(
        train_content_path,
        mmap_mode="r",
    )

    val_content = np.load(
        val_content_path,
        mmap_mode="r",
    )

    train_h = np.load(
        arch_paths["train"],
        mmap_mode="r",
    )

    val_h = np.load(
        arch_paths["val"],
        mmap_mode="r",
    )

    # Historical selection-index semantics.
    probe_train_idx = np.asarray(
        historical.sample_indices(
            len(train_dataset),
            5000,
            args.seed + 17,
        ),
        dtype=np.int64,
    )

    probe_val_idx = np.asarray(
        historical.sample_indices(
            len(val_dataset),
            2000,
            args.seed + 1017,
        ),
        dtype=np.int64,
    )

    np.save(
        args.output_dir
        / "epoch_probe_train_indices.npy",
        probe_train_idx,
    )

    np.save(
        args.output_dir
        / "epoch_probe_val_indices.npy",
        probe_val_idx,
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = FrozenRepresentationStageB(
        input_dim=768,
        rep_dim=128,
        kp=200,
        kc=50,
    ).to(device)

    warm_ckpt = load_warm_start(
        model,
        warm_path,
        args.architecture,
        args.seed,
        warm_recipe,
    )

    # Exact historical prior construction.
    prior_probs = (
        historical.make_prior(
            train_persona.tolist(),
            200,
        )
        .to(device)
    )

    adv_params = (
        list(
            model
            .mlp_adversary
            .parameters()
        )
        +
        list(
            model
            .linear_adversary
            .parameters()
        )
    )

    adv_ids = {
        id(p)
        for p in adv_params
    }

    main_params = [
        p
        for p in model.parameters()
        if id(p) not in adv_ids
    ]

    main_optimizer = torch.optim.AdamW(
        main_params,
        lr=1e-5,
        weight_decay=0.01,
    )

    adv_optimizer = torch.optim.AdamW(
        adv_params,
        lr=5e-5,
        weight_decay=0.01,
    )

    print("=" * 145)
    print(
        "E10_03 — FROZEN-REP STAGE B COMPONENT ABLATION"
    )
    print("=" * 145)

    print(
        "Architecture       :",
        args.architecture,
    )

    print(
        "Seed               :",
        args.seed,
    )

    print(
        "Variant            :",
        args.variant,
    )

    print(
        "Warm Stage-A recipe:",
        warm_recipe,
    )

    print(
        "Warm Stage-A epoch :",
        warm_ckpt.get(
            "best_epoch"
        ),
    )

    print(
        "Device             :",
        device,
    )

    print(
        "adversary_steps    :",
        config[
            "adversary_steps"
        ],
    )

    print(
        "lambda_confusion   :",
        config[
            "lambda_confusion"
        ],
    )

    print(
        "lambda_hsic        :",
        config[
            "lambda_hsic"
        ],
    )

    print(
        "lambda_content     :",
        config[
            "lambda_content"
        ],
    )

    print(
        "lambda_orth        :",
        config[
            "lambda_orth"
        ],
    )

    print(
        "lambda_zc_norm     :",
        config[
            "lambda_zc_norm"
        ],
    )

    print(
        "Input transform    : IDENTITY"
    )

    print(
        "Backbone training  : FALSE"
    )

    print(
        "Legacy test        : FALSE"
    )

    print("=" * 145)

    history = []

    best_score = -math.inf
    best_epoch = None

    for epoch in range(
        1,
        7,
    ):

        train_sums = {
            "persona_loss": 0.0,
            "content_loss": 0.0,
            "adv_predict_loss": 0.0,
            "adv_confusion_loss": 0.0,
            "hsic_loss": 0.0,
            "orth_loss": 0.0,
            "zc_norm_loss": 0.0,
            "total_loss": 0.0,
            "zc_norm_sum": 0.0,
        }

        total = 0

        for batch in train_loader:

            h = batch["h"].to(
                device,
                non_blocking=True,
            )

            y_p = batch["persona"].to(
                device,
                non_blocking=True,
            )

            y_c = batch["content"].to(
                device,
                non_blocking=True,
            )

            # ==================================================
            # Step A — train adversaries on detached normalized zc
            # ==================================================

            set_adversary_requires_grad(
                model,
                True,
            )

            model.eval()

            for _ in range(
                config[
                    "adversary_steps"
                ]
            ):

                with torch.no_grad():

                    base_out = (
                        model.forward_base(
                            h
                        )
                    )

                    zc_detached = (
                        base_out[
                            "z_c_normalized"
                        ]
                        .detach()
                    )

                adv_logits = (
                    model.adversary_logits(
                        zc_detached
                    )
                )

                adv_loss = (
                    historical
                    .adversary_prediction_loss(
                        adv_logits,
                        y_p,
                    )
                )

                adv_optimizer.zero_grad(
                    set_to_none=True
                )

                adv_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    adv_params,
                    max_norm=1.0,
                )

                adv_optimizer.step()

            # ==================================================
            # Step B — main representation update
            # ==================================================

            set_adversary_requires_grad(
                model,
                False,
            )

            model.train()

            out = model.forward_base(h)

            adv_logits = (
                model.adversary_logits(
                    out[
                        "z_c_normalized"
                    ]
                )
            )

            persona_loss = (
                F.cross_entropy(
                    out[
                        "persona_logits"
                    ],
                    y_p,
                )
            )

            content_loss = (
                F.cross_entropy(
                    out[
                        "content_logits"
                    ],
                    y_c,
                )
            )

            adv_predict = (
                historical
                .adversary_prediction_loss(
                    adv_logits,
                    y_p,
                )
            )

            adv_confusion = (
                historical
                .adversary_confusion_loss(
                    adv_logits,
                    prior_probs,
                )
            )

            hsic = (
                historical
                .normalized_hsic_rbf_delta(
                    out[
                        "z_c_normalized"
                    ],
                    y_p,
                    sigma=1.0,
                )
            )

            orth = (
                historical
                .orthogonality_loss(
                    out["z_p"],
                    out["z_c"],
                )
            )

            norm = (
                historical
                .zc_norm_loss(
                    out["z_c"],
                    1.0,
                )
            )

            total_loss = (
                persona_loss
                + config[
                    "lambda_content"
                ]
                * content_loss
                + config[
                    "lambda_confusion"
                ]
                * adv_confusion
                + config[
                    "lambda_hsic"
                ]
                * hsic
                + config[
                    "lambda_orth"
                ]
                * orth
                + config[
                    "lambda_zc_norm"
                ]
                * norm
            )

            main_optimizer.zero_grad(
                set_to_none=True
            )

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                max_norm=1.0,
            )

            main_optimizer.step()

            bs = h.size(0)

            total += bs

            metrics = {
                "persona_loss":
                    persona_loss,

                "content_loss":
                    content_loss,

                "adv_predict_loss":
                    adv_predict,

                "adv_confusion_loss":
                    adv_confusion,

                "hsic_loss":
                    hsic,

                "orth_loss":
                    orth,

                "zc_norm_loss":
                    norm,

                "total_loss":
                    total_loss,
            }

            for key, value in (
                metrics.items()
            ):

                train_sums[
                    key
                ] += (
                    float(
                        value.item()
                    )
                    * bs
                )

            train_sums[
                "zc_norm_sum"
            ] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        set_adversary_requires_grad(
            model,
            True,
        )

        train_record = {
            f"train_{key}":
                value
                / max(total, 1)
            for key, value
            in train_sums.items()
        }

        train_record[
            "train_zc_norm_mean"
        ] = train_record.pop(
            "train_zc_norm_sum"
        )

        val = validate(
            model,
            val_loader,
            device,
            config,
            prior_probs,
            historical,
        )

        external = run_epoch_external(
            model,
            train_h,
            val_h,
            train_persona,
            val_persona,
            train_content,
            val_content,
            probe_train_idx,
            probe_val_idx,
            historical,
            device,
        )

        record = {
            "epoch":
                epoch,

            "architecture":
                args.architecture,

            "seed":
                args.seed,

            "variant":
                args.variant,

            **train_record,

            "val_persona_accuracy":
                val[
                    "persona_accuracy"
                ],

            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_adv_predict_loss":
                val[
                    "adv_predict_loss"
                ],

            "val_adv_confusion_loss":
                val[
                    "adv_confusion_loss"
                ],

            "val_hsic_loss":
                val[
                    "hsic_loss"
                ],

            "val_orth_loss":
                val[
                    "orth_loss"
                ],

            "val_zc_norm_mean":
                val[
                    "zc_norm_mean"
                ],

            **external,
        }

        history.append(
            record
        )

        print(
            f"Epoch {epoch:02d} | "
            f"loss="
            f"{train_record['train_total_loss']:.4f} | "
            f"valP="
            f"{val['persona_accuracy']*100:.2f}% | "
            f"valC="
            f"{val['content_accuracy']*100:.2f}% | "
            f"miniP="
            f"{external['normalized_zc_leakage_accuracy']*100:.2f}% | "
            f"miniC="
            f"{external['normalized_zc_content_accuracy']*100:.2f}% | "
            f"advPred="
            f"{val['adv_predict_loss']:.4f} | "
            f"advConf="
            f"{val['adv_confusion_loss']:.4f} | "
            f"norm="
            f"{val['zc_norm_mean']:.4f} | "
            f"score="
            f"{external['score']:.6f}",
            flush=True,
        )

        if (
            external["score"]
            > best_score
        ):

            best_score = (
                external["score"]
            )

            best_epoch = epoch

            torch.save(
                {
                    "experiment":
                        "E10",

                    "stage":
                        "B",

                    "version":
                        "V001",

                    "architecture":
                        args.architecture,

                    "seed":
                        args.seed,

                    "variant":
                        args.variant,

                    "warm_stage_a_recipe":
                        warm_recipe,

                    "warm_stage_a_path":
                        str(warm_path),

                    "warm_stage_a_sha256":
                        sha256_file(
                            warm_path
                        ),

                    "epoch":
                        epoch,

                    "best_epoch":
                        epoch,

                    "best_score":
                        best_score,

                    "model_state_dict":
                        model.state_dict(),

                    "config":
                        config,

                    "input_transform":
                        "identity",

                    "backbone_training":
                        False,

                    "protocol_lock_sha256":
                        EXPECTED_LOCK_SHA,

                    "historical_stage_b_sha256":
                        EXPECTED_OLD_STAGE_B_SHA,

                    "selection_metrics":
                        external,

                    "legacy_test_used":
                        False,
                },

                args.output_dir
                / "best_tradeoff_model.pt",
            )

    history_path = (
        args.output_dir
        / "history.csv"
    )

    with history_path.open(
        "w",
        newline="",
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

    summary = {
        "experiment":
            "E10",

        "stage":
            "B",

        "version":
            "V001",

        "architecture":
            args.architecture,

        "seed":
            args.seed,

        "variant":
            args.variant,

        "warm_stage_a_recipe":
            warm_recipe,

        "warm_stage_a_path":
            str(warm_path),

        "best_epoch":
            best_epoch,

        "best_score":
            best_score,

        "epochs":
            6,

        "adversary_steps":
            config[
                "adversary_steps"
            ],

        "lambda_confusion":
            config[
                "lambda_confusion"
            ],

        "lambda_hsic":
            config[
                "lambda_hsic"
            ],

        "lambda_content":
            config[
                "lambda_content"
            ],

        "lambda_orth":
            config[
                "lambda_orth"
            ],

        "lambda_zc_norm":
            config[
                "lambda_zc_norm"
            ],

        "input_transform":
            "identity",

        "backbone_training":
            False,

        "protocol_lock_sha256":
            EXPECTED_LOCK_SHA,

        "legacy_test_used":
            False,
    }

    (
        args.output_dir
        / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    print()
    print("=" * 145)
    print(
        "E10_03 STAGE-B COMPLETE"
    )
    print("=" * 145)

    print(
        "Architecture:",
        args.architecture,
    )

    print(
        "Seed        :",
        args.seed,
    )

    print(
        "Variant     :",
        args.variant,
    )

    print(
        "Best epoch  :",
        best_epoch,
    )

    print(
        "Best score  :",
        f"{best_score:.6f}",
    )

    print(
        "Checkpoint  :",
        args.output_dir
        / "best_tradeoff_model.pt",
    )

    print(
        "Legacy test : FALSE"
    )

    print("=" * 145)


if __name__ == "__main__":
    main()
