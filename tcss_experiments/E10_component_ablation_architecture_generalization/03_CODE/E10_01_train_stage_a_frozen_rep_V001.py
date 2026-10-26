#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# GLOBAL PATHS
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

LOCK_PATH = (
    E10
    / "00_PROTOCOL"
    / "E10_00_COMPONENT_ABLATION_LOCK_V001.json"
)

EXPECTED_LOCK_SHA = (
    "4aaf98d4ed0c148ab67c935db5f981fb"
    "ff2657c51c305753f50bf7bc39bc28a5"
)

LABEL_ROOT = (
    E10
    / "05_CACHE"
    / "E10_00_ALIGNED_LABELS_V001"
)

OLD_STAGE_A = Path(
    "/data/mtech/Varun/Project2/"
    "final_selected_model_component_ablation_distilbert_k200/"
    "training/train_stage_a.py"
)

EXPECTED_OLD_STAGE_A_SHA = (
    "68e8016fdefce7e166c2ebeb3e70dca4"
    "ed664f25a62e2e45f9497461e800801d"
)


ARCH_PATHS = {

    "GPT2_DECODER_ONLY": {

        "train":
            (
                ROOT
                / "tai_experiments"
                / "E9_architecture_family_generalization"
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_train.npy"
            ),

        "val":
            (
                ROOT
                / "tai_experiments"
                / "E9_architecture_family_generalization"
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V001"
                / "GPT2_DECODER_ONLY"
                / "H_val.npy"
            ),
    },

    "BART_ENCODER_SIDE": {

        "train":
            (
                ROOT
                / "tai_experiments"
                / "E9_architecture_family_generalization"
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_train.npy"
            ),

        "val":
            (
                ROOT
                / "tai_experiments"
                / "E9_architecture_family_generalization"
                / "05_CACHE"
                / "E9_02_FROZEN_BACKBONE_REP_V002"
                / "BART_ENCODER_SIDE"
                / "H_RAW_val.npy"
            ),
    },
}


RECIPES = {

    "common": {
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_orth": {
        "lambda_content": 0.40,
        "lambda_orth": 0.0,
        "lambda_zc_norm": 0.010,
    },

    "no_content": {
        "lambda_content": 0.0,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.010,
    },

    "no_zc_norm": {
        "lambda_content": 0.40,
        "lambda_orth": 0.005,
        "lambda_zc_norm": 0.0,
    },
}


# ============================================================
# UTILITIES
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


def load_old_stage_a_helpers():

    spec = importlib.util.spec_from_file_location(
        "historical_stage_a",
        OLD_STAGE_A,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# MODEL
# ============================================================

class ProjectionHead(nn.Module):

    def __init__(
        self,
        input_dim=768,
        output_dim=128,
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


class FrozenRepresentationStageA(nn.Module):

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

    def forward(self, h):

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


# ============================================================
# DATASET
# ============================================================

class FrozenRepDataset(Dataset):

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
                "Representation/label length mismatch."
            )

    def __len__(self):

        return len(self.h)

    def __getitem__(
        self,
        index,
    ):

        return {
            "h":
                torch.tensor(
                    self.h[index],
                    dtype=torch.float32,
                ),

            "persona":
                torch.tensor(
                    int(
                        self.persona[index]
                    ),
                    dtype=torch.long,
                ),

            "content":
                torch.tensor(
                    int(
                        self.content[index]
                    ),
                    dtype=torch.long,
                ),
        }


# ============================================================
# HISTORICAL LOSSES
# ============================================================

def orthogonality_loss(
    z_p,
    z_c,
):

    z_p_n = F.normalize(
        z_p,
        p=2,
        dim=1,
        eps=1e-12,
    )

    z_c_n = F.normalize(
        z_c,
        p=2,
        dim=1,
        eps=1e-12,
    )

    return torch.mean(
        torch.sum(
            z_p_n * z_c_n,
            dim=1,
        ) ** 2
    )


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


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    device,
    recipe,
):

    model.eval()

    sums = {
        "persona_loss": 0.0,
        "content_loss": 0.0,
        "orth_loss": 0.0,
        "zc_norm_loss": 0.0,
        "total_loss": 0.0,
        "zc_norm_sum": 0.0,
    }

    persona_correct = 0
    content_correct = 0
    total = 0

    for batch in loader:

        h = batch[
            "h"
        ].to(
            device,
            non_blocking=True,
        )

        persona = batch[
            "persona"
        ].to(
            device,
            non_blocking=True,
        )

        content = batch[
            "content"
        ].to(
            device,
            non_blocking=True,
        )

        out = model(h)

        persona_loss = F.cross_entropy(
            out["persona_logits"],
            persona,
        )

        content_loss = F.cross_entropy(
            out["content_logits"],
            content,
        )

        orth = orthogonality_loss(
            out["z_p"],
            out["z_c"],
        )

        norm = zc_norm_loss(
            out["z_c"],
            1.0,
        )

        total_loss = (
            persona_loss
            + recipe[
                "lambda_content"
            ] * content_loss
            + recipe[
                "lambda_orth"
            ] * orth
            + recipe[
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
            .eq(persona)
            .sum()
            .item()
        )

        content_correct += (
            out[
                "content_logits"
            ]
            .argmax(dim=1)
            .eq(content)
            .sum()
            .item()
        )

        sums[
            "persona_loss"
        ] += (
            persona_loss.item()
            * bs
        )

        sums[
            "content_loss"
        ] += (
            content_loss.item()
            * bs
        )

        sums[
            "orth_loss"
        ] += (
            orth.item()
            * bs
        )

        sums[
            "zc_norm_loss"
        ] += (
            norm.item()
            * bs
        )

        sums[
            "total_loss"
        ] += (
            total_loss.item()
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
# REPRESENTATION EXTRACTION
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

    raw_parts = []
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

        out = model(h)

        raw_parts.append(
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
            raw_parts,
            axis=0,
        ),
        np.concatenate(
            zc_parts,
            axis=0,
        ),
    )


# ============================================================
# MINI EXTERNAL CHECKPOINT SELECTION
# ============================================================

def build_probe_indices(
    n_train,
    n_val,
    seed,
    historical,
):

    train_idx = historical.sample_indices(
        n_train,
        5000,
        seed + 17,
    )

    val_idx = historical.sample_indices(
        n_val,
        2000,
        seed + 1017,
    )

    return (
        np.asarray(
            train_idx,
            dtype=np.int64,
        ),
        np.asarray(
            val_idx,
            dtype=np.int64,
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

    raw_persona_probe = (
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

    zc_persona_probe = (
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

    zc_content_probe = (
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

    raw_leakage = float(
        raw_persona_probe[
            "MaxAccuracy"
        ]
    )

    zc_leakage = float(
        zc_persona_probe[
            "MaxAccuracy"
        ]
    )

    zc_content = float(
        zc_content_probe[
            "MaxAccuracy"
        ]
    )

    leakage_reduction = (
        raw_leakage
        - zc_leakage
    )

    score = (
        zc_content
        - zc_leakage
        + 0.25
        * leakage_reduction
    )

    return {
        "raw_encoder_leakage_accuracy":
            raw_leakage,

        "normalized_zc_leakage_accuracy":
            zc_leakage,

        "normalized_zc_content_accuracy":
            zc_content,

        "leakage_reduction_vs_raw":
            leakage_reduction,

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
        "--recipe",
        required=True,
        choices=list(
            RECIPES.keys()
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

    # --------------------------------------------------------
    # Protocol assertions
    # --------------------------------------------------------

    if (
        sha256_file(
            LOCK_PATH
        )
        != EXPECTED_LOCK_SHA
    ):

        raise RuntimeError(
            "E10 protocol lock SHA mismatch."
        )

    if (
        sha256_file(
            OLD_STAGE_A
        )
        != EXPECTED_OLD_STAGE_A_SHA
    ):

        raise RuntimeError(
            "Historical Stage-A SHA mismatch."
        )

    set_seed(
        args.seed
    )

    historical = (
        load_old_stage_a_helpers()
    )

    recipe = RECIPES[
        args.recipe
    ]

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    paths = ARCH_PATHS[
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
        paths["train"],
        train_persona_path,
        train_content_path,
    )

    val_dataset = FrozenRepDataset(
        paths["val"],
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
        paths["train"],
        mmap_mode="r",
    )

    val_h = np.load(
        paths["val"],
        mmap_mode="r",
    )

    probe_train_idx, probe_val_idx = (
        build_probe_indices(
            len(train_dataset),
            len(val_dataset),
            args.seed,
            historical,
        )
    )

    # Persist selection population.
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

    model = FrozenRepresentationStageA(
        input_dim=768,
        rep_dim=128,
        kp=200,
        kc=50,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
        weight_decay=0.01,
    )

    print("=" * 130)
    print(
        "E10_01 — FROZEN-REP STAGE A"
    )
    print("=" * 130)

    print(
        "Architecture :",
        args.architecture,
    )

    print(
        "Seed         :",
        args.seed,
    )

    print(
        "Recipe       :",
        args.recipe,
    )

    print(
        "Device       :",
        device,
    )

    print(
        "Input H      : IDENTITY / FROZEN"
    )

    print(
        "Train N      :",
        len(train_dataset),
    )

    print(
        "Val N        :",
        len(val_dataset),
    )

    print(
        "lambda_content :",
        recipe[
            "lambda_content"
        ],
    )

    print(
        "lambda_orth    :",
        recipe[
            "lambda_orth"
        ],
    )

    print(
        "lambda_zc_norm :",
        recipe[
            "lambda_zc_norm"
        ],
    )

    print(
        "lambda_hsic    : 0.0"
    )

    print(
        "Legacy test    : FALSE"
    )

    print("=" * 130)

    history = []

    best_score = -math.inf
    best_epoch = None

    for epoch in range(
        1,
        11,
    ):

        model.train()

        train_sums = {
            "persona_loss": 0.0,
            "content_loss": 0.0,
            "orth_loss": 0.0,
            "zc_norm_loss": 0.0,
            "total_loss": 0.0,
            "zc_norm_sum": 0.0,
        }

        total = 0

        for batch in train_loader:

            h = batch[
                "h"
            ].to(
                device,
                non_blocking=True,
            )

            persona = batch[
                "persona"
            ].to(
                device,
                non_blocking=True,
            )

            content = batch[
                "content"
            ].to(
                device,
                non_blocking=True,
            )

            out = model(h)

            persona_loss = (
                F.cross_entropy(
                    out[
                        "persona_logits"
                    ],
                    persona,
                )
            )

            content_loss = (
                F.cross_entropy(
                    out[
                        "content_logits"
                    ],
                    content,
                )
            )

            orth = orthogonality_loss(
                out["z_p"],
                out["z_c"],
            )

            norm = zc_norm_loss(
                out["z_c"],
                1.0,
            )

            total_loss = (
                persona_loss
                + recipe[
                    "lambda_content"
                ]
                * content_loss
                + recipe[
                    "lambda_orth"
                ]
                * orth
                + recipe[
                    "lambda_zc_norm"
                ]
                * norm
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            bs = h.size(0)

            total += bs

            train_sums[
                "persona_loss"
            ] += (
                persona_loss.item()
                * bs
            )

            train_sums[
                "content_loss"
            ] += (
                content_loss.item()
                * bs
            )

            train_sums[
                "orth_loss"
            ] += (
                orth.item()
                * bs
            )

            train_sums[
                "zc_norm_loss"
            ] += (
                norm.item()
                * bs
            )

            train_sums[
                "total_loss"
            ] += (
                total_loss.item()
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
            recipe,
        )

        external = (
            run_epoch_external(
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
        )

        record = {
            "epoch":
                epoch,

            "architecture":
                args.architecture,

            "seed":
                args.seed,

            "recipe":
                args.recipe,

            **train_record,

            "val_persona_accuracy":
                val[
                    "persona_accuracy"
                ],

            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_orth_loss":
                val[
                    "orth_loss"
                ],

            "val_zc_norm_loss":
                val[
                    "zc_norm_loss"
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
                external[
                    "score"
                ]
            )

            best_epoch = epoch

            torch.save(
                {
                    "experiment":
                        "E10",

                    "stage":
                        "A",

                    "version":
                        "V001",

                    "architecture":
                        args.architecture,

                    "seed":
                        args.seed,

                    "recipe":
                        args.recipe,

                    "epoch":
                        epoch,

                    "best_epoch":
                        epoch,

                    "best_score":
                        best_score,

                    "model_state_dict":
                        model.state_dict(),

                    "input_transform":
                        "identity",

                    "backbone_training":
                        False,

                    "lambda_content":
                        recipe[
                            "lambda_content"
                        ],

                    "lambda_orth":
                        recipe[
                            "lambda_orth"
                        ],

                    "lambda_hsic":
                        0.0,

                    "lambda_zc_norm":
                        recipe[
                            "lambda_zc_norm"
                        ],

                    "zc_norm_target":
                        1.0,

                    "protocol_lock_sha256":
                        EXPECTED_LOCK_SHA,

                    "historical_stage_a_sha256":
                        EXPECTED_OLD_STAGE_A_SHA,

                    "selection_metrics":
                        external,

                    "legacy_test_used":
                        False,
                },

                args.output_dir
                / "best_tradeoff_model.pt",
            )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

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
            "A",

        "version":
            "V001",

        "architecture":
            args.architecture,

        "seed":
            args.seed,

        "recipe":
            args.recipe,

        "best_epoch":
            best_epoch,

        "best_score":
            best_score,

        "epochs":
            10,

        "train_n":
            len(train_dataset),

        "val_n":
            len(val_dataset),

        "input_transform":
            "identity",

        "backbone_training":
            False,

        "lambda_content":
            recipe[
                "lambda_content"
            ],

        "lambda_orth":
            recipe[
                "lambda_orth"
            ],

        "lambda_hsic":
            0.0,

        "lambda_zc_norm":
            recipe[
                "lambda_zc_norm"
            ],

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
    print("=" * 130)
    print(
        "E10_01 STAGE-A COMPLETE"
    )
    print("=" * 130)

    print(
        "Architecture:",
        args.architecture,
    )

    print(
        "Seed        :",
        args.seed,
    )

    print(
        "Recipe      :",
        args.recipe,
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

    print("=" * 130)


if __name__ == "__main__":
    main()
