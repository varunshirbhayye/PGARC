#!/usr/bin/env python3

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader, Subset


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Live CE-trained linear attacker
# ============================================================

class LinearPersonaCritic(nn.Module):

    def __init__(
        self,
        input_dim=128,
        num_persona_classes=200,
    ):
        super().__init__()

        self.classifier = nn.Linear(
            input_dim,
            num_persona_classes,
        )

    def forward(self, z):
        return self.classifier(z)


# ============================================================
# True Ridge-style {-1,+1} regression objective
# ============================================================

def ridge_targets(
    labels,
    num_classes=200,
):

    targets = torch.full(
        (
            labels.size(0),
            num_classes,
        ),
        -1.0,
        dtype=torch.float32,
        device=labels.device,
    )

    targets.scatter_(
        1,
        labels.view(-1, 1),
        1.0,
    )

    return targets


def ridge_squared_loss(
    scores,
    labels,
):

    targets = ridge_targets(
        labels,
        scores.size(1),
    )

    return (
        (
            scores
            - targets
        ) ** 2
    ).sum(dim=1).mean()


# ============================================================
# Sampling
# ============================================================

def sample_indices(
    n,
    sample_size,
    seed,
):

    if (
        sample_size is None
        or sample_size <= 0
        or sample_size >= n
    ):
        return np.arange(n)

    rng = np.random.default_rng(seed)

    return np.sort(
        rng.choice(
            n,
            size=sample_size,
            replace=False,
        )
    )


# ============================================================
# Extract current deterministic z_c
# ============================================================

def extract_zc_indices(
    model,
    dataset,
    tokenizer,
    indices,
    batch_size,
    max_length,
    device,
):

    subset = Subset(
        dataset,
        [
            int(i)
            for i in indices
        ],
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=stage1.Collator(
            tokenizer,
            max_length,
        ),
        num_workers=2,
        pin_memory=True,
    )

    model.eval()
    model.frozen_eval()
    model.content_extractor.eval()
    model.content_classifier.eval()

    z_values = []

    with torch.no_grad():

        for batch in loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            z_values.append(
                out["z_c_normalized"]
                .cpu()
                .numpy()
            )

    return np.concatenate(
        z_values,
        axis=0,
    )


# ============================================================
# Fit sklearn Ridge and transfer exactly to PyTorch
# ============================================================

def fit_ridge_attacker(
    model,
    train_dataset,
    val_dataset,
    tokenizer,
    train_indices,
    val_indices,
    batch_size,
    max_length,
    device,
    ridge_alpha,
):

    z_train = extract_zc_indices(
        model,
        train_dataset,
        tokenizer,
        train_indices,
        batch_size,
        max_length,
        device,
    )

    z_val = extract_zc_indices(
        model,
        val_dataset,
        tokenizer,
        val_indices,
        batch_size,
        max_length,
        device,
    )

    y_train = (
        train_dataset.persona_labels[
            train_indices
        ]
    )

    y_val = (
        val_dataset.persona_labels[
            val_indices
        ]
    )

    scaler = StandardScaler()

    z_train_scaled = (
        scaler.fit_transform(
            z_train
        )
    )

    z_val_scaled = (
        scaler.transform(
            z_val
        )
    )

    ridge = RidgeClassifier(
        alpha=ridge_alpha,
    )

    ridge.fit(
        z_train_scaled,
        y_train,
    )

    train_pred = ridge.predict(
        z_train_scaled
    )

    val_pred = ridge.predict(
        z_val_scaled
    )

    train_acc = float(
        accuracy_score(
            y_train,
            train_pred,
        )
    )

    val_acc = float(
        accuracy_score(
            y_val,
            val_pred,
        )
    )

    # --------------------------------------------------------
    # Fold StandardScaler into the linear layer:
    #
    # W ((z - mean) / scale) + b
    #
    # =
    #
    # (W / scale) z
    # +
    # [b - W(mean / scale)]
    # --------------------------------------------------------

    coef = ridge.coef_.astype(
        np.float32
    )

    intercept = (
        ridge.intercept_
        .astype(np.float32)
    )

    mean = (
        scaler.mean_
        .astype(np.float32)
    )

    scale = (
        scaler.scale_
        .astype(np.float32)
    )

    raw_weight = (
        coef
        / scale[None, :]
    )

    raw_bias = (
        intercept
        - (
            coef
            * (
                mean
                / scale
            )[None, :]
        ).sum(axis=1)
    )

    ridge_torch = nn.Linear(
        128,
        200,
    )

    with torch.no_grad():

        ridge_torch.weight.copy_(
            torch.tensor(
                raw_weight,
                dtype=torch.float32,
            )
        )

        ridge_torch.bias.copy_(
            torch.tensor(
                raw_bias,
                dtype=torch.float32,
            )
        )

    ridge_torch.to(device)

    ridge_torch.eval()

    for p in ridge_torch.parameters():
        p.requires_grad = False

    # --------------------------------------------------------
    # Exact-transfer verification
    # --------------------------------------------------------

    with torch.no_grad():

        z_val_tensor = torch.tensor(
            z_val,
            dtype=torch.float32,
            device=device,
        )

        torch_pred = (
            ridge_torch(
                z_val_tensor
            )
            .argmax(1)
            .cpu()
            .numpy()
        )

    torch_val_acc = float(
        accuracy_score(
            y_val,
            torch_pred,
        )
    )

    transfer_agreement = float(
        np.mean(
            torch_pred
            == val_pred
        )
    )

    if transfer_agreement < 0.999:

        raise RuntimeError(
            "Ridge transfer mismatch: "
            f"agreement="
            f"{transfer_agreement:.6f}"
        )

    metrics = {
        "ridge_fit_train_accuracy":
            train_acc,

        "ridge_fit_val_accuracy":
            val_acc,

        "ridge_torch_val_accuracy":
            torch_val_acc,

        "ridge_transfer_agreement":
            transfer_agreement,
    }

    return (
        ridge_torch,
        metrics,
    )


# ============================================================
# Validation
# ============================================================

def evaluate(
    model,
    ce_critic,
    ridge_critic,
    loader,
    persona_prior,
    lambda_norm,
    lambda_ref,
    lambda_ce_adv,
    lambda_ridge_adv,
    norm_target,
    device,
):

    model.eval()
    model.frozen_eval()

    ce_critic.eval()
    ridge_critic.eval()

    total = 0

    content_correct = 0
    reference_correct = 0
    ce_critic_correct = 0
    ridge_correct = 0

    sums = {
        "content_ce": 0.0,
        "norm_loss": 0.0,
        "reference_kl": 0.0,
        "ce_critic_ce": 0.0,
        "ridge_squared_loss": 0.0,
        "main_loss": 0.0,
        "zc_norm": 0.0,
    }

    with torch.no_grad():

        for batch in loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            content_ce = F.cross_entropy(
                out["content_logits"],
                batch["content_label"],
            )

            norm_loss = gated.zc_norm_loss(
                out["z_c"],
                norm_target,
            )

            ref_loss = (
                gated.reference_prior_kl(
                    out[
                        "ref_persona_logits"
                    ],
                    persona_prior,
                )
            )

            ce_logits = ce_critic(
                out["z_c_normalized"]
            )

            ce_critic_ce = (
                F.cross_entropy(
                    ce_logits,
                    batch["persona_label"],
                )
            )

            ridge_scores = ridge_critic(
                out["z_c_normalized"]
            )

            ridge_loss = (
                ridge_squared_loss(
                    ridge_scores,
                    batch["persona_label"],
                )
            )

            main_loss = (
                content_ce
                + lambda_norm
                * norm_loss
                + lambda_ref
                * ref_loss
                - lambda_ce_adv
                * ce_critic_ce
                - lambda_ridge_adv
                * ridge_loss
            )

            n = (
                batch["content_label"]
                .size(0)
            )

            total += n

            content_correct += (
                out["content_logits"]
                .argmax(1)
                == batch["content_label"]
            ).sum().item()

            reference_correct += (
                out["ref_persona_logits"]
                .argmax(1)
                == batch["persona_label"]
            ).sum().item()

            ce_critic_correct += (
                ce_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            ridge_correct += (
                ridge_scores.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            sums["content_ce"] += (
                content_ce.item()
                * n
            )

            sums["norm_loss"] += (
                norm_loss.item()
                * n
            )

            sums["reference_kl"] += (
                ref_loss.item()
                * n
            )

            sums["ce_critic_ce"] += (
                ce_critic_ce.item()
                * n
            )

            sums[
                "ridge_squared_loss"
            ] += (
                ridge_loss.item()
                * n
            )

            sums["main_loss"] += (
                main_loss.item()
                * n
            )

            sums["zc_norm"] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

    alpha = torch.sigmoid(
        model.gate_logits.detach()
    )

    return {
        "content_accuracy":
            content_correct / total,

        "content_ce":
            sums["content_ce"] / total,

        "reference_accuracy":
            reference_correct / total,

        "reference_kl":
            sums["reference_kl"] / total,

        "ce_critic_accuracy":
            ce_critic_correct / total,

        "ce_critic_ce":
            sums["ce_critic_ce"] / total,

        "ridge_accuracy":
            ridge_correct / total,

        "ridge_squared_loss":
            sums[
                "ridge_squared_loss"
            ] / total,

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


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--labels-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--teacher-checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--linear-adv-checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    # --------------------------------------------------------
    # Optimizer schedule already validated by Linear-ADV
    # --------------------------------------------------------

    parser.add_argument(
        "--gate-lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--content-lr",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--critic-lr",
        type=float,
        default=0.003,
    )

    parser.add_argument(
        "--critic-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    # --------------------------------------------------------
    # Objectives
    # --------------------------------------------------------

    parser.add_argument(
        "--lambda-ref",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--lambda-zc-norm",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--lambda-ce-adv",
        type=float,
        default=0.40,
    )

    parser.add_argument(
        "--lambda-ridge-adv",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--zc-norm-target",
        type=float,
        default=1.0,
    )

    # --------------------------------------------------------
    # Ridge refresh configuration
    # --------------------------------------------------------

    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--ridge-fit-samples",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--ridge-val-samples",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--ridge-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--ridge-seed-offset",
        type=int,
        default=17,
    )

    # --------------------------------------------------------
    # Fast epoch probes
    # --------------------------------------------------------

    parser.add_argument(
        "--probe-train-samples",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--probe-val-samples",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--probe-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--probe-seed-offset",
        type=int,
        default=17,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(args.seed)

    # ========================================================
    # Data
    # ========================================================

    train_records = stage1.load_records(
        stage1.find_split_file(
            args.data_dir,
            "train",
        )
    )

    val_records = stage1.load_records(
        stage1.find_split_file(
            args.data_dir,
            "val",
        )
    )

    train_content_labels = (
        stage1.load_content_labels(
            args.labels_dir,
            "train",
        )
    )

    val_content_labels = (
        stage1.load_content_labels(
            args.labels_dir,
            "val",
        )
    )

    train_dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content_labels,
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content_labels,
        )
    )

    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    prior_np = (
        counts
        / counts.sum()
    )

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    collator = stage1.Collator(
        tokenizer,
        args.max_length,
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    # ========================================================
    # Stage-1 teacher
    # ========================================================

    teacher = (
        stage1.PersonaSubspaceModel(
            model_name=
                "distilbert-base-uncased",
            num_persona_classes=200,
            freeze_layers=4,
            rep_dim=128,
            classifier_hidden=256,
            dropout=0.10,
        )
    )

    teacher_ckpt = torch.load(
        args.teacher_checkpoint,
        map_location="cpu",
    )

    teacher.load_state_dict(
        teacher_ckpt[
            "model_state_dict"
        ]
    )

    # ========================================================
    # Warm start selected CE-Linear-ADV checkpoint
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    warm_ckpt = torch.load(
        args.linear_adv_checkpoint,
        map_location="cpu",
    )

    model.load_state_dict(
        warm_ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    # Frozen components.
    for p in model.encoder.parameters():
        p.requires_grad = False

    for p in (
        model.persona_subspace
        .parameters()
    ):
        p.requires_grad = False

    for p in (
        model.persona_classifier
        .parameters()
    ):
        p.requires_grad = False

    # Privacy-controllable path.
    model.gate_logits.requires_grad = True

    for p in (
        model.content_extractor
        .parameters()
    ):
        p.requires_grad = True

    for p in (
        model.content_classifier
        .parameters()
    ):
        p.requires_grad = True

    # ========================================================
    # Continue live CE critic from selected Linear-ADV epoch
    # ========================================================

    ce_critic = LinearPersonaCritic(
        128,
        200,
    )

    if (
        "critic_state_dict"
        not in warm_ckpt
    ):
        raise RuntimeError(
            "Selected Linear-ADV checkpoint "
            "does not contain critic_state_dict."
        )

    ce_critic.load_state_dict(
        warm_ckpt[
            "critic_state_dict"
        ]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)
    ce_critic.to(device)

    persona_prior = torch.tensor(
        prior_np,
        dtype=torch.float32,
        device=device,
    )

    # ========================================================
    # Fixed Ridge fit / validation subsets
    # ========================================================

    ridge_train_indices = (
        sample_indices(
            len(train_dataset),
            args.ridge_fit_samples,
            args.seed
            + args.ridge_seed_offset,
        )
    )

    ridge_val_indices = (
        sample_indices(
            len(val_dataset),
            args.ridge_val_samples,
            args.seed
            + args.ridge_seed_offset
            + 1000,
        )
    )

    # ========================================================
    # Fixed mini probe subsets
    # ========================================================

    train_probe_indices = (
        sample_indices(
            len(train_dataset),
            args.probe_train_samples,
            args.seed
            + args.probe_seed_offset,
        )
    )

    val_probe_indices = (
        sample_indices(
            len(val_dataset),
            args.probe_val_samples,
            args.seed
            + args.probe_seed_offset
            + 1000,
        )
    )

    # ========================================================
    # Audit
    # ========================================================

    print("=" * 80)

    print(
        "ADV-v2 Stage 2 — "
        "Dual Linear Adversaries"
    )

    print("=" * 80)

    print(
        "Teacher epoch:",
        teacher_ckpt.get(
            "epoch",
            "unknown",
        ),
    )

    print(
        "Warm-start epoch:",
        warm_ckpt.get(
            "epoch",
            "unknown",
        ),
    )

    print(
        "gate LR:",
        args.gate_lr,
    )

    print(
        "content LR:",
        args.content_lr,
    )

    print(
        "CE critic LR:",
        args.critic_lr,
    )

    print(
        "CE critic steps:",
        args.critic_steps,
    )

    print(
        "lambda_ref:",
        args.lambda_ref,
    )

    print(
        "lambda_norm:",
        args.lambda_zc_norm,
    )

    print(
        "lambda_ce_adv:",
        args.lambda_ce_adv,
    )

    print(
        "lambda_ridge_adv:",
        args.lambda_ridge_adv,
    )

    print(
        "ridge alpha:",
        args.ridge_alpha,
    )

    print(
        "ridge fit samples:",
        len(ridge_train_indices),
    )

    print(
        "ridge val samples:",
        len(ridge_val_indices),
    )

    print(
        "Device:",
        device,
    )

    print("\nTRAINABILITY AUDIT")

    print(
        "Encoder:",
        any(
            p.requires_grad
            for p in
            model.encoder.parameters()
        ),
    )

    print(
        "Wp:",
        any(
            p.requires_grad
            for p in
            model.persona_subspace.parameters()
        ),
    )

    print(
        "Persona teacher:",
        any(
            p.requires_grad
            for p in
            model.persona_classifier.parameters()
        ),
    )

    print(
        "Gate:",
        model.gate_logits.requires_grad,
    )

    print(
        "Content extractor:",
        any(
            p.requires_grad
            for p in
            model.content_extractor.parameters()
        ),
    )

    print(
        "Content classifier:",
        any(
            p.requires_grad
            for p in
            model.content_classifier.parameters()
        ),
    )

    print(
        "CE critic:",
        any(
            p.requires_grad
            for p in
            ce_critic.parameters()
        ),
    )

    # ========================================================
    # Initial Ridge fit = epoch-1 Ridge refresh
    # ========================================================

    print(
        "\nFitting initial Ridge attacker "
        "on current z_c..."
    )

    (
        ridge_critic,
        ridge_refresh_metrics,
    ) = fit_ridge_attacker(
        model,
        train_dataset,
        val_dataset,
        tokenizer,
        ridge_train_indices,
        ridge_val_indices,
        args.ridge_batch_size,
        args.max_length,
        device,
        args.ridge_alpha,
    )

    print(
        "Initial Ridge refresh:",
        json.dumps(
            ridge_refresh_metrics,
            indent=2,
        ),
    )

    # ========================================================
    # Initial metrics
    # ========================================================

    initial_val = evaluate(
        model,
        ce_critic,
        ridge_critic,
        val_loader,
        persona_prior,
        args.lambda_zc_norm,
        args.lambda_ref,
        args.lambda_ce_adv,
        args.lambda_ridge_adv,
        args.zc_norm_target,
        device,
    )

    initial_probe = (
        gated.run_mini_probe(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            args=argparse.Namespace(
                probe_batch_size=
                    args.probe_batch_size,

                max_length=
                    args.max_length,
            ),
            device=device,
            train_indices=
                train_probe_indices,
            val_indices=
                val_probe_indices,
        )
    )

    print("\nINITIAL VALIDATION")

    print(
        json.dumps(
            initial_val,
            indent=2,
        )
    )

    print(
        "\nINITIAL EXTERNAL MINI-PROBE"
    )

    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # ========================================================
    # Optimizers
    # ========================================================

    gate_params = [
        model.gate_logits,
    ]

    content_params = [
        *list(
            model.content_extractor
            .parameters()
        ),
        *list(
            model.content_classifier
            .parameters()
        ),
    ]

    main_params = (
        gate_params
        + content_params
    )

    main_optimizer = (
        torch.optim.AdamW(
            [
                {
                    "params":
                        gate_params,

                    "lr":
                        args.gate_lr,
                },
                {
                    "params":
                        content_params,

                    "lr":
                        args.content_lr,
                },
            ],
            weight_decay=
                args.weight_decay,
        )
    )

    ce_critic_optimizer = (
        torch.optim.AdamW(
            ce_critic.parameters(),
            lr=args.critic_lr,
            weight_decay=
                args.weight_decay,
        )
    )

    history = []
    ridge_refresh_history = []

    # ========================================================
    # Training
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        # ----------------------------------------------------
        # Initial fit already serves epoch 1.
        # Refresh again before epochs 2, 3, ...
        # ----------------------------------------------------

        if epoch > 1:

            print(
                f"\nRefreshing Ridge attacker "
                f"before epoch {epoch}..."
            )

            (
                ridge_critic,
                ridge_refresh_metrics,
            ) = fit_ridge_attacker(
                model,
                train_dataset,
                val_dataset,
                tokenizer,
                ridge_train_indices,
                ridge_val_indices,
                args.ridge_batch_size,
                args.max_length,
                device,
                args.ridge_alpha,
            )

            print(
                f"Ridge refresh epoch "
                f"{epoch}:",
                json.dumps(
                    ridge_refresh_metrics,
                    indent=2,
                ),
            )

        ridge_refresh_history.append(
            {
                "epoch": epoch,
                **ridge_refresh_metrics,
            }
        )

        pd.DataFrame(
            ridge_refresh_history
        ).to_csv(
            args.output_dir
            / "ridge_refresh_history.csv",
            index=False,
        )

        totals = {
            "n": 0,
            "content_ce": 0.0,
            "content_acc": 0,
            "ref_kl": 0.0,
            "ref_acc": 0,
            "ce_critic_ce": 0.0,
            "ce_critic_acc": 0,
            "ridge_loss": 0.0,
            "ridge_acc": 0,
            "main_loss": 0.0,
            "zc_norm": 0.0,
        }

        for batch in train_loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            # =================================================
            # STEP A:
            # Live CE critic gets 5 adaptive updates
            # =================================================

            model.train()
            model.frozen_eval()

            ce_critic.train()

            for p in ce_critic.parameters():
                p.requires_grad = True

            for _ in range(
                args.critic_steps
            ):

                ce_critic_optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.no_grad():

                    critic_out = model(
                        batch["input_ids"],
                        batch[
                            "attention_mask"
                        ],
                    )

                    z_detached = (
                        critic_out[
                            "z_c_normalized"
                        ].detach()
                    )

                ce_critic_logits = (
                    ce_critic(
                        z_detached
                    )
                )

                ce_critic_ce = (
                    F.cross_entropy(
                        ce_critic_logits,
                        batch[
                            "persona_label"
                        ],
                    )
                )

                ce_critic_ce.backward()

                torch.nn.utils.clip_grad_norm_(
                    ce_critic.parameters(),
                    args.grad_clip,
                )

                ce_critic_optimizer.step()

            # =================================================
            # STEP B:
            # Main representation update against BOTH
            # linear attackers
            # =================================================

            model.train()
            model.frozen_eval()

            ce_critic.eval()
            ridge_critic.eval()

            for p in ce_critic.parameters():
                p.requires_grad = False

            main_optimizer.zero_grad(
                set_to_none=True
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            content_ce = F.cross_entropy(
                out["content_logits"],
                batch["content_label"],
            )

            norm_loss = gated.zc_norm_loss(
                out["z_c"],
                args.zc_norm_target,
            )

            ref_loss = (
                gated.reference_prior_kl(
                    out[
                        "ref_persona_logits"
                    ],
                    persona_prior,
                )
            )

            # --------------------------------------------
            # CE-style adaptive linear adversary
            # --------------------------------------------

            ce_adv_logits = (
                ce_critic(
                    out[
                        "z_c_normalized"
                    ]
                )
            )

            ce_adv_ce = F.cross_entropy(
                ce_adv_logits,
                batch["persona_label"],
            )

            # --------------------------------------------
            # Refreshed Ridge-style linear adversary
            # --------------------------------------------

            ridge_scores = (
                ridge_critic(
                    out[
                        "z_c_normalized"
                    ]
                )
            )

            ridge_loss = (
                ridge_squared_loss(
                    ridge_scores,
                    batch[
                        "persona_label"
                    ],
                )
            )

            # --------------------------------------------
            # Dual-linear main objective
            # --------------------------------------------

            main_loss = (
                content_ce
                + args.lambda_zc_norm
                * norm_loss
                + args.lambda_ref
                * ref_loss
                - args.lambda_ce_adv
                * ce_adv_ce
                - args.lambda_ridge_adv
                * ridge_loss
            )

            main_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                args.grad_clip,
            )

            main_optimizer.step()

            # Restore for next critic phase.
            for p in ce_critic.parameters():
                p.requires_grad = True

            # =================================================
            # Logging
            # =================================================

            n = (
                batch["content_label"]
                .size(0)
            )

            totals["n"] += n

            totals["content_ce"] += (
                content_ce.item()
                * n
            )

            totals["content_acc"] += (
                out["content_logits"]
                .argmax(1)
                == batch["content_label"]
            ).sum().item()

            totals["ref_kl"] += (
                ref_loss.item()
                * n
            )

            totals["ref_acc"] += (
                out["ref_persona_logits"]
                .argmax(1)
                == batch["persona_label"]
            ).sum().item()

            totals["ce_critic_ce"] += (
                ce_adv_ce.item()
                * n
            )

            totals["ce_critic_acc"] += (
                ce_adv_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            totals["ridge_loss"] += (
                ridge_loss.item()
                * n
            )

            totals["ridge_acc"] += (
                ridge_scores.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            totals["main_loss"] += (
                main_loss.item()
                * n
            )

            totals["zc_norm"] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        # ====================================================
        # Validation
        #
        # Ridge is the epoch-start attacker, so end-of-epoch
        # Ridge accuracy tells us how much it has become stale.
        # ====================================================

        val = evaluate(
            model,
            ce_critic,
            ridge_critic,
            val_loader,
            persona_prior,
            args.lambda_zc_norm,
            args.lambda_ref,
            args.lambda_ce_adv,
            args.lambda_ridge_adv,
            args.zc_norm_target,
            device,
        )

        probe = (
            gated.run_mini_probe(
                model=model,
                train_dataset=
                    train_dataset,
                val_dataset=
                    val_dataset,
                tokenizer=
                    tokenizer,
                args=
                    argparse.Namespace(
                        probe_batch_size=
                            args.probe_batch_size,

                        max_length=
                            args.max_length,
                    ),
                device=device,
                train_indices=
                    train_probe_indices,
                val_indices=
                    val_probe_indices,
            )
        )

        alpha = torch.sigmoid(
            model.gate_logits.detach()
        )

        n = totals["n"]

        row = {
            "epoch":
                epoch,

            # Ridge strength exactly at epoch start.
            "ridge_fit_train_accuracy":
                ridge_refresh_metrics[
                    "ridge_fit_train_accuracy"
                ],

            "ridge_fit_val_accuracy":
                ridge_refresh_metrics[
                    "ridge_fit_val_accuracy"
                ],

            "ridge_transfer_agreement":
                ridge_refresh_metrics[
                    "ridge_transfer_agreement"
                ],

            # Train
            "train_content_ce":
                totals["content_ce"] / n,

            "train_content_accuracy":
                totals["content_acc"] / n,

            "train_reference_kl":
                totals["ref_kl"] / n,

            "train_reference_accuracy":
                totals["ref_acc"] / n,

            "train_ce_critic_ce":
                totals["ce_critic_ce"] / n,

            "train_ce_critic_accuracy":
                totals["ce_critic_acc"] / n,

            "train_ridge_squared_loss":
                totals["ridge_loss"] / n,

            "train_ridge_accuracy_stale":
                totals["ridge_acc"] / n,

            "train_main_loss":
                totals["main_loss"] / n,

            "train_zc_norm":
                totals["zc_norm"] / n,

            # Validation
            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_content_ce":
                val[
                    "content_ce"
                ],

            "val_reference_kl":
                val[
                    "reference_kl"
                ],

            "val_reference_accuracy":
                val[
                    "reference_accuracy"
                ],

            "val_ce_critic_accuracy":
                val[
                    "ce_critic_accuracy"
                ],

            "val_ce_critic_ce":
                val[
                    "ce_critic_ce"
                ],

            "val_ridge_accuracy_stale":
                val[
                    "ridge_accuracy"
                ],

            "val_ridge_squared_loss_stale":
                val[
                    "ridge_squared_loss"
                ],

            "val_zc_norm":
                val[
                    "zc_norm_mean"
                ],

            # Gate
            "alpha_mean":
                float(
                    alpha.mean()
                ),

            "alpha_std":
                float(
                    alpha.std()
                ),

            "alpha_min":
                float(
                    alpha.min()
                ),

            "alpha_max":
                float(
                    alpha.max()
                ),

            # External mini probe
            **probe,
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            args.output_dir
            / "training_history_dual_linear_adv.csv",
            index=False,
        )

        torch.save(
            {
                "epoch":
                    epoch,

                "seed":
                    args.seed,

                "model_state_dict":
                    model.state_dict(),

                "critic_state_dict":
                    ce_critic.state_dict(),

                "epoch_metrics":
                    row,

                "initial_validation":
                    initial_val,

                "initial_probe":
                    initial_probe,

                "ridge_refresh_metrics":
                    ridge_refresh_metrics,

                "args":
                    vars(args),
            },
            args.output_dir
            / (
                f"epoch_{epoch:02d}_"
                "dual_linear_adv.pt"
            ),
        )

        print(
            f"\nEpoch {epoch:02d} | "
            f"content="
            f"{row['val_content_accuracy']:.4f} | "
            f"CEcritic="
            f"{row['val_ce_critic_accuracy']:.4f} | "
            f"RidgeFit="
            f"{row['ridge_fit_val_accuracy']:.4f} | "
            f"RidgeStale="
            f"{row['val_ridge_accuracy_stale']:.4f} | "
            f"zcP="
            f"{row['zc_persona_ridge_accuracy']:.4f} | "
            f"zcC="
            f"{row['zc_content_ridge_accuracy']:.4f} | "
            f"norm="
            f"{row['val_zc_norm']:.4f} | "
            f"alpha="
            f"{row['alpha_mean']:.4f}"
        )

    payload = {
        "initial_validation":
            initial_val,

        "initial_probe":
            initial_probe,

        "initial_ridge_refresh":
            ridge_refresh_history[0],

        "ridge_refresh_history":
            ridge_refresh_history,

        "history":
            history,
    }

    (
        args.output_dir
        / "dual_linear_adv_summary.json"
    ).write_text(
        json.dumps(
            payload,
            indent=2,
        )
    )

    print("\n" + "=" * 80)
    print(
        "DUAL-LINEAR TRAINING COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
