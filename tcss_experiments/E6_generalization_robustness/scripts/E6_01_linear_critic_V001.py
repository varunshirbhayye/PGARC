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

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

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
# Adaptive linear attacker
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
# Extract fixed z_c
# ============================================================

def extract_zc(
    model,
    dataset,
    tokenizer,
    batch_size,
    max_length,
    device,
):

    loader = DataLoader(
        dataset,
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

    zs = []
    ys = []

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

            zs.append(
                out["z_c_normalized"]
                .cpu()
            )

            ys.append(
                batch["persona_label"]
                .cpu()
            )

    return (
        torch.cat(zs, dim=0),
        torch.cat(ys, dim=0),
    )


# ============================================================
# Critic evaluation
# ============================================================

def evaluate_critic(
    critic,
    loader,
    device,
):

    critic.eval()

    total = 0
    correct = 0
    ce_sum = 0.0

    with torch.no_grad():

        for z, y in loader:

            z = z.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            logits = critic(z)

            ce = F.cross_entropy(
                logits,
                y,
            )

            n = y.size(0)

            total += n

            correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

            ce_sum += ce.item() * n

    return {
        "ce": ce_sum / total,
        "accuracy": correct / total,
    }


# ============================================================
# Gradient utilities
# ============================================================

def flatten_grads(
    grads,
    params,
):

    parts = []

    for grad, param in zip(
        grads,
        params,
    ):

        if grad is None:
            parts.append(
                torch.zeros_like(param)
                .reshape(-1)
            )
        else:
            parts.append(
                grad.reshape(-1)
            )

    return torch.cat(parts)


def gradient_diagnostic(
    model,
    critic,
    train_loader,
    persona_prior,
    device,
    lambda_norm,
    lambda_ref,
    norm_target,
    num_batches,
):

    # --------------------------------------------------------
    # Parameters through which privacy can actually change z_c
    # --------------------------------------------------------

    shared_params = [
        model.gate_logits,
        *list(
            model.content_extractor.parameters()
        ),
    ]

    # Critic remains fixed while measuring representation
    # gradients.
    for p in critic.parameters():
        p.requires_grad = False

    critic.eval()

    rows = []

    for batch_idx, batch in enumerate(
        train_loader
    ):

        if batch_idx >= num_batches:
            break

        batch = stage1.move_batch(
            batch,
            device,
        )

        # Training conditions for T_c.
        model.train()

        # Frozen teacher must remain deterministic.
        model.frozen_eval()

        out = model(
            batch["input_ids"],
            batch["attention_mask"],
        )

        # ----------------------------------------------------
        # Existing main objective
        # ----------------------------------------------------

        content_ce = F.cross_entropy(
            out["content_logits"],
            batch["content_label"],
        )

        norm_loss = gated.zc_norm_loss(
            out["z_c"],
            norm_target,
        )

        ref_loss = gated.reference_prior_kl(
            out["ref_persona_logits"],
            persona_prior,
        )

        base_loss = (
            content_ce
            + lambda_norm * norm_loss
            + lambda_ref * ref_loss
        )

        # ----------------------------------------------------
        # Adaptive attacker objective
        # ----------------------------------------------------

        critic_logits = critic(
            out["z_c_normalized"]
        )

        critic_ce = F.cross_entropy(
            critic_logits,
            batch["persona_label"],
        )

        # Representation wants the critic CE to increase.
        adv_main_loss = -critic_ce

        # ----------------------------------------------------
        # Gradients on exactly the shared params
        # ----------------------------------------------------

        g_base = torch.autograd.grad(
            base_loss,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )

        g_content = torch.autograd.grad(
            content_ce,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )

        g_norm = torch.autograd.grad(
            lambda_norm * norm_loss,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )

        g_ref = torch.autograd.grad(
            lambda_ref * ref_loss,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )

        g_adv = torch.autograd.grad(
            adv_main_loss,
            shared_params,
            retain_graph=False,
            allow_unused=True,
        )

        vb = flatten_grads(
            g_base,
            shared_params,
        )

        vc = flatten_grads(
            g_content,
            shared_params,
        )

        vn = flatten_grads(
            g_norm,
            shared_params,
        )

        vr = flatten_grads(
            g_ref,
            shared_params,
        )

        va = flatten_grads(
            g_adv,
            shared_params,
        )

        base_norm = torch.norm(vb)
        adv_norm = torch.norm(va)

        cosine = F.cosine_similarity(
            vb.unsqueeze(0),
            va.unsqueeze(0),
            dim=1,
        ).item()

        rows.append({
            "batch":
                batch_idx + 1,

            "content_ce":
                float(content_ce.item()),

            "norm_loss":
                float(norm_loss.item()),

            "reference_kl":
                float(ref_loss.item()),

            "critic_ce":
                float(critic_ce.item()),

            "critic_accuracy":
                float(
                    (
                        critic_logits.argmax(1)
                        == batch["persona_label"]
                    )
                    .float()
                    .mean()
                    .item()
                ),

            "grad_content":
                float(torch.norm(vc).item()),

            "grad_weighted_norm":
                float(torch.norm(vn).item()),

            "grad_weighted_ref":
                float(torch.norm(vr).item()),

            "grad_base":
                float(base_norm.item()),

            "grad_adv_unweighted":
                float(adv_norm.item()),

            "base_adv_cosine":
                float(cosine),

            "lambda_equal":
                (
                    float(
                        base_norm.item()
                        / adv_norm.item()
                    )
                    if adv_norm.item() > 0
                    else float("inf")
                ),
        })

    df = pd.DataFrame(rows)

    summary = {}

    for col in [
        "content_ce",
        "norm_loss",
        "reference_kl",
        "critic_ce",
        "critic_accuracy",
        "grad_content",
        "grad_weighted_norm",
        "grad_weighted_ref",
        "grad_base",
        "grad_adv_unweighted",
        "base_adv_cosine",
        "lambda_equal",
    ]:

        summary[col + "_mean"] = float(
            df[col].mean()
        )

        summary[col + "_std"] = float(
            df[col].std(ddof=1)
        )

    return df, summary


# ============================================================
# Main
# ============================================================


# ============================================================
# E6_01 backbone resolver
# ============================================================

def resolve_teacher_backbone(checkpoint_path):
    """
    Recover the encoder model name directly from the Stage-1
    teacher checkpoint.

    This prevents Stage-2 from independently hard-coding a
    backbone that could disagree with the teacher weights.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    checkpoint_args = checkpoint.get("args")

    if checkpoint_args is None:
        raise RuntimeError(
            "Stage-1 teacher checkpoint has no 'args' metadata."
        )

    if isinstance(checkpoint_args, dict):
        model_name = checkpoint_args.get(
            "model_name"
        )
    else:
        model_name = getattr(
            checkpoint_args,
            "model_name",
            None,
        )

    if not model_name:
        raise RuntimeError(
            "Could not recover model_name from "
            "Stage-1 teacher checkpoint."
        )

    return str(model_name)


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
        "--gate-checkpoint",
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
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--critic-batch-size",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--critic-lr",
        type=float,
        default=0.003,
    )

    parser.add_argument(
        "--critic-epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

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
        "--zc-norm-target",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--gradient-batches",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    backbone_name = resolve_teacher_backbone(
        args.teacher_checkpoint
    )

    print(
        f"E6_01 resolved backbone: {backbone_name}"
    )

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

    # Training persona prior
    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    prior_np = counts / counts.sum()

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            backbone_name,
            use_fast=True,
        )
    )

    text_collator = stage1.Collator(
        tokenizer,
        args.max_length,
    )

    # ========================================================
    # Load Stage-1 teacher
    # ========================================================

    teacher = stage1.PersonaSubspaceModel(
        model_name=backbone_name,
        num_persona_classes=200,
        freeze_layers=4,
        rep_dim=128,
        classifier_hidden=256,
        dropout=0.10,
    )

    teacher_ckpt = torch.load(
        args.teacher_checkpoint,
        map_location="cpu",
    )

    teacher.load_state_dict(
        teacher_ckpt["model_state_dict"]
    )

    # ========================================================
    # Build gated model + load selected gate checkpoint
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    gate_ckpt = torch.load(
        args.gate_checkpoint,
        map_location="cpu",
    )

    model.load_state_dict(
        gate_ckpt["model_state_dict"],
        strict=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)

    persona_prior = torch.tensor(
        prior_np,
        dtype=torch.float32,
        device=device,
    )

    alpha = torch.sigmoid(
        model.gate_logits.detach()
    )

    print("=" * 80)
    print("ADV-v2 ADAPTIVE LINEAR CRITIC DIAGNOSTIC")
    print("=" * 80)

    print(
        "Teacher epoch:",
        teacher_ckpt.get("epoch"),
    )

    print(
        "Gate checkpoint epoch:",
        gate_ckpt.get("epoch"),
    )

    print(
        "alpha mean:",
        float(alpha.mean()),
    )

    print(
        "alpha max:",
        float(alpha.max()),
    )

    print(
        "Device:",
        device,
    )

    # ========================================================
    # Cache the CURRENT z_c representation
    # ========================================================

    print("\nExtracting current train z_c...")

    z_train, y_train = extract_zc(
        model,
        train_dataset,
        tokenizer,
        batch_size=256,
        max_length=args.max_length,
        device=device,
    )

    print("Extracting current validation z_c...")

    z_val, y_val = extract_zc(
        model,
        val_dataset,
        tokenizer,
        batch_size=256,
        max_length=args.max_length,
        device=device,
    )

    print(
        "Train z_c:",
        tuple(z_train.shape),
    )

    print(
        "Val z_c:",
        tuple(z_val.shape),
    )

    # ========================================================
    # Critic loaders
    # ========================================================

    critic_train_loader = DataLoader(
        TensorDataset(
            z_train,
            y_train,
        ),
        batch_size=args.critic_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    critic_val_loader = DataLoader(
        TensorDataset(
            z_val,
            y_val,
        ),
        batch_size=args.critic_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # ========================================================
    # Train adaptive linear critic
    # ========================================================

    critic = LinearPersonaCritic(
        input_dim=128,
        num_persona_classes=200,
    ).to(device)

    optimizer = torch.optim.AdamW(
        critic.parameters(),
        lr=args.critic_lr,
        weight_decay=args.weight_decay,
    )

    history = []

    best_val_ce = float("inf")
    best_path = (
        args.output_dir
        / "best_linear_critic.pt"
    )

    for epoch in range(
        1,
        args.critic_epochs + 1,
    ):

        critic.train()

        total = 0
        correct = 0
        ce_sum = 0.0

        for z, y in critic_train_loader:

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

            logits = critic(z)

            ce = F.cross_entropy(
                logits,
                y,
            )

            ce.backward()

            optimizer.step()

            n = y.size(0)

            total += n

            correct += (
                logits.argmax(1) == y
            ).sum().item()

            ce_sum += ce.item() * n

        train_acc = correct / total
        train_ce = ce_sum / total

        val_metrics = evaluate_critic(
            critic,
            critic_val_loader,
            device,
        )

        row = {
            "epoch": epoch,
            "train_ce": train_ce,
            "train_accuracy": train_acc,
            "val_ce":
                val_metrics["ce"],
            "val_accuracy":
                val_metrics["accuracy"],
        }

        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_acc={train_acc:.4f} | "
            f"val_acc="
            f"{val_metrics['accuracy']:.4f} | "
            f"val_ce="
            f"{val_metrics['ce']:.4f}"
        )

        if (
            val_metrics["ce"]
            < best_val_ce
        ):

            best_val_ce = (
                val_metrics["ce"]
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        critic.state_dict(),
                    "val_metrics":
                        val_metrics,
                    "args":
                        vars(args),
                },
                best_path,
            )

    pd.DataFrame(history).to_csv(
        args.output_dir
        / "linear_critic_history.csv",
        index=False,
    )

    # ========================================================
    # Reload strongest critic
    # ========================================================

    best = torch.load(
        best_path,
        map_location=device,
    )

    critic.load_state_dict(
        best["model_state_dict"]
    )

    print(
        "\nBest critic epoch:",
        best["epoch"],
    )

    print(
        "Best critic validation:",
        json.dumps(
            best["val_metrics"],
            indent=2,
        ),
    )

    # ========================================================
    # Gradient diagnostic on fresh text batches
    # ========================================================

    generator = torch.Generator()
    generator.manual_seed(
        args.seed + 999
    )

    text_train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=text_collator,
        num_workers=2,
        pin_memory=True,
    )

    grad_df, grad_summary = (
        gradient_diagnostic(
            model=model,
            critic=critic,
            train_loader=
                text_train_loader,
            persona_prior=
                persona_prior,
            device=device,
            lambda_norm=
                args.lambda_zc_norm,
            lambda_ref=
                args.lambda_ref,
            norm_target=
                args.zc_norm_target,
            num_batches=
                args.gradient_batches,
        )
    )

    grad_df.to_csv(
        args.output_dir
        / "linear_critic_gradient_batches.csv",
        index=False,
    )

    (
        args.output_dir
        / "linear_critic_gradient_summary.json"
    ).write_text(
        json.dumps(
            grad_summary,
            indent=2,
        )
    )

    print("\n" + "=" * 80)
    print("GRADIENT SUMMARY")
    print("=" * 80)

    print(
        json.dumps(
            grad_summary,
            indent=2,
        )
    )

    print("\n" + "=" * 80)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
