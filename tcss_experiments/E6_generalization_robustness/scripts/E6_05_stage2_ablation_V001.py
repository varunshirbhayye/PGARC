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

from torch.utils.data import DataLoader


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
# Linear adaptive persona critic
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
# Evaluation
# ============================================================

def evaluate(
    model,
    critic,
    loader,
    persona_prior,
    lambda_norm,
    lambda_ref,
    lambda_adv,
    norm_target,
    device,
):

    model.eval()
    model.frozen_eval()

    critic.eval()

    total = 0

    content_correct = 0
    reference_correct = 0
    critic_correct = 0

    sums = {
        "content_ce": 0.0,
        "norm_loss": 0.0,
        "reference_kl": 0.0,
        "critic_ce": 0.0,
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

            ref_loss = gated.reference_prior_kl(
                out["ref_persona_logits"],
                persona_prior,
            )

            critic_logits = critic(
                out["z_c_normalized"]
            )

            critic_ce = F.cross_entropy(
                critic_logits,
                batch["persona_label"],
            )

            main_loss = (
                content_ce
                + lambda_norm * norm_loss
                + lambda_ref * ref_loss
                - lambda_adv * critic_ce
            )

            n = (
                batch["content_label"]
                .size(0)
            )

            total += n

            content_correct += (
                out["content_logits"].argmax(1)
                == batch["content_label"]
            ).sum().item()

            reference_correct += (
                out["ref_persona_logits"].argmax(1)
                == batch["persona_label"]
            ).sum().item()

            critic_correct += (
                critic_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            sums["content_ce"] += (
                content_ce.item() * n
            )

            sums["norm_loss"] += (
                norm_loss.item() * n
            )

            sums["reference_kl"] += (
                ref_loss.item() * n
            )

            sums["critic_ce"] += (
                critic_ce.item() * n
            )

            sums["main_loss"] += (
                main_loss.item() * n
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

        "critic_accuracy":
            critic_correct / total,

        "critic_ce":
            sums["critic_ce"] / total,

        "main_loss":
            sums["main_loss"] / total,

        "zc_norm_mean":
            sums["zc_norm"] / total,

        "alpha_mean":
            float(alpha.mean().item()),

        "alpha_std":
            float(alpha.std().item()),

        "alpha_min":
            float(alpha.min().item()),

        "alpha_max":
            float(alpha.max().item()),
    }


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
        "--critic-checkpoint",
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
        "--lambda-adv",
        type=float,
        default=0.40,
    )

    parser.add_argument(
        "--zc-norm-target",
        type=float,
        default=1.0,
    )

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

    parser.add_argument(
        "--ablation",
        type=str,
        default="FULL",
        choices=[
            "FULL",
            "NOADV",
            "FIXEDCRITIC",
            "NOREF",
            "FROZENGATE",
            "NONORM",
        ],
    )

    args = parser.parse_args()

    # ========================================================
    # E6_05 controlled component-ablation policy
    #
    # All settings remain identical to the E6_01 frozen
    # backbone-generalization protocol except the explicitly
    # ablated component.
    # ========================================================

    if args.ablation == "NOADV":
        args.lambda_adv = 0.0

    elif args.ablation == "NOREF":
        args.lambda_ref = 0.0

    elif args.ablation == "NONORM":
        args.lambda_zc_norm = 0.0

    print(
        "E6_05 ablation:",
        args.ablation,
    )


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

    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    prior_np = (
        counts / counts.sum()
    )

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            backbone_name,
            use_fast=True,
        )
    )

    collator = stage1.Collator(
        tokenizer,
        args.max_length,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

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
    # Gated Stage-2 model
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

    # Ensure intended trainability.
    for p in model.encoder.parameters():
        p.requires_grad = False

    for p in model.persona_subspace.parameters():
        p.requires_grad = False

    for p in model.persona_classifier.parameters():
        p.requires_grad = False

    model.gate_logits.requires_grad = (
        args.ablation != "FROZENGATE"
    )

    for p in model.content_extractor.parameters():
        p.requires_grad = True

    for p in model.content_classifier.parameters():
        p.requires_grad = True

    # ========================================================
    # Adaptive linear critic
    # ========================================================

    critic = LinearPersonaCritic(
        input_dim=128,
        num_persona_classes=200,
    )

    critic_ckpt = torch.load(
        args.critic_checkpoint,
        map_location="cpu",
    )

    critic.load_state_dict(
        critic_ckpt["model_state_dict"]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)
    critic.to(device)

    persona_prior = torch.tensor(
        prior_np,
        dtype=torch.float32,
        device=device,
    )

    # ========================================================
    # Audits
    # ========================================================

    print("=" * 80)
    print(
        "ADV-v2 Stage 2 — Adaptive Linear Adversary"
    )
    print("=" * 80)

    print(
        "Teacher epoch:",
        teacher_ckpt.get("epoch"),
    )

    print(
        "Gate warm-start epoch:",
        gate_ckpt.get("epoch"),
    )

    print(
        "Critic warm-start epoch:",
        critic_ckpt.get("epoch"),
    )

    print(
        "lambda_adv:",
        args.lambda_adv,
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
        "gate LR:",
        args.gate_lr,
    )

    print(
        "content LR:",
        args.content_lr,
    )

    print(
        "critic LR:",
        args.critic_lr,
    )

    print(
        "critic steps per main step:",
        args.critic_steps,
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
            for p in model.encoder.parameters()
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
        "Critic:",
        any(
            p.requires_grad
            for p in critic.parameters()
        ),
    )

    # ========================================================
    # Fixed probe subsets
    # ========================================================

    train_probe_indices = (
        gated.sample_indices(
            len(train_dataset),
            args.probe_train_samples,
            args.seed
            + args.probe_seed_offset,
        )
    )

    val_probe_indices = (
        gated.sample_indices(
            len(val_dataset),
            args.probe_val_samples,
            args.seed
            + args.probe_seed_offset
            + 1000,
        )
    )

    # ========================================================
    # Initial metrics
    # ========================================================

    initial_val = evaluate(
        model,
        critic,
        val_loader,
        persona_prior,
        args.lambda_zc_norm,
        args.lambda_ref,
        args.lambda_adv,
        args.zc_norm_target,
        device,
    )

    initial_probe = gated.run_mini_probe(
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

    print("\nINITIAL VALIDATION")
    print(
        json.dumps(
            initial_val,
            indent=2,
        )
    )

    print("\nINITIAL EXTERNAL PROBE")
    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # ========================================================
    # Optimizers
    # ========================================================

    if args.ablation == "FROZENGATE":

        model.gate_logits.requires_grad = False

        gate_params = []

    else:

        model.gate_logits.requires_grad = True

        gate_params = [
            model.gate_logits,
        ]

    content_params = [
        *list(
            model.content_extractor.parameters()
        ),
        *list(
            model.content_classifier.parameters()
        ),
    ]

    main_params = (
        gate_params
        + content_params
    )

    optimizer_groups = []

    if gate_params:

        optimizer_groups.append(
            {
                "params": gate_params,
                "lr": args.gate_lr,
            }
        )

    optimizer_groups.append(
        {
            "params": content_params,
            "lr": args.content_lr,
        }
    )

    main_optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=args.weight_decay,
    )

    # The pretrained critic is retained for FIXEDCRITIC,
    # but its parameters are never updated.
    if args.ablation == "FIXEDCRITIC":

        for p in critic.parameters():
            p.requires_grad = False

    critic_optimizer = torch.optim.AdamW(
        critic.parameters(),
        lr=args.critic_lr,
        weight_decay=args.weight_decay,
    )

    print()
    print("E6_05 TRAINABILITY")
    print(
        "Gate trainable:",
        model.gate_logits.requires_grad,
    )
    print(
        "Adaptive critic:",
        args.ablation != "FIXEDCRITIC",
    )

    history = []

    # ========================================================
    # Alternating training
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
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

            batch = stage1.move_batch(
                batch,
                device,
            )

            # =================================================
            # STEP A: adaptive critic update
            # =================================================

            model.train()
            model.frozen_eval()

            if args.ablation == "FIXEDCRITIC":

                critic.eval()

                for p in critic.parameters():
                    p.requires_grad = False

            else:

                critic.train()

                for p in critic.parameters():
                    p.requires_grad = True

            critic_ce = None
            critic_logits = None

            for _ in range(
                0
                if args.ablation == "FIXEDCRITIC"
                else args.critic_steps
            ):

                critic_optimizer.zero_grad(
                    set_to_none=True
                )

                # Main model weights remain unchanged here.
                # no_grad prevents gradients into representation,
                # while model.train() keeps the content-path
                # dropout distribution consistent with main
                # training.
                with torch.no_grad():

                    critic_out = model(
                        batch["input_ids"],
                        batch["attention_mask"],
                    )

                    z_detached = (
                        critic_out[
                            "z_c_normalized"
                        ].detach()
                    )

                critic_logits = critic(
                    z_detached
                )

                critic_ce = F.cross_entropy(
                    critic_logits,
                    batch["persona_label"],
                )

                critic_ce.backward()

                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    args.grad_clip,
                )

                critic_optimizer.step()

            # =================================================
            # STEP B: representation/main update
            # =================================================

            model.train()
            model.frozen_eval()

            critic.eval()

            for p in critic.parameters():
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

            ref_loss = gated.reference_prior_kl(
                out["ref_persona_logits"],
                persona_prior,
            )

            adv_logits = critic(
                out["z_c_normalized"]
            )

            adv_ce = F.cross_entropy(
                adv_logits,
                batch["persona_label"],
            )

            main_loss = (
                content_ce
                + args.lambda_zc_norm
                * norm_loss
                + args.lambda_ref
                * ref_loss
                - args.lambda_adv
                * adv_ce
            )

            main_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                args.grad_clip,
            )

            main_optimizer.step()

            # Restore critic trainability only for the
            # adaptive-critic configurations.
            for p in critic.parameters():
                p.requires_grad = (
                    args.ablation
                    != "FIXEDCRITIC"
                )

            # =================================================
            # Logging
            # =================================================

            n = (
                batch["content_label"]
                .size(0)
            )

            totals["n"] += n

            totals["content_ce"] += (
                content_ce.item() * n
            )

            totals["content_acc"] += (
                out["content_logits"].argmax(1)
                == batch["content_label"]
            ).sum().item()

            totals["ref_kl"] += (
                ref_loss.item() * n
            )

            totals["ref_acc"] += (
                out["ref_persona_logits"].argmax(1)
                == batch["persona_label"]
            ).sum().item()

            totals["critic_ce"] += (
                adv_ce.item() * n
            )

            totals["critic_acc"] += (
                adv_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            totals["main_loss"] += (
                main_loss.item() * n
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
        # ====================================================

        val = evaluate(
            model,
            critic,
            val_loader,
            persona_prior,
            args.lambda_zc_norm,
            args.lambda_ref,
            args.lambda_adv,
            args.zc_norm_target,
            device,
        )

        probe = gated.run_mini_probe(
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

        alpha = torch.sigmoid(
            model.gate_logits.detach()
        )

        n = totals["n"]

        row = {
            "epoch": epoch,

            "train_content_ce":
                totals["content_ce"] / n,

            "train_content_accuracy":
                totals["content_acc"] / n,

            "train_reference_kl":
                totals["ref_kl"] / n,

            "train_reference_accuracy":
                totals["ref_acc"] / n,

            "train_critic_ce":
                totals["critic_ce"] / n,

            "train_critic_accuracy":
                totals["critic_acc"] / n,

            "train_main_loss":
                totals["main_loss"] / n,

            "train_zc_norm":
                totals["zc_norm"] / n,

            "val_content_accuracy":
                val["content_accuracy"],

            "val_content_ce":
                val["content_ce"],

            "val_reference_kl":
                val["reference_kl"],

            "val_reference_accuracy":
                val["reference_accuracy"],

            "val_critic_accuracy":
                val["critic_accuracy"],

            "val_critic_ce":
                val["critic_ce"],

            "val_zc_norm":
                val["zc_norm_mean"],

            "alpha_mean":
                float(alpha.mean()),

            "alpha_std":
                float(alpha.std()),

            "alpha_min":
                float(alpha.min()),

            "alpha_max":
                float(alpha.max()),

            **probe,
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            args.output_dir
            / "training_history_linear_adv.csv",
            index=False,
        )

        torch.save(
            {
                "epoch": epoch,
                "seed": args.seed,
                "model_state_dict":
                    model.state_dict(),
                "critic_state_dict":
                    critic.state_dict(),
                "epoch_metrics":
                    row,
                "initial_validation":
                    initial_val,
                "initial_probe":
                    initial_probe,
                "args":
                    vars(args),
            },
            args.output_dir
            / f"epoch_{epoch:02d}_linear_adv.pt",
        )

        print(
            f"\nEpoch {epoch:02d} | "
            f"content={row['val_content_accuracy']:.4f} | "
            f"critic={row['val_critic_accuracy']:.4f} | "
            f"criticCE={row['val_critic_ce']:.4f} | "
            f"zcP={row['zc_persona_ridge_accuracy']:.4f} | "
            f"zcC={row['zc_content_ridge_accuracy']:.4f} | "
            f"alpha={row['alpha_mean']:.4f}"
        )

    (
        args.output_dir
        / "linear_adv_summary.json"
    ).write_text(
        json.dumps(
            {
                "initial_validation":
                    initial_val,

                "initial_probe":
                    initial_probe,

                "history":
                    history,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
