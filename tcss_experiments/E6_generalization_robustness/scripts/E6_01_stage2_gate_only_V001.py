#!/usr/bin/env python3

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))

import train_stage1_persona_subspace as stage1
import train_stage2_content_baseline as stage2base
import train_stage2_gated_teacher as gated


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(
    model,
    loader,
    persona_prior,
    lambda_ref,
    lambda_norm,
    norm_target,
    device,
):
    model.eval()
    model.frozen_eval()

    total = 0
    content_correct = 0
    ref_correct = 0

    sums = {
        "content_ce": 0.0,
        "reference_kl": 0.0,
        "norm_loss": 0.0,
        "total_loss": 0.0,
        "zc_norm": 0.0,
    }

    with torch.no_grad():
        for batch in loader:
            batch = stage1.move_batch(batch, device)

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            content_ce = F.cross_entropy(
                out["content_logits"],
                batch["content_label"],
            )

            ref_loss = gated.reference_prior_kl(
                out["ref_persona_logits"],
                persona_prior,
            )

            norm_loss = gated.zc_norm_loss(
                out["z_c"],
                norm_target,
            )

            loss = (
                content_ce
                + lambda_ref * ref_loss
                + lambda_norm * norm_loss
            )

            n = batch["content_label"].size(0)
            total += n

            content_correct += (
                out["content_logits"].argmax(1)
                == batch["content_label"]
            ).sum().item()

            ref_correct += (
                out["ref_persona_logits"].argmax(1)
                == batch["persona_label"]
            ).sum().item()

            sums["content_ce"] += content_ce.item() * n
            sums["reference_kl"] += ref_loss.item() * n
            sums["norm_loss"] += norm_loss.item() * n
            sums["total_loss"] += loss.item() * n

            sums["zc_norm"] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                ).sum().item()
            )

    alpha = torch.sigmoid(
        model.gate_logits.detach()
    )

    return {
        "content_ce":
            sums["content_ce"] / total,

        "content_accuracy":
            content_correct / total,

        "reference_kl":
            sums["reference_kl"] / total,

        "reference_persona_accuracy":
            ref_correct / total,

        "norm_loss":
            sums["norm_loss"] / total,

        "total_loss":
            sums["total_loss"] / total,

        "zc_norm_mean":
            sums["zc_norm"] / total,

        "alpha_mean":
            float(alpha.mean().item()),

        "alpha_min":
            float(alpha.min().item()),

        "alpha_max":
            float(alpha.max().item()),

        "alpha_std":
            float(alpha.std().item()),
    }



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
        "--content-checkpoint",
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
        "--gate-init",
        type=float,
        default=-4.0,
    )

    parser.add_argument(
        "--gate-learning-rate",
        type=float,
        default=0.001,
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

    # Empirical persona prior.
    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    persona_prior_np = (
        counts / counts.sum()
    )

    tokenizer = (
        stage1.AutoTokenizer.from_pretrained(
            backbone_name,
            use_fast=True,
        )
    )

    collator = stage1.Collator(
        tokenizer,
        args.max_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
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
    # Load corrected Stage-1 teacher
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
    # Construct gated model
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=args.gate_init,
    )

    # ========================================================
    # Warm-start the mature content branch
    # ========================================================

    content_ckpt = torch.load(
        args.content_checkpoint,
        map_location="cpu",
    )

    missing, unexpected = model.load_state_dict(
        content_ckpt["model_state_dict"],
        strict=False,
    )

    if set(missing) != {"gate_logits"}:
        raise RuntimeError(
            f"Unexpected missing keys: {missing}"
        )

    if unexpected:
        raise RuntimeError(
            f"Unexpected keys: {unexpected}"
        )

    # ========================================================
    # Freeze EVERYTHING except gate logits
    # ========================================================

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.gate_logits.requires_grad = True

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)

    persona_prior = torch.tensor(
        persona_prior_np,
        dtype=torch.float32,
        device=device,
    )

    print("=" * 80)
    print(
        "ADV-v2 Stage 2 — Gate-Only Privacy Diagnostic"
    )
    print("=" * 80)

    print(
        "Teacher epoch:",
        teacher_ckpt.get("epoch"),
    )

    print(
        "Content warm-start epoch:",
        content_ckpt.get("epoch"),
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
        "Gate LR:",
        args.gate_learning_rate,
    )

    print(
        "Trainable parameter count:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    if sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    ) != 128:
        raise RuntimeError(
            "Gate-only run must have exactly 128 "
            "trainable parameters."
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
    # Initial evaluation
    # ========================================================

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

    initial_val = evaluate(
        model,
        val_loader,
        persona_prior,
        args.lambda_ref,
        args.lambda_zc_norm,
        args.zc_norm_target,
        device,
    )

    print("\nINITIAL VALIDATION")
    print(
        json.dumps(
            initial_val,
            indent=2,
        )
    )

    print("\nINITIAL PROBE")
    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # ========================================================
    # Optimizer: gate only
    # ========================================================

    optimizer = torch.optim.Adam(
        [model.gate_logits],
        lr=args.gate_learning_rate,
    )

    history = []

    # ========================================================
    # Training
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        model.train()

        # Every frozen module must remain deterministic.
        model.encoder.eval()
        model.persona_subspace.eval()
        model.persona_classifier.eval()
        model.content_extractor.eval()
        model.content_classifier.eval()

        total = 0

        sums = {
            "content_ce": 0.0,
            "reference_kl": 0.0,
            "norm_loss": 0.0,
            "total_loss": 0.0,
        }

        content_correct = 0
        ref_correct = 0

        for batch in train_loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(
                set_to_none=True,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            content_ce = F.cross_entropy(
                out["content_logits"],
                batch["content_label"],
            )

            ref_loss = gated.reference_prior_kl(
                out["ref_persona_logits"],
                persona_prior,
            )

            norm_loss = gated.zc_norm_loss(
                out["z_c"],
                args.zc_norm_target,
            )

            loss = (
                content_ce
                + args.lambda_ref
                * ref_loss
                + args.lambda_zc_norm
                * norm_loss
            )

            loss.backward()

            optimizer.step()

            n = batch["content_label"].size(0)
            total += n

            sums["content_ce"] += (
                content_ce.item() * n
            )

            sums["reference_kl"] += (
                ref_loss.item() * n
            )

            sums["norm_loss"] += (
                norm_loss.item() * n
            )

            sums["total_loss"] += (
                loss.item() * n
            )

            content_correct += (
                out["content_logits"].argmax(1)
                == batch["content_label"]
            ).sum().item()

            ref_correct += (
                out["ref_persona_logits"].argmax(1)
                == batch["persona_label"]
            ).sum().item()

        val = evaluate(
            model,
            val_loader,
            persona_prior,
            args.lambda_ref,
            args.lambda_zc_norm,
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

        row = {
            "epoch": epoch,

            "train_content_ce":
                sums["content_ce"] / total,

            "train_content_accuracy":
                content_correct / total,

            "train_reference_kl":
                sums["reference_kl"] / total,

            "train_reference_accuracy":
                ref_correct / total,

            "train_norm_loss":
                sums["norm_loss"] / total,

            "train_total_loss":
                sums["total_loss"] / total,

            "val_content_ce":
                val["content_ce"],

            "val_content_accuracy":
                val["content_accuracy"],

            "val_reference_kl":
                val["reference_kl"],

            "val_reference_accuracy":
                val[
                    "reference_persona_accuracy"
                ],

            "val_zc_norm_mean":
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
            / "training_history_gate_only.csv",
            index=False,
        )

        torch.save(
            {
                "epoch": epoch,
                "seed": args.seed,
                "model_state_dict":
                    model.state_dict(),
                "epoch_metrics":
                    row,
                "initial_probe":
                    initial_probe,
                "initial_validation":
                    initial_val,
                "args":
                    vars(args),
            },
            args.output_dir
            / f"epoch_{epoch:02d}_gate_only.pt",
        )

        print(
            f"\nEpoch {epoch} | "
            f"alpha={row['alpha_mean']:.4f} | "
            f"val_content={row['val_content_accuracy']:.4f} | "
            f"ref_KL={row['val_reference_kl']:.4f} | "
            f"hc_persona={row['hc_persona_ridge_accuracy']:.4f} | "
            f"zc_persona={row['zc_persona_ridge_accuracy']:.4f} | "
            f"zc_content={row['zc_content_ridge_accuracy']:.4f}"
        )

    payload = {
        "initial_validation":
            initial_val,
        "initial_probe":
            initial_probe,
        "history":
            history,
    }

    (
        args.output_dir
        / "gate_only_summary.json"
    ).write_text(
        json.dumps(
            payload,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
