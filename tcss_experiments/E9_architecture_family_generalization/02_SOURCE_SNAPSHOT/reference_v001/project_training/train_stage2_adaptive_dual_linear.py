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
import train_stage2_gated_teacher as gated
import train_stage2_dual_linear_adv as dual


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)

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

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)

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

    # Main representation schedule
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

    # CE linear attacker
    parser.add_argument(
        "--ce-critic-lr",
        type=float,
        default=0.003,
    )

    parser.add_argument(
        "--ce-critic-steps",
        type=int,
        default=5,
    )

    # Adaptive least-squares attacker
    parser.add_argument(
        "--ls-critic-lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--ls-critic-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--lambda-ce-adv",
        type=float,
        default=0.40,
    )

    parser.add_argument(
        "--lambda-ls-adv",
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
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    # Exact Ridge initialization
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
        "--ridge-alpha",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--ridge-seed-offset",
        type=int,
        default=17,
    )

    # Mini probe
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
    # DATA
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

    train_dataset = stage1.PersonaContentDataset(
        train_records,
        train_content_labels,
    )

    val_dataset = stage1.PersonaContentDataset(
        val_records,
        val_content_labels,
    )

    tokenizer = (
        stage1.AutoTokenizer.from_pretrained(
            "distilbert-base-uncased",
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

    # Persona prior
    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    prior_np = (
        counts / counts.sum()
    )

    # ========================================================
    # STAGE-1 TEACHER
    # ========================================================

    teacher = stage1.PersonaSubspaceModel(
        model_name="distilbert-base-uncased",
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
    # SELECTED LINEAR-ADV WARM START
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
        warm_ckpt["model_state_dict"],
        strict=True,
    )

    # Frozen teacher
    for p in model.encoder.parameters():
        p.requires_grad = False

    for p in model.persona_subspace.parameters():
        p.requires_grad = False

    for p in model.persona_classifier.parameters():
        p.requires_grad = False

    model.gate_logits.requires_grad = True

    for p in model.content_extractor.parameters():
        p.requires_grad = True

    for p in model.content_classifier.parameters():
        p.requires_grad = True

    # ========================================================
    # LIVE CE CRITIC
    # ========================================================

    ce_critic = dual.LinearPersonaCritic(
        input_dim=128,
        num_persona_classes=200,
    )

    ce_critic.load_state_dict(
        warm_ckpt["critic_state_dict"]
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
    # EXACT RIDGE INITIALIZATION
    # ========================================================

    ridge_train_indices = dual.sample_indices(
        len(train_dataset),
        args.ridge_fit_samples,
        args.seed + args.ridge_seed_offset,
    )

    ridge_val_indices = dual.sample_indices(
        len(val_dataset),
        args.ridge_val_samples,
        args.seed
        + args.ridge_seed_offset
        + 1000,
    )

    print("=" * 80)
    print(
        "ADV-v2 — ADAPTIVE DUAL LINEAR ATTACKERS"
    )
    print("=" * 80)

    print(
        "Warm-start Linear-ADV epoch:",
        warm_ckpt.get("epoch"),
    )

    print(
        "lambda CE ADV:",
        args.lambda_ce_adv,
    )

    print(
        "lambda LS ADV:",
        args.lambda_ls_adv,
    )

    print(
        "CE critic steps:",
        args.ce_critic_steps,
    )

    print(
        "LS critic steps:",
        args.ls_critic_steps,
    )

    print(
        "\nFitting exact Ridge initialization..."
    )

    (
        ls_critic,
        ridge_init_metrics,
    ) = dual.fit_ridge_attacker(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        train_indices=ridge_train_indices,
        val_indices=ridge_val_indices,
        batch_size=args.ridge_batch_size,
        max_length=args.max_length,
        device=device,
        ridge_alpha=args.ridge_alpha,
    )

    # Ridge transfer function returns a frozen layer.
    # It now becomes a LIVE least-squares critic.
    for p in ls_critic.parameters():
        p.requires_grad = True

    print(
        "\nRIDGE INITIALIZATION"
    )

    print(
        json.dumps(
            ridge_init_metrics,
            indent=2,
        )
    )

    # ========================================================
    # MINI-PROBE SUBSETS
    # ========================================================

    train_probe_indices = dual.sample_indices(
        len(train_dataset),
        args.probe_train_samples,
        args.seed + args.probe_seed_offset,
    )

    val_probe_indices = dual.sample_indices(
        len(val_dataset),
        args.probe_val_samples,
        args.seed
        + args.probe_seed_offset
        + 1000,
    )

    # ========================================================
    # INITIAL VALIDATION
    # ========================================================

    initial_val = dual.evaluate(
        model=model,
        ce_critic=ce_critic,
        ridge_critic=ls_critic,
        loader=val_loader,
        persona_prior=persona_prior,
        lambda_norm=args.lambda_zc_norm,
        lambda_ref=args.lambda_ref,
        lambda_ce_adv=args.lambda_ce_adv,
        lambda_ridge_adv=args.lambda_ls_adv,
        norm_target=args.zc_norm_target,
        device=device,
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
        train_indices=train_probe_indices,
        val_indices=val_probe_indices,
    )

    print("\nINITIAL VALIDATION")
    print(
        json.dumps(
            initial_val,
            indent=2,
        )
    )

    print("\nINITIAL MINI-PROBE")
    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # ========================================================
    # OPTIMIZERS
    # ========================================================

    gate_params = [
        model.gate_logits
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

    main_optimizer = torch.optim.AdamW(
        [
            {
                "params": gate_params,
                "lr": args.gate_lr,
            },
            {
                "params": content_params,
                "lr": args.content_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )

    ce_optimizer = torch.optim.AdamW(
        ce_critic.parameters(),
        lr=args.ce_critic_lr,
        weight_decay=args.weight_decay,
    )

    # No weight decay here:
    # the critic starts from the exact regularized Ridge
    # solution and then tracks representation changes.
    ls_optimizer = torch.optim.Adam(
        ls_critic.parameters(),
        lr=args.ls_critic_lr,
    )

    history = []

    # ========================================================
    # TRAINING
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        total = 0

        sums = {
            "content_correct": 0,
            "content_ce": 0.0,

            "ce_correct": 0,
            "ce_ce": 0.0,

            "ls_correct": 0,
            "ls_loss": 0.0,

            "ref_kl": 0.0,
            "main_loss": 0.0,
        }

        for batch in train_loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            # =================================================
            # A. ADAPTIVE CE CRITIC
            # =================================================

            model.train()
            model.frozen_eval()

            ce_critic.train()

            for p in ce_critic.parameters():
                p.requires_grad = True

            for _ in range(
                args.ce_critic_steps
            ):

                ce_optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.no_grad():

                    out_det = model(
                        batch["input_ids"],
                        batch["attention_mask"],
                    )

                    z_det = (
                        out_det[
                            "z_c_normalized"
                        ].detach()
                    )

                ce_logits = ce_critic(
                    z_det
                )

                ce_loss = F.cross_entropy(
                    ce_logits,
                    batch["persona_label"],
                )

                ce_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    ce_critic.parameters(),
                    args.grad_clip,
                )

                ce_optimizer.step()

            # =================================================
            # B. ADAPTIVE LEAST-SQUARES CRITIC
            # =================================================

            ls_critic.train()

            for p in ls_critic.parameters():
                p.requires_grad = True

            for _ in range(
                args.ls_critic_steps
            ):

                ls_optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.no_grad():

                    out_det = model(
                        batch["input_ids"],
                        batch["attention_mask"],
                    )

                    z_det = (
                        out_det[
                            "z_c_normalized"
                        ].detach()
                    )

                ls_scores = ls_critic(
                    z_det
                )

                ls_loss = (
                    dual.ridge_squared_loss(
                        ls_scores,
                        batch["persona_label"],
                    )
                )

                ls_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    ls_critic.parameters(),
                    args.grad_clip,
                )

                ls_optimizer.step()

            # =================================================
            # C. MAIN REPRESENTATION UPDATE
            # =================================================

            model.train()
            model.frozen_eval()

            ce_critic.eval()
            ls_critic.eval()

            for p in ce_critic.parameters():
                p.requires_grad = False

            for p in ls_critic.parameters():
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

            ce_logits_main = ce_critic(
                out["z_c_normalized"]
            )

            ce_adv_loss = F.cross_entropy(
                ce_logits_main,
                batch["persona_label"],
            )

            ls_scores_main = ls_critic(
                out["z_c_normalized"]
            )

            ls_adv_loss = (
                dual.ridge_squared_loss(
                    ls_scores_main,
                    batch["persona_label"],
                )
            )

            main_loss = (
                content_ce
                + args.lambda_zc_norm
                * norm_loss
                + args.lambda_ref
                * ref_loss
                - args.lambda_ce_adv
                * ce_adv_loss
                - args.lambda_ls_adv
                * ls_adv_loss
            )

            main_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                args.grad_clip,
            )

            main_optimizer.step()

            # Restore critics.
            for p in ce_critic.parameters():
                p.requires_grad = True

            for p in ls_critic.parameters():
                p.requires_grad = True

            # =================================================
            # Logging
            # =================================================

            n = batch["persona_label"].size(0)

            total += n

            sums["content_correct"] += (
                out["content_logits"]
                .argmax(1)
                == batch["content_label"]
            ).sum().item()

            sums["content_ce"] += (
                content_ce.item() * n
            )

            sums["ce_correct"] += (
                ce_logits_main.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            sums["ce_ce"] += (
                ce_adv_loss.item() * n
            )

            sums["ls_correct"] += (
                ls_scores_main.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            sums["ls_loss"] += (
                ls_adv_loss.item() * n
            )

            sums["ref_kl"] += (
                ref_loss.item() * n
            )

            sums["main_loss"] += (
                main_loss.item() * n
            )

        # ====================================================
        # VALIDATION
        # ====================================================

        val = dual.evaluate(
            model=model,
            ce_critic=ce_critic,
            ridge_critic=ls_critic,
            loader=val_loader,
            persona_prior=persona_prior,
            lambda_norm=args.lambda_zc_norm,
            lambda_ref=args.lambda_ref,
            lambda_ce_adv=args.lambda_ce_adv,
            lambda_ridge_adv=args.lambda_ls_adv,
            norm_target=args.zc_norm_target,
            device=device,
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
            train_indices=train_probe_indices,
            val_indices=val_probe_indices,
        )

        alpha = torch.sigmoid(
            model.gate_logits.detach()
        )

        row = {
            "epoch": epoch,

            "train_content_accuracy":
                sums["content_correct"]
                / total,

            "train_content_ce":
                sums["content_ce"]
                / total,

            "train_ce_critic_accuracy":
                sums["ce_correct"]
                / total,

            "train_ce_critic_ce":
                sums["ce_ce"]
                / total,

            "train_ls_critic_accuracy":
                sums["ls_correct"]
                / total,

            "train_ls_squared_loss":
                sums["ls_loss"]
                / total,

            "train_reference_kl":
                sums["ref_kl"]
                / total,

            "train_main_loss":
                sums["main_loss"]
                / total,

            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_ce_critic_accuracy":
                val[
                    "ce_critic_accuracy"
                ],

            "val_ce_critic_ce":
                val[
                    "ce_critic_ce"
                ],

            "val_ls_critic_accuracy":
                val[
                    "ridge_accuracy"
                ],

            "val_ls_squared_loss":
                val[
                    "ridge_squared_loss"
                ],

            "val_reference_kl":
                val[
                    "reference_kl"
                ],

            "val_zc_norm":
                val[
                    "zc_norm_mean"
                ],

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
            / "training_history_adaptive_dual_linear.csv",
            index=False,
        )

        torch.save(
            {
                "epoch": epoch,
                "seed": args.seed,

                "model_state_dict":
                    model.state_dict(),

                "ce_critic_state_dict":
                    ce_critic.state_dict(),

                "ls_critic_state_dict":
                    ls_critic.state_dict(),

                "ridge_initialization":
                    ridge_init_metrics,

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
            / (
                f"epoch_{epoch:02d}_"
                "adaptive_dual_linear.pt"
            ),
        )

        print(
            f"\nEpoch {epoch:02d} | "
            f"content="
            f"{row['val_content_accuracy']:.4f} | "
            f"CE="
            f"{row['val_ce_critic_accuracy']:.4f} | "
            f"LS="
            f"{row['val_ls_critic_accuracy']:.4f} | "
            f"zcP="
            f"{row['zc_persona_ridge_accuracy']:.4f} | "
            f"zcC="
            f"{row['zc_content_ridge_accuracy']:.4f} | "
            f"norm="
            f"{row['val_zc_norm']:.4f} | "
            f"alpha="
            f"{row['alpha_mean']:.4f}"
        )

    (
        args.output_dir
        / "adaptive_dual_linear_summary.json"
    ).write_text(
        json.dumps(
            {
                "ridge_initialization":
                    ridge_init_metrics,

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
