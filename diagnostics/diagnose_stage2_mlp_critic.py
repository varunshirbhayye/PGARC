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

from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "diagnostics"))

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated
import evaluate_stage2_gate_large_probe as probeutils


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# MLP attacker
# ============================================================

class MLPPersonaCritic(nn.Module):

    def __init__(
        self,
        input_dim=128,
        hidden1=256,
        hidden2=128,
        num_classes=200,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden1,
            ),
            nn.GELU(),

            nn.Linear(
                hidden1,
                hidden2,
            ),
            nn.GELU(),

            nn.Linear(
                hidden2,
                num_classes,
            ),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Train one attacker restart
# ============================================================

def train_one_restart(
    x_train,
    y_train,
    x_val,
    y_val,
    seed,
    epochs,
    batch_size,
    lr,
    weight_decay,
    grad_clip,
    device,
    output_dir,
):

    set_seed(seed)

    model = MLPPersonaCritic().to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    train_dataset = TensorDataset(
        torch.tensor(
            x_train,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_train,
            dtype=torch.long,
        ),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True,
    )

    x_val_tensor = torch.tensor(
        x_val,
        dtype=torch.float32,
        device=device,
    )

    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.long,
        device=device,
    )

    history = []

    best_val_accuracy = -1.0
    best_epoch = -1
    best_state = None

    for epoch in range(
        1,
        epochs + 1,
    ):

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model.train()

        train_total = 0
        train_correct = 0
        train_ce_sum = 0.0

        for xb, yb in train_loader:

            xb = xb.to(
                device,
                non_blocking=True,
            )

            yb = yb.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(xb)

            loss = F.cross_entropy(
                logits,
                yb,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip,
            )

            optimizer.step()

            n = yb.size(0)

            train_total += n

            train_ce_sum += (
                loss.item() * n
            )

            train_correct += (
                logits.argmax(1)
                == yb
            ).sum().item()

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        model.eval()

        with torch.no_grad():

            val_logits = model(
                x_val_tensor
            )

            val_ce = F.cross_entropy(
                val_logits,
                y_val_tensor,
            ).item()

            val_pred = (
                val_logits.argmax(1)
            )

            val_accuracy = (
                (
                    val_pred
                    == y_val_tensor
                )
                .float()
                .mean()
                .item()
            )

        row = {
            "restart_seed":
                seed,

            "epoch":
                epoch,

            "train_ce":
                train_ce_sum
                / train_total,

            "train_accuracy":
                train_correct
                / train_total,

            "val_ce":
                val_ce,

            "val_accuracy":
                val_accuracy,
        }

        history.append(row)

        if (
            val_accuracy
            > best_val_accuracy
        ):

            best_val_accuracy = (
                val_accuracy
            )

            best_epoch = epoch

            best_state = {
                k:
                    v.detach()
                    .cpu()
                    .clone()
                for k, v
                in model.state_dict().items()
            }

        print(
            f"seed={seed} "
            f"epoch={epoch:02d} | "
            f"train_acc="
            f"{row['train_accuracy']:.4f} | "
            f"val_acc="
            f"{val_accuracy:.4f} | "
            f"val_ce="
            f"{val_ce:.4f}"
        )

    # ========================================================
    # Final epoch result
    # ========================================================

    final_val_accuracy = (
        history[-1][
            "val_accuracy"
        ]
    )

    final_val_ce = (
        history[-1][
            "val_ce"
        ]
    )

    # ========================================================
    # Restore best attacker and save predictions
    # ========================================================

    model.load_state_dict(
        best_state
    )

    model.eval()

    with torch.no_grad():

        best_logits = model(
            x_val_tensor
        )

        best_pred = (
            best_logits
            .argmax(1)
            .cpu()
            .numpy()
        )

    np.save(
        output_dir
        / (
            f"mlp_predictions_"
            f"seed{seed}.npy"
        ),
        best_pred,
    )

    torch.save(
        {
            "seed":
                seed,

            "best_epoch":
                best_epoch,

            "best_val_accuracy":
                best_val_accuracy,

            "model_state_dict":
                best_state,
        },
        output_dir
        / (
            f"best_mlp_critic_"
            f"seed{seed}.pt"
        ),
    )

    return (
        pd.DataFrame(history),
        {
            "restart_seed":
                seed,

            "best_epoch":
                best_epoch,

            "best_val_accuracy":
                float(
                    best_val_accuracy
                ),

            "final_val_accuracy":
                float(
                    final_val_accuracy
                ),

            "final_val_ce":
                float(
                    final_val_ce
                ),
        },
    )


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
        "--model-checkpoint",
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
        "--train-samples",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--val-samples",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--extract-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--seed-offset",
        type=int,
        default=17,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--attacker-batch-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(args.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 80)
    print(
        "ADV-v2 FROZEN MLP PERSONA "
        "ATTACKER DIAGNOSTIC"
    )
    print("=" * 80)

    print("Device:", device)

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

    # EXACT same sampling protocol used
    # by the 30k/10k standardized probes.
    train_indices = (
        gated.sample_indices(
            len(train_dataset),
            args.train_samples,
            args.seed
            + args.seed_offset,
        )
    )

    val_indices = (
        gated.sample_indices(
            len(val_dataset),
            args.val_samples,
            args.seed
            + args.seed_offset
            + 1000,
        )
    )

    y_train = np.asarray(
        train_dataset.persona_labels
    )[train_indices]

    y_val = np.asarray(
        val_dataset.persona_labels
    )[val_indices]

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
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
    # Selected CE-linear-ADV model
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    model_ckpt = torch.load(
        args.model_checkpoint,
        map_location="cpu",
    )

    model.load_state_dict(
        model_ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    model.to(device)

    model.eval()
    model.frozen_eval()

    for p in model.parameters():
        p.requires_grad = False

    alpha = torch.sigmoid(
        model.gate_logits.detach()
    )

    print(
        "Checkpoint epoch:",
        model_ckpt.get(
            "epoch",
            "unknown",
        ),
    )

    print(
        "alpha mean:",
        float(alpha.mean()),
    )

    print(
        "alpha max:",
        float(alpha.max()),
    )

    # ========================================================
    # Extract exactly same frozen h
    # ========================================================

    print(
        "\nExtracting frozen train h..."
    )

    h_train = probeutils.extract_h(
        teacher.encoder,
        train_dataset,
        tokenizer,
        train_indices,
        args.extract_batch_size,
        args.max_length,
        device,
    )

    print(
        "Extracting frozen validation h..."
    )

    h_val = probeutils.extract_h(
        teacher.encoder,
        val_dataset,
        tokenizer,
        val_indices,
        args.extract_batch_size,
        args.max_length,
        device,
    )

    # ========================================================
    # Transform to selected z_c
    # ========================================================

    print(
        "Transforming train h -> z_c..."
    )

    (
        _,
        z_train,
        _,
    ) = probeutils.transform_h(
        model,
        h_train,
        args.extract_batch_size,
        device,
    )

    print(
        "Transforming validation h -> z_c..."
    )

    (
        _,
        z_val,
        _,
    ) = probeutils.transform_h(
        model,
        h_val,
        args.extract_batch_size,
        device,
    )

    print(
        "z_train:",
        z_train.shape
    )

    print(
        "z_val:",
        z_val.shape
    )

    # ========================================================
    # Linear controls on the EXACT same z_c
    # ========================================================

    print(
        "\nRunning linear control probes..."
    )

    ridge_accuracy = (
        probeutils.ridge_probe(
            z_train,
            y_train,
            z_val,
            y_val,
        )
    )

    logreg_accuracy = (
        probeutils.logreg_probe(
            z_train,
            y_train,
            z_val,
            y_val,
        )
    )

    linear_max = max(
        ridge_accuracy,
        logreg_accuracy,
    )

    print(
        "Ridge:",
        ridge_accuracy,
    )

    print(
        "LogReg:",
        logreg_accuracy,
    )

    print(
        "Linear max:",
        linear_max,
    )

    # ========================================================
    # Standardize MLP inputs using TRAIN ONLY
    # ========================================================

    scaler = StandardScaler()

    x_train = (
        scaler.fit_transform(
            z_train
        )
        .astype(np.float32)
    )

    x_val = (
        scaler.transform(
            z_val
        )
        .astype(np.float32)
    )

    np.save(
        args.output_dir
        / "persona_val_labels.npy",
        y_val,
    )

    # ========================================================
    # Three independent attacker restarts
    # ========================================================

    all_history = []
    restart_results = []

    for restart in range(
        args.restarts
    ):

        attacker_seed = (
            args.seed
            + 100
            + restart
        )

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"MLP RESTART "
            f"{restart + 1}/"
            f"{args.restarts} "
            f"(seed={attacker_seed})"
        )

        print(
            "=" * 80
        )

        (
            hist,
            result,
        ) = train_one_restart(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            seed=attacker_seed,
            epochs=args.epochs,
            batch_size=
                args.attacker_batch_size,
            lr=args.lr,
            weight_decay=
                args.weight_decay,
            grad_clip=
                args.grad_clip,
            device=device,
            output_dir=
                args.output_dir,
        )

        all_history.append(hist)
        restart_results.append(
            result
        )

    history_df = pd.concat(
        all_history,
        ignore_index=True,
    )

    restart_df = pd.DataFrame(
        restart_results
    )

    history_df.to_csv(
        args.output_dir
        / "mlp_critic_history.csv",
        index=False,
    )

    restart_df.to_csv(
        args.output_dir
        / "mlp_restart_summary.csv",
        index=False,
    )

    # ========================================================
    # Aggregate attacker strength
    # ========================================================

    best_values = (
        restart_df[
            "best_val_accuracy"
        ].to_numpy()
    )

    final_values = (
        restart_df[
            "final_val_accuracy"
        ].to_numpy()
    )

    mlp_best_max = float(
        best_values.max()
    )

    mlp_best_mean = float(
        best_values.mean()
    )

    mlp_best_std = float(
        best_values.std(
            ddof=1
        )
        if len(best_values) > 1
        else 0.0
    )

    mlp_final_mean = float(
        final_values.mean()
    )

    mlp_gain_vs_ridge = (
        mlp_best_max
        - ridge_accuracy
    )

    mlp_gain_vs_linear_max = (
        mlp_best_max
        - linear_max
    )

    summary = {
        "checkpoint_epoch":
            model_ckpt.get(
                "epoch",
                None,
            ),

        "train_samples":
            int(len(train_indices)),

        "val_samples":
            int(len(val_indices)),

        "ridge_accuracy":
            float(ridge_accuracy),

        "logreg_accuracy":
            float(logreg_accuracy),

        "linear_max":
            float(linear_max),

        "mlp_restarts":
            int(args.restarts),

        "mlp_best_accuracy_max":
            mlp_best_max,

        "mlp_best_accuracy_mean":
            mlp_best_mean,

        "mlp_best_accuracy_std":
            mlp_best_std,

        "mlp_final_accuracy_mean":
            mlp_final_mean,

        "mlp_gain_vs_ridge":
            float(
                mlp_gain_vs_ridge
            ),

        "mlp_gain_vs_linear_max":
            float(
                mlp_gain_vs_linear_max
            ),

        "restart_results":
            restart_results,
    }

    (
        args.output_dir
        / "mlp_critic_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FINAL MLP ATTACKER SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
