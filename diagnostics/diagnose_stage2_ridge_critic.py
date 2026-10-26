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

from torch.utils.data import DataLoader


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten_grads(
    grads,
    params,
):

    output = []

    for grad, param in zip(
        grads,
        params,
    ):

        if grad is None:

            output.append(
                torch.zeros_like(
                    param
                ).reshape(-1)
            )

        else:

            output.append(
                grad.reshape(-1)
            )

    return torch.cat(output)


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
        "--probe-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--gradient-batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--gradient-batches",
        type=int,
        default=20,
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

    yp_train = (
        train_dataset.persona_labels[
            train_indices
        ]
    )

    yp_val = (
        val_dataset.persona_labels[
            val_indices
        ]
    )

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    # ========================================================
    # PERSONA PRIOR
    # ========================================================

    counts = np.bincount(
        train_dataset.persona_labels,
        minlength=200,
    ).astype(np.float64)

    counts += 1e-8

    prior_np = (
        counts / counts.sum()
    )

    # ========================================================
    # LOAD STAGE-1 TEACHER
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
    # CURRENT LINEAR-ADV MODEL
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

    print("=" * 80)
    print("ADV-v2 RIDGE-STYLE LINEAR CRITIC DIAGNOSTIC")
    print("=" * 80)

    print(
        "Model checkpoint epoch:",
        model_ckpt.get(
            "epoch",
            "unknown",
        ),
    )

    alpha = torch.sigmoid(
        model.gate_logits.detach()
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
    # EXTRACT 30k/10k z_c
    # ========================================================

    print("\nExtracting 30k train representations...")

    (
        _,
        _,
        z_train,
    ) = gated.extract_representations(
        model=model,
        dataset=train_dataset,
        tokenizer=tokenizer,
        indices=train_indices,
        batch_size=
            args.probe_batch_size,
        max_length=
            args.max_length,
        device=device,
    )

    print("Extracting 10k validation representations...")

    (
        _,
        _,
        z_val,
    ) = gated.extract_representations(
        model=model,
        dataset=val_dataset,
        tokenizer=tokenizer,
        indices=val_indices,
        batch_size=
            args.probe_batch_size,
        max_length=
            args.max_length,
        device=device,
    )

    print(
        "z_train shape:",
        z_train.shape,
    )

    print(
        "z_val shape:",
        z_val.shape,
    )

    # ========================================================
    # EXACT EXTERNAL RIDGE PROBE
    # ========================================================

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

    ridge = RidgeClassifier()

    ridge.fit(
        z_train_scaled,
        yp_train,
    )

    sklearn_pred = ridge.predict(
        z_val_scaled
    )

    sklearn_accuracy = (
        accuracy_score(
            yp_val,
            sklearn_pred,
        )
    )

    print("\n" + "=" * 80)
    print("SKLEARN RIDGE")
    print("=" * 80)

    print(
        "Validation accuracy:",
        sklearn_accuracy,
    )

    # ========================================================
    # FOLD StandardScaler INTO A RAW-z TORCH LINEAR LAYER
    #
    # W ((z - mu) / scale) + b
    #
    # =
    #
    # (W / scale) z
    # +
    # [b - W(mu / scale)]
    # ========================================================

    coef = ridge.coef_.astype(
        np.float32
    )

    intercept = ridge.intercept_.astype(
        np.float32
    )

    mean = scaler.mean_.astype(
        np.float32
    )

    scale = scaler.scale_.astype(
        np.float32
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

    for p in ridge_torch.parameters():
        p.requires_grad = False

    ridge_torch.eval()

    # ========================================================
    # VERIFY EXACT PREDICTION AGREEMENT
    # ========================================================

    with torch.no_grad():

        z_val_tensor = torch.tensor(
            z_val,
            dtype=torch.float32,
            device=device,
        )

        torch_logits = ridge_torch(
            z_val_tensor
        )

        torch_pred = (
            torch_logits.argmax(
                dim=1
            )
            .cpu()
            .numpy()
        )

    torch_accuracy = accuracy_score(
        yp_val,
        torch_pred,
    )

    agreement = np.mean(
        torch_pred
        == sklearn_pred
    )

    print("\n" + "=" * 80)
    print("TORCH TRANSFER CHECK")
    print("=" * 80)

    print(
        "Torch accuracy:",
        torch_accuracy,
    )

    print(
        "Sklearn/Torch prediction agreement:",
        agreement,
    )

    if agreement < 0.999:

        raise RuntimeError(
            "Transferred Ridge classifier "
            "does not reproduce sklearn."
        )

    # ========================================================
    # GRADIENT DIAGNOSTIC
    # ========================================================

    print("\nRunning gradient diagnostic...")

    generator = torch.Generator()

    generator.manual_seed(
        args.seed + 999
    )

    text_loader = DataLoader(
        train_dataset,
        batch_size=
            args.gradient_batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=
            stage1.Collator(
                tokenizer,
                args.max_length,
            ),
        num_workers=2,
        pin_memory=True,
    )

    shared_params = [
        model.gate_logits,
        *list(
            model.content_extractor
            .parameters()
        ),
    ]

    rows = []

    for batch_idx, batch in enumerate(
        text_loader
    ):

        if (
            batch_idx
            >= args.gradient_batches
        ):
            break

        batch = stage1.move_batch(
            batch,
            device,
        )

        # Same representation-training regime.
        model.train()
        model.frozen_eval()

        out = model(
            batch["input_ids"],
            batch["attention_mask"],
        )

        # --------------------------------------------
        # Existing base objective
        # --------------------------------------------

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

        base_loss = (
            content_ce
            + args.lambda_zc_norm
            * norm_loss
            + args.lambda_ref
            * ref_loss
        )

        # --------------------------------------------
        # Ridge attacker on current z_c
        # --------------------------------------------

        ridge_logits = ridge_torch(
            out["z_c_normalized"]
        )

        # RidgeClassifier trains one-vs-rest regression
        # targets encoded as {-1, +1}, not softmax CE.
        ridge_targets = torch.full_like(
            ridge_logits,
            -1.0,
        )

        ridge_targets.scatter_(
            1,
            batch["persona_label"].view(-1, 1),
            1.0,
        )

        # SSE per example, averaged over the batch.
        # The L2 penalty on the frozen Ridge weights is constant
        # with respect to z_c, so it does not contribute to the
        # representation gradient.
        ridge_squared_loss = (
            (
                ridge_logits
                - ridge_targets
            ) ** 2
        ).sum(dim=1).mean()

        ridge_accuracy = (
            (
                ridge_logits.argmax(1)
                == batch["persona_label"]
            )
            .float()
            .mean()
        )

        # Representation maximizes Ridge regression error.
        ridge_adv_loss = -ridge_squared_loss

        # --------------------------------------------
        # Gradients
        # --------------------------------------------

        g_base = torch.autograd.grad(
            base_loss,
            shared_params,
            retain_graph=True,
            allow_unused=True,
        )

        g_ridge = torch.autograd.grad(
            ridge_adv_loss,
            shared_params,
            retain_graph=False,
            allow_unused=True,
        )

        vb = flatten_grads(
            g_base,
            shared_params,
        )

        vr = flatten_grads(
            g_ridge,
            shared_params,
        )

        base_norm = torch.norm(vb)
        ridge_norm = torch.norm(vr)

        cosine = F.cosine_similarity(
            vb.unsqueeze(0),
            vr.unsqueeze(0),
            dim=1,
        ).item()

        # Gate-only portions
        gate_base_norm = (
            torch.norm(
                g_base[0]
            ).item()
            if g_base[0]
            is not None
            else 0.0
        )

        gate_ridge_norm = (
            torch.norm(
                g_ridge[0]
            ).item()
            if g_ridge[0]
            is not None
            else 0.0
        )

        rows.append({
            "batch":
                batch_idx + 1,

            "content_ce":
                float(
                    content_ce.item()
                ),

            "reference_kl":
                float(
                    ref_loss.item()
                ),

            "ridge_squared_loss":
                float(
                    ridge_squared_loss.item()
                ),

            "ridge_accuracy":
                float(
                    ridge_accuracy.item()
                ),

            "grad_base":
                float(
                    base_norm.item()
                ),

            "grad_ridge_unweighted":
                float(
                    ridge_norm.item()
                ),

            "base_ridge_cosine":
                float(cosine),

            "lambda_equal":
                (
                    float(
                        base_norm.item()
                        / ridge_norm.item()
                    )
                    if ridge_norm.item() > 0
                    else float("inf")
                ),

            "gate_grad_base":
                float(
                    gate_base_norm
                ),

            "gate_grad_ridge":
                float(
                    gate_ridge_norm
                ),
        })

    df = pd.DataFrame(rows)

    summary = {
        "ridge_sklearn_accuracy":
            float(
                sklearn_accuracy
            ),

        "ridge_torch_accuracy":
            float(
                torch_accuracy
            ),

        "ridge_transfer_agreement":
            float(
                agreement
            ),
    }

    for col in [
        "content_ce",
        "reference_kl",
        "ridge_squared_loss",
        "ridge_accuracy",
        "grad_base",
        "grad_ridge_unweighted",
        "base_ridge_cosine",
        "lambda_equal",
        "gate_grad_base",
        "gate_grad_ridge",
    ]:

        summary[
            col + "_mean"
        ] = float(
            df[col].mean()
        )

        summary[
            col + "_std"
        ] = float(
            df[col].std(
                ddof=1
            )
        )

    df.to_csv(
        args.output_dir
        / "ridge_gradient_batches.csv",
        index=False,
    )

    (
        args.output_dir
        / "ridge_gradient_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\n" + "=" * 80)
    print("RIDGE GRADIENT SUMMARY")
    print("=" * 80)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nSaved to:")
    print(args.output_dir)


if __name__ == "__main__":
    main()
