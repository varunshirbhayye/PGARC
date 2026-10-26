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


# ============================================================
# Import the validated Stage-1 infrastructure
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(
    0,
    str(ROOT / "training"),
)

import train_stage1_persona_subspace as stage1


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Content extractor
# ============================================================

class ContentExtractor(nn.Module):
    """
    Stage-2 content bottleneck.

        h:   768
             |
             v
            256
             |
            GELU
             |
          Dropout
             |
             v
        z_c: 128
    """

    def __init__(
        self,
        input_dim=768,
        hidden_dim=256,
        output_dim=128,
        dropout=0.10,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                output_dim,
            ),
        )

    def forward(self, h):
        return self.net(h)


# ============================================================
# Stage-2 baseline model
# ============================================================

class Stage2ContentBaseline(nn.Module):

    def __init__(
        self,
        teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
    ):
        super().__init__()

        # --------------------------------------------
        # Stage-1 components
        # --------------------------------------------

        self.encoder = teacher.encoder

        self.persona_subspace = (
            teacher.persona_subspace
        )

        self.persona_classifier = (
            teacher.persona_classifier
        )

        # Stage-1 teacher is entirely frozen.
        for module in [
            self.encoder,
            self.persona_subspace,
            self.persona_classifier,
        ]:
            for parameter in module.parameters():
                parameter.requires_grad = False

        hidden_dim = (
            self.encoder.config.hidden_size
        )

        # --------------------------------------------
        # New Stage-2 content pathway
        # --------------------------------------------

        self.content_extractor = (
            ContentExtractor(
                input_dim=hidden_dim,
                hidden_dim=content_hidden,
                output_dim=rep_dim,
                dropout=dropout,
            )
        )

        self.content_classifier = nn.Linear(
            rep_dim,
            num_content_classes,
        )

    def encode(
        self,
        input_ids,
        attention_mask,
    ):

        # Encoder is frozen, but we still need h
        # for the trainable content branch.
        with torch.no_grad():

            output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            h = (
                output.last_hidden_state[:, 0]
            )

        return h

    def forward(
        self,
        input_ids,
        attention_mask,
    ):

        h = self.encode(
            input_ids,
            attention_mask,
        )

        z_c = self.content_extractor(h)

        z_c_normalized = F.normalize(
            z_c,
            p=2,
            dim=1,
        )

        content_logits = (
            self.content_classifier(
                z_c_normalized
            )
        )

        return {
            "h": h,
            "z_c": z_c,
            "z_c_normalized":
                z_c_normalized,
            "content_logits":
                content_logits,
        }


# ============================================================
# Losses
# ============================================================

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
        (norms - target) ** 2
    )


# ============================================================
# Probe helpers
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


def ridge_probe(
    x_train,
    y_train,
    x_val,
    y_val,
):

    scaler = StandardScaler()

    x_train = scaler.fit_transform(
        x_train
    )

    x_val = scaler.transform(
        x_val
    )

    clf = RidgeClassifier()

    clf.fit(
        x_train,
        y_train,
    )

    pred = clf.predict(
        x_val
    )

    return float(
        accuracy_score(
            y_val,
            pred,
        )
    )


def extract_representations(
    model,
    dataset,
    tokenizer,
    indices,
    batch_size,
    max_length,
    device,
):

    subset = [
        dataset[int(i)]
        for i in indices
    ]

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

    h_values = []
    zc_values = []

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

            h_values.append(
                out["h"]
                .cpu()
                .numpy()
            )

            zc_values.append(
                out["z_c_normalized"]
                .cpu()
                .numpy()
            )

    return (
        np.concatenate(
            h_values,
            axis=0,
        ),
        np.concatenate(
            zc_values,
            axis=0,
        ),
    )


def run_mini_probe(
    model,
    train_dataset,
    val_dataset,
    tokenizer,
    args,
    device,
    train_indices,
    val_indices,
):

    h_train, zc_train = (
        extract_representations(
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
    )

    h_val, zc_val = (
        extract_representations(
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

    yc_train = (
        train_dataset.content_labels[
            train_indices
        ]
    )

    yc_val = (
        val_dataset.content_labels[
            val_indices
        ]
    )

    h_persona = ridge_probe(
        h_train,
        yp_train,
        h_val,
        yp_val,
    )

    h_content = ridge_probe(
        h_train,
        yc_train,
        h_val,
        yc_val,
    )

    zc_persona = ridge_probe(
        zc_train,
        yp_train,
        zc_val,
        yp_val,
    )

    zc_content = ridge_probe(
        zc_train,
        yc_train,
        zc_val,
        yc_val,
    )

    return {
        "h_persona_ridge_accuracy":
            h_persona,

        "h_content_ridge_accuracy":
            h_content,

        "zc_persona_ridge_accuracy":
            zc_persona,

        "zc_content_ridge_accuracy":
            zc_content,

        "persona_reduction_vs_h":
            h_persona - zc_persona,

        "content_retention_vs_h":
            (
                zc_content / h_content
                if h_content > 0
                else float("nan")
            ),
    }


# ============================================================
# Validation
# ============================================================

def run_validation(
    model,
    loader,
    device,
    lambda_norm,
    norm_target,
):

    model.eval()

    total = 0
    correct = 0

    ce_sum = 0.0
    norm_loss_sum = 0.0
    loss_sum = 0.0
    norm_sum = 0.0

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

            norm_loss = zc_norm_loss(
                out["z_c"],
                target=norm_target,
            )

            loss = (
                content_ce
                + lambda_norm
                * norm_loss
            )

            current = (
                batch["content_label"]
                .size(0)
            )

            total += current

            correct += (
                out["content_logits"]
                .argmax(dim=1)
                == batch["content_label"]
            ).sum().item()

            ce_sum += (
                content_ce.item()
                * current
            )

            norm_loss_sum += (
                norm_loss.item()
                * current
            )

            loss_sum += (
                loss.item()
                * current
            )

            norm_sum += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

    return {
        "content_ce":
            ce_sum / total,

        "norm_loss":
            norm_loss_sum / total,

        "total_loss":
            loss_sum / total,

        "content_accuracy":
            correct / total,

        "zc_norm_mean":
            norm_sum / total,
    }


# ============================================================
# Freeze audit
# ============================================================

def freeze_audit(model):

    print("\nFREEZE AUDIT")
    print("-" * 70)

    if hasattr(
        model.encoder,
        "embeddings",
    ):
        print(
            "Embeddings trainable:",
            any(
                p.requires_grad
                for p in
                model.encoder.embeddings.parameters()
            ),
        )

    if hasattr(
        model.encoder,
        "transformer",
    ):
        layers = (
            model.encoder.transformer.layer
        )

    else:
        layers = (
            model.encoder.encoder.layer
        )

    for i, layer in enumerate(layers):

        print(
            f"Transformer layer {i} trainable:",
            any(
                p.requires_grad
                for p in layer.parameters()
            ),
        )

    print(
        "W_p trainable:",
        any(
            p.requires_grad
            for p in
            model.persona_subspace.parameters()
        ),
    )

    print(
        "Persona classifier trainable:",
        any(
            p.requires_grad
            for p in
            model.persona_classifier.parameters()
        ),
    )

    print(
        "Content extractor trainable:",
        any(
            p.requires_grad
            for p in
            model.content_extractor.parameters()
        ),
    )

    print(
        "Content classifier trainable:",
        any(
            p.requires_grad
            for p in
            model.content_classifier.parameters()
        ),
    )


# ============================================================
# Smoke test
# ============================================================

def run_smoke_test(
    model,
    loader,
    device,
    lambda_norm,
    norm_target,
):

    print("\n" + "=" * 80)
    print("ADV-v2 STAGE-2 CONTENT BASELINE SMOKE TEST")
    print("=" * 80)

    freeze_audit(model)

    model.train()

    # Frozen Stage-1 modules must remain deterministic.
    model.encoder.eval()
    model.persona_subspace.eval()
    model.persona_classifier.eval()

    batch = next(
        iter(loader)
    )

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

    norm_loss = zc_norm_loss(
        out["z_c"],
        norm_target,
    )

    loss = (
        content_ce
        + lambda_norm
        * norm_loss
    )

    model.zero_grad(
        set_to_none=True
    )

    loss.backward()

    content_grad = 0.0

    for parameter in (
        model.content_extractor.parameters()
    ):
        if parameter.grad is not None:
            content_grad += (
                parameter.grad.norm().item()
                ** 2
            )

    content_grad = (
        content_grad ** 0.5
    )

    classifier_grad = 0.0

    for parameter in (
        model.content_classifier.parameters()
    ):
        if parameter.grad is not None:
            classifier_grad += (
                parameter.grad.norm().item()
                ** 2
            )

    classifier_grad = (
        classifier_grad ** 0.5
    )

    frozen_grad_count = sum(
        1
        for parameter in list(
            model.encoder.parameters()
        )
        + list(
            model.persona_subspace.parameters()
        )
        + list(
            model.persona_classifier.parameters()
        )
        if parameter.grad is not None
    )

    print("\nSHAPES")
    print(
        "h:",
        tuple(out["h"].shape),
    )
    print(
        "z_c:",
        tuple(out["z_c"].shape),
    )
    print(
        "content_logits:",
        tuple(
            out["content_logits"].shape
        ),
    )

    print("\nLOSSES")

    print(
        "Content CE:",
        float(content_ce.item()),
    )

    print(
        "Norm loss:",
        float(norm_loss.item()),
    )

    print(
        "lambda_norm * norm:",
        float(
            lambda_norm
            * norm_loss.item()
        ),
    )

    print(
        "Total loss:",
        float(loss.item()),
    )

    print(
        "Mean z_c norm:",
        float(
            torch.norm(
                out["z_c"],
                p=2,
                dim=1,
            ).mean().item()
        ),
    )

    print("\nGRADIENTS")

    print(
        "Content extractor grad norm:",
        content_grad,
    )

    print(
        "Content classifier grad norm:",
        classifier_grad,
    )

    print(
        "Frozen teacher parameters with gradients:",
        frozen_grad_count,
    )

    finite = (
        torch.isfinite(loss).item()
        and content_grad > 0
        and classifier_grad > 0
        and frozen_grad_count == 0
    )

    print(
        "\nFinite/correct gradients:",
        finite,
    )

    if out["h"].shape[1] != 768:
        raise RuntimeError(
            "Expected h dimension 768."
        )

    if out["z_c"].shape[1] != 128:
        raise RuntimeError(
            "Expected z_c dimension 128."
        )

    if (
        out["content_logits"].shape[1]
        != 50
    ):
        raise RuntimeError(
            "Expected 50 content logits."
        )

    if not finite:
        raise RuntimeError(
            "Smoke test failed."
        )

    print("\nSMOKE TEST PASSED")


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
        default=6,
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
        "--rep-dim",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--content-hidden",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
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
        "--lambda-zc-norm",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--zc-norm-target",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--epoch-probe-train-samples",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--epoch-probe-val-samples",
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
        "--smoke-test",
        action="store_true",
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

    # --------------------------------------------------------
    # Canonical constraints
    # --------------------------------------------------------

    if args.batch_size != 64:
        raise RuntimeError(
            "Expected batch size 64."
        )

    if args.rep_dim != 128:
        raise RuntimeError(
            "Expected z_c dimension 128."
        )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Load Stage-1 teacher
    # --------------------------------------------------------

    if not args.teacher_checkpoint.exists():
        raise FileNotFoundError(
            args.teacher_checkpoint
        )

    teacher = (
        stage1.PersonaSubspaceModel(
            model_name=
                backbone_name,
            num_persona_classes=200,
            freeze_layers=4,
            rep_dim=128,
            classifier_hidden=256,
            dropout=0.10,
        )
    )

    checkpoint = torch.load(
        args.teacher_checkpoint,
        map_location="cpu",
    )

    teacher.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------------
    # Stage-2 model
    # --------------------------------------------------------

    model = Stage2ContentBaseline(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=
            args.content_hidden,
        rep_dim=args.rep_dim,
        dropout=args.dropout,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)

    print("=" * 80)
    print(
        "ADV-v2 Stage 2 — Content-Only Baseline"
    )
    print("=" * 80)

    print(
        "Teacher checkpoint:",
        args.teacher_checkpoint,
    )

    print(
        "Teacher epoch:",
        checkpoint.get(
            "epoch",
            "unknown",
        ),
    )

    print(
        "Train size:",
        len(train_dataset),
    )

    print(
        "Validation size:",
        len(val_dataset),
    )

    print(
        "Device:",
        device,
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    if args.smoke_test:

        run_smoke_test(
            model=model,
            loader=train_loader,
            device=device,
            lambda_norm=
                args.lambda_zc_norm,
            norm_target=
                args.zc_norm_target,
        )

        return

    # --------------------------------------------------------
    # Fixed probe subsets
    # --------------------------------------------------------

    train_probe_indices = sample_indices(
        len(train_dataset),
        args.epoch_probe_train_samples,
        args.seed
        + args.probe_seed_offset,
    )

    val_probe_indices = sample_indices(
        len(val_dataset),
        args.epoch_probe_val_samples,
        args.seed
        + args.probe_seed_offset
        + 1000,
    )

    print(
        "\nComputing initial Stage-2 probes..."
    )

    initial_probe = run_mini_probe(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        args=args,
        device=device,
        train_indices=
            train_probe_indices,
        val_indices=
            val_probe_indices,
    )

    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # Optimizer: ONLY Stage-2 content branch
    # --------------------------------------------------------

    trainable_params = [
        p
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        model.train()

        # model.train() would otherwise reactivate dropout in
        # the frozen DistilBERT/persona teacher.
        model.encoder.eval()
        model.persona_subspace.eval()
        model.persona_classifier.eval()

        total = 0
        correct = 0

        ce_sum = 0.0
        norm_sum = 0.0
        loss_sum = 0.0
        zc_norm_sum = 0.0

        for batch in train_loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(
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

            norm_loss = zc_norm_loss(
                out["z_c"],
                args.zc_norm_target,
            )

            loss = (
                content_ce
                + args.lambda_zc_norm
                * norm_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                args.grad_clip,
            )

            optimizer.step()

            current = (
                batch["content_label"]
                .size(0)
            )

            total += current

            correct += (
                out["content_logits"]
                .argmax(dim=1)
                == batch["content_label"]
            ).sum().item()

            ce_sum += (
                content_ce.item()
                * current
            )

            norm_sum += (
                norm_loss.item()
                * current
            )

            loss_sum += (
                loss.item()
                * current
            )

            zc_norm_sum += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        train_metrics = {
            "train_content_ce":
                ce_sum / total,

            "train_norm_loss":
                norm_sum / total,

            "train_total_loss":
                loss_sum / total,

            "train_content_accuracy":
                correct / total,

            "train_zc_norm_mean":
                zc_norm_sum / total,
        }

        val = run_validation(
            model=model,
            loader=val_loader,
            device=device,
            lambda_norm=
                args.lambda_zc_norm,
            norm_target=
                args.zc_norm_target,
        )

        probe = run_mini_probe(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            args=args,
            device=device,
            train_indices=
                train_probe_indices,
            val_indices=
                val_probe_indices,
        )

        row = {
            "epoch": epoch,
            "seed": args.seed,

            **train_metrics,

            "val_content_ce":
                val["content_ce"],

            "val_norm_loss":
                val["norm_loss"],

            "val_total_loss":
                val["total_loss"],

            "val_content_accuracy":
                val["content_accuracy"],

            "val_zc_norm_mean":
                val["zc_norm_mean"],

            **probe,
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            args.output_dir
            / "training_history_stage2_content_baseline.csv",
            index=False,
        )

        torch.save(
            {
                "epoch": epoch,
                "seed": args.seed,
                "teacher_checkpoint":
                    str(
                        args.teacher_checkpoint
                    ),
                "model_state_dict":
                    model.state_dict(),
                "epoch_metrics":
                    row,
                "initial_probe":
                    initial_probe,
                "args":
                    vars(args),
            },
            args.output_dir
            / f"epoch_{epoch:02d}_model.pt",
        )

        print(
            f"\nEpoch {epoch:02d} | "
            f"train_content="
            f"{row['train_content_accuracy']:.4f} | "
            f"val_content="
            f"{row['val_content_accuracy']:.4f} | "
            f"probe_content="
            f"{row['zc_content_ridge_accuracy']:.4f} | "
            f"probe_persona="
            f"{row['zc_persona_ridge_accuracy']:.4f} | "
            f"retention="
            f"{row['content_retention_vs_h']:.4f} | "
            f"z_c_norm="
            f"{row['val_zc_norm_mean']:.4f}"
        )

    (
        args.output_dir
        / "stage2_content_baseline_summary.json"
    ).write_text(
        json.dumps(
            {
                "seed": args.seed,
                "initial_probe":
                    initial_probe,
                "epochs":
                    history,
                "selection_status":
                    "NOT_SELECTED_YET",
            },
            indent=2,
            default=str,
        )
    )

    print("\n" + "=" * 80)
    print(
        "Stage-2 content baseline complete."
    )
    print(
        "No checkpoint selected yet."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
