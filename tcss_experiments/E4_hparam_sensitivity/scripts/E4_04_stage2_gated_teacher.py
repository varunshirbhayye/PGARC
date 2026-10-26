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

sys.path.insert(
    0,
    str(ROOT / "training"),
)

import E4_04_stage1_persona_dim as stage1
import E4_04_stage2_content_baseline as stage2base


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Gated Stage-2 model
# ============================================================

class Stage2GatedTeacher(nn.Module):

    def __init__(
        self,
        teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    ):
        super().__init__()

        # Frozen Stage-1 components
        self.encoder = teacher.encoder
        self.persona_subspace = (
            teacher.persona_subspace
        )
        self.persona_classifier = (
            teacher.persona_classifier
        )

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

        # Same Stage-2 content branch as baseline
        self.content_extractor = (
            stage2base.ContentExtractor(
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

        # --------------------------------------------
        # Global interpretable persona-removal gate
        #
        # sigmoid(-4) ~= 0.018
        #
        # Therefore training begins very close to the
        # established content-only baseline.
        # --------------------------------------------

        self.gate_logits = nn.Parameter(
            torch.full(
                (teacher.persona_subspace.out_features,),
                float(gate_init),
            )
        )

    def frozen_eval(self):
        """
        Frozen modules must stay deterministic even when
        model.train() is called.
        """
        self.encoder.eval()
        self.persona_subspace.eval()
        self.persona_classifier.eval()

    def encode(
        self,
        input_ids,
        attention_mask,
    ):
        with torch.no_grad():

            output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            h = output.last_hidden_state[:, 0]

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

        # Frozen persona coordinates
        with torch.no_grad():
            z_p = self.persona_subspace(h)

        alpha = torch.sigmoid(
            self.gate_logits
        )

        # Selectively removed persona coordinates
        removed_zp = (
            z_p * alpha.unsqueeze(0)
        )

        Wp = (
            self.persona_subspace.weight
        )

        # z_p @ Wp maps back into h-space
        removed_h = (
            removed_zp @ Wp
        )

        h_c = h - removed_h

        # Because Wp Wp^T ~= I:
        # Wp(h_c) = (1-alpha) * z_p
        residual_zp = (
            z_p
            * (1.0 - alpha).unsqueeze(0)
        )

        # Frozen reference persona teacher.
        # Do NOT use torch.no_grad here:
        # classifier weights are frozen, but gradients must
        # flow through residual_zp back to alpha.
        ref_persona_logits = (
            self.persona_classifier(
                residual_zp
            )
        )

        z_c = self.content_extractor(
            h_c
        )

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
            "z_p": z_p,
            "alpha": alpha,
            "removed_zp": removed_zp,
            "h_c": h_c,
            "residual_zp": residual_zp,
            "ref_persona_logits":
                ref_persona_logits,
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


def reference_prior_kl(
    logits,
    persona_prior,
    eps=1e-8,
):
    """
    KL(q || pi)

    q  = frozen teacher prediction on the residual
         persona coordinates.

    pi = empirical training persona prior.

    Minimization pushes the frozen teacher's prediction
    distribution toward the prior rather than making it
    confidently wrong.
    """

    log_q = F.log_softmax(
        logits,
        dim=1,
    )

    q = torch.exp(log_q)

    log_prior = torch.log(
        persona_prior.clamp_min(eps)
    )

    return torch.sum(
        q * (
            log_q
            - log_prior.unsqueeze(0)
        ),
        dim=1,
    ).mean()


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

    return float(
        accuracy_score(
            y_val,
            clf.predict(x_val),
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
    model.frozen_eval()

    h_values = []
    hc_values = []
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
                out["h"].cpu().numpy()
            )

            hc_values.append(
                out["h_c"].cpu().numpy()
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
            hc_values,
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

    (
        h_train,
        hc_train,
        zc_train,
    ) = extract_representations(
        model,
        train_dataset,
        tokenizer,
        train_indices,
        args.probe_batch_size,
        args.max_length,
        device,
    )

    (
        h_val,
        hc_val,
        zc_val,
    ) = extract_representations(
        model,
        val_dataset,
        tokenizer,
        val_indices,
        args.probe_batch_size,
        args.max_length,
        device,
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

    hc_persona = ridge_probe(
        hc_train,
        yp_train,
        hc_val,
        yp_val,
    )

    zc_persona = ridge_probe(
        zc_train,
        yp_train,
        zc_val,
        yp_val,
    )

    h_content = ridge_probe(
        h_train,
        yc_train,
        h_val,
        yc_val,
    )

    hc_content = ridge_probe(
        hc_train,
        yc_train,
        hc_val,
        yc_val,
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

        "hc_persona_ridge_accuracy":
            hc_persona,

        "zc_persona_ridge_accuracy":
            zc_persona,

        "h_content_ridge_accuracy":
            h_content,

        "hc_content_ridge_accuracy":
            hc_content,

        "zc_content_ridge_accuracy":
            zc_content,

        "hc_persona_reduction_vs_h":
            h_persona - hc_persona,

        "zc_persona_reduction_vs_h":
            h_persona - zc_persona,

        "hc_content_retention_vs_h":
            (
                hc_content / h_content
                if h_content > 0
                else float("nan")
            ),

        "zc_content_retention_vs_h":
            (
                zc_content / h_content
                if h_content > 0
                else float("nan")
            ),
    }


# ============================================================
# Gradient diagnostic
# ============================================================

def gradient_diagnostic(
    model,
    batch,
    persona_prior,
    norm_target,
    device,
):

    batch = stage1.move_batch(
        batch,
        device,
    )

    model.train()
    model.frozen_eval()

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

    ref_loss = reference_prior_kl(
        out["ref_persona_logits"],
        persona_prior,
    )

    # --------------------------------------------
    # Gate gradient from content CE
    # --------------------------------------------

    g_content = torch.autograd.grad(
        content_ce,
        model.gate_logits,
        retain_graph=True,
        allow_unused=False,
    )[0]

    # Gate gradient from norm loss
    g_norm = torch.autograd.grad(
        norm_loss,
        model.gate_logits,
        retain_graph=True,
        allow_unused=False,
    )[0]

    # Gate gradient from frozen teacher privacy
    g_ref = torch.autograd.grad(
        ref_loss,
        model.gate_logits,
        retain_graph=True,
        allow_unused=False,
    )[0]

    def norm(x):
        return float(
            torch.norm(x).item()
        )

    content_norm = norm(g_content)
    norm_norm = norm(g_norm)
    ref_norm = norm(g_ref)

    cosine = float(
        F.cosine_similarity(
            g_content.view(1, -1),
            g_ref.view(1, -1),
            dim=1,
        ).item()
    )

    return {
        "content_ce":
            float(content_ce.item()),

        "norm_loss":
            float(norm_loss.item()),

        "reference_kl":
            float(ref_loss.item()),

        "gate_grad_content":
            content_norm,

        "gate_grad_norm":
            norm_norm,

        "gate_grad_reference":
            ref_norm,

        "content_reference_grad_cosine":
            cosine,

        "suggested_equal_gradient_lambda":
            (
                content_norm / ref_norm
                if ref_norm > 0
                else float("inf")
            ),

        "alpha_mean":
            float(
                out["alpha"].mean().item()
            ),

        "alpha_min":
            float(
                out["alpha"].min().item()
            ),

        "alpha_max":
            float(
                out["alpha"].max().item()
            ),

        "ref_persona_accuracy":
            float(
                (
                    out["ref_persona_logits"]
                    .argmax(dim=1)
                    == batch["persona_label"]
                )
                .float()
                .mean()
                .item()
            ),
    }


# ============================================================
# Freeze audit
# ============================================================

def freeze_audit(model):

    print("\nFREEZE AUDIT")
    print("-" * 70)

    print(
        "Encoder trainable:",
        any(
            p.requires_grad
            for p in
            model.encoder.parameters()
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
        "Gate trainable:",
        model.gate_logits.requires_grad,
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
        "--gate-init",
        type=float,
        default=-4.0,
    )

    parser.add_argument(
        "--lambda-ref",
        type=float,
        default=0.0,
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
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--persona-dim",
        type=int,
        default=128,
        help=(
            "Persona-subspace dimension d_p. "
            "E4_04 values: 32, 64, 128, 256."
        ),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.persona_dim not in {
        32, 64, 128, 256
    }:
        raise RuntimeError(
            "E4_04 requires persona_dim in "
            "{32, 64, 128, 256}."
        )

    set_seed(args.seed)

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

    # Empirical persona prior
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
            "distilbert-base-uncased",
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

    # --------------------------------------------------------
    # Load corrected Stage-1 teacher
    # --------------------------------------------------------

    teacher = (
        stage1.PersonaSubspaceModel(
            model_name=
                "distilbert-base-uncased",
            num_persona_classes=200,
            freeze_layers=4,
            rep_dim=args.persona_dim,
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

    # --------------------------------------------------------
    # Construct gated model
    # --------------------------------------------------------

    model = Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=
            args.content_hidden,
        rep_dim=args.rep_dim,
        dropout=args.dropout,
        gate_init=args.gate_init,
    )

    # --------------------------------------------------------
    # Warm-start content pathway from mature content baseline
    # --------------------------------------------------------

    content_ckpt = torch.load(
        args.content_checkpoint,
        map_location="cpu",
    )

    state = content_ckpt[
        "model_state_dict"
    ]

    missing, unexpected = (
        model.load_state_dict(
            state,
            strict=False,
        )
    )

    allowed_missing = {
        "gate_logits",
    }

    bad_missing = (
        set(missing)
        - allowed_missing
    )

    if bad_missing:
        raise RuntimeError(
            f"Unexpected missing keys: "
            f"{bad_missing}"
        )

    if unexpected:
        raise RuntimeError(
            f"Unexpected checkpoint keys: "
            f"{unexpected}"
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
    print(
        "ADV-v2 Stage 2 — Gated Persona Teacher"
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
        "Content warm-start epoch:",
        content_ckpt.get(
            "epoch",
            "unknown",
        ),
    )

    print(
        "Initial gate sigmoid:",
        float(
            torch.sigmoid(
                torch.tensor(
                    args.gate_init
                )
            ).item()
        ),
    )

    print(
        "lambda_ref:",
        args.lambda_ref,
    )

    print(
        "lambda_zc_norm:",
        args.lambda_zc_norm,
    )

    print(
        "Device:",
        device,
    )

    freeze_audit(model)

    if not args.smoke_test:
        raise RuntimeError(
            "Training loop intentionally not enabled yet. "
            "Run the gradient smoke test first."
        )

    # --------------------------------------------------------
    # Gradient smoke test
    # --------------------------------------------------------

    batch = next(
        iter(train_loader)
    )

    diag = gradient_diagnostic(
        model=model,
        batch=batch,
        persona_prior=persona_prior,
        norm_target=
            args.zc_norm_target,
        device=device,
    )

    print("\n" + "=" * 80)
    print("GATE GRADIENT DIAGNOSTIC")
    print("=" * 80)

    print(
        json.dumps(
            diag,
            indent=2,
        )
    )

    (
        args.output_dir
        / "gate_gradient_diagnostic.json"
    ).write_text(
        json.dumps(
            diag,
            indent=2,
        )
    )

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
