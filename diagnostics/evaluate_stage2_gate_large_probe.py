#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.linear_model import (
    RidgeClassifier,
    LogisticRegression,
)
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

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


# ============================================================
# Probe functions
# ============================================================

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


def logreg_probe(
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

    clf = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=0,
    )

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


# ============================================================
# Extract frozen h only once
# ============================================================

def extract_h(
    encoder,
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

    encoder.eval()

    values = []

    with torch.no_grad():

        for batch in loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            out = encoder(
                input_ids=
                    batch["input_ids"],
                attention_mask=
                    batch["attention_mask"],
            )

            h = (
                out.last_hidden_state[:, 0]
            )

            values.append(
                h.cpu().numpy()
            )

    return np.concatenate(
        values,
        axis=0,
    )


# ============================================================
# Transform cached h using each gate checkpoint
# ============================================================

def transform_h(
    model,
    h_np,
    batch_size,
    device,
):

    model.eval()
    model.frozen_eval()
    model.content_extractor.eval()

    hc_values = []
    zc_values = []

    Wp = (
        model.persona_subspace.weight
        .detach()
    )

    alpha = torch.sigmoid(
        model.gate_logits.detach()
    )

    with torch.no_grad():

        for start in range(
            0,
            len(h_np),
            batch_size,
        ):

            end = start + batch_size

            h = torch.tensor(
                h_np[start:end],
                dtype=torch.float32,
                device=device,
            )

            zp = (
                model.persona_subspace(h)
            )

            removed_zp = (
                zp
                * alpha.unsqueeze(0)
            )

            removed_h = (
                removed_zp @ Wp
            )

            hc = h - removed_h

            zc = (
                model.content_extractor(
                    hc
                )
            )

            zc = F.normalize(
                zc,
                p=2,
                dim=1,
            )

            hc_values.append(
                hc.cpu().numpy()
            )

            zc_values.append(
                zc.cpu().numpy()
            )

    return (
        np.concatenate(
            hc_values,
            axis=0,
        ),
        np.concatenate(
            zc_values,
            axis=0,
        ),
        alpha.cpu().numpy(),
    )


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
        "--gate-checkpoint-dir",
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
        "--batch-size",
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

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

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

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    # ========================================================
    # Teacher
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    teacher.to(device)
    teacher.encoder.eval()

    print(
        "Extracting frozen h once..."
    )

    h_train = extract_h(
        teacher.encoder,
        train_dataset,
        tokenizer,
        train_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    h_val = extract_h(
        teacher.encoder,
        val_dataset,
        tokenizer,
        val_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    # ========================================================
    # Raw h reference probes
    # ========================================================

    print(
        "Running raw-h reference probes..."
    )

    h_persona_ridge = ridge_probe(
        h_train,
        yp_train,
        h_val,
        yp_val,
    )

    h_persona_logreg = logreg_probe(
        h_train,
        yp_train,
        h_val,
        yp_val,
    )

    h_persona_max = max(
        h_persona_ridge,
        h_persona_logreg,
    )

    h_content_ridge = ridge_probe(
        h_train,
        yc_train,
        h_val,
        yc_val,
    )

    h_content_logreg = logreg_probe(
        h_train,
        yc_train,
        h_val,
        yc_val,
    )

    h_content_max = max(
        h_content_ridge,
        h_content_logreg,
    )

    # ========================================================
    # Construct reusable gated model
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    model.to(device)

    content_ckpt = torch.load(
        args.content_checkpoint,
        map_location="cpu",
    )

    initial_state = (
        content_ckpt[
            "model_state_dict"
        ]
    )

    # ========================================================
    # Evaluate initial + epochs 1..5
    # ========================================================

    rows = []

    checkpoints = [
        ("initial", None)
    ]

    for epoch in range(1, 6):

        p = (
            args.gate_checkpoint_dir
            / f"epoch_{epoch:02d}_gate_only.pt"
        )

        if p.exists():
            checkpoints.append(
                (str(epoch), p)
            )

    for label, checkpoint_path in checkpoints:

        print(
            "\nEvaluating:",
            label,
        )

        if checkpoint_path is None:

            # Reset gate to the intended initialization.
            with torch.no_grad():
                model.gate_logits.fill_(-4.0)

            missing, unexpected = (
                model.load_state_dict(
                    initial_state,
                    strict=False,
                )
            )

            if (
                set(missing)
                != {"gate_logits"}
            ):
                raise RuntimeError(
                    f"Bad initial missing keys: "
                    f"{missing}"
                )

            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys: "
                    f"{unexpected}"
                )

            epoch_value = 0

        else:

            ckpt = torch.load(
                checkpoint_path,
                map_location="cpu",
            )

            model.load_state_dict(
                ckpt["model_state_dict"],
                strict=True,
            )

            epoch_value = int(label)

        (
            hc_train,
            zc_train,
            alpha,
        ) = transform_h(
            model,
            h_train,
            args.batch_size,
            device,
        )

        (
            hc_val,
            zc_val,
            _,
        ) = transform_h(
            model,
            h_val,
            args.batch_size,
            device,
        )

        # --------------------------------------------
        # Persona probes
        # --------------------------------------------

        hc_persona_ridge = ridge_probe(
            hc_train,
            yp_train,
            hc_val,
            yp_val,
        )

        hc_persona_logreg = logreg_probe(
            hc_train,
            yp_train,
            hc_val,
            yp_val,
        )

        zc_persona_ridge = ridge_probe(
            zc_train,
            yp_train,
            zc_val,
            yp_val,
        )

        zc_persona_logreg = logreg_probe(
            zc_train,
            yp_train,
            zc_val,
            yp_val,
        )

        hc_persona_max = max(
            hc_persona_ridge,
            hc_persona_logreg,
        )

        zc_persona_max = max(
            zc_persona_ridge,
            zc_persona_logreg,
        )

        # --------------------------------------------
        # Content probes
        # --------------------------------------------

        hc_content_ridge = ridge_probe(
            hc_train,
            yc_train,
            hc_val,
            yc_val,
        )

        hc_content_logreg = logreg_probe(
            hc_train,
            yc_train,
            hc_val,
            yc_val,
        )

        hc_content_max = max(
            hc_content_ridge,
            hc_content_logreg,
        )

        zc_content_ridge = ridge_probe(
            zc_train,
            yc_train,
            zc_val,
            yc_val,
        )

        zc_content_logreg = logreg_probe(
            zc_train,
            yc_train,
            zc_val,
            yc_val,
        )

        zc_content_max = max(
            zc_content_ridge,
            zc_content_logreg,
        )

        rows.append({
            "epoch": epoch_value,

            "alpha_mean":
                float(alpha.mean()),

            "alpha_std":
                float(alpha.std()),

            "alpha_min":
                float(alpha.min()),

            "alpha_max":
                float(alpha.max()),

            "h_persona_ridge":
                h_persona_ridge,

            "h_persona_logreg":
                h_persona_logreg,

            "h_persona_max":
                h_persona_max,

            "hc_persona_ridge":
                hc_persona_ridge,

            "hc_persona_logreg":
                hc_persona_logreg,

            "hc_persona_max":
                hc_persona_max,

            "zc_persona_ridge":
                zc_persona_ridge,

            "zc_persona_logreg":
                zc_persona_logreg,

            "zc_persona_max":
                zc_persona_max,

            "h_content_ridge":
                h_content_ridge,

            "h_content_logreg":
                h_content_logreg,

            "h_content_max":
                h_content_max,

            "hc_content_ridge":
                hc_content_ridge,

            "hc_content_logreg":
                hc_content_logreg,

            "hc_content_max":
                hc_content_max,

            "zc_content_ridge":
                zc_content_ridge,

            "zc_content_logreg":
                zc_content_logreg,

            "zc_content_max":
                zc_content_max,

            "hc_persona_reduction":
                (
                    h_persona_max
                    - hc_persona_max
                ),

            "zc_persona_reduction":
                (
                    h_persona_max
                    - zc_persona_max
                ),

            "hc_content_retention":
                (
                    hc_content_ridge
                    / h_content_ridge
                ),

            "zc_content_retention":
                (
                    zc_content_ridge
                    / h_content_ridge
                ),

            "hc_content_retention_max":
                (
                    hc_content_max
                    / h_content_max
                ),

            "zc_content_retention_max":
                (
                    zc_content_max
                    / h_content_max
                ),
        })

    df = pd.DataFrame(rows)

    out = (
        args.output_dir
        / "stage2_gate_large_probe_results.csv"
    )

    df.to_csv(
        out,
        index=False,
    )

    print("\n" + "=" * 120)

    cols = [
        "epoch",
        "alpha_mean",
        "alpha_max",
        "h_persona_max",
        "hc_persona_max",
        "zc_persona_max",
        "zc_persona_reduction",
        "h_content_ridge",
        "h_content_logreg",
        "h_content_max",
        "hc_content_max",
        "zc_content_ridge",
        "zc_content_logreg",
        "zc_content_max",
        "zc_content_retention_max",
        "zc_persona_ridge",
        "zc_persona_logreg",
    ]

    print(
        df[cols].to_string(
            index=False
        )
    )

    print("=" * 120)

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
