#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
)
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader
from transformers import AutoTokenizer


# ============================================================
# Import Stage-1 implementation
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
# Probe helpers
# ============================================================

def run_probe_suite(
    x_train,
    y_train,
    x_val,
    y_val,
):
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(
        x_train
    )

    x_val_scaled = scaler.transform(
        x_val
    )

    results = {}

    ridge = RidgeClassifier()

    ridge.fit(
        x_train_scaled,
        y_train,
    )

    results["RidgeClassifier"] = float(
        accuracy_score(
            y_val,
            ridge.predict(x_val_scaled),
        )
    )

    logreg = LogisticRegression(
        max_iter=700,
        solver="lbfgs",
        n_jobs=-1,
        multi_class="auto",
    )

    logreg.fit(
        x_train_scaled,
        y_train,
    )

    results["LogisticRegression"] = float(
        accuracy_score(
            y_val,
            logreg.predict(x_val_scaled),
        )
    )

    results["MaxAccuracy"] = max(
        results["RidgeClassifier"],
        results["LogisticRegression"],
    )

    return results


def sample_indices(
    n,
    sample_size,
    seed,
):
    rng = np.random.default_rng(seed)

    if sample_size >= n:
        return np.arange(n)

    return np.sort(
        rng.choice(
            n,
            size=sample_size,
            replace=False,
        )
    )


def extract_h(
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

    values = []

    with torch.no_grad():

        for batch in loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            h = model.encode(
                batch["input_ids"],
                batch["attention_mask"],
            )

            values.append(
                h.cpu().numpy()
            )

    return np.concatenate(
        values,
        axis=0,
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        type=Path,
    )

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

    stage1.set_seed(
        args.seed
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

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased",
        use_fast=True,
    )

    train_indices = sample_indices(
        len(train_dataset),
        args.train_samples,
        args.seed + args.seed_offset,
    )

    val_indices = sample_indices(
        len(val_dataset),
        args.val_samples,
        args.seed
        + args.seed_offset
        + 1000,
    )

    y_persona_train = (
        train_dataset.persona_labels[
            train_indices
        ]
    )

    y_persona_val = (
        val_dataset.persona_labels[
            val_indices
        ]
    )

    y_content_train = (
        train_dataset.content_labels[
            train_indices
        ]
    )

    y_content_val = (
        val_dataset.content_labels[
            val_indices
        ]
    )

    # --------------------------------------------------------
    # Instantiate model and load epoch 1 to extract h.
    #
    # Encoder is frozen throughout Stage 1, so h is identical
    # across all five checkpoints. We extract it only once.
    # --------------------------------------------------------

    checkpoint_files = sorted(
        args.checkpoint_dir.glob(
            "epoch_*_model.pt"
        )
    )

    if not checkpoint_files:
        raise FileNotFoundError(
            "No epoch checkpoints found in "
            f"{args.checkpoint_dir}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = stage1.PersonaSubspaceModel(
        model_name="distilbert-base-uncased",
        num_persona_classes=200,
        freeze_layers=4,
        rep_dim=128,
        classifier_hidden=256,
        dropout=0.10,
    )

    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    model.to(device)

    first = torch.load(
        checkpoint_files[0],
        map_location=device,
    )

    model.load_state_dict(
        first["model_state_dict"]
    )

    print(
        "Extracting frozen h representations once..."
    )

    h_train = extract_h(
        model,
        train_dataset,
        tokenizer,
        train_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    h_val = extract_h(
        model,
        val_dataset,
        tokenizer,
        val_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    print(
        "h_train:",
        h_train.shape,
    )

    print(
        "h_val:",
        h_val.shape,
    )

    # --------------------------------------------------------
    # Baseline h probes
    # --------------------------------------------------------

    print("\nRunning baseline h probes...")

    h_persona_probe = run_probe_suite(
        h_train,
        y_persona_train,
        h_val,
        y_persona_val,
    )

    h_content_probe = run_probe_suite(
        h_train,
        y_content_train,
        h_val,
        y_content_val,
    )

    print(
        "Raw h persona:",
        h_persona_probe,
    )

    print(
        "Raw h content:",
        h_content_probe,
    )

    # --------------------------------------------------------
    # Evaluate each W_p checkpoint offline
    # --------------------------------------------------------

    rows = []
    payload = {
        "raw_h_persona_probe":
            h_persona_probe,

        "raw_h_content_probe":
            h_content_probe,

        "epochs": {},
    }

    for checkpoint_path in checkpoint_files:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        epoch = int(
            checkpoint["epoch"]
        )

        state = checkpoint[
            "model_state_dict"
        ]

        Wp = (
            state[
                "persona_subspace.weight"
            ]
            .float()
            .cpu()
            .numpy()
        )

        # h: [N, 768]
        # Wp: [128, 768]

        zp_train = (
            h_train @ Wp.T
        )

        zp_val = (
            h_val @ Wp.T
        )

        h_removed_train = (
            h_train
            - zp_train @ Wp
        )

        h_removed_val = (
            h_val
            - zp_val @ Wp
        )

        print(
            f"\nEpoch {epoch}: probing z_p..."
        )

        zp_persona_probe = run_probe_suite(
            zp_train,
            y_persona_train,
            zp_val,
            y_persona_val,
        )

        print(
            f"Epoch {epoch}: probing "
            "h_removed persona..."
        )

        removed_persona_probe = (
            run_probe_suite(
                h_removed_train,
                y_persona_train,
                h_removed_val,
                y_persona_val,
            )
        )

        print(
            f"Epoch {epoch}: probing "
            "h_removed content..."
        )

        removed_content_probe = (
            run_probe_suite(
                h_removed_train,
                y_content_train,
                h_removed_val,
                y_content_val,
            )
        )

        raw_persona = (
            h_persona_probe[
                "MaxAccuracy"
            ]
        )

        raw_content = (
            h_content_probe[
                "MaxAccuracy"
            ]
        )

        removed_persona = (
            removed_persona_probe[
                "MaxAccuracy"
            ]
        )

        removed_content = (
            removed_content_probe[
                "MaxAccuracy"
            ]
        )

        row = {
            "epoch": epoch,

            "h_persona":
                raw_persona,

            "zp_persona":
                zp_persona_probe[
                    "MaxAccuracy"
                ],

            "h_removed_persona":
                removed_persona,

            "persona_reduction":
                raw_persona
                - removed_persona,

            "h_content":
                raw_content,

            "h_removed_content":
                removed_content,

            "content_delta":
                removed_content
                - raw_content,

            "content_retention":
                (
                    removed_content
                    / raw_content
                    if raw_content > 0
                    else np.nan
                ),

            "zp_persona_ridge":
                zp_persona_probe[
                    "RidgeClassifier"
                ],

            "zp_persona_logreg":
                zp_persona_probe[
                    "LogisticRegression"
                ],

            "removed_persona_ridge":
                removed_persona_probe[
                    "RidgeClassifier"
                ],

            "removed_persona_logreg":
                removed_persona_probe[
                    "LogisticRegression"
                ],
        }

        rows.append(
            row
        )

        payload["epochs"][str(epoch)] = {
            "zp_persona_probe":
                zp_persona_probe,

            "removed_persona_probe":
                removed_persona_probe,

            "removed_content_probe":
                removed_content_probe,

            "summary":
                row,
        }

    df = pd.DataFrame(
        rows
    ).sort_values("epoch")

    output_csv = (
        args.output_dir
        / "stage1_large_probe_results.csv"
    )

    df.to_csv(
        output_csv,
        index=False,
    )

    (
        args.output_dir
        / "stage1_large_probe_results.json"
    ).write_text(
        json.dumps(
            payload,
            indent=2,
        )
    )

    print("\n" + "=" * 100)

    print(
        df.to_string(
            index=False
        )
    )

    print("=" * 100)

    print(
        "\nSaved:",
        output_csv,
    )


if __name__ == "__main__":
    main()
