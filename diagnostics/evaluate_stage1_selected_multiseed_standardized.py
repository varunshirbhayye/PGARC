#!/usr/bin/env python3

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from torch.utils.data import DataLoader
from transformers import AutoTokenizer


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))

import train_stage1_persona_subspace as stage1


DATA_DIR = ROOT / "processed_data"
LABELS_DIR = ROOT / "content_labels"

OUT_DIR = (
    ROOT
    / "results"
    / "final_adv_v2_stage1_standardized"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDS = [42, 43, 44]

TRAIN_SAMPLES = 30000
VAL_SAMPLES = 10000

PROBE_SEED_OFFSET = 17

BATCH_SIZE = 256
MAX_LENGTH = 128


# ============================================================
# Sampling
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
        return np.arange(
            n,
            dtype=np.int64,
        )

    rng = np.random.default_rng(seed)

    return np.sort(
        rng.choice(
            n,
            size=sample_size,
            replace=False,
        )
    ).astype(np.int64)


# ============================================================
# Standardized external probe
# ============================================================

def run_probe(
    x_train,
    y_train,
    x_val,
    y_val,
):

    scaler = StandardScaler()

    x_train_s = scaler.fit_transform(
        x_train
    )

    x_val_s = scaler.transform(
        x_val
    )

    ridge = RidgeClassifier()

    ridge.fit(
        x_train_s,
        y_train,
    )

    ridge_acc = float(
        accuracy_score(
            y_val,
            ridge.predict(x_val_s),
        )
    )

    logreg = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=0,
    )

    logreg.fit(
        x_train_s,
        y_train,
    )

    logreg_acc = float(
        accuracy_score(
            y_val,
            logreg.predict(x_val_s),
        )
    )

    return {
        "ridge": ridge_acc,
        "logreg": logreg_acc,
        "max": max(
            ridge_acc,
            logreg_acc,
        ),
    }


# ============================================================
# Encoder equality audit
# ============================================================

def load_checkpoint(seed):

    path = (
        ROOT
        / "stage1_checkpoints"
        / f"selected_persona_teacher_seed{seed}.pt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return torch.load(
        path,
        map_location="cpu",
    )


def audit_encoder_identity(checkpoints):

    reference = checkpoints[42][
        "model_state_dict"
    ]

    encoder_keys = sorted(
        key
        for key in reference
        if key.startswith("encoder.")
    )

    if not encoder_keys:
        raise RuntimeError(
            "No encoder parameters found."
        )

    for seed in [43, 44]:

        state = checkpoints[seed][
            "model_state_dict"
        ]

        for key in encoder_keys:

            if key not in state:
                raise RuntimeError(
                    f"Missing {key} in seed {seed}"
                )

            if not torch.equal(
                reference[key],
                state[key],
            ):
                raise RuntimeError(
                    "Encoder checkpoints are not "
                    f"identical: seed {seed}, {key}"
                )

    print(
        "Encoder identity audit: PASS"
    )

    print(
        "All three selected Stage-1 "
        "checkpoints contain identical "
        "frozen encoder parameters."
    )


# ============================================================
# Dataset
# ============================================================

def build_datasets():

    train_records = stage1.load_records(
        stage1.find_split_file(
            DATA_DIR,
            "train",
        )
    )

    val_records = stage1.load_records(
        stage1.find_split_file(
            DATA_DIR,
            "val",
        )
    )

    train_content = (
        stage1.load_content_labels(
            LABELS_DIR,
            "train",
        )
    )

    val_content = (
        stage1.load_content_labels(
            LABELS_DIR,
            "val",
        )
    )

    train_dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content,
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content,
        )
    )

    return (
        train_dataset,
        val_dataset,
    )


# ============================================================
# Extract raw frozen h
# ============================================================

def extract_h(
    encoder,
    dataset,
    tokenizer,
    device,
):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=stage1.Collator(
            tokenizer,
            MAX_LENGTH,
        ),
        num_workers=2,
        pin_memory=True,
    )

    encoder.eval()

    values = []

    total = 0

    with torch.no_grad():

        for batch_idx, batch in enumerate(
            loader,
            1,
        ):

            batch = stage1.move_batch(
                batch,
                device,
            )

            out = encoder(
                input_ids=batch["input_ids"],
                attention_mask=
                    batch["attention_mask"],
            )

            h = (
                out.last_hidden_state[
                    :,
                    0,
                ]
            )

            values.append(
                h.cpu().numpy().astype(
                    np.float32
                )
            )

            total += h.size(0)

            if batch_idx % 100 == 0:
                print(
                    "  extracted:",
                    total,
                    "/",
                    len(dataset),
                )

    return np.concatenate(
        values,
        axis=0,
    )


# ============================================================
# Representation transformation
# ============================================================

def transform_stage1(
    h,
    Wp,
):

    # PyTorch:
    # z_p = Linear(h)
    #
    # Wp shape:
    # [128, 768]

    zp = h @ Wp.T

    # Full Stage-1 hard persona component:
    #
    # h_persona = z_p @ Wp

    h_persona = zp @ Wp

    # Fully removed representation

    h_removed = (
        h
        - h_persona
    )

    return (
        zp.astype(np.float32),
        h_removed.astype(np.float32),
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 90)
    print(
        "ADV-v2 Stage-1 selected "
        "multi-seed standardized evaluation"
    )
    print("=" * 90)

    checkpoints = {
        seed: load_checkpoint(seed)
        for seed in SEEDS
    }

    # --------------------------------------------------------
    # Verify selected epochs and frozen Stage-1 configs
    # --------------------------------------------------------

    for seed in SEEDS:

        ckpt = checkpoints[seed]

        print(
            f"Seed {seed}: "
            f"epoch={ckpt.get('epoch')}"
        )

        args = ckpt.get(
            "args",
            {},
        )

        print(
            "  freeze_encoder_stage1:",
            args.get(
                "freeze_encoder_stage1"
            ),
        )

        print(
            "  hard_orthogonal_retraction:",
            args.get(
                "hard_orthogonal_retraction"
            ),
        )

    audit_encoder_identity(
        checkpoints
    )

    # --------------------------------------------------------
    # Build data
    # --------------------------------------------------------

    (
        train_dataset,
        val_dataset,
    ) = build_datasets()

    print(
        "\nTrain size:",
        len(train_dataset),
    )

    print(
        "Val size:",
        len(val_dataset),
    )

    # --------------------------------------------------------
    # Reconstruct seed-42 teacher only for shared h extraction
    # --------------------------------------------------------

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

    teacher.load_state_dict(
        checkpoints[42][
            "model_state_dict"
        ]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    teacher.to(device)

    teacher.eval()
    teacher.encoder.eval()

    tokenizer = (
        AutoTokenizer.from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    print(
        "\nExtracting shared frozen "
        "train h..."
    )

    h_train_all = extract_h(
        teacher.encoder,
        train_dataset,
        tokenizer,
        device,
    )

    print(
        "\nExtracting shared frozen "
        "validation h..."
    )

    h_val_all = extract_h(
        teacher.encoder,
        val_dataset,
        tokenizer,
        device,
    )

    print(
        "\nShared h shapes:"
    )

    print(
        "train:",
        h_train_all.shape
    )

    print(
        "val:",
        h_val_all.shape
    )

    rows = []

    # --------------------------------------------------------
    # Per-seed selected Wp evaluation
    # --------------------------------------------------------

    for seed in SEEDS:

        print(
            "\n" + "=" * 90
        )

        print(
            "SEED",
            seed,
        )

        print(
            "=" * 90
        )

        state = checkpoints[seed][
            "model_state_dict"
        ]

        Wp = (
            state[
                "persona_subspace.weight"
            ]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # Orthonormality audit

        gram = Wp @ Wp.T

        identity = np.eye(
            Wp.shape[0],
            dtype=np.float32,
        )

        basis_fro_error = float(
            np.linalg.norm(
                gram - identity,
                ord="fro",
            )
        )

        print(
            "Basis Fro error:",
            basis_fro_error,
        )

        train_indices = sample_indices(
            len(train_dataset),
            TRAIN_SAMPLES,
            seed
            + PROBE_SEED_OFFSET,
        )

        val_indices = sample_indices(
            len(val_dataset),
            VAL_SAMPLES,
            seed
            + PROBE_SEED_OFFSET
            + 1000,
        )

        h_train = h_train_all[
            train_indices
        ]

        h_val = h_val_all[
            val_indices
        ]

        zp_train, removed_train = (
            transform_stage1(
                h_train,
                Wp,
            )
        )

        zp_val, removed_val = (
            transform_stage1(
                h_val,
                Wp,
            )
        )

        yp_train = (
            train_dataset
            .persona_labels[
                train_indices
            ]
        )

        yp_val = (
            val_dataset
            .persona_labels[
                val_indices
            ]
        )

        yc_train = (
            train_dataset
            .content_labels[
                train_indices
            ]
        )

        yc_val = (
            val_dataset
            .content_labels[
                val_indices
            ]
        )

        print(
            "Running persona probes..."
        )

        persona_h = run_probe(
            h_train,
            yp_train,
            h_val,
            yp_val,
        )

        persona_zp = run_probe(
            zp_train,
            yp_train,
            zp_val,
            yp_val,
        )

        persona_removed = run_probe(
            removed_train,
            yp_train,
            removed_val,
            yp_val,
        )

        print(
            "Running content probes..."
        )

        content_h = run_probe(
            h_train,
            yc_train,
            h_val,
            yc_val,
        )

        content_zp = run_probe(
            zp_train,
            yc_train,
            zp_val,
            yc_val,
        )

        content_removed = run_probe(
            removed_train,
            yc_train,
            removed_val,
            yc_val,
        )

        row = {
            "seed": seed,

            "basis_fro_error":
                basis_fro_error,

            # Persona
            "h_persona_ridge":
                persona_h["ridge"],
            "h_persona_logreg":
                persona_h["logreg"],
            "h_persona_max":
                persona_h["max"],

            "zp_persona_ridge":
                persona_zp["ridge"],
            "zp_persona_logreg":
                persona_zp["logreg"],
            "zp_persona_max":
                persona_zp["max"],

            "removed_persona_ridge":
                persona_removed["ridge"],
            "removed_persona_logreg":
                persona_removed["logreg"],
            "removed_persona_max":
                persona_removed["max"],

            # Content
            "h_content_ridge":
                content_h["ridge"],
            "h_content_logreg":
                content_h["logreg"],
            "h_content_max":
                content_h["max"],

            "zp_content_ridge":
                content_zp["ridge"],
            "zp_content_logreg":
                content_zp["logreg"],
            "zp_content_max":
                content_zp["max"],

            "removed_content_ridge":
                content_removed["ridge"],
            "removed_content_logreg":
                content_removed["logreg"],
            "removed_content_max":
                content_removed["max"],
        }

        row[
            "persona_reduction_h_to_removed"
        ] = (
            row["h_persona_max"]
            - row["removed_persona_max"]
        )

        row[
            "persona_reduction_relative"
        ] = (
            row[
                "persona_reduction_h_to_removed"
            ]
            / row["h_persona_max"]
            if row["h_persona_max"] > 0
            else np.nan
        )

        row[
            "content_retention_removed_vs_h"
        ] = (
            row["removed_content_max"]
            / row["h_content_max"]
            if row["h_content_max"] > 0
            else np.nan
        )

        row[
            "zp_persona_gain_vs_h"
        ] = (
            row["zp_persona_max"]
            - row["h_persona_max"]
        )

        rows.append(row)

        print(
            "\nPersona:"
        )

        print(
            "h       :",
            persona_h,
        )

        print(
            "z_p     :",
            persona_zp,
        )

        print(
            "removed :",
            persona_removed,
        )

        print(
            "\nContent:"
        )

        print(
            "h       :",
            content_h,
        )

        print(
            "z_p     :",
            content_zp,
        )

        print(
            "removed :",
            content_removed,
        )

    # ========================================================
    # Save seedwise
    # ========================================================

    seedwise = pd.DataFrame(
        rows
    )

    seedwise_path = (
        OUT_DIR
        / "stage1_standardized_seedwise.csv"
    )

    seedwise.to_csv(
        seedwise_path,
        index=False,
    )

    # ========================================================
    # Mean ± sample SD
    # ========================================================

    numeric_columns = [
        column
        for column in seedwise.columns
        if column != "seed"
    ]

    summary_rows = []

    for metric in numeric_columns:

        values = seedwise[
            metric
        ].astype(float)

        summary_rows.append(
            {
                "metric": metric,
                "mean":
                    float(values.mean()),
                "std":
                    float(
                        values.std(
                            ddof=1
                        )
                    ),
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUT_DIR
        / "stage1_standardized_mean_std.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    config = {
        "evaluation":
            "Adv-v2 Stage-1 standardized selected checkpoint evaluation",
        "seeds":
            SEEDS,
        "selected_stage1_epoch":
            4,
        "probe_train_samples":
            TRAIN_SAMPLES,
        "probe_val_samples":
            VAL_SAMPLES,
        "probe_train_sampling_seed":
            "seed + 17",
        "probe_val_sampling_seed":
            "seed + 17 + 1000",
        "scaler":
            "StandardScaler fitted on probe train representation",
        "persona_probes": [
            "RidgeClassifier",
            "LogisticRegression",
        ],
        "content_probes": [
            "RidgeClassifier",
            "LogisticRegression",
        ],
        "logistic_regression": {
            "max_iter": 1000,
            "solver": "lbfgs",
            "random_state": 0,
        },
        "representations": {
            "h":
                "raw frozen DistilBERT CLS",
            "z_p":
                "W_p h",
            "h_removed":
                "h - (W_p h) W_p",
        },
        "test_split_used":
            False,
    }

    (
        OUT_DIR
        / "stage1_standardized_protocol.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n" + "=" * 90
    )

    print(
        "FINAL SEEDWISE RESULTS"
    )

    print(
        "=" * 90
    )

    print(
        seedwise.to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 90
    )

    print(
        "MEAN ± SAMPLE SD"
    )

    print(
        "=" * 90
    )

    for _, row in summary.iterrows():

        print(
            f"{row['metric']:40s}: "
            f"{row['mean']:.6f} "
            f"± {row['std']:.6f}"
        )

    print(
        "\nSaved:"
    )

    print(
        seedwise_path
    )

    print(
        summary_path
    )


if __name__ == "__main__":
    main()
