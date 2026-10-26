#!/usr/bin/env python3

import argparse
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from sklearn.model_selection import (
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


REPRESENTATIONS = [
    "ZC_E4_LNORM_N005",
]

HIDDEN_DIM = 256
DROPOUT = 0.20

BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

MAX_SELECTION_EPOCHS = 50
PATIENCE = 6
MIN_EPOCHS = 5

INTERNAL_DEV_FRACTION = 0.10


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP3(nn.Module):
    """
    Three trainable linear layers:

        input
          ↓
        Linear(d,256)
          ↓
        GELU
          ↓
        Dropout(0.20)
          ↓
        Linear(256,128)
          ↓
        GELU
          ↓
        Dropout(0.20)
          ↓
        Linear(128,num_classes)
    """

    def __init__(
        self,
        input_dim,
        num_classes,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                HIDDEN_DIM,
            ),
            nn.GELU(),
            nn.Dropout(
                DROPOUT
            ),
            nn.Linear(
                HIDDEN_DIM,
                128,
            ),
            nn.GELU(),
            nn.Dropout(
                DROPOUT
            ),
            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(self, x):
        return self.net(x)


def make_loader(
    X,
    y,
    batch_size,
    shuffle,
):
    dataset = TensorDataset(
        torch.from_numpy(
            X.astype(
                np.float32,
                copy=False,
            )
        ),
        torch.from_numpy(
            y.astype(
                np.int64,
                copy=False,
            )
        ),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def predict(
    model,
    loader,
    device,
):
    model.eval()

    predictions = []
    labels = []

    for x, y in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        logits = model(x)

        pred = (
            logits
            .argmax(dim=1)
            .cpu()
            .numpy()
        )

        predictions.append(
            pred
        )

        labels.append(
            y.numpy()
        )

    return (
        np.concatenate(labels),
        np.concatenate(predictions),
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
):
    model.train()

    total_loss = 0.0
    total = 0

    for x, y in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        y = y.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(x)

        loss = criterion(
            logits,
            y,
        )

        loss.backward()

        optimizer.step()

        n = y.size(0)

        total_loss += (
            loss.item()
            * n
        )

        total += n

    return (
        total_loss / total
    )


def select_epoch_count(
    X,
    y,
    num_classes,
    experiment_seed,
    device,
):
    indices = np.arange(
        len(y)
    )

    train_idx, dev_idx = (
        train_test_split(
            indices,
            test_size=
                INTERNAL_DEV_FRACTION,
            random_state=
                experiment_seed,
            shuffle=True,
            stratify=y,
        )
    )

    # Preprocessing for model-selection stage:
    # internal training portion ONLY.
    scaler = StandardScaler()

    X_internal_train = (
        scaler.fit_transform(
            X[train_idx]
        )
        .astype(np.float32)
    )

    X_internal_dev = (
        scaler.transform(
            X[dev_idx]
        )
        .astype(np.float32)
    )

    y_internal_train = (
        y[train_idx]
    )

    y_internal_dev = (
        y[dev_idx]
    )

    train_loader = make_loader(
        X_internal_train,
        y_internal_train,
        BATCH_SIZE,
        True,
    )

    dev_loader = make_loader(
        X_internal_dev,
        y_internal_dev,
        BATCH_SIZE,
        False,
    )

    set_seed(
        experiment_seed
    )

    model = MLP3(
        input_dim=X.shape[1],
        num_classes=num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = (
        nn.CrossEntropyLoss()
    )

    best_epoch = None
    best_dev_accuracy = -1.0

    patience_counter = 0

    history = []

    for epoch in range(
        1,
        MAX_SELECTION_EPOCHS + 1,
    ):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        dev_true, dev_pred = predict(
            model,
            dev_loader,
            device,
        )

        dev_accuracy = (
            accuracy_score(
                dev_true,
                dev_pred,
            )
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss":
                    float(train_loss),
                "internal_dev_accuracy":
                    float(dev_accuracy),
            }
        )

        print(
            f"    selection epoch={epoch:02d} "
            f"loss={train_loss:.6f} "
            f"dev_acc={dev_accuracy:.6f}"
        )

        if (
            dev_accuracy
            > best_dev_accuracy
        ):
            best_dev_accuracy = (
                dev_accuracy
            )

            best_epoch = epoch

            patience_counter = 0

        else:
            patience_counter += 1

        if (
            epoch >= MIN_EPOCHS
            and patience_counter
            >= PATIENCE
        ):
            break

    if best_epoch is None:
        raise RuntimeError(
            "No best epoch selected."
        )

    return (
        best_epoch,
        best_dev_accuracy,
        history,
    )


def refit_and_evaluate(
    X_train,
    y_train,
    X_val,
    y_val,
    num_classes,
    selected_epochs,
    experiment_seed,
    device,
):
    # Final scaler is fit on ALL 30k
    # attacker-training examples.
    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
        .astype(np.float32)
    )

    X_val_scaled = (
        scaler.transform(
            X_val
        )
        .astype(np.float32)
    )

    train_loader = make_loader(
        X_train_scaled,
        y_train,
        BATCH_SIZE,
        True,
    )

    val_loader = make_loader(
        X_val_scaled,
        y_val,
        BATCH_SIZE,
        False,
    )

    set_seed(
        experiment_seed
    )

    model = MLP3(
        input_dim=X_train.shape[1],
        num_classes=num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = (
        nn.CrossEntropyLoss()
    )

    refit_history = []

    start = time.time()

    for epoch in range(
        1,
        selected_epochs + 1,
    ):

        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        refit_history.append(
            {
                "epoch": epoch,
                "train_loss":
                    float(loss),
            }
        )

        print(
            f"    refit epoch={epoch:02d} "
            f"loss={loss:.6f}"
        )

    fit_seconds = (
        time.time() - start
    )

    y_true, y_pred = predict(
        model,
        val_loader,
        device,
    )

    metrics = {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "fit_seconds":
            float(fit_seconds),
    }

    return (
        metrics,
        refit_history,
    )


def evaluate_target(
    representation,
    target_name,
    X_train,
    X_val,
    y_train,
    y_val,
    num_classes,
    seed,
    device,
):
    rep_index = (
        REPRESENTATIONS.index(
            representation
        )
    )

    target_offset = (
        0
        if target_name == "persona"
        else 10000
    )

    experiment_seed = (
        seed * 1000
        + rep_index * 10
        + target_offset
        + 3
    )

    print(
        f"  TARGET: {target_name}"
    )

    print(
        f"  internal seed: "
        f"{experiment_seed}"
    )

    (
        selected_epochs,
        best_internal_dev_accuracy,
        selection_history,
    ) = select_epoch_count(
        X=X_train,
        y=y_train,
        num_classes=num_classes,
        experiment_seed=
            experiment_seed,
        device=device,
    )

    print(
        "    selected epochs:",
        selected_epochs,
    )

    (
        final_metrics,
        refit_history,
    ) = refit_and_evaluate(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_classes=num_classes,
        selected_epochs=
            selected_epochs,
        experiment_seed=
            experiment_seed,
        device=device,
    )

    result = {
        f"{target_name}_accuracy":
            final_metrics["accuracy"],

        f"{target_name}_balanced_accuracy":
            final_metrics[
                "balanced_accuracy"
            ],

        f"{target_name}_macro_f1":
            final_metrics[
                "macro_f1"
            ],

        f"{target_name}_fit_seconds":
            final_metrics[
                "fit_seconds"
            ],

        f"{target_name}_selected_epochs":
            selected_epochs,

        f"{target_name}_best_internal_dev_accuracy":
            float(
                best_internal_dev_accuracy
            ),
    }

    history_rows = []

    for row in selection_history:
        history_rows.append(
            {
                "representation":
                    representation,
                "target":
                    target_name,
                "phase":
                    "epoch_selection",
                **row,
            }
        )

    for row in refit_history:
        history_rows.append(
            {
                "representation":
                    representation,
                "target":
                    target_name,
                "phase":
                    "full_30k_refit",
                "internal_dev_accuracy":
                    np.nan,
                **row,
            }
        )

    return (
        result,
        history_rows,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=[42, 43, 44],
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    seed = args.seed
    cache_dir = args.cache_dir
    run_dir = args.run_dir

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        run_dir / "status.json"
    )

    config = {
        "experiment":
            "E4",
        "subexperiment":
            "E4_03_N005_MLP3",
        "attacker":
            "MLP3",
        "definition":
            "three trainable Linear layers",
        "hidden_dim":
            HIDDEN_DIM,
        "activation":
            "GELU",
        "dropout":
            DROPOUT,
        "batch_size":
            BATCH_SIZE,
        "learning_rate":
            LEARNING_RATE,
        "optimizer":
            "AdamW",
        "weight_decay":
            WEIGHT_DECAY,
        "max_selection_epochs":
            MAX_SELECTION_EPOCHS,
        "patience":
            PATIENCE,
        "internal_dev_fraction":
            INTERNAL_DEV_FRACTION,
        "reported_validation_used_for_selection":
            False,
        "test_split_used":
            False,
        "seed":
            seed,
    }

    save_json(
        run_dir / "config.json",
        config,
    )

    save_json(
        status_path,
        {
            "experiment": "E4",
            "subexperiment": "E4_03_N005_MLP3",
            "attacker": "MLP3",
            "seed": seed,
            "configuration": "E3_LNORM_N005_MLP3_V001",
            "status": "RUNNING",
            "results_verified": False,
        },
    )

    try:

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("=" * 90)
        print(
            "E1_04 — 3-LAYER MLP "
            "EXTERNAL ATTACK"
        )
        print("=" * 90)

        print(
            "Seed:",
            seed,
        )

        print(
            "Device:",
            device,
        )

        y_persona_train = np.load(
            cache_dir
            / "train_persona_labels.npy"
        )

        y_persona_val = np.load(
            cache_dir
            / "val_persona_labels.npy"
        )

        y_content_train = np.load(
            cache_dir
            / "train_content_labels.npy"
        )

        y_content_val = np.load(
            cache_dir
            / "val_content_labels.npy"
        )

        rows = []
        all_history = []

        for rep in REPRESENTATIONS:

            print()
            print("=" * 90)
            print(
                "REPRESENTATION:",
                rep,
            )
            print("=" * 90)

            X_train = np.load(
                cache_dir
                / f"{rep}_train.npy"
            )

            X_val = np.load(
                cache_dir
                / f"{rep}_val.npy"
            )

            persona_result, persona_hist = (
                evaluate_target(
                    representation=rep,
                    target_name="persona",
                    X_train=X_train,
                    X_val=X_val,
                    y_train=y_persona_train,
                    y_val=y_persona_val,
                    num_classes=200,
                    seed=seed,
                    device=device,
                )
            )

            content_result, content_hist = (
                evaluate_target(
                    representation=rep,
                    target_name="content",
                    X_train=X_train,
                    X_val=X_val,
                    y_train=y_content_train,
                    y_val=y_content_val,
                    num_classes=50,
                    seed=seed,
                    device=device,
                )
            )

            row = {
                "experiment":
                    "E4_03_N005_MLP3",
                "attacker":
                    "MLP3",
                "seed":
                    seed,
                "representation":
                    rep,
                "train_samples":
                    len(X_train),
                "val_samples":
                    len(X_val),
                "dimension":
                    X_train.shape[1],
                **persona_result,
                **content_result,
            }

            rows.append(row)

            all_history.extend(
                persona_hist
            )

            all_history.extend(
                content_hist
            )

            print()
            print(
                "FINAL Persona accuracy:",
                f"{row['persona_accuracy']:.6f}",
                f"({100*row['persona_accuracy']:.2f}%)",
            )

            print(
                "FINAL Content accuracy:",
                f"{row['content_accuracy']:.6f}",
                f"({100*row['content_accuracy']:.2f}%)",
            )

            del X_train
            del X_val

        frame = pd.DataFrame(rows)

        frame.to_csv(
            run_dir / "metrics.csv",
            index=False,
        )

        pd.DataFrame(
            all_history
        ).to_csv(
            run_dir
            / "training_history.csv",
            index=False,
        )

        save_json(
            run_dir / "metrics.json",
            {
                "config":
                    config,
                "results":
                    rows,
            },
        )

        save_json(
            status_path,
            {
                "experiment":
                    "E4",
                "subexperiment":
                    "E4_03_N005_MLP3",
                "attacker":
                    "MLP3",
                "seed":
                    seed,
                "configuration":
                    "E3_LNORM_N005_MLP3_V001",
                "status":
                    "SUCCESS",
                "results_verified":
                    False,
                "metrics_csv":
                    str(
                        run_dir
                        / "metrics.csv"
                    ),
                "history_csv":
                    str(
                        run_dir
                        / "training_history.csv"
                    ),
            },
        )

        print()
        print("=" * 90)
        print("E1_04 MLP3 SUCCESS")
        print("=" * 90)

        print(
            frame[
                [
                    "representation",
                    "persona_accuracy",
                    "persona_selected_epochs",
                    "content_accuracy",
                    "content_selected_epochs",
                ]
            ].to_string(
                index=False
            )
        )

    except Exception as exc:

        save_json(
            status_path,
            {
                "experiment": "E4",
                "subexperiment": "E4_03_N005_MLP3",
                "attacker": "MLP3",
                "seed": seed,
                "configuration": "E3_LNORM_N005_MLP3_V001",
                "status": "FAILED",
                "results_verified": False,
                "error": repr(exc),
            },
        )

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
