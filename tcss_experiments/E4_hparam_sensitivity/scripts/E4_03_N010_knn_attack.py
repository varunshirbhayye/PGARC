#!/usr/bin/env python3

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


REPRESENTATIONS = [
    "ZC_E4_LNORM_N010",
]

K = 5


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def evaluate_target(
    X_train,
    X_val,
    y_train,
    y_val,
    target_name,
):
    # --------------------------------------------------------
    # Fit preprocessing only on attacker-training data.
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
        .astype(
            np.float32,
            copy=False,
        )
    )

    X_val_scaled = (
        scaler.transform(
            X_val
        )
        .astype(
            np.float32,
            copy=False,
        )
    )

    # --------------------------------------------------------
    # Fixed kNN attacker.
    # No validation hyperparameter tuning.
    # --------------------------------------------------------

    clf = KNeighborsClassifier(
        n_neighbors=K,
        weights="distance",
        algorithm="brute",
        metric="euclidean",
        n_jobs=-1,
    )

    fit_start = time.time()

    clf.fit(
        X_train_scaled,
        y_train,
    )

    fit_seconds = (
        time.time()
        - fit_start
    )

    pred_start = time.time()

    pred = clf.predict(
        X_val_scaled
    )

    predict_seconds = (
        time.time()
        - pred_start
    )

    return {
        f"{target_name}_accuracy":
            float(
                accuracy_score(
                    y_val,
                    pred,
                )
            ),

        f"{target_name}_balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_val,
                    pred,
                )
            ),

        f"{target_name}_macro_f1":
            float(
                f1_score(
                    y_val,
                    pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        f"{target_name}_fit_seconds":
            float(fit_seconds),

        f"{target_name}_predict_seconds":
            float(predict_seconds),
    }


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
        run_dir
        / "status.json"
    )

    config = {
        "experiment": "E4",
        "subexperiment": "E4_03_N010_KNN",
        "attacker": "kNN",
        "configuration": "E3_LNORM_N010_KNN5_V001",
        "n_neighbors": K,
        "weights": "distance",
        "algorithm": "brute",
        "metric": "euclidean",
        "standard_scaler": True,
        "validation_used_for_tuning": False,
        "test_split_used": False,
        "seed": seed,
    }

    save_json(
        run_dir / "config.json",
        config,
    )

    save_json(
        status_path,
        {
            "experiment": "E4",
            "subexperiment": "E4_03_N010_KNN",
            "attacker": "kNN",
            "seed": seed,
            "configuration": "E3_LNORM_N010_KNN5_V001",
            "status": "RUNNING",
            "results_verified": False,
        },
    )

    try:

        print("=" * 90)
        print(
            "E1_05 — kNN EXTERNAL ATTACK"
        )
        print("=" * 90)

        print("Seed:", seed)
        print("k:", K)
        print("weights: distance")
        print("metric: euclidean")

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

            print(
                "Train:",
                X_train.shape
            )

            print(
                "Val:",
                X_val.shape
            )

            print(
                "  Running persona kNN..."
            )

            persona_metrics = (
                evaluate_target(
                    X_train,
                    X_val,
                    y_persona_train,
                    y_persona_val,
                    "persona",
                )
            )

            print(
                "  Persona accuracy:",
                f"{persona_metrics['persona_accuracy']:.6f}",
                f"({100*persona_metrics['persona_accuracy']:.2f}%)",
            )

            print(
                "  Running content kNN..."
            )

            content_metrics = (
                evaluate_target(
                    X_train,
                    X_val,
                    y_content_train,
                    y_content_val,
                    "content",
                )
            )

            print(
                "  Content accuracy:",
                f"{content_metrics['content_accuracy']:.6f}",
                f"({100*content_metrics['content_accuracy']:.2f}%)",
            )

            row = {
                "experiment":
                    "E4_03_N010_KNN",

                "attacker":
                    "kNN",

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

                "n_neighbors":
                    K,

                **persona_metrics,
                **content_metrics,
            }

            rows.append(row)

            del X_train
            del X_val

        frame = pd.DataFrame(
            rows
        )

        frame.to_csv(
            run_dir
            / "metrics.csv",
            index=False,
        )

        save_json(
            run_dir
            / "metrics.json",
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
                    "E4_03_N010_KNN",

                "attacker":
                    "kNN",

                "seed":
                    seed,

                "configuration":
                    "E3_LNORM_N010_KNN5_V001",

                "status":
                    "SUCCESS",

                "results_verified":
                    False,

                "metrics_csv":
                    str(
                        run_dir
                        / "metrics.csv"
                    ),
            },
        )

        print()
        print("=" * 90)
        print(
            "E1_05 kNN SUCCESS"
        )
        print("=" * 90)

        print(
            frame[
                [
                    "representation",
                    "persona_accuracy",
                    "content_accuracy",
                    "persona_predict_seconds",
                    "content_predict_seconds",
                ]
            ].to_string(
                index=False
            )
        )

    except Exception as exc:

        save_json(
            status_path,
            {
                "experiment":
                    "E4",

                "subexperiment":
                    "E4_03_N010_KNN",

                "attacker":
                    "kNN",

                "seed":
                    seed,

                "configuration":
                    "E3_LNORM_N010_KNN5_V001",

                "status":
                    "FAILED",

                "results_verified":
                    False,

                "error":
                    repr(exc),
            },
        )

        traceback.print_exc()

        raise


if __name__ == "__main__":
    main()
