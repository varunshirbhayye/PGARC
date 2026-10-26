#!/usr/bin/env python3

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


REPRESENTATIONS = [
    "ZC_E4_LNORM_N010",
]


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2) + "\n",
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
    # Standardization is fitted ONLY on attacker-training data.
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_val_scaled = scaler.transform(
        X_val
    )

    # --------------------------------------------------------
    # Fixed Ridge attacker.
    # No validation tuning.
    # --------------------------------------------------------

    clf = RidgeClassifier(
        alpha=1.0,
        class_weight=None,
    )

    start = time.time()

    clf.fit(
        X_train_scaled,
        y_train,
    )

    fit_seconds = (
        time.time()
        - start
    )

    pred = clf.predict(
        X_val_scaled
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
        run_dir / "status.json"
    )

    save_json(
        status_path,
        {
            "experiment": "E4",
            "subexperiment": "E4_03_N010_RIDGE",
            "attacker": "RidgeClassifier",
            "seed": seed,
            "configuration": "E3_LNORM_N010_RIDGE_V001",
            "status": "RUNNING",
            "results_verified": False,
        },
    )

    try:

        print("=" * 80)
        print("E1_01 — RIDGE EXTERNAL ATTACK")
        print("=" * 80)
        print("Seed:", seed)

        # ----------------------------------------------------
        # Labels
        # ----------------------------------------------------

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
            print("-" * 80)
            print("REPRESENTATION:", rep)
            print("-" * 80)

            X_train = np.load(
                cache_dir
                / f"{rep}_train.npy",
            )

            X_val = np.load(
                cache_dir
                / f"{rep}_val.npy",
            )

            print(
                "Train shape:",
                X_train.shape,
            )

            print(
                "Val shape:",
                X_val.shape,
            )

            # ------------------------------------------------
            # Persona attacker
            # ------------------------------------------------

            persona_metrics = evaluate_target(
                X_train,
                X_val,
                y_persona_train,
                y_persona_val,
                "persona",
            )

            # ------------------------------------------------
            # Content probe
            # ------------------------------------------------

            content_metrics = evaluate_target(
                X_train,
                X_val,
                y_content_train,
                y_content_val,
                "content",
            )

            row = {
                "experiment":
                    "E4_03_N010_RIDGE",

                "attacker":
                    "RidgeClassifier",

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

                **persona_metrics,
                **content_metrics,
            }

            rows.append(row)

            print(
                "Persona accuracy:",
                f"{row['persona_accuracy']:.6f}",
                f"({100*row['persona_accuracy']:.2f}%)",
            )

            print(
                "Persona balanced accuracy:",
                f"{row['persona_balanced_accuracy']:.6f}",
            )

            print(
                "Persona macro-F1:",
                f"{row['persona_macro_f1']:.6f}",
            )

            print(
                "Content accuracy:",
                f"{row['content_accuracy']:.6f}",
                f"({100*row['content_accuracy']:.2f}%)",
            )

            del X_train
            del X_val

        frame = pd.DataFrame(rows)

        csv_path = (
            run_dir
            / "metrics.csv"
        )

        frame.to_csv(
            csv_path,
            index=False,
        )

        json_path = (
            run_dir
            / "metrics.json"
        )

        save_json(
            json_path,
            {
                "experiment":
                    "E4_03_N010_RIDGE",

                "attacker":
                    "RidgeClassifier",

                "attacker_parameters": {
                    "alpha": 1.0,
                    "class_weight": None,
                },

                "preprocessing": {
                    "standard_scaler": True,
                    "scaler_fit_split":
                        "attacker train only",
                },

                "seed":
                    seed,

                "test_split_used":
                    False,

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
                    "E4_03_N010_RIDGE",

                "attacker":
                    "RidgeClassifier",

                "seed":
                    seed,

                "configuration":
                    "E3_LNORM_N010_RIDGE_V001",

                "status":
                    "SUCCESS",

                "results_verified":
                    False,

                "metrics_csv":
                    str(csv_path),

                "metrics_json":
                    str(json_path),
            },
        )

        print()
        print("=" * 80)
        print("E1_01 RIDGE SUCCESS")
        print("=" * 80)

        print(
            frame[
                [
                    "representation",
                    "persona_accuracy",
                    "content_accuracy",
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
                "subexperiment": "E4_03_N010_RIDGE",
                "attacker": "RidgeClassifier",
                "seed": seed,
                "configuration": "E3_LNORM_N010_RIDGE_V001",
                "status": "FAILED",
                "results_verified": False,
                "error": repr(exc),
            },
        )

        traceback.print_exc()

        raise


if __name__ == "__main__":
    main()
