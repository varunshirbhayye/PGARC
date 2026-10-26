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


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2) + "\n",
        encoding="utf-8",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=[42,43,44],
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--reference-metrics",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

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
            "experiment": "E6",
            "subexperiment": "E6_03",
            "configuration":
                "RIDGE_PERSONA_PREDICTIONS_V001",
            "seed": args.seed,
            "status": "RUNNING",
            "test_split_used": False,
        },
    )

    try:

        print("=" * 86)
        print("E6_03 — RIDGE PERSONA PREDICTION REPRODUCTION")
        print("=" * 86)
        print("Seed:", args.seed)

        # ====================================================
        # Load canonical E1 30k / 10k cache
        # ====================================================

        X_train = np.load(
            args.cache_dir
            / "ZC_FINAL_ADVV2_train.npy"
        )

        X_val = np.load(
            args.cache_dir
            / "ZC_FINAL_ADVV2_val.npy"
        )

        y_train = np.load(
            args.cache_dir
            / "train_persona_labels.npy"
        )

        y_val = np.load(
            args.cache_dir
            / "val_persona_labels.npy"
        )

        content_val = np.load(
            args.cache_dir
            / "val_content_labels.npy"
        )

        val_indices = np.load(
            args.cache_dir
            / "val_indices.npy"
        )

        assert X_train.shape == (30000,128)
        assert X_val.shape == (10000,128)

        assert len(y_train) == 30000
        assert len(y_val) == 10000
        assert len(content_val) == 10000
        assert len(val_indices) == 10000

        # ====================================================
        # EXACT validated E1 Ridge procedure
        # ====================================================

        scaler = StandardScaler()

        X_train_scaled = (
            scaler.fit_transform(
                X_train
            )
        )

        X_val_scaled = (
            scaler.transform(
                X_val
            )
        )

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
            time.time() - start
        )

        pred = clf.predict(
            X_val_scaled
        )

        acc = float(
            accuracy_score(
                y_val,
                pred,
            )
        )

        bacc = float(
            balanced_accuracy_score(
                y_val,
                pred,
            )
        )

        macro_f1 = float(
            f1_score(
                y_val,
                pred,
                average="macro",
                zero_division=0,
            )
        )

        # ====================================================
        # Exact parity check against validated E1 Ridge
        # ====================================================

        ref = pd.read_csv(
            args.reference_metrics
        )

        row = ref[
            ref["representation"].astype(str)
            == "ZC_FINAL_ADVV2"
        ]

        assert len(row) == 1

        reference_accuracy = float(
            row.iloc[0][
                "persona_accuracy"
            ]
        )

        difference = abs(
            acc - reference_accuracy
        )

        assert difference <= 1e-12, (
            args.seed,
            acc,
            reference_accuracy,
            difference,
        )

        # ====================================================
        # Save predictions
        # ====================================================

        np.save(
            run_dir
            / "persona_true.npy",
            y_val,
        )

        np.save(
            run_dir
            / "persona_pred.npy",
            pred,
        )

        np.save(
            run_dir
            / "content_labels.npy",
            content_val,
        )

        np.save(
            run_dir
            / "val_indices.npy",
            val_indices,
        )

        metrics = {
            "experiment":
                "E6",

            "subexperiment":
                "E6_03",

            "seed":
                args.seed,

            "representation":
                "ZC_FINAL_ADVV2",

            "attacker":
                "RidgeClassifier",

            "alpha":
                1.0,

            "class_weight":
                None,

            "standard_scaler":
                True,

            "scaler_fit_split":
                "attacker train only",

            "attacker_train_samples":
                30000,

            "validation_samples":
                10000,

            "persona_accuracy":
                acc,

            "persona_balanced_accuracy":
                bacc,

            "persona_macro_f1":
                macro_f1,

            "fit_seconds":
                fit_seconds,

            "reference_E1_accuracy":
                reference_accuracy,

            "absolute_parity_difference":
                difference,

            "exact_E1_accuracy_parity":
                True,

            "model_retrained":
                False,

            "adv_v2_retuned":
                False,

            "test_split_used":
                False,
        }

        save_json(
            run_dir / "metrics.json",
            metrics,
        )

        pd.DataFrame(
            [metrics]
        ).to_csv(
            run_dir / "metrics.csv",
            index=False,
        )

        save_json(
            status_path,
            {
                "experiment": "E6",
                "subexperiment": "E6_03",
                "configuration":
                    "RIDGE_PERSONA_PREDICTIONS_V001",
                "seed": args.seed,
                "status": "DONE",
                "results_verified": True,
                "exact_E1_accuracy_parity": True,
                "test_split_used": False,
            },
        )

        print()
        print("Persona accuracy :", acc)
        print(
            "E1 reference     :",
            reference_accuracy
        )
        print(
            "Difference       :",
            difference
        )
        print("PARITY           : PASS")
        print("TEST USED        : FALSE")

    except Exception as exc:

        save_json(
            status_path,
            {
                "experiment": "E6",
                "subexperiment": "E6_03",
                "seed": args.seed,
                "status": "FAILED",
                "error": repr(exc),
                "test_split_used": False,
            },
        )

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
