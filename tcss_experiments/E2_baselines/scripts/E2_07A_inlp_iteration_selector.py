#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler


ALPHA = 1.0
DEV_FRACTION = 0.10
SPLIT_RANDOM_STATE = 0
MAX_ROUNDS = 10
STOP_MARGIN = 0.002


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n"
    )


def metrics(y_true, y_pred):
    return {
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
    }


def numerical_rank_and_null_basis(weight):
    """
    Return numerical row-space rank and an
    orthonormal basis for its null space.

    W has shape:
        num_classes x current_dimension
    """

    w = np.asarray(
        weight,
        dtype=np.float64,
    )

    if w.ndim == 1:
        w = w[None, :]

    # full_matrices=True is required so V^T contains
    # a complete basis of the current feature space.
    _, singular_values, vt = np.linalg.svd(
        w,
        full_matrices=True,
    )

    if len(singular_values) == 0:
        return (
            0,
            np.eye(
                w.shape[1],
                dtype=np.float64,
            ),
            singular_values,
            0.0,
        )

    tolerance = (
        max(w.shape)
        * np.finfo(np.float64).eps
        * singular_values[0]
    )

    rank = int(
        np.sum(
            singular_values > tolerance
        )
    )

    null_basis = (
        vt[rank:, :].T
    )

    return (
        rank,
        null_basis,
        singular_values,
        float(tolerance),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cache-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        args.run_dir / "status.json"
    )

    config = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_07A",

        "method":
            "INLP iteration selector",

        "source_representation":
            "H_RAW_FULL",

        "source_dimension":
            768,

        "fit_split":
            "training only",

        "internal_dev_fraction":
            DEV_FRACTION,

        "stratification":
            "persona",

        "split_random_state":
            SPLIT_RANDOM_STATE,

        "ridge_alpha":
            ALPHA,

        "max_rounds":
            MAX_ROUNDS,

        "stop_margin":
            STOP_MARGIN,

        "standardization":
            "fit once on internal INLP-fit partition",

        "content_metric_use":
            "diagnostic only",

        "validation_split_used":
            False,

        "test_split_used":
            False,
    }

    save_json(
        args.run_dir / "config.json",
        config,
    )

    save_json(
        status_path,
        {
            "experiment":
                "E2",
            "subexperiment":
                "E2_07A",
            "status":
                "RUNNING",
            "results_verified":
                False,
            "validation_split_used":
                False,
            "test_split_used":
                False,
        },
    )

    print("=" * 90)
    print("E2_07A — INLP TRAINING-ONLY ITERATION SELECTOR")
    print("=" * 90)

    # ---------------------------------------------------------
    # Load full canonical training representation.
    # ---------------------------------------------------------

    h = np.load(
        args.cache_dir
        / "H_RAW_FULL_train.npy",
        mmap_mode="r",
    )

    y_persona = np.load(
        args.cache_dir
        / "train_persona_labels.npy",
    )

    y_content = np.load(
        args.cache_dir
        / "train_content_labels.npy",
    )

    if h.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Unexpected H shape: {h.shape}"
        )

    if len(y_persona) != len(h):
        raise RuntimeError(
            "Persona-label length mismatch."
        )

    if len(y_content) != len(h):
        raise RuntimeError(
            "Content-label length mismatch."
        )

    print(
        "Full training H:",
        h.shape
    )

    print(
        "Persona classes:",
        len(np.unique(y_persona))
    )

    print(
        "Content classes:",
        len(np.unique(y_content))
    )

    # ---------------------------------------------------------
    # Training-only internal split.
    # ---------------------------------------------------------

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=DEV_FRACTION,
        random_state=SPLIT_RANDOM_STATE,
    )

    fit_idx, dev_idx = next(
        splitter.split(
            np.zeros(
                len(y_persona),
                dtype=np.uint8,
            ),
            y_persona,
        )
    )

    np.save(
        args.run_dir
        / "inlp_fit_indices.npy",
        fit_idx.astype(np.int64),
    )

    np.save(
        args.run_dir
        / "inlp_dev_indices.npy",
        dev_idx.astype(np.int64),
    )

    yp_fit = y_persona[fit_idx]
    yp_dev = y_persona[dev_idx]

    yc_fit = y_content[fit_idx]
    yc_dev = y_content[dev_idx]

    counts = np.bincount(
        yp_dev
    )

    majority_accuracy = float(
        counts.max() / len(yp_dev)
    )

    stop_threshold = (
        majority_accuracy
        + STOP_MARGIN
    )

    print(
        "INLP fit examples:",
        len(fit_idx)
    )

    print(
        "INLP internal-dev examples:",
        len(dev_idx)
    )

    print(
        "Majority persona baseline:",
        f"{majority_accuracy:.6f}"
    )

    print(
        "Stopping threshold:",
        f"{stop_threshold:.6f}"
    )

    # ---------------------------------------------------------
    # Standardize ONCE using only internal fit partition.
    # ---------------------------------------------------------

    print()
    print(
        "Standardizing H using INLP-fit partition..."
    )

    scaler = StandardScaler()

    x_fit = scaler.fit_transform(
        np.asarray(
            h[fit_idx],
            dtype=np.float32,
        )
    ).astype(
        np.float32,
        copy=False,
    )

    x_dev = scaler.transform(
        np.asarray(
            h[dev_idx],
            dtype=np.float32,
        )
    ).astype(
        np.float32,
        copy=False,
    )

    np.save(
        args.run_dir
        / "scaler_mean.npy",
        scaler.mean_.astype(np.float32),
    )

    np.save(
        args.run_dir
        / "scaler_scale.npy",
        scaler.scale_.astype(np.float32),
    )

    current_dim = int(
        x_fit.shape[1]
    )

    completed_removals = 0

    history = []

    stop_reason = None

    # ---------------------------------------------------------
    # Iterative null-space projection.
    # ---------------------------------------------------------

    for round_idx in range(
        MAX_ROUNDS + 1
    ):

        print()
        print("=" * 90)

        print(
            f"ROUND STATE {round_idx} | "
            f"current_dim={current_dim}"
        )

        print("=" * 90)

        if current_dim <= 0:
            stop_reason = (
                "representation_dimension_zero"
            )
            break

        # -----------------------------------------------------
        # Fresh persona classifier on current representation.
        # -----------------------------------------------------

        start = time.time()

        persona_clf = RidgeClassifier(
            alpha=ALPHA
        )

        persona_clf.fit(
            x_fit,
            yp_fit,
        )

        persona_fit_seconds = (
            time.time() - start
        )

        persona_pred = (
            persona_clf.predict(
                x_dev
            )
        )

        persona_metrics = metrics(
            yp_dev,
            persona_pred,
        )

        # -----------------------------------------------------
        # Content diagnostic only.
        # -----------------------------------------------------

        start = time.time()

        content_clf = RidgeClassifier(
            alpha=ALPHA
        )

        content_clf.fit(
            x_fit,
            yc_fit,
        )

        content_fit_seconds = (
            time.time() - start
        )

        content_pred = (
            content_clf.predict(
                x_dev
            )
        )

        content_metrics = metrics(
            yc_dev,
            content_pred,
        )

        print(
            "Persona dev accuracy:",
            f"{persona_metrics['accuracy']:.6f}"
        )

        print(
            "Persona dev balanced accuracy:",
            f"{persona_metrics['balanced_accuracy']:.6f}"
        )

        print(
            "Content dev accuracy:",
            f"{content_metrics['accuracy']:.6f}"
        )

        row = {
            "round_state":
                round_idx,

            "completed_removals_before_state":
                completed_removals,

            "current_dimension":
                current_dim,

            "persona_accuracy":
                persona_metrics["accuracy"],

            "persona_balanced_accuracy":
                persona_metrics[
                    "balanced_accuracy"
                ],

            "persona_macro_f1":
                persona_metrics["macro_f1"],

            "content_accuracy":
                content_metrics["accuracy"],

            "content_balanced_accuracy":
                content_metrics[
                    "balanced_accuracy"
                ],

            "content_macro_f1":
                content_metrics["macro_f1"],

            "majority_persona_accuracy":
                majority_accuracy,

            "stop_threshold":
                stop_threshold,

            "persona_fit_seconds":
                persona_fit_seconds,

            "content_fit_seconds":
                content_fit_seconds,

            "classifier_rank":
                None,

            "next_dimension":
                None,

            "removal_applied":
                False,
        }

        # -----------------------------------------------------
        # Standard INLP stopping test.
        # -----------------------------------------------------

        if (
            persona_metrics["accuracy"]
            <= stop_threshold
        ):
            stop_reason = (
                "persona_at_or_below_"
                "majority_plus_margin"
            )

            history.append(row)

            print()
            print(
                "Stopping criterion reached."
            )

            break

        if round_idx == MAX_ROUNDS:
            stop_reason = (
                "max_rounds_reached"
            )

            history.append(row)

            print()
            print(
                "Maximum round limit reached."
            )

            break

        # -----------------------------------------------------
        # Remove row space of persona classifier.
        # -----------------------------------------------------

        (
            rank,
            null_basis,
            singular_values,
            tolerance,
        ) = numerical_rank_and_null_basis(
            persona_clf.coef_
        )

        next_dim = int(
            null_basis.shape[1]
        )

        row[
            "classifier_rank"
        ] = rank

        row[
            "rank_tolerance"
        ] = tolerance

        row[
            "largest_singular_value"
        ] = (
            float(singular_values[0])
            if len(singular_values)
            else 0.0
        )

        row[
            "smallest_reported_singular_value"
        ] = (
            float(singular_values[-1])
            if len(singular_values)
            else 0.0
        )

        row[
            "next_dimension"
        ] = next_dim

        print(
            "Classifier row-space rank:",
            rank
        )

        print(
            "Next null-space dimension:",
            next_dim
        )

        # Do not create an empty representation.
        if next_dim <= 0:

            stop_reason = (
                "next_projection_would_"
                "collapse_representation"
            )

            history.append(row)

            print()
            print(
                "STOP: next INLP projection "
                "would produce dimension 0."
            )

            break

        # Project into orthonormal coordinates
        # spanning the null space.
        x_fit = (
            x_fit
            @ null_basis
        ).astype(
            np.float32,
            copy=False,
        )

        x_dev = (
            x_dev
            @ null_basis
        ).astype(
            np.float32,
            copy=False,
        )

        row[
            "removal_applied"
        ] = True

        history.append(row)

        completed_removals += 1
        current_dim = next_dim

        pd.DataFrame(
            history
        ).to_csv(
            args.run_dir
            / "inlp_internal_history.csv",
            index=False,
        )

    # ---------------------------------------------------------
    # Save final history/results.
    # ---------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        args.run_dir
        / "inlp_internal_history.csv",
        index=False,
    )

    result = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_07A",

        "status":
            "SUCCESS",

        "full_training_examples":
            int(len(h)),

        "internal_fit_examples":
            int(len(fit_idx)),

        "internal_dev_examples":
            int(len(dev_idx)),

        "source_dimension":
            768,

        "selected_removal_iterations":
            int(completed_removals),

        "final_internal_dimension":
            int(current_dim),

        "majority_persona_accuracy":
            majority_accuracy,

        "stop_margin":
            STOP_MARGIN,

        "stop_threshold":
            stop_threshold,

        "stop_reason":
            stop_reason,

        "validation_split_used":
            False,

        "test_split_used":
            False,
    }

    save_json(
        args.run_dir
        / "selection_result.json",
        result,
    )

    save_json(
        status_path,
        {
            "experiment":
                "E2",

            "subexperiment":
                "E2_07A",

            "status":
                "SUCCESS",

            "results_verified":
                False,

            "selected_removal_iterations":
                int(completed_removals),

            "final_internal_dimension":
                int(current_dim),

            "stop_reason":
                stop_reason,

            "validation_split_used":
                False,

            "test_split_used":
                False,
        },
    )

    print()
    print("=" * 90)
    print("E2_07A INLP SELECTOR FINISHED")
    print("=" * 90)

    print(
        "Completed INLP removals:",
        completed_removals
    )

    print(
        "Final internal dimension:",
        current_dim
    )

    print(
        "Stop reason:",
        stop_reason
    )


if __name__ == "__main__":
    main()
