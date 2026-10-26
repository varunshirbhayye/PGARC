#!/usr/bin/env python3

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg

from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler


NUM_ROUNDS = 3
RIDGE_ALPHA = 1.0
INPUT_DIM = 768

METHOD_NAME = "INLP3_MAXNONDEG_V001"


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n"
    )


def get_rowspace_projection(W):
    W = np.asarray(
        W,
        dtype=np.float64,
    )

    if W.ndim == 1:
        W = W[None, :]

    if np.allclose(W, 0):
        basis = np.zeros(
            (W.shape[1], 0),
            dtype=np.float64,
        )
    else:
        basis = scipy.linalg.orth(
            W.T
        )

    P = basis @ basis.T

    return P, int(basis.shape[1])


def intersection_nullspace_projection(
    rowspace_projections,
    input_dim,
):
    I = np.eye(
        input_dim,
        dtype=np.float64,
    )

    Q = np.sum(
        rowspace_projections,
        axis=0,
    )

    P_Q, removed_rank = (
        get_rowspace_projection(Q)
    )

    P = I - P_Q

    return (
        P,
        removed_rank,
        input_dim - removed_rank,
    )


def transform_in_batches(
    source,
    scaler,
    projection,
    destination,
    batch_size=4096,
):
    output = np.lib.format.open_memmap(
        destination,
        mode="w+",
        dtype=np.float32,
        shape=(
            len(source),
            INPUT_DIM,
        ),
    )

    for start in range(
        0,
        len(source),
        batch_size,
    ):
        end = min(
            len(source),
            start + batch_size,
        )

        x = np.asarray(
            source[start:end],
            dtype=np.float32,
        )

        x = scaler.transform(
            x
        )

        x = (
            x @ projection
        )

        output[start:end] = (
            x.astype(
                np.float32,
                copy=False,
            )
        )

        if (
            start == 0
            or end == len(source)
            or end % 32768 == 0
        ):
            print(
                f"  {end:>7d}/"
                f"{len(source):<7d}",
                flush=True,
            )

    output.flush()

    return output


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full-cache-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--e1-cache-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        args.run_dir / "status.json"
    )

    save_json(
        status_path,
        {
            "experiment": "E2",
            "subexperiment": "E2_07B",
            "method": "INLP-3",
            "configuration": METHOD_NAME,
            "status": "RUNNING",
            "results_verified": False,
            "validation_used_for_fit": False,
            "test_split_used": False,
        },
    )

    print("=" * 90)
    print(
        "E2_07B — FULL-TRAIN INLP-3 "
        "(MAXIMAL NON-DEGENERATE)"
    )
    print("=" * 90)

    # ---------------------------------------------------------
    # Load canonical full H.
    # ---------------------------------------------------------

    h_train = np.load(
        args.full_cache_dir
        / "H_RAW_FULL_train.npy",
        mmap_mode="r",
    )

    h_val = np.load(
        args.full_cache_dir
        / "H_RAW_FULL_val.npy",
        mmap_mode="r",
    )

    y_persona_train = np.load(
        args.full_cache_dir
        / "train_persona_labels.npy",
    )

    y_persona_val = np.load(
        args.full_cache_dir
        / "val_persona_labels.npy",
    )

    y_content_train = np.load(
        args.full_cache_dir
        / "train_content_labels.npy",
    )

    y_content_val = np.load(
        args.full_cache_dir
        / "val_content_labels.npy",
    )

    if h_train.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad train H: {h_train.shape}"
        )

    if h_val.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad val H: {h_val.shape}"
        )

    # ---------------------------------------------------------
    # Fit StandardScaler on FULL TRAIN only.
    # ---------------------------------------------------------

    print()
    print(
        "Fitting StandardScaler on "
        "full training split..."
    )

    scaler = StandardScaler()

    scaler.fit(
        h_train
    )

    np.save(
        args.output_dir
        / "scaler_mean.npy",
        scaler.mean_.astype(np.float32),
    )

    np.save(
        args.output_dir
        / "scaler_scale.npy",
        scaler.scale_.astype(np.float32),
    )

    # Materialize standardized full train once
    # because three Ridge classifiers need it.
    print()
    print(
        "Standardizing full training H..."
    )

    x_base = scaler.transform(
        np.asarray(
            h_train,
            dtype=np.float32,
        )
    ).astype(
        np.float32,
        copy=False,
    )

    if not np.isfinite(x_base).all():
        raise RuntimeError(
            "Non-finite standardized train H."
        )

    x_current = x_base

    rowspace_projections = []
    classifier_weights = []
    history = []

    final_projection = np.eye(
        INPUT_DIM,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # Exactly 3 preselected INLP rounds.
    # ---------------------------------------------------------

    for round_idx in range(
        1,
        NUM_ROUNDS + 1,
    ):

        print()
        print("=" * 90)
        print(
            f"INLP ROUND {round_idx}/{NUM_ROUNDS}"
        )
        print("=" * 90)

        start = time.time()

        clf = RidgeClassifier(
            alpha=RIDGE_ALPHA
        )

        clf.fit(
            x_current,
            y_persona_train,
        )

        fit_seconds = (
            time.time() - start
        )

        W = np.asarray(
            clf.coef_,
            dtype=np.float64,
        )

        P_row, classifier_rank = (
            get_rowspace_projection(W)
        )

        rowspace_projections.append(
            P_row
        )

        classifier_weights.append(
            W
        )

        (
            final_projection,
            cumulative_removed_rank,
            remaining_rank,
        ) = (
            intersection_nullspace_projection(
                rowspace_projections,
                INPUT_DIM,
            )
        )

        # Match official autoregressive behaviour:
        # always reproject the ORIGINAL standardized
        # representation onto the current intersection.
        x_current = (
            x_base @ final_projection
        ).astype(
            np.float32,
            copy=False,
        )

        train_acc_after_fit = float(
            clf.score(
                (
                    x_base
                    if round_idx == 1
                    else (
                        x_base
                        @ intersection_nullspace_projection(
                            rowspace_projections[:-1],
                            INPUT_DIM,
                        )[0]
                    )
                ),
                y_persona_train,
            )
        )

        annihilation = float(
            np.linalg.norm(
                W @ final_projection
            )
            /
            max(
                np.linalg.norm(W),
                1e-30,
            )
        )

        projection_symmetry_error = float(
            np.linalg.norm(
                final_projection
                - final_projection.T
            )
        )

        projection_idempotence_error = float(
            np.linalg.norm(
                final_projection
                @ final_projection
                - final_projection
            )
        )

        print(
            "Classifier rank:",
            classifier_rank
        )

        print(
            "Cumulative removed rank:",
            cumulative_removed_rank
        )

        print(
            "Remaining projection rank:",
            remaining_rank
        )

        print(
            "W @ P relative norm:",
            f"{annihilation:.3e}"
        )

        history.append({
            "round":
                round_idx,

            "classifier_rank":
                classifier_rank,

            "cumulative_removed_rank":
                cumulative_removed_rank,

            "remaining_rank":
                remaining_rank,

            "classifier_fit_seconds":
                fit_seconds,

            "classifier_train_accuracy":
                train_acc_after_fit,

            "classifier_projection_annihilation_relative":
                annihilation,

            "projection_symmetry_error":
                projection_symmetry_error,

            "projection_idempotence_error":
                projection_idempotence_error,
        })

        pd.DataFrame(
            history
        ).to_csv(
            args.run_dir
            / "inlp_fit_history.csv",
            index=False,
        )

        np.save(
            args.output_dir
            / f"round{round_idx}_classifier_weights.npy",
            W.astype(np.float32),
        )

        np.save(
            args.output_dir
            / f"round{round_idx}_projection.npy",
            final_projection.astype(
                np.float32
            ),
        )

        gc.collect()

    # ---------------------------------------------------------
    # Final projection geometry.
    # ---------------------------------------------------------

    final_rank = int(
        np.linalg.matrix_rank(
            final_projection,
            tol=1e-8,
        )
    )

    print()
    print(
        "Final projection rank:",
        final_rank
    )

    if final_rank <= 0:
        raise RuntimeError(
            "INLP collapsed representation."
        )

    if final_rank > 200:
        raise RuntimeError(
            "Unexpected INLP final rank: "
            f"{final_rank}"
        )

    # Check every learned classifier is annihilated.
    annihilation_all = []

    for i, W in enumerate(
        classifier_weights,
        start=1,
    ):

        value = float(
            np.linalg.norm(
                W @ final_projection
            )
            /
            max(
                np.linalg.norm(W),
                1e-30,
            )
        )

        annihilation_all.append(value)

        print(
            f"Round {i} final annihilation:",
            f"{value:.3e}"
        )

    np.save(
        args.output_dir
        / "INLP3_projection.npy",
        final_projection.astype(
            np.float32
        ),
    )

    # Free large training working arrays before
    # materializing complete transformed caches.
    del x_current
    del x_base
    gc.collect()

    # ---------------------------------------------------------
    # Transform FULL TRAIN and FULL VAL.
    # ---------------------------------------------------------

    print()
    print(
        "Transforming FULL TRAIN..."
    )

    train_path = (
        args.output_dir
        / "INLP3_FULL_train.npy"
    )

    train_inlp = transform_in_batches(
        source=h_train,
        scaler=scaler,
        projection=final_projection,
        destination=train_path,
    )

    print()
    print(
        "Transforming FULL VAL..."
    )

    val_path = (
        args.output_dir
        / "INLP3_FULL_val.npy"
    )

    val_inlp = transform_in_batches(
        source=h_val,
        scaler=scaler,
        projection=final_projection,
        destination=val_path,
    )

    if train_inlp.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad INLP train shape: "
            f"{train_inlp.shape}"
        )

    if val_inlp.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad INLP val shape: "
            f"{val_inlp.shape}"
        )

    if not np.isfinite(train_inlp).all():
        raise RuntimeError(
            "Non-finite INLP train."
        )

    if not np.isfinite(val_inlp).all():
        raise RuntimeError(
            "Non-finite INLP val."
        )

    # ---------------------------------------------------------
    # Build exact locked E1 attacker caches.
    # ---------------------------------------------------------

    seed_manifests = {}

    for seed in [42, 43, 44]:

        print()
        print(
            f"Preparing E1-compatible "
            f"attacker cache: seed{seed}"
        )

        e1_dir = (
            args.e1_cache_root
            / f"seed{seed}"
        )

        seed_dir = (
            args.output_dir
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        train_idx = np.load(
            e1_dir
            / "train_indices.npy"
        )

        val_idx = np.load(
            e1_dir
            / "val_indices.npy"
        )

        np.save(
            seed_dir
            / "INLP3_train.npy",
            np.asarray(
                train_inlp[train_idx],
                dtype=np.float32,
            ),
        )

        np.save(
            seed_dir
            / "INLP3_val.npy",
            np.asarray(
                val_inlp[val_idx],
                dtype=np.float32,
            ),
        )

        np.save(
            seed_dir
            / "train_indices.npy",
            train_idx,
        )

        np.save(
            seed_dir
            / "val_indices.npy",
            val_idx,
        )

        persona_train = (
            y_persona_train[
                train_idx
            ]
        )

        persona_val = (
            y_persona_val[
                val_idx
            ]
        )

        content_train = (
            y_content_train[
                train_idx
            ]
        )

        content_val = (
            y_content_val[
                val_idx
            ]
        )

        # Exact E1 label verification.
        checks = {
            "train_persona":
                np.array_equal(
                    persona_train,
                    np.load(
                        e1_dir
                        / "train_persona_labels.npy"
                    ),
                ),

            "val_persona":
                np.array_equal(
                    persona_val,
                    np.load(
                        e1_dir
                        / "val_persona_labels.npy"
                    ),
                ),

            "train_content":
                np.array_equal(
                    content_train,
                    np.load(
                        e1_dir
                        / "train_content_labels.npy"
                    ),
                ),

            "val_content":
                np.array_equal(
                    content_val,
                    np.load(
                        e1_dir
                        / "val_content_labels.npy"
                    ),
                ),
        }

        if not all(checks.values()):
            raise RuntimeError(
                f"Seed {seed}: "
                f"E1 label alignment failed: "
                f"{checks}"
            )

        np.save(
            seed_dir
            / "train_persona_labels.npy",
            persona_train,
        )

        np.save(
            seed_dir
            / "val_persona_labels.npy",
            persona_val,
        )

        np.save(
            seed_dir
            / "train_content_labels.npy",
            content_train,
        )

        np.save(
            seed_dir
            / "val_content_labels.npy",
            content_val,
        )

        seed_manifest = {
            "seed":
                seed,

            "representation":
                "INLP3",

            "stored_dimension":
                768,

            "effective_rank":
                final_rank,

            "train_samples":
                30000,

            "val_samples":
                10000,

            "sampling_identical_to_E1":
                True,

            "label_alignment":
                True,

            "test_split_used":
                False,
        }

        save_json(
            seed_dir
            / "cache_manifest.json",
            seed_manifest,
        )

        seed_manifests[
            str(seed)
        ] = seed_manifest

    # ---------------------------------------------------------
    # Save full manifest.
    # ---------------------------------------------------------

    manifest = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_07B",

        "baseline":
            "INLP-3",

        "configuration":
            METHOD_NAME,

        "selection_type":
            "maximal_non_degenerate_geometry_limited",

        "source_representation":
            "H_RAW",

        "source_dimension":
            768,

        "stored_output_dimension":
            768,

        "effective_projection_rank":
            final_rank,

        "num_inlp_rounds":
            NUM_ROUNDS,

        "ridge_alpha":
            RIDGE_ALPHA,

        "fit_examples":
            117676,

        "fit_split":
            "full training only",

        "standardizer_fit_split":
            "full training only",

        "validation_used_for_fit":
            False,

        "test_split_used":
            False,

        "round_history":
            history,

        "final_classifier_annihilation_relative":
            annihilation_all,

        "seed_attacker_caches":
            seed_manifests,
    }

    save_json(
        args.output_dir
        / "cache_manifest.json",
        manifest,
    )

    save_json(
        status_path,
        {
            "experiment":
                "E2",

            "subexperiment":
                "E2_07B",

            "baseline":
                "INLP-3",

            "configuration":
                METHOD_NAME,

            "status":
                "SUCCESS",

            "results_verified":
                False,

            "num_rounds":
                NUM_ROUNDS,

            "effective_projection_rank":
                final_rank,

            "e1_sampling_alignment":
                True,

            "validation_used_for_fit":
                False,

            "test_split_used":
                False,
        },
    )

    print()
    print("=" * 90)
    print("E2_07B INLP-3 CACHE SUCCESS")
    print("=" * 90)

    print(
        "Stored dimension: 768"
    )

    print(
        "Effective rank:",
        final_rank
    )


if __name__ == "__main__":
    main()
