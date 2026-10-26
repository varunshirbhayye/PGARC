#!/usr/bin/env python3

import argparse
import gc
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from concept_erasure import LeaceFitter


EXPECTED_VERSION = "0.2.4"

INPUT_DIM = 768
NUM_PERSONAS = 200
BATCH_SIZE = 4096

METHOD = "leace"
AFFINE = True
CONSTRAIN_COV_TRACE = True
SHRINKAGE = True
SVD_TOL = 0.001

DTYPE = torch.float64

REPRESENTATION = "LEACE_SVD1E3"


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def transform_to_memmap(
    eraser,
    source,
    destination,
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

    with torch.no_grad():

        for start in range(
            0,
            len(source),
            BATCH_SIZE,
        ):

            end = min(
                len(source),
                start + BATCH_SIZE,
            )

            x = torch.from_numpy(
                np.asarray(
                    source[start:end],
                    dtype=np.float64,
                )
            )

            erased = (
                eraser(x)
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            output[start:end] = erased

            if (
                start == 0
                or end == len(source)
                or end % 32768 == 0
            ):
                print(
                    f"  transformed "
                    f"{end:>7d}/{len(source):<7d}",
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

    # ---------------------------------------------------------
    # Package/version audit.
    # ---------------------------------------------------------

    package_version = version(
        "concept-erasure"
    )

    print(
        "concept-erasure version:",
        package_version,
    )

    if package_version != EXPECTED_VERSION:
        raise RuntimeError(
            "Unexpected concept-erasure version: "
            f"{package_version}; "
            f"expected {EXPECTED_VERSION}"
        )

    status_path = (
        args.run_dir / "status.json"
    )

    config = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_08B",

        "baseline":
            "LEACE",

        "configuration":
            "LEACE_SVD1E3_FULLTRAIN_V001",

        "package":
            "concept-erasure",

        "package_version":
            package_version,

        "source_representation":
            "H_RAW",

        "source_dimension":
            INPUT_DIM,

        "persona_classes":
            NUM_PERSONAS,

        "concept_encoding":
            "200-dimensional one-hot",

        "fit_split":
            "full training only",

        "pre_standardization":
            False,

        "method":
            METHOD,

        "affine":
            AFFINE,

        "constrain_cov_trace":
            CONSTRAIN_COV_TRACE,

        "shrinkage":
            SHRINKAGE,

        "svd_tol":
            SVD_TOL,

        "statistics_dtype":
            "float64",

        "validation_used_for_fit":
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
                "E2_08B",

            "baseline":
                "LEACE",

            "status":
                "RUNNING",

            "results_verified":
                False,

            "validation_used_for_fit":
                False,

            "test_split_used":
                False,
        },
    )

    # ---------------------------------------------------------
    # Load canonical raw H.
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

    persona_train = np.load(
        args.full_cache_dir
        / "train_persona_labels.npy",
    )

    persona_val = np.load(
        args.full_cache_dir
        / "val_persona_labels.npy",
    )

    content_train = np.load(
        args.full_cache_dir
        / "train_content_labels.npy",
    )

    content_val = np.load(
        args.full_cache_dir
        / "val_content_labels.npy",
    )

    if h_train.shape != (
        117676,
        INPUT_DIM,
    ):
        raise RuntimeError(
            f"Unexpected train H: "
            f"{h_train.shape}"
        )

    if h_val.shape != (
        14667,
        INPUT_DIM,
    ):
        raise RuntimeError(
            f"Unexpected val H: "
            f"{h_val.shape}"
        )

    classes = np.unique(
        persona_train
    )

    if not np.array_equal(
        classes,
        np.arange(NUM_PERSONAS),
    ):
        raise RuntimeError(
            "Persona labels are not exactly "
            "0...199."
        )

    print()
    print("=" * 90)
    print("E2_08A — FULL TRAINING LEACE")
    print("=" * 90)

    print(
        "Train H:",
        h_train.shape
    )

    print(
        "Val H:",
        h_val.shape
    )

    print(
        "Persona classes:",
        len(classes)
    )

    print(
        "Concept representation:",
        "200-D one-hot"
    )

    print(
        "Pre-standardization: NONE"
    )

    # ---------------------------------------------------------
    # Streaming LEACE fitting.
    # ---------------------------------------------------------

    fitter = LeaceFitter(
        x_dim=INPUT_DIM,
        z_dim=NUM_PERSONAS,
        method=METHOD,
        affine=AFFINE,
        constrain_cov_trace=(
            CONSTRAIN_COV_TRACE
        ),
        shrinkage=SHRINKAGE,
        svd_tol=SVD_TOL,
        device="cpu",
        dtype=DTYPE,
    )

    print()
    print(
        "Streaming LEACE statistics "
        "over full training split..."
    )

    fit_start = time.time()

    with torch.no_grad():

        for start in range(
            0,
            len(h_train),
            BATCH_SIZE,
        ):

            end = min(
                len(h_train),
                start + BATCH_SIZE,
            )

            x = torch.from_numpy(
                np.asarray(
                    h_train[start:end],
                    dtype=np.float64,
                )
            )

            y = torch.from_numpy(
                np.asarray(
                    persona_train[start:end],
                    dtype=np.int64,
                )
            )

            # CRITICAL:
            # persona is categorical.
            # Do not pass integer IDs directly.
            z = F.one_hot(
                y,
                num_classes=NUM_PERSONAS,
            ).to(
                dtype=DTYPE
            )

            fitter.update(
                x,
                z,
            )

            if (
                start == 0
                or end == len(h_train)
                or end % 32768 == 0
            ):
                print(
                    f"  fitted "
                    f"{end:>7d}/{len(h_train):<7d}",
                    flush=True,
                )

    statistics_seconds = (
        time.time() - fit_start
    )

    print(
        "Statistics accumulated in:",
        f"{statistics_seconds:.2f}s"
    )

    # ---------------------------------------------------------
    # Materialize eraser.
    # ---------------------------------------------------------

    print()
    print(
        "Computing LEACE eraser..."
    )

    start = time.time()

    eraser = fitter.eraser

    eraser_seconds = (
        time.time() - start
    )

    print(
        "Eraser computed in:",
        f"{eraser_seconds:.2f}s"
    )

    P_t = eraser.P.detach().cpu()

    P = (
        P_t.numpy()
        .astype(
            np.float64,
            copy=False,
        )
    )

    proj_left = (
        eraser.proj_left
        .detach()
        .cpu()
        .numpy()
    )

    proj_right = (
        eraser.proj_right
        .detach()
        .cpu()
        .numpy()
    )

    bias = (
        eraser.bias
        .detach()
        .cpu()
        .numpy()
        if eraser.bias is not None
        else None
    )

    np.save(
        args.output_dir
        / "LEACE_projection.npy",
        P,
    )

    np.save(
        args.output_dir
        / "LEACE_proj_left.npy",
        proj_left,
    )

    np.save(
        args.output_dir
        / "LEACE_proj_right.npy",
        proj_right,
    )

    if bias is not None:
        np.save(
            args.output_dir
            / "LEACE_bias.npy",
            bias,
        )

    # ---------------------------------------------------------
    # Geometry audit.
    # ---------------------------------------------------------

    singular_values = np.linalg.svd(
        P,
        compute_uv=False,
    )

    np.save(
        args.output_dir
        / "LEACE_projection_singular_values.npy",
        singular_values,
    )

    eps = np.finfo(
        np.float64
    ).eps

    rank_tol_standard = (
        max(P.shape)
        * eps
        * singular_values[0]
    )

    rank_standard = int(
        np.sum(
            singular_values
            > rank_tol_standard
        )
    )

    rank_1e8 = int(
        np.sum(
            singular_values > 1e-8
        )
    )

    rank_1e6 = int(
        np.sum(
            singular_values > 1e-6
        )
    )

    I = np.eye(
        INPUT_DIM,
        dtype=np.float64,
    )

    perturbation = (
        I - P
    )

    perturbation_rank = int(
        np.linalg.matrix_rank(
            perturbation,
        )
    )

    idempotence_relative = float(
        np.linalg.norm(
            P @ P - P
        )
        /
        max(
            np.linalg.norm(P),
            1e-30,
        )
    )

    # ---------------------------------------------------------
    # Training cross-covariance erasure audit.
    #
    # fitter.sigma_xz_ is the centered, unnormalized
    # cross-covariance accumulated by Welford updates.
    # For affine LEACE, the transformed cross-covariance
    # is P @ Sigma_xz.
    # ---------------------------------------------------------

    sigma_xz_before = (
        fitter.sigma_xz_
        .detach()
        .cpu()
    )

    sigma_xz_after = (
        P_t
        @ sigma_xz_before
    )

    crosscov_before_norm = float(
        torch.linalg.norm(
            sigma_xz_before
        ).item()
    )

    crosscov_after_norm = float(
        torch.linalg.norm(
            sigma_xz_after
        ).item()
    )

    crosscov_relative = float(
        crosscov_after_norm
        /
        max(
            crosscov_before_norm,
            1e-30,
        )
    )

    print()
    print("=" * 90)
    print("LEACE GEOMETRY")
    print("=" * 90)

    print(
        "Projection shape:",
        P.shape
    )

    print(
        "Numerical rank "
        "(standard tolerance):",
        rank_standard
    )

    print(
        "Numerical rank (>1e-8):",
        rank_1e8
    )

    print(
        "Numerical rank (>1e-6):",
        rank_1e6
    )

    print(
        "rank(I-P):",
        perturbation_rank
    )

    print(
        "Relative idempotence error:",
        f"{idempotence_relative:.3e}"
    )

    print(
        "Training cross-cov norm before:",
        f"{crosscov_before_norm:.6e}"
    )

    print(
        "Training cross-cov norm after:",
        f"{crosscov_after_norm:.6e}"
    )

    print(
        "Relative cross-cov residual:",
        f"{crosscov_relative:.6e}"
    )

    # ---------------------------------------------------------
    # Transform full train / validation.
    # ---------------------------------------------------------

    print()
    print(
        "Transforming FULL TRAIN..."
    )

    train_leace = transform_to_memmap(
        eraser=eraser,
        source=h_train,
        destination=(
            args.output_dir
            / "LEACE_SVD1E3_FULL_train.npy"
        ),
    )

    print()
    print(
        "Transforming FULL VAL..."
    )

    val_leace = transform_to_memmap(
        eraser=eraser,
        source=h_val,
        destination=(
            args.output_dir
            / "LEACE_SVD1E3_FULL_val.npy"
        ),
    )

    if train_leace.shape != (
        117676,
        INPUT_DIM,
    ):
        raise RuntimeError(
            "Bad LEACE train shape."
        )

    if val_leace.shape != (
        14667,
        INPUT_DIM,
    ):
        raise RuntimeError(
            "Bad LEACE val shape."
        )

    if not np.isfinite(
        train_leace
    ).all():
        raise RuntimeError(
            "Non-finite LEACE train."
        )

    if not np.isfinite(
        val_leace
    ).all():
        raise RuntimeError(
            "Non-finite LEACE val."
        )

    # ---------------------------------------------------------
    # Exact E1 attacker caches.
    # ---------------------------------------------------------

    seed_manifests = {}

    for seed in [42, 43, 44]:

        print()
        print(
            f"Preparing locked attacker "
            f"cache seed{seed}..."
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
            / "LEACE_SVD1E3_train.npy",
            np.asarray(
                train_leace[train_idx],
                dtype=np.float32,
            ),
        )

        np.save(
            seed_dir
            / "LEACE_SVD1E3_val.npy",
            np.asarray(
                val_leace[val_idx],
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

        p_train = (
            persona_train[
                train_idx
            ]
        )

        p_val = (
            persona_val[
                val_idx
            ]
        )

        c_train = (
            content_train[
                train_idx
            ]
        )

        c_val = (
            content_val[
                val_idx
            ]
        )

        checks = {
            "persona_train":
                np.array_equal(
                    p_train,
                    np.load(
                        e1_dir
                        / "train_persona_labels.npy"
                    ),
                ),

            "persona_val":
                np.array_equal(
                    p_val,
                    np.load(
                        e1_dir
                        / "val_persona_labels.npy"
                    ),
                ),

            "content_train":
                np.array_equal(
                    c_train,
                    np.load(
                        e1_dir
                        / "train_content_labels.npy"
                    ),
                ),

            "content_val":
                np.array_equal(
                    c_val,
                    np.load(
                        e1_dir
                        / "val_content_labels.npy"
                    ),
                ),
        }

        if not all(
            checks.values()
        ):
            raise RuntimeError(
                f"Seed {seed} label "
                f"alignment failed: {checks}"
            )

        np.save(
            seed_dir
            / "train_persona_labels.npy",
            p_train,
        )

        np.save(
            seed_dir
            / "val_persona_labels.npy",
            p_val,
        )

        np.save(
            seed_dir
            / "train_content_labels.npy",
            c_train,
        )

        np.save(
            seed_dir
            / "val_content_labels.npy",
            c_val,
        )

        seed_manifest = {
            "seed":
                seed,

            "representation":
                REPRESENTATION,

            "stored_dimension":
                INPUT_DIM,

            "effective_rank_standard":
                rank_standard,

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
    # Save manifest.
    # ---------------------------------------------------------

    manifest = {
        **config,

        "fit_examples":
            117676,

        "stored_output_dimension":
            INPUT_DIM,

        "projection_rank_standard":
            rank_standard,

        "projection_rank_gt_1e8":
            rank_1e8,

        "projection_rank_gt_1e6":
            rank_1e6,

        "perturbation_rank":
            perturbation_rank,

        "rank_tolerance_standard":
            rank_tol_standard,

        "projection_idempotence_relative":
            idempotence_relative,

        "crosscov_before_norm":
            crosscov_before_norm,

        "crosscov_after_norm":
            crosscov_after_norm,

        "crosscov_relative_residual":
            crosscov_relative,

        "statistics_seconds":
            statistics_seconds,

        "eraser_seconds":
            eraser_seconds,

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
                "E2_08B",

            "baseline":
                "LEACE",

            "configuration":
                "LEACE_SVD1E3_FULLTRAIN_V001",

            "status":
                "SUCCESS",

            "results_verified":
                False,

            "package_version":
                package_version,

            "concept_encoding":
                "200-dimensional one-hot",

            "projection_rank_standard":
                rank_standard,

            "perturbation_rank":
                perturbation_rank,

            "crosscov_relative_residual":
                crosscov_relative,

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
    print("E2_08B LEACE SVD1E3 CACHE SUCCESS")
    print("=" * 90)

    print(
        "Stored dimension:",
        INPUT_DIM
    )

    print(
        "Numerical projection rank:",
        rank_standard
    )

    print(
        "rank(I-P):",
        perturbation_rank
    )

    print(
        "Cross-cov residual:",
        f"{crosscov_relative:.6e}"
    )

    gc.collect()


if __name__ == "__main__":
    main()
