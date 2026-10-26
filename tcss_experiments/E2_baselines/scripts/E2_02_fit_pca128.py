#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


N_COMPONENTS = 128

REPRESENTATION_NAME = "PCA128"

PCA_RANDOM_STATE = 0
PCA_SOLVER = "randomized"
PCA_ITERATED_POWER = 7
PCA_N_OVERSAMPLES = 20


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def save_memmap_transform(
    pca,
    source,
    destination,
    batch_size=8192,
):
    output = np.lib.format.open_memmap(
        destination,
        mode="w+",
        dtype=np.float32,
        shape=(
            len(source),
            N_COMPONENTS,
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

        transformed = pca.transform(
            np.asarray(
                source[start:end]
            )
        )

        output[start:end] = (
            transformed.astype(
                np.float32,
                copy=False,
            )
        )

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

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        args.output_dir / "status.json"
    )

    save_json(
        status_path,
        {
            "experiment": "E2",
            "subexperiment": "E2_02",
            "baseline": "PCA-128",
            "status": "RUNNING",
            "results_verified": False,
            "test_split_used": False,
        },
    )

    print("=" * 90)
    print("E2_02 — PCA-128 DIMENSION CONTROL")
    print("=" * 90)

    # --------------------------------------------------------
    # Canonical raw H.
    # --------------------------------------------------------

    train_h = np.load(
        args.full_cache_dir
        / "H_RAW_FULL_train.npy",
        mmap_mode="r",
    )

    val_h = np.load(
        args.full_cache_dir
        / "H_RAW_FULL_val.npy",
        mmap_mode="r",
    )

    if train_h.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Unexpected train shape: "
            f"{train_h.shape}"
        )

    if val_h.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Unexpected val shape: "
            f"{val_h.shape}"
        )

    print(
        "Full train H:",
        train_h.shape,
    )

    print(
        "Full val H:",
        val_h.shape,
    )

    # --------------------------------------------------------
    # Fit PCA on FULL TRAIN only.
    # --------------------------------------------------------

    pca = PCA(
        n_components=N_COMPONENTS,
        svd_solver=PCA_SOLVER,
        random_state=PCA_RANDOM_STATE,
        iterated_power=PCA_ITERATED_POWER,
        n_oversamples=PCA_N_OVERSAMPLES,
        whiten=False,
        copy=True,
    )

    print()
    print(
        "Fitting PCA on full training split..."
    )

    start = time.time()

    pca.fit(train_h)

    fit_seconds = (
        time.time() - start
    )

    print(
        f"PCA fit complete in "
        f"{fit_seconds:.2f}s"
    )

    # --------------------------------------------------------
    # Save PCA parameters explicitly.
    # --------------------------------------------------------

    np.save(
        args.output_dir
        / "pca_components.npy",
        pca.components_.astype(
            np.float32
        ),
    )

    np.save(
        args.output_dir
        / "pca_mean.npy",
        pca.mean_.astype(
            np.float32
        ),
    )

    np.save(
        args.output_dir
        / "pca_explained_variance.npy",
        pca.explained_variance_.astype(
            np.float32
        ),
    )

    np.save(
        args.output_dir
        / "pca_explained_variance_ratio.npy",
        pca.explained_variance_ratio_.astype(
            np.float32
        ),
    )

    cumulative_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    print(
        "Explained variance retained:",
        f"{cumulative_variance:.6f}",
        f"({100*cumulative_variance:.2f}%)",
    )

    # --------------------------------------------------------
    # Transform complete train and validation sets.
    # --------------------------------------------------------

    print()
    print(
        "Transforming FULL TRAIN..."
    )

    train_pca_path = (
        args.output_dir
        / "PCA128_FULL_train.npy"
    )

    train_pca = save_memmap_transform(
        pca=pca,
        source=train_h,
        destination=train_pca_path,
    )

    print()
    print(
        "Transforming FULL VAL..."
    )

    val_pca_path = (
        args.output_dir
        / "PCA128_FULL_val.npy"
    )

    val_pca = save_memmap_transform(
        pca=pca,
        source=val_h,
        destination=val_pca_path,
    )

    if train_pca.shape != (
        117676,
        128,
    ):
        raise RuntimeError(
            f"Bad PCA train shape: "
            f"{train_pca.shape}"
        )

    if val_pca.shape != (
        14667,
        128,
    ):
        raise RuntimeError(
            f"Bad PCA val shape: "
            f"{val_pca.shape}"
        )

    if not np.isfinite(
        train_pca
    ).all():
        raise RuntimeError(
            "Non-finite PCA train values."
        )

    if not np.isfinite(
        val_pca
    ).all():
        raise RuntimeError(
            "Non-finite PCA val values."
        )

    # --------------------------------------------------------
    # Full labels.
    # --------------------------------------------------------

    full_persona_train = np.load(
        args.full_cache_dir
        / "train_persona_labels.npy"
    )

    full_persona_val = np.load(
        args.full_cache_dir
        / "val_persona_labels.npy"
    )

    full_content_train = np.load(
        args.full_cache_dir
        / "train_content_labels.npy"
    )

    full_content_val = np.load(
        args.full_cache_dir
        / "val_content_labels.npy"
    )

    seed_manifests = {}

    # --------------------------------------------------------
    # Create exact E1-compatible attacker samples.
    # --------------------------------------------------------

    for seed in [42, 43, 44]:

        print()
        print(
            "=" * 70
        )

        print(
            f"Preparing seed {seed} "
            f"attacker cache"
        )

        print(
            "=" * 70
        )

        e1 = (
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
            e1 / "train_indices.npy"
        )

        val_idx = np.load(
            e1 / "val_indices.npy"
        )

        if len(train_idx) != 30000:
            raise RuntimeError(
                f"Seed {seed}: "
                f"bad train sample count"
            )

        if len(val_idx) != 10000:
            raise RuntimeError(
                f"Seed {seed}: "
                f"bad val sample count"
            )

        # Exact locked representation samples.
        pca_train_sample = np.asarray(
            train_pca[train_idx],
            dtype=np.float32,
        )

        pca_val_sample = np.asarray(
            val_pca[val_idx],
            dtype=np.float32,
        )

        np.save(
            seed_dir
            / "PCA128_train.npy",
            pca_train_sample,
        )

        np.save(
            seed_dir
            / "PCA128_val.npy",
            pca_val_sample,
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

        # Exact same E1 labels.
        persona_train = (
            full_persona_train[
                train_idx
            ]
        )

        persona_val = (
            full_persona_val[
                val_idx
            ]
        )

        content_train = (
            full_content_train[
                train_idx
            ]
        )

        content_val = (
            full_content_val[
                val_idx
            ]
        )

        if not np.array_equal(
            persona_train,
            np.load(
                e1
                / "train_persona_labels.npy"
            ),
        ):
            raise RuntimeError(
                f"Seed {seed}: "
                f"persona train alignment failed"
            )

        if not np.array_equal(
            persona_val,
            np.load(
                e1
                / "val_persona_labels.npy"
            ),
        ):
            raise RuntimeError(
                f"Seed {seed}: "
                f"persona val alignment failed"
            )

        if not np.array_equal(
            content_train,
            np.load(
                e1
                / "train_content_labels.npy"
            ),
        ):
            raise RuntimeError(
                f"Seed {seed}: "
                f"content train alignment failed"
            )

        if not np.array_equal(
            content_val,
            np.load(
                e1
                / "val_content_labels.npy"
            ),
        ):
            raise RuntimeError(
                f"Seed {seed}: "
                f"content val alignment failed"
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
                REPRESENTATION_NAME,

            "train_shape":
                list(
                    pca_train_sample.shape
                ),

            "val_shape":
                list(
                    pca_val_sample.shape
                ),

            "train_samples":
                len(train_idx),

            "val_samples":
                len(val_idx),

            "persona_label_alignment":
                True,

            "content_label_alignment":
                True,

            "sampling_identical_to_E1":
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

        print(
            "Train:",
            pca_train_sample.shape
        )

        print(
            "Val:",
            pca_val_sample.shape
        )

        print(
            "Label alignment: PASS"
        )

    # --------------------------------------------------------
    # Overall manifest.
    # --------------------------------------------------------

    manifest = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_02",

        "baseline":
            "PCA-128",

        "source_representation":
            "H_RAW",

        "source_dimension":
            768,

        "output_dimension":
            128,

        "fit_split":
            "full training only",

        "fit_examples":
            117676,

        "validation_used_for_fit":
            False,

        "labels_used_for_fit":
            False,

        "whiten":
            False,

        "svd_solver":
            PCA_SOLVER,

        "random_state":
            PCA_RANDOM_STATE,

        "iterated_power":
            PCA_ITERATED_POWER,

        "n_oversamples":
            PCA_N_OVERSAMPLES,

        "fit_seconds":
            float(fit_seconds),

        "explained_variance_ratio_sum":
            cumulative_variance,

        "full_train_shape":
            list(train_pca.shape),

        "full_val_shape":
            list(val_pca.shape),

        "seed_attacker_caches":
            seed_manifests,

        "test_split_used":
            False,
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
                "E2_02",

            "baseline":
                "PCA-128",

            "status":
                "SUCCESS",

            "results_verified":
                False,

            "pca_fit_complete":
                True,

            "full_train_fit":
                True,

            "e1_sampling_alignment":
                True,

            "explained_variance_ratio_sum":
                cumulative_variance,

            "test_split_used":
                False,
        },
    )

    print()
    print("=" * 90)
    print("E2_02 PCA-128 CACHE SUCCESS")
    print("=" * 90)

    print(
        "Explained variance retained:",
        f"{100*cumulative_variance:.4f}%"
    )

    print(
        "Full train:",
        train_pca.shape
    )

    print(
        "Full val:",
        val_pca.shape
    )


if __name__ == "__main__":
    main()
