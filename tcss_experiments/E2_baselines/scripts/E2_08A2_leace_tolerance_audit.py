#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from concept_erasure import LeaceFitter


INPUT_DIM = 768
NUM_PERSONAS = 200
BATCH_SIZE = 4096

TOLERANCES = [
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
]


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2) + "\n",
        encoding="utf-8",
    )


def fit_one(
    h_train,
    persona_train,
    svd_tol,
):

    fitter = LeaceFitter(
        x_dim=INPUT_DIM,
        z_dim=NUM_PERSONAS,
        method="leace",
        affine=True,
        constrain_cov_trace=True,
        shrinkage=True,
        svd_tol=svd_tol,
        device="cpu",
        dtype=torch.float64,
    )

    start_time = time.time()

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

            z = F.one_hot(
                y,
                num_classes=NUM_PERSONAS,
            ).to(torch.float64)

            fitter.update(
                x,
                z,
            )

    eraser = fitter.eraser

    P_t = (
        eraser.P
        .detach()
        .cpu()
    )

    P = (
        P_t.numpy()
        .astype(np.float64)
    )

    I = np.eye(
        INPUT_DIM,
        dtype=np.float64,
    )

    sigma_xz = (
        fitter.sigma_xz_
        .detach()
        .cpu()
    )

    sigma_after = (
        P_t @ sigma_xz
    )

    before_norm = float(
        torch.linalg.norm(
            sigma_xz
        ).item()
    )

    after_norm = float(
        torch.linalg.norm(
            sigma_after
        ).item()
    )

    residual = (
        after_norm
        / max(before_norm, 1e-30)
    )

    singular_values = np.linalg.svd(
        P,
        compute_uv=False,
    )

    eps = np.finfo(
        np.float64
    ).eps

    rank_tol = (
        max(P.shape)
        * eps
        * singular_values[0]
    )

    projection_rank = int(
        np.sum(
            singular_values
            > rank_tol
        )
    )

    perturbation_rank = int(
        np.linalg.matrix_rank(
            I - P
        )
    )

    idempotence_error = float(
        np.linalg.norm(
            P @ P - P
        )
        /
        max(
            np.linalg.norm(P),
            1e-30,
        )
    )

    return {
        "svd_tol":
            svd_tol,

        "projection_rank":
            projection_rank,

        "perturbation_rank":
            perturbation_rank,

        "crosscov_before_norm":
            before_norm,

        "crosscov_after_norm":
            after_norm,

        "crosscov_relative_residual":
            residual,

        "crosscov_removed_fraction":
            1.0 - residual,

        "projection_idempotence_relative":
            idempotence_error,

        "fit_seconds":
            time.time()
            - start_time,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full-cache-dir",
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

    save_json(
        status_path,
        {
            "experiment": "E2",
            "subexperiment": "E2_08A2",
            "status": "RUNNING",
            "results_verified": False,
            "validation_used": False,
            "test_split_used": False,
        }
    )

    h_train = np.load(
        args.full_cache_dir
        / "H_RAW_FULL_train.npy",
        mmap_mode="r",
    )

    persona_train = np.load(
        args.full_cache_dir
        / "train_persona_labels.npy",
    )

    assert h_train.shape == (
        117676,
        768,
    )

    assert np.array_equal(
        np.unique(persona_train),
        np.arange(200),
    )

    rows = []

    for tol in TOLERANCES:

        print()
        print("=" * 80)

        print(
            "LEACE svd_tol =",
            tol,
        )

        print("=" * 80)

        result = fit_one(
            h_train=h_train,
            persona_train=persona_train,
            svd_tol=tol,
        )

        rows.append(result)

        print(
            "rank(I-P):",
            result[
                "perturbation_rank"
            ]
        )

        print(
            "projection rank:",
            result[
                "projection_rank"
            ]
        )

        print(
            "crosscov residual:",
            f"{result['crosscov_relative_residual']:.8e}"
        )

        pd.DataFrame(
            rows
        ).to_csv(
            args.run_dir
            / "leace_tolerance_audit.csv",
            index=False,
        )

    df = pd.DataFrame(rows)

    # Selection rule:
    # smallest erasure / largest tolerance
    # achieving <= 1e-3 training residual.
    candidates = df[
        df[
            "crosscov_relative_residual"
        ] <= 1e-3
    ]

    if len(candidates) > 0:

        selected = (
            candidates
            .sort_values(
                "svd_tol",
                ascending=False,
            )
            .iloc[0]
        )

        selected_tol = float(
            selected["svd_tol"]
        )

        selection_reason = (
            "largest_tolerance_with_"
            "training_crosscov_residual_"
            "le_1e-3"
        )

    else:

        selected_row = (
            df.sort_values(
                "crosscov_relative_residual"
            )
            .iloc[0]
        )

        selected_tol = float(
            selected_row[
                "svd_tol"
            ]
        )

        selection_reason = (
            "lowest_training_crosscov_"
            "residual_in_fixed_audit_grid"
        )

    result = {
        "experiment":
            "E2",

        "subexperiment":
            "E2_08A2",

        "status":
            "SUCCESS",

        "selection_basis":
            "training geometry only",

        "selected_svd_tol":
            selected_tol,

        "selection_reason":
            selection_reason,

        "target_crosscov_residual":
            1e-3,

        "validation_used":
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
            **result,
            "results_verified":
                False,
        }
    )

    print()
    print("=" * 80)
    print("LEACE TOLERANCE AUDIT COMPLETE")
    print("=" * 80)

    print(
        df.to_string(
            index=False
        )
    )

    print()
    print(
        "Selected tolerance:",
        selected_tol,
    )


if __name__ == "__main__":
    main()
