#!/usr/bin/env python3

from pathlib import Path
import argparse
import importlib.util
import json
import sys

import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = (
    ROOT / "tai_experiments"
    / "E1_external_leakage"
)

ORIGINAL_BUILDER = (
    E1 / "scripts"
    / "E1_00_build_representation_cache.py"
)


def load_builder():

    if not ORIGINAL_BUILDER.exists():
        raise FileNotFoundError(
            ORIGINAL_BUILDER
        )

    spec = importlib.util.spec_from_file_location(
        "e1_original_cache_builder",
        ORIGINAL_BUILDER,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load original E1 cache builder."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    return module


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--model-seed",
        type=int,
        required=True,
        choices=[43, 44],
    )

    p.add_argument(
        "--reference-cache",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
    )

    return p.parse_args()


def main():

    args = parse_args()

    ref = args.reference_cache

    train_ref = np.load(
        ref / "train_indices.npy"
    )

    val_ref = np.load(
        ref / "val_indices.npy"
    )

    if train_ref.shape != (30000,):
        raise RuntimeError(
            f"Unexpected reference train shape: "
            f"{train_ref.shape}"
        )

    if val_ref.shape != (10000,):
        raise RuntimeError(
            f"Unexpected reference val shape: "
            f"{val_ref.shape}"
        )

    if len(
        np.unique(train_ref)
    ) != 30000:
        raise RuntimeError(
            "Reference train indices are not unique."
        )

    if len(
        np.unique(val_ref)
    ) != 10000:
        raise RuntimeError(
            "Reference validation indices are not unique."
        )


    builder = load_builder()


    if not hasattr(
        builder,
        "stage1"
    ):
        raise RuntimeError(
            "Original builder has no `stage1` module."
        )

    if not hasattr(
        builder.stage1,
        "sample_indices"
    ):
        raise RuntimeError(
            "Original builder stage1 has no sample_indices."
        )

    if not hasattr(
        builder,
        "main"
    ):
        raise RuntimeError(
            "Original builder has no main()."
        )


    original_sampler = (
        builder.stage1.sample_indices
    )

    intercepted_calls = []


    def fixed_sample_indices(
        *call_args,
        **call_kwargs,
    ):

        # Expected production signature:
        # sample_indices(n, sample_size, seed)
        #
        # Handle both positional and keyword forms.
        n = call_kwargs.get(
            "n",
            None,
        )

        sample_size = call_kwargs.get(
            "sample_size",
            None,
        )

        if n is None and len(
            call_args
        ) >= 1:
            n = call_args[0]

        if (
            sample_size is None
            and len(call_args) >= 2
        ):
            sample_size = call_args[1]


        if sample_size == 30000:

            chosen = train_ref.copy()
            split = "train"

        elif sample_size == 10000:

            chosen = val_ref.copy()
            split = "val"

        else:

            # Conservative fallback for any unrelated call.
            return original_sampler(
                *call_args,
                **call_kwargs,
            )


        if n is not None:

            n = int(n)

            if int(
                chosen.max()
            ) >= n:
                raise RuntimeError(
                    f"Fixed {split} index exceeds "
                    f"dataset length {n}."
                )


        intercepted_calls.append(
            {
                "split":
                    split,

                "sample_size":
                    int(
                        sample_size
                    ),

                "dataset_length":
                    (
                        int(n)
                        if n is not None
                        else None
                    ),
            }
        )

        return chosen


    builder.stage1.sample_indices = (
        fixed_sample_indices
    )


    args.run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # Preserve exact original E1 builder CLI.
    old_argv = sys.argv[:]

    try:

        sys.argv = [
            str(
                ORIGINAL_BUILDER
            ),

            "--seed",
            str(
                args.model_seed
            ),

            "--run-dir",
            str(
                args.run_dir
            ),

            "--cache-dir",
            str(
                args.cache_dir
            ),
        ]

        builder.main()

    finally:

        sys.argv = old_argv

        builder.stage1.sample_indices = (
            original_sampler
        )


    # ========================================================
    # Hard post-build fixed-index audit
    # ========================================================

    train_out = np.load(
        args.cache_dir
        / "train_indices.npy"
    )

    val_out = np.load(
        args.cache_dir
        / "val_indices.npy"
    )

    train_equal = np.array_equal(
        train_out,
        train_ref,
    )

    val_equal = np.array_equal(
        val_out,
        val_ref,
    )

    if not train_equal:
        raise RuntimeError(
            "Generated train indices do not exactly "
            "match seed42 reference."
        )

    if not val_equal:
        raise RuntimeError(
            "Generated validation indices do not exactly "
            "match seed42 reference."
        )


    required_arrays = [
        "ZC_FINAL_ADVV2_train.npy",
        "ZC_FINAL_ADVV2_val.npy",
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
    ]

    for filename in required_arrays:

        p = (
            args.cache_dir
            / filename
        )

        if not p.exists():
            raise FileNotFoundError(
                p
            )


    ztrain = np.load(
        args.cache_dir
        / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    zval = np.load(
        args.cache_dir
        / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )

    if ztrain.shape != (
        30000,
        128,
    ):
        raise RuntimeError(
            f"Unexpected zc train shape: "
            f"{ztrain.shape}"
        )

    if zval.shape != (
        10000,
        128,
    ):
        raise RuntimeError(
            f"Unexpected zc val shape: "
            f"{zval.shape}"
        )


    train_norm = np.linalg.norm(
        np.asarray(
            ztrain[
                :min(
                    5000,
                    len(ztrain)
                )
            ],
            dtype=np.float64,
        ),
        axis=1,
    )

    val_norm = np.linalg.norm(
        np.asarray(
            zval,
            dtype=np.float64,
        ),
        axis=1,
    )


    max_norm_error = max(
        float(
            np.max(
                np.abs(
                    train_norm - 1.0
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    val_norm - 1.0
                )
            )
        ),
    )


    # Original builder's status should explicitly say no test.
    original_status_path = (
        args.run_dir
        / "status.json"
    )

    original_status = None

    if original_status_path.exists():

        original_status = json.loads(
            original_status_path.read_text()
        )

        verification = (
            original_status.get(
                "verification",
                {}
            )
        )

        if verification.get(
            "test_split_used",
            False,
        ):
            raise RuntimeError(
                "Original builder reports test split use."
            )


    wrapper_status = {
        "experiment":
            "E8",

        "subexperiment":
            "E8_05",

        "configuration":
            "FIXED_SEED42_PROBE_CACHE_V001",

        "model_seed":
            args.model_seed,

        "reference_probe_seed":
            42,

        "reference_cache":
            str(ref),

        "cache_dir":
            str(
                args.cache_dir
            ),

        "intercepted_sample_calls":
            intercepted_calls,

        "train_indices_exact_reference":
            train_equal,

        "val_indices_exact_reference":
            val_equal,

        "zc_train_shape":
            list(
                ztrain.shape
            ),

        "zc_val_shape":
            list(
                zval.shape
            ),

        "maximum_sampled_normalization_error":
            max_norm_error,

        "model_retrained":
            False,

        "test_split_used":
            False,

        "status":
            "DONE",
    }


    (
        args.run_dir
        / "E8_05_fixed_cache_status.json"
    ).write_text(
        json.dumps(
            wrapper_status,
            indent=2,
        )
        + "\n"
    )


    print()
    print("=" * 94)
    print(
        f"E8_05 FIXED CACHE — MODEL SEED "
        f"{args.model_seed}"
    )
    print("=" * 94)
    print("REFERENCE PROBE SEED        : 42")
    print("TRAIN INDICES EXACT MATCH   :", train_equal)
    print("VAL INDICES EXACT MATCH     :", val_equal)
    print("ZC TRAIN SHAPE              :", ztrain.shape)
    print("ZC VAL SHAPE                :", zval.shape)
    print(
        "MAX NORMALIZATION ERROR     :",
        f"{max_norm_error:.8e}"
    )
    print(
        "INTERCEPTED SAMPLE CALLS    :",
        len(
            intercepted_calls
        )
    )
    print("MODEL RETRAINED             : FALSE")
    print("TEST USED                   : FALSE")
    print("STATUS                      : DONE")
    print("=" * 94)


if __name__ == "__main__":
    main()
