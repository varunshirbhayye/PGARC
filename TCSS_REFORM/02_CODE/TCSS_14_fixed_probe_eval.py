#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time

import numpy as np


# ============================================================
# Paths
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TASK14_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CONTROLS"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

E9_RUNNER = (
    E9
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

E9_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_18_EXTERNAL_FIXED_PROBE_LOCK_V001.json"
)

# Exact canonical fixed-probe population used by E9.
REF_CACHE = (
    ROOT
    / "tai_experiments"
    / "E8_efficiency_reproducibility"
    / "cache"
    / "E8_05_FIXED_S42"
    / "seed43"
)

OUT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_FIXED_PROBE"
)

CACHE_BASE = (
    OUT_ROOT
    / "cache"
)

RUN_BASE = (
    OUT_ROOT
    / "runs"
)

STATUS_BASE = (
    OUT_ROOT
    / "status"
)

MANIFEST_BASE = (
    ROOT
    / "TCSS_REFORM"
    / "05_MANIFESTS"
    / "TCSS_14_FIXED_PROBE"
)


# ============================================================
# Protocol constants
# ============================================================

CONTROLS = [
    "RANDOM_BOTTLENECK",
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
    "FULL_REPLICA",
]

ARCH_MAP = {
    "DISTILBERT_ENCODER_ONLY":
        "DistilBERT",

    "GPT2_DECODER_ONLY":
        "GPT2",

    "BART_ENCODER_SIDE":
        "BART",
}

ARCHES = list(
    ARCH_MAP.keys()
)

SEEDS = [
    42,
    43,
    44,
]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

ATTACKER_SEED = 42

EXPECTED_TRAIN_N = 30000
EXPECTED_VAL_N = 10000
REP_DIM = 128

EXPECTED_TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

EXPECTED_VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


# ============================================================
# Helpers
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def import_e9_runner():

    if not E9_RUNNER.exists():

        raise FileNotFoundError(
            E9_RUNNER
        )

    spec = (
        importlib.util.spec_from_file_location(
            "e9_fixed_probe_runner",
            E9_RUNNER,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not import E9 runner."
        )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


def verify_reference_population():

    required = {
        "train_indices.npy":
            (EXPECTED_TRAIN_N,),

        "val_indices.npy":
            (EXPECTED_VAL_N,),

        "train_persona_labels.npy":
            (EXPECTED_TRAIN_N,),

        "val_persona_labels.npy":
            (EXPECTED_VAL_N,),

        "train_content_labels.npy":
            (EXPECTED_TRAIN_N,),

        "val_content_labels.npy":
            (EXPECTED_VAL_N,),
    }

    for name, shape in required.items():

        p = REF_CACHE / name

        if not p.exists():
            raise FileNotFoundError(
                p
            )

        x = np.load(
            p,
            mmap_mode="r",
        )

        if tuple(x.shape) != shape:

            raise RuntimeError(
                f"{p}: "
                f"{x.shape} != {shape}"
            )

    train_sha = sha256_file(
        REF_CACHE
        / "train_indices.npy"
    )

    val_sha = sha256_file(
        REF_CACHE
        / "val_indices.npy"
    )

    if (
        train_sha
        != EXPECTED_TRAIN_INDEX_SHA
    ):
        raise RuntimeError(
            "Canonical train-index "
            "SHA256 mismatch."
        )

    if (
        val_sha
        != EXPECTED_VAL_INDEX_SHA
    ):
        raise RuntimeError(
            "Canonical val-index "
            "SHA256 mismatch."
        )

    return {
        "train_indices_sha256":
            train_sha,

        "val_indices_sha256":
            val_sha,
    }


def required_source_files(
    source,
):

    return [
        source / "DONE.json",
        source / "zc_train.npy",
        source / "zc_val.npy",
        source / "yp_train.npy",
        source / "yp_val.npy",
        source / "yc_train.npy",
        source / "yc_val.npy",
    ]


# ============================================================
# Build exact fixed probe cache
# ============================================================

def build_fixed_cache(
    control,
    condition,
    seed,
):

    friendly_arch = (
        ARCH_MAP[
            condition
        ]
    )

    source = (
        TASK14_ROOT
        / friendly_arch
        / f"S{seed}"
        / control
    )

    for p in required_source_files(
        source
    ):
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    done = json.loads(
        (
            source
            / "DONE.json"
        ).read_text()
    )

    if (
        done.get("status")
        != "PASS"
    ):
        raise RuntimeError(
            f"Source run not PASS: "
            f"{source}"
        )

    destination = (
        CACHE_BASE
        / control
        / condition
        / f"S{seed}"
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Canonical indices / labels
    # --------------------------------------------------------

    train_idx = np.load(
        REF_CACHE
        / "train_indices.npy",
        mmap_mode="r",
    )

    val_idx = np.load(
        REF_CACHE
        / "val_indices.npy",
        mmap_mode="r",
    )

    ref_yp_train = np.load(
        REF_CACHE
        / "train_persona_labels.npy",
        mmap_mode="r",
    )

    ref_yp_val = np.load(
        REF_CACHE
        / "val_persona_labels.npy",
        mmap_mode="r",
    )

    ref_yc_train = np.load(
        REF_CACHE
        / "train_content_labels.npy",
        mmap_mode="r",
    )

    ref_yc_val = np.load(
        REF_CACHE
        / "val_content_labels.npy",
        mmap_mode="r",
    )

    # --------------------------------------------------------
    # Task-14 complete arrays
    # --------------------------------------------------------

    zc_train = np.load(
        source
        / "zc_train.npy",
        mmap_mode="r",
    )

    zc_val = np.load(
        source
        / "zc_val.npy",
        mmap_mode="r",
    )

    yp_train = np.load(
        source
        / "yp_train.npy",
        mmap_mode="r",
    )

    yp_val = np.load(
        source
        / "yp_val.npy",
        mmap_mode="r",
    )

    yc_train = np.load(
        source
        / "yc_train.npy",
        mmap_mode="r",
    )

    yc_val = np.load(
        source
        / "yc_val.npy",
        mmap_mode="r",
    )

    if (
        zc_train.ndim != 2
        or zc_train.shape[1] != REP_DIM
    ):
        raise RuntimeError(
            f"Bad train ZC shape: "
            f"{zc_train.shape}"
        )

    if (
        zc_val.ndim != 2
        or zc_val.shape[1] != REP_DIM
    ):
        raise RuntimeError(
            f"Bad val ZC shape: "
            f"{zc_val.shape}"
        )

    if len(yp_train) != len(zc_train):
        raise RuntimeError(
            "yp_train length mismatch"
        )

    if len(yc_train) != len(zc_train):
        raise RuntimeError(
            "yc_train length mismatch"
        )

    if len(yp_val) != len(zc_val):
        raise RuntimeError(
            "yp_val length mismatch"
        )

    if len(yc_val) != len(zc_val):
        raise RuntimeError(
            "yc_val length mismatch"
        )

    if (
        int(np.max(train_idx))
        >= len(zc_train)
    ):
        raise RuntimeError(
            "Train index outside "
            "Task-14 population."
        )

    if (
        int(np.max(val_idx))
        >= len(zc_val)
    ):
        raise RuntimeError(
            "Val index outside "
            "Task-14 population."
        )

    # --------------------------------------------------------
    # Critical alignment audit
    #
    # Task-14 labels at the canonical indices MUST equal
    # the already-locked E9 fixed-probe labels.
    # --------------------------------------------------------

    checks = {
        "train_persona":
            np.array_equal(
                np.asarray(
                    yp_train[
                        np.asarray(
                            train_idx
                        )
                    ]
                ),
                np.asarray(
                    ref_yp_train
                ),
            ),

        "val_persona":
            np.array_equal(
                np.asarray(
                    yp_val[
                        np.asarray(
                            val_idx
                        )
                    ]
                ),
                np.asarray(
                    ref_yp_val
                ),
            ),

        "train_content":
            np.array_equal(
                np.asarray(
                    yc_train[
                        np.asarray(
                            train_idx
                        )
                    ]
                ),
                np.asarray(
                    ref_yc_train
                ),
            ),

        "val_content":
            np.array_equal(
                np.asarray(
                    yc_val[
                        np.asarray(
                            val_idx
                        )
                    ]
                ),
                np.asarray(
                    ref_yc_val
                ),
            ),
    }

    if not all(
        checks.values()
    ):
        raise RuntimeError(
            "FIXED-PROBE LABEL ALIGNMENT "
            f"FAILED: {checks}"
        )

    # --------------------------------------------------------
    # Save representation subset
    # --------------------------------------------------------

    zc_train_fixed = (
        np.asarray(
            zc_train[
                np.asarray(
                    train_idx
                )
            ],
            dtype=np.float32,
        )
    )

    zc_val_fixed = (
        np.asarray(
            zc_val[
                np.asarray(
                    val_idx
                )
            ],
            dtype=np.float32,
        )
    )

    if (
        zc_train_fixed.shape
        != (
            EXPECTED_TRAIN_N,
            REP_DIM,
        )
    ):
        raise RuntimeError(
            zc_train_fixed.shape
        )

    if (
        zc_val_fixed.shape
        != (
            EXPECTED_VAL_N,
            REP_DIM,
        )
    ):
        raise RuntimeError(
            zc_val_fixed.shape
        )

    # The existing E9 wrapper expects this exact representation
    # filename. The semantic control identity is retained in the
    # surrounding Task-14 cache/run directory and manifest.
    np.save(
        destination
        / "ZC_FINAL_ADVV2_train.npy",
        zc_train_fixed,
    )

    np.save(
        destination
        / "ZC_FINAL_ADVV2_val.npy",
        zc_val_fixed,
    )

    # --------------------------------------------------------
    # Copy canonical indices + canonical labels exactly.
    # --------------------------------------------------------

    canonical_files = [
        "train_indices.npy",
        "val_indices.npy",
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
    ]

    for name in canonical_files:

        shutil.copy2(
            REF_CACHE / name,
            destination / name,
        )

    # --------------------------------------------------------
    # Cache manifest
    # --------------------------------------------------------

    manifest = {
        "experiment":
            "TCSS_14_MECHANISM_CONTROLS",

        "evaluation":
            "FIXED_EXTERNAL_PROBE",

        "control":
            control,

        "architecture":
            condition,

        "model_seed":
            seed,

        "source_task14_directory":
            str(source),

        "source_zc_train":
            str(
                source
                / "zc_train.npy"
            ),

        "source_zc_val":
            str(
                source
                / "zc_val.npy"
            ),

        "fixed_cache_directory":
            str(destination),

        "representation_adapter_name":
            "ZC_FINAL_ADVV2",

        "representation_adapter_note":
            (
                "Filename adapter only so the "
                "unchanged E9_20/E1 fixed attacker "
                "implementation can be reused. "
                f"Actual Task-14 condition={control}."
            ),

        "full_train_population":
            len(zc_train),

        "full_val_population":
            len(zc_val),

        "fixed_train_population":
            EXPECTED_TRAIN_N,

        "fixed_val_population":
            EXPECTED_VAL_N,

        "representation_dim":
            REP_DIM,

        "label_alignment":
            checks,

        "train_indices_sha256":
            sha256_file(
                destination
                / "train_indices.npy"
            ),

        "val_indices_sha256":
            sha256_file(
                destination
                / "val_indices.npy"
            ),

        "attacker_seed":
            ATTACKER_SEED,

        "legacy_test_used":
            False,

        "attacker_hyperparameter_retuning":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,
    }

    (
        destination
        / "TCSS_14_cache_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    return destination


# ============================================================
# Run unchanged E9 fixed-probe evaluator
# ============================================================

def run_control(
    e9_runner,
    original_attacker_map,
    control,
    conditions,
    seed,
    attackers,
):

    # Build every requested fixed cache first.
    for condition in conditions:

        cache = build_fixed_cache(
            control,
            condition,
            seed,
        )

        print(
            "CACHE_PASS | "
            f"{control:20s} | "
            f"{condition:30s} | "
            f"S{seed} | "
            f"{cache}",
            flush=True,
        )

    # --------------------------------------------------------
    # Patch ONLY population/run roots and requested dimensions.
    #
    # The actual attacker algorithms, hyperparameters, E1
    # reference commands, E9 wrapper, fixed-index verification,
    # and attacker RNG remain those of E9_20 V002.
    # --------------------------------------------------------

    e9_runner.CACHE_ROOT = (
        CACHE_BASE
        / control
    )

    # Seed-specific process root prevents parallel processes
    # from racing on E9 summary/status files.
    e9_runner.RUN_ROOT = (
        RUN_BASE
        / control
        / f"PROCESS_S{seed}"
    )

    e9_runner.CONDITIONS = list(
        conditions
    )

    e9_runner.MODEL_SEEDS = [
        seed
    ]

    e9_runner.ATTACKERS = {
        name:
            original_attacker_map[
                name
            ]
        for name in attackers
    }

    e9_runner.ATTACKER_SEED = (
        ATTACKER_SEED
    )

    print()
    print(
        "=" * 110,
        flush=True,
    )

    print(
        "RUN FIXED PROBES | "
        f"CONTROL={control} | "
        f"SEED={seed} | "
        f"ARCHES={conditions} | "
        f"ATTACKERS={attackers}",
        flush=True,
    )

    print(
        "=" * 110,
        flush=True,
    )

    try:

        e9_runner.main()

    except SystemExit as exc:

        if exc.code not in (
            None,
            0,
        ):
            raise

    # --------------------------------------------------------
    # Verify every expected metrics.csv exists and passes the
    # original E9 validation.
    # --------------------------------------------------------

    verified = []

    for condition in conditions:

        for attacker in attackers:

            metrics = (
                e9_runner.RUN_ROOT
                / condition
                / f"S{seed}"
                / attacker
                / "metrics.csv"
            )

            e9_runner.validate_metrics(
                metrics
            )

            verified.append(
                str(metrics)
            )

    status = {
        "status":
            "PASS",

        "control":
            control,

        "seed":
            seed,

        "architectures":
            list(conditions),

        "attackers":
            list(attackers),

        "verified_metric_files":
            verified,

        "verified_count":
            len(verified),

        "legacy_test_used":
            False,

        "attacker_seed":
            ATTACKER_SEED,
    }

    status_path = (
        STATUS_BASE
        / control
        / f"S{seed}.json"
    )

    status_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path.write_text(
        json.dumps(
            status,
            indent=2,
        )
    )

    print(
        f"CONTROL_PASS | "
        f"{control} | "
        f"S{seed} | "
        f"evaluations={len(verified)}",
        flush=True,
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=SEEDS,
    )

    parser.add_argument(
        "--controls",
        nargs="+",
        default=CONTROLS,
        choices=CONTROLS,
    )

    parser.add_argument(
        "--arches",
        nargs="+",
        default=ARCHES,
        choices=ARCHES,
    )

    parser.add_argument(
        "--attackers",
        nargs="+",
        default=ATTACKERS,
        choices=ATTACKERS,
    )

    args = parser.parse_args()

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    CACHE_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUN_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATUS_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_BASE.mkdir(
        parents=True,
        exist_ok=True,
    )

    reference_info = (
        verify_reference_population()
    )

    e9_runner = (
        import_e9_runner()
    )

    original_attacker_map = dict(
        e9_runner.ATTACKERS
    )

    missing_attackers = [
        a
        for a in args.attackers
        if a not in original_attacker_map
    ]

    if missing_attackers:

        raise RuntimeError(
            "Requested attacker(s) "
            "not present in E9 runner: "
            f"{missing_attackers}"
        )

    global_manifest = {
        "experiment":
            "TCSS_14_FIXED_PROBE",

        "seed":
            args.seed,

        "controls":
            args.controls,

        "architectures":
            args.arches,

        "attackers":
            args.attackers,

        "attacker_seed":
            ATTACKER_SEED,

        "reference_cache":
            str(REF_CACHE),

        "e9_runner":
            str(E9_RUNNER),

        "e9_runner_sha256":
            sha256_file(
                E9_RUNNER
            ),

        "e9_protocol_lock":
            str(E9_LOCK),

        "e9_protocol_lock_sha256":
            sha256_file(
                E9_LOCK
            ),

        "fixed_population":
            reference_info,

        "train_samples":
            EXPECTED_TRAIN_N,

        "val_samples":
            EXPECTED_VAL_N,

        "legacy_test_used":
            False,

        "attacker_hyperparameter_retuning":
            False,

        "note":
            (
                "Task-14 representations are "
                "subsampled with the exact E9 "
                "fixed-probe indices and evaluated "
                "through the unchanged E9_20 V002 "
                "attacker runner."
            ),
    }

    (
        MANIFEST_BASE
        / f"S{args.seed}_request_manifest.json"
    ).write_text(
        json.dumps(
            global_manifest,
            indent=2,
        )
    )

    start = time.time()

    for control in args.controls:

        run_control(
            e9_runner,
            original_attacker_map,
            control,
            args.arches,
            args.seed,
            args.attackers,
        )

    elapsed = (
        time.time()
        - start
    )

    # Only write the canonical final marker when this process
    # requested the complete Task-14 evaluation set.
    is_full = (
        set(args.controls)
        == set(CONTROLS)
        and
        set(args.arches)
        == set(ARCHES)
        and
        set(args.attackers)
        == set(ATTACKERS)
    )

    if is_full:

        final_status = {
            "status":
                "PASS",

            "seed":
                args.seed,

            "controls":
                CONTROLS,

            "architectures":
                ARCHES,

            "attackers":
                ATTACKERS,

            "evaluations":
                (
                    len(CONTROLS)
                    * len(ARCHES)
                    * len(ATTACKERS)
                ),

            "attacker_seed":
                ATTACKER_SEED,

            "legacy_test_used":
                False,

            "elapsed_seconds":
                elapsed,
        }

        (
            STATUS_BASE
            / (
                f"SEED_{args.seed}_"
                "ALL_FIXED_PROBES_DONE.json"
            )
        ).write_text(
            json.dumps(
                final_status,
                indent=2,
            )
        )

    print()
    print(
        "=" * 110
    )

    print(
        f"TCSS-14 FIXED PROBE PROCESS "
        f"COMPLETE | S{args.seed} | "
        f"time={elapsed/60:.2f} min"
    )

    print(
        "=" * 110
    )


if __name__ == "__main__":
    main()
