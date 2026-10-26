#!/usr/bin/env python3

from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd


# =====================================================================
# Paths
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E9 = TAI / "E9_architecture_family_generalization"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

LOCK = (
    E12
    / "00_PROTOCOL"
    / "E12_11A_NEW75_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)

WRAPPER = (
    E9
    / "03_CODE"
    / "E9_20A_final_zc_only_attacker_wrapper_V002.py"
)

RUN_ROOT = (
    E12
    / "04_RUNS"
    / "E12_11B_NEW75_FIXED_EXTERNAL_ATTACKS_V001"
)

SUMMARY_ROOT = (
    E12
    / "07_SUMMARY"
)

SUMMARY_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# =====================================================================
# Frozen identities
# =====================================================================

EXPECTED_LOCK_SHA = (
    "914f4ee45606652d1ad72a36137393bd5f73fd668bebbabbecac285172b1ec4d"
)

EXPECTED_WRAPPER_SHA = (
    "e094e40a15a35cb7973ccce3caea19e206f33121d9dbc8ff7b3039d4dca5e478"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)

ATTACKER_SEED = 42

MAX_CONCURRENT = 3


# =====================================================================
# Utilities
# =====================================================================

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def replace_option(tokens, candidates, value):

    found = []

    for option in candidates:

        if option in tokens:

            i = tokens.index(option)

            require(
                i + 1 < len(tokens),
                f"No value after {option}",
            )

            tokens[i + 1] = str(value)
            found.append(option)

    require(
        len(found) == 1,
        (
            f"Expected exactly one of "
            f"{candidates}; found {found}"
        ),
    )


def command_option(tokens, candidates):

    found = []

    for option in candidates:

        if option in tokens:

            i = tokens.index(option)

            require(
                i + 1 < len(tokens),
                f"No value after {option}",
            )

            found.append(
                (
                    option,
                    tokens[i + 1],
                )
            )

    require(
        len(found) == 1,
        (
            f"Expected exactly one of "
            f"{candidates}; found {found}"
        ),
    )

    return found[0][1]


# =====================================================================
# Metrics validation
# =====================================================================

def validate_metrics(metrics_path):

    require(
        metrics_path.exists(),
        f"Missing metrics: {metrics_path}",
    )

    text = metrics_path.read_text(
        errors="replace"
    )

    require(
        bool(text.strip()),
        f"Empty metrics file: {metrics_path}",
    )

    require(
        "ZC_FINAL_ADVV2" in text,
        (
            "metrics.csv contains no "
            "ZC_FINAL_ADVV2 result."
        ),
    )

    df = pd.read_csv(
        metrics_path
    )

    require(
        "representation" in df.columns,
        "No representation column.",
    )

    rows = df[
        df["representation"]
        == "ZC_FINAL_ADVV2"
    ]

    require(
        len(rows) == 1,
        (
            "Expected exactly one "
            "ZC_FINAL_ADVV2 row; "
            f"found {len(rows)}"
        ),
    )

    row = rows.iloc[0]

    for col in [
        "train_samples",
        "val_samples",
        "dimension",
        "persona_accuracy",
        "content_accuracy",
    ]:

        require(
            col in df.columns,
            f"Missing metrics column: {col}",
        )

    require(
        int(row["train_samples"]) == 30000,
        "train_samples != 30000",
    )

    require(
        int(row["val_samples"]) == 10000,
        "val_samples != 10000",
    )

    require(
        int(row["dimension"]) == 128,
        "dimension != 128",
    )

    p_acc = float(
        row["persona_accuracy"]
    )

    c_acc = float(
        row["content_accuracy"]
    )

    require(
        np.isfinite(p_acc)
        and 0.0 <= p_acc <= 1.0,
        "Invalid persona accuracy.",
    )

    require(
        np.isfinite(c_acc)
        and 0.0 <= c_acc <= 1.0,
        "Invalid content accuracy.",
    )

    return {
        "persona_accuracy":
            p_acc,

        "content_accuracy":
            c_acc,

        "metrics_sha256":
            sha256_file(
                metrics_path
            ),
    }


# =====================================================================
# Cache validation
# =====================================================================

def verify_cache(cell):

    cache = Path(
        cell["cache"]
    ).resolve()

    require(
        cache.exists(),
        f"Cache missing: {cache}",
    )

    manifest = (
        cache
        / "cache_manifest.json"
    )

    require(
        manifest.exists(),
        f"Cache manifest missing: {manifest}",
    )

    require(
        sha256_file(manifest)
        == cell[
            "cache_manifest_sha256"
        ],
        (
            f"{cell['cell_id']}: "
            "cache manifest SHA changed."
        ),
    )


    fixed = {
        "train_indices.npy":
            TRAIN_INDEX_SHA,

        "val_indices.npy":
            VAL_INDEX_SHA,
    }

    for name, expected_sha in fixed.items():

        p = cache / name

        require(
            p.exists(),
            f"Missing fixed file: {p}",
        )

        require(
            sha256_file(p)
            == expected_sha,
            (
                f"{cell['cell_id']}: "
                f"{name} SHA changed."
            ),
        )


    ztrain = (
        cache
        / "ZC_FINAL_ADVV2_train.npy"
    )

    zval = (
        cache
        / "ZC_FINAL_ADVV2_val.npy"
    )

    require(
        ztrain.exists()
        and zval.exists(),
        (
            f"{cell['cell_id']}: "
            "ZC arrays missing."
        ),
    )

    xtrain = np.load(
        ztrain,
        mmap_mode="r",
    )

    xval = np.load(
        zval,
        mmap_mode="r",
    )

    require(
        xtrain.shape == (30000, 128),
        (
            f"{cell['cell_id']}: "
            f"train shape {xtrain.shape}"
        ),
    )

    require(
        xval.shape == (10000, 128),
        (
            f"{cell['cell_id']}: "
            f"val shape {xval.shape}"
        ),
    )

    require(
        xtrain.dtype == np.float32,
        (
            f"{cell['cell_id']}: "
            f"train dtype {xtrain.dtype}"
        ),
    )

    require(
        xval.dtype == np.float32,
        (
            f"{cell['cell_id']}: "
            f"val dtype {xval.dtype}"
        ),
    )

    return cache


# =====================================================================
# Exact canonical-E9 command transformation
# =====================================================================

def build_wrapped_command(cell):

    reference_command_path = Path(
        cell[
            "reference_command"
        ]
    ).resolve()

    require(
        reference_command_path.exists(),
        (
            f"{cell['cell_id']}: "
            "reference command missing."
        ),
    )

    require(
        sha256_file(
            reference_command_path
        )
        == cell[
            "reference_command_sha256"
        ],
        (
            f"{cell['cell_id']}: "
            "reference command SHA changed."
        ),
    )


    original_cmd = shlex.split(
        reference_command_path
        .read_text()
        .strip()
    )

    require(
        original_cmd,
        (
            f"{cell['cell_id']}: "
            "empty reference command."
        ),
    )


    cmd = list(
        original_cmd
    )


    # Force same attacker RNG seed.
    require(
        "--seed" in cmd,
        (
            f"{cell['cell_id']}: "
            "--seed not found."
        ),
    )

    i = cmd.index(
        "--seed"
    )

    require(
        i + 1 < len(cmd),
        "Reference --seed missing value.",
    )

    cmd[i + 1] = str(
        ATTACKER_SEED
    )


    cache = Path(
        cell["cache"]
    ).resolve()

    run_dir = Path(
        cell["run_dir"]
    ).resolve()


    replace_option(
        cmd,
        [
            "--cache-dir",
            "--cache_dir",
        ],
        cache,
    )


    replace_option(
        cmd,
        [
            "--run-dir",
            "--run_dir",
            "--output-dir",
            "--output_dir",
        ],
        run_dir,
    )


    script_positions = [
        i
        for i, token in enumerate(cmd)
        if token.endswith(".py")
    ]

    require(
        len(script_positions) == 1,
        (
            f"{cell['cell_id']}: "
            "expected one attacker script; "
            f"found {script_positions}"
        ),
    )


    script_i = (
        script_positions[0]
    )

    attacker_script = Path(
        cmd[script_i]
    ).resolve()


    require(
        attacker_script.exists(),
        (
            f"{cell['cell_id']}: "
            f"attacker script missing: "
            f"{attacker_script}"
        ),
    )


    require(
        attacker_script
        == Path(
            cell[
                "attacker_script"
            ]
        ).resolve(),
        (
            f"{cell['cell_id']}: "
            "attacker script path differs "
            "from E12_11A."
        ),
    )


    require(
        sha256_file(
            attacker_script
        )
        == cell[
            "attacker_script_sha256"
        ],
        (
            f"{cell['cell_id']}: "
            "attacker script SHA changed."
        ),
    )


    attacker_args = (
        cmd[
            script_i + 1:
        ]
    )


    wrapped = [

        sys.executable,

        str(
            WRAPPER
        ),

        "--attacker-script",

        str(
            attacker_script
        ),

        *attacker_args,
    ]


    # Verify transformed arguments.
    require(
        command_option(
            wrapped,
            ["--seed"],
        )
        == "42",
        "Wrapped attacker seed != 42.",
    )

    require(
        Path(
            command_option(
                wrapped,
                [
                    "--cache-dir",
                    "--cache_dir",
                ],
            )
        ).resolve()
        == cache,
        "Wrapped cache differs.",
    )

    require(
        Path(
            command_option(
                wrapped,
                [
                    "--run-dir",
                    "--run_dir",
                    "--output-dir",
                    "--output_dir",
                ],
            )
        ).resolve()
        == run_dir,
        "Wrapped run directory differs.",
    )


    return (
        wrapped,
        attacker_script,
        reference_command_path,
        original_cmd,
    )


# =====================================================================
# Provenance
# =====================================================================

def expected_provenance(
    cell,
    attacker_script,
    reference_command_path,
    original_cmd,
    command,
):

    return {

        "experiment":
            "E12",

        "subexperiment":
            "E12_11B_NEW75_FIXED_EXTERNAL_ATTACKS",

        "version":
            "V001",

        "cell_id":
            cell["cell_id"],

        "architecture":
            "DISTILBERT_ENCODER_ONLY",

        "variant":
            cell["variant"],

        "model_seed":
            int(
                cell["model_seed"]
            ),

        "attacker":
            cell["attacker"],

        "attacker_seed":
            42,

        "representation":
            "ZC_FINAL_ADVV2",

        "representation_scope_adapter":
            (
                "canonical E9 AST restriction "
                "to ZC_FINAL_ADVV2 only"
            ),

        "attacker_algorithm_changed":
            False,

        "attacker_hyperparameters_changed":
            False,

        "original_attacker_script":
            str(
                attacker_script
            ),

        "original_attacker_script_sha256":
            sha256_file(
                attacker_script
            ),

        "original_reference_command":
            shlex.join(
                original_cmd
            ),

        "reference_command_file":
            str(
                reference_command_path
            ),

        "reference_command_file_sha256":
            sha256_file(
                reference_command_path
            ),

        "executed_wrapped_command":
            shlex.join(
                command
            ),

        "cache_dir":
            str(
                Path(
                    cell["cache"]
                ).resolve()
            ),

        "cache_manifest_sha256":
            cell[
                "cache_manifest_sha256"
            ],

        "model_checkpoint":
            cell[
                "model_checkpoint"
            ],

        "model_checkpoint_sha256":
            cell[
                "model_checkpoint_sha256"
            ],

        "wrapper":
            str(
                WRAPPER.resolve()
            ),

        "wrapper_sha256":
            EXPECTED_WRAPPER_SHA,

        "e12_11a_lock":
            str(
                LOCK.resolve()
            ),

        "e12_11a_lock_sha256":
            EXPECTED_LOCK_SHA,

        "fixed_train_size":
            30000,

        "fixed_val_size":
            10000,

        "dimension":
            128,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

        "maximum_concurrent_attackers":
            3,

        "model_training":
            False,

        "model_retraining":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "attacker_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "project2_used":
            False,

        "e10_used":
            False,
    }


# =====================================================================
# Resume validation
# =====================================================================

def valid_existing_run(
    cell,
    expected_command,
    provenance,
):

    run_dir = Path(
        cell["run_dir"]
    ).resolve()

    command_path = (
        run_dir
        / "command.txt"
    )

    provenance_path = (
        run_dir
        / "E12_11B_provenance.json"
    )

    metrics_path = (
        run_dir
        / "metrics.csv"
    )


    if not (
        command_path.exists()
        and provenance_path.exists()
        and metrics_path.exists()
    ):
        return None


    saved_command = (
        command_path
        .read_text()
        .strip()
    )

    if saved_command != shlex.join(
        expected_command
    ):
        return None


    try:

        saved_prov = json.loads(
            provenance_path
            .read_text()
        )

    except Exception:
        return None


    if saved_prov != provenance:
        return None


    try:

        metrics_result = validate_metrics(
            metrics_path
        )

    except Exception:
        return None


    return metrics_result


# =====================================================================
# One cell
# =====================================================================

def run_one(cell):

    cell_id = cell[
        "cell_id"
    ]

    try:

        cache = verify_cache(
            cell
        )


        (
            command,
            attacker_script,
            reference_command_path,
            original_cmd,
        ) = build_wrapped_command(
            cell
        )


        run_dir = Path(
            cell[
                "run_dir"
            ]
        ).resolve()

        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )


        provenance = expected_provenance(
            cell=cell,
            attacker_script=
                attacker_script,
            reference_command_path=
                reference_command_path,
            original_cmd=
                original_cmd,
            command=
                command,
        )


        # ---------------------------------------------------------
        # Fail-closed resume
        # ---------------------------------------------------------

        reused = valid_existing_run(
            cell,
            command,
            provenance,
        )

        if reused is not None:

            return {

                "cell_id":
                    cell_id,

                "variant":
                    cell["variant"],

                "model_seed":
                    cell["model_seed"],

                "attacker":
                    cell["attacker"],

                "status":
                    "DONE_REUSED",

                "returncode":
                    0,

                "run_dir":
                    str(run_dir),

                **reused,
            }


        # ---------------------------------------------------------
        # No silent reuse of an incompatible old result.
        # Existing incomplete/incompatible files are provenance,
        # but metrics are not accepted.
        # ---------------------------------------------------------

        command_path = (
            run_dir
            / "command.txt"
        )

        provenance_path = (
            run_dir
            / "E12_11B_provenance.json"
        )

        command_path.write_text(
            shlex.join(
                command
            )
            + "\n"
        )

        provenance_path.write_text(
            json.dumps(
                provenance,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )


        log_path = (
            run_dir
            / "run.log"
        )


        print(
            f"RUN   | "
            f"{cell['variant']:12s} | "
            f"S{cell['model_seed']} | "
            f"{cell['attacker']}",
            flush=True,
        )


        with log_path.open(
            "w"
        ) as log:

            result = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
            )


        if result.returncode != 0:

            return {

                "cell_id":
                    cell_id,

                "variant":
                    cell["variant"],

                "model_seed":
                    cell["model_seed"],

                "attacker":
                    cell["attacker"],

                "status":
                    "FAILED",

                "returncode":
                    int(
                        result.returncode
                    ),

                "run_dir":
                    str(run_dir),

                "error":
                    "attacker subprocess returned non-zero",
            }


        metrics = (
            run_dir
            / "metrics.csv"
        )


        metrics_result = validate_metrics(
            metrics
        )


        return {

            "cell_id":
                cell_id,

            "variant":
                cell["variant"],

            "model_seed":
                cell["model_seed"],

            "attacker":
                cell["attacker"],

            "status":
                "DONE",

            "returncode":
                0,

            "run_dir":
                str(run_dir),

            **metrics_result,
        }


    except Exception as exc:

        return {

            "cell_id":
                cell_id,

            "variant":
                cell.get(
                    "variant"
                ),

            "model_seed":
                cell.get(
                    "model_seed"
                ),

            "attacker":
                cell.get(
                    "attacker"
                ),

            "status":
                "FAILED",

            "returncode":
                None,

            "run_dir":
                cell.get(
                    "run_dir"
                ),

            "error":
                str(exc),

            "traceback":
                traceback.format_exc(),
        }


# =====================================================================
# Main
# =====================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "pilot",
            "all",
        ],
        required=True,
    )

    args = parser.parse_args()


    print("=" * 130)
    print(
        "E12_11B V001 — FIXED EXTERNAL ATTACKERS"
    )
    print("=" * 130)


    # -------------------------------------------------------------
    # Global source/protocol locks
    # -------------------------------------------------------------

    require(
        LOCK.exists(),
        f"E12_11A lock missing: {LOCK}",
    )

    require(
        sha256_file(LOCK)
        == EXPECTED_LOCK_SHA,
        "E12_11A lock SHA changed.",
    )

    require(
        WRAPPER.exists(),
        f"Wrapper missing: {WRAPPER}",
    )

    require(
        sha256_file(WRAPPER)
        == EXPECTED_WRAPPER_SHA,
        "Canonical E9 wrapper SHA changed.",
    )


    protocol = json.loads(
        LOCK.read_text()
    )


    require(
        protocol["status"] == "PASS",
        "E12_11A status != PASS.",
    )

    require(
        protocol[
            "new_attack_cells"
        ]
        == 75,
        "Protocol new cell count != 75.",
    )

    require(
        protocol[
            "attacker_seed"
        ]
        == 42,
        "Protocol attacker seed != 42.",
    )

    require(
        protocol[
            "maximum_concurrent_attacker_subprocesses"
        ]
        == 3,
        "Protocol concurrency != 3.",
    )

    require(
        protocol[
            "representation"
        ]
        == "ZC_FINAL_ADVV2",
        "Protocol representation differs.",
    )


    cells = protocol[
        "cells"
    ]

    require(
        len(cells) == 75,
        f"Expected 75 cells; got {len(cells)}.",
    )


    # -------------------------------------------------------------
    # Pilot is exactly 3 pre-specified cells.
    # No selection based on outcomes.
    # -------------------------------------------------------------

    if args.mode == "pilot":

        wanted = {
            (
                "NOADV",
                42,
                "RIDGE",
            ),
            (
                "NOADV",
                42,
                "LOGREG",
            ),
            (
                "NOADV",
                42,
                "MLP2",
            ),
        }

        selected = [
            cell
            for cell in cells
            if (
                cell["variant"],
                int(
                    cell[
                        "model_seed"
                    ]
                ),
                cell["attacker"],
            )
            in wanted
        ]

        require(
            len(selected) == 3,
            (
                "Pilot matrix resolution "
                f"failed: {len(selected)}"
            ),
        )

    else:

        selected = cells


    print(
        "MODE                         :",
        args.mode.upper(),
    )

    print(
        "SELECTED CELLS               :",
        len(selected),
    )

    print(
        "MAX CONCURRENT ATTACKERS     :",
        MAX_CONCURRENT,
    )

    print(
        "ATTACKER RNG                 :",
        ATTACKER_SEED,
    )

    print(
        "REPRESENTATION               :",
        "ZC_FINAL_ADVV2",
    )

    print(
        "MODEL TRAINING               : FALSE"
    )

    print(
        "RETUNING                     : FALSE"
    )

    print(
        "LEGACY TEST                  : FALSE"
    )

    print()


    # -------------------------------------------------------------
    # Execute in batches bounded by ThreadPoolExecutor(max_workers=3)
    # -------------------------------------------------------------

    results = []


    with concurrent.futures.ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT
    ) as executor:

        future_map = {
            executor.submit(
                run_one,
                cell,
            ):
            cell
            for cell in selected
        }


        for future in concurrent.futures.as_completed(
            future_map
        ):

            result = future.result()

            results.append(
                result
            )


            if result[
                "status"
            ] in {
                "DONE",
                "DONE_REUSED",
            }:

                print(
                    f"{result['status']:11s} | "
                    f"{result['variant']:12s} | "
                    f"S{result['model_seed']} | "
                    f"{result['attacker']:6s} | "
                    f"P={100*result['persona_accuracy']:.4f}% | "
                    f"C={100*result['content_accuracy']:.4f}%",
                    flush=True,
                )

            else:

                print(
                    f"FAILED      | "
                    f"{result['cell_id']} | "
                    f"{result.get('error')}",
                    flush=True,
                )


    # -------------------------------------------------------------
    # Batch result audit
    # -------------------------------------------------------------

    results = sorted(
        results,
        key=lambda x:
            x["cell_id"],
    )


    done = [
        r
        for r in results
        if r["status"]
        in {
            "DONE",
            "DONE_REUSED",
        }
    ]

    failed = [
        r
        for r in results
        if r["status"]
        == "FAILED"
    ]


    summary = {

        "experiment":
            "E12",

        "stage":
            "E12_11B",

        "version":
            "V001",

        "mode":
            args.mode,

        "e12_11a_lock":
            str(LOCK),

        "e12_11a_lock_sha256":
            EXPECTED_LOCK_SHA,

        "wrapper":
            str(WRAPPER),

        "wrapper_sha256":
            EXPECTED_WRAPPER_SHA,

        "maximum_concurrent_attackers":
            3,

        "requested_cells":
            len(selected),

        "completed_cells":
            len(done),

        "failed_cells":
            len(failed),

        "model_training":
            False,

        "hyperparameter_retuning":
            False,

        "legacy_test_used":
            False,

        "results":
            results,
    }


    if args.mode == "pilot":

        summary_path = (
            SUMMARY_ROOT
            / "E12_11B_PILOT3_STATUS_V001.json"
        )

    else:

        summary_path = (
            SUMMARY_ROOT
            / "E12_11B_NEW75_STATUS_V001.json"
        )


    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


    summary_sha = sha256_file(
        summary_path
    )


    summary_path.with_suffix(
        ".sha256"
    ).write_text(
        f"{summary_sha}  {summary_path.name}\n"
    )


    print()
    print("=" * 130)
    print("E12_11B BATCH SUMMARY")
    print("=" * 130)

    print(
        "REQUESTED CELLS              :",
        len(selected),
    )

    print(
        "COMPLETED CELLS              :",
        len(done),
    )

    print(
        "FAILED CELLS                 :",
        len(failed),
    )

    print(
        "MAX CONCURRENT ATTACKERS     :",
        3,
    )

    print(
        "MODEL TRAINING               : FALSE"
    )

    print(
        "RETUNING                     : FALSE"
    )

    print(
        "LEGACY TEST                  : FALSE"
    )

    print()
    print("STATUS FILE:")
    print(summary_path)

    print()
    print("STATUS SHA256:")
    print(summary_sha)


    # Fail closed if even one requested cell failed.
    if failed:

        print()
        print(
            "FINAL: E12_11B BATCH FAILED"
        )

        sys.exit(1)


    require(
        len(done)
        == len(selected),
        "Completed-cell count mismatch.",
    )


    print()
    print(
        f"FINAL: E12_11B "
        f"{args.mode.upper()} "
        f"{len(done)}/{len(selected)} PASS"
    )


if __name__ == "__main__":
    main()
