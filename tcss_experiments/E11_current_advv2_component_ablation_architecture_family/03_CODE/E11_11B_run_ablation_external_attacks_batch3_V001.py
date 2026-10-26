#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading

import numpy as np


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)

PROTOCOL_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_11A_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)

CACHE_MANIFEST = (
    E11
    / "05_CACHE"
    / "E11_10B_ALL36_FIXED_PROBE_CACHE_MANIFEST_V001.json"
)

RUN_ROOT = (
    E11
    / "04_RUNS"
    / "E11_11B_EXTERNAL_ATTACKS_V001"
)

LOG_ROOT = (
    E11
    / "logs"
    / "E11_11B_EXTERNAL_ATTACKS_V001"
)

FINAL_MANIFEST = (
    E11
    / "04_RUNS"
    / "E11_11B_NEW150_ATTACK_MANIFEST_V001.json"
)


EXPECTED_PROTOCOL_LOCK_SHA = (
    "80eaa23ec52b99e65bb3d9a70037d5f6"
    "3c5fd24532d366741f7c225a4c82463a"
)

EXPECTED_CACHE_MANIFEST_SHA = (
    "f23072004baf1648ccd2271a00b88062"
    "8efedd88b10a7a97e8a9008216cbe017"
)


MAX_PARALLEL = 3


# ======================================================================
# HELPERS
# ======================================================================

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


def import_module(name, path):

    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
        )
    )

    require(
        spec is not None
        and spec.loader is not None,
        f"Cannot import: {path}",
    )

    module = (
        importlib.util
        .module_from_spec(spec)
    )

    spec.loader.exec_module(module)

    return module


# ======================================================================
# LOAD FROZEN PROTOCOL
# ======================================================================

require(
    PROTOCOL_LOCK.exists(),
    f"Missing protocol lock: {PROTOCOL_LOCK}",
)

require(
    sha256_file(PROTOCOL_LOCK)
    == EXPECTED_PROTOCOL_LOCK_SHA,
    "E11_11A protocol-lock SHA mismatch.",
)


lock = json.loads(
    PROTOCOL_LOCK.read_text()
)


require(
    lock["status"] == "LOCKED",
    "External attack protocol is not locked.",
)

require(
    int(lock["attacker_seed"]) == 42,
    "Attacker RNG seed != 42.",
)

require(
    int(lock["new_ablation_attacker_runs"])
    == 150,
    "Expected 150 new attack runs.",
)

require(
    int(lock["existing_full_attacker_results_reused"])
    == 30,
    "Expected 30 reused FULL attacks.",
)

require(
    int(lock["total_final_attacker_results"])
    == 180,
    "Expected 180 total final results.",
)

require(
    int(lock["max_parallel_processes"])
    == 3,
    "Frozen max parallel != 3.",
)

require(
    lock["legacy_test_used"] is False,
    "Legacy-test protocol violation.",
)

require(
    lock["attacker_algorithm_changed"] is False,
    "Attacker algorithm change detected.",
)

require(
    lock["attacker_hyperparameters_changed"] is False,
    "Attacker hyperparameter change detected.",
)


# ======================================================================
# LOAD CACHE MANIFEST
# ======================================================================

require(
    CACHE_MANIFEST.exists(),
    f"Missing cache manifest: {CACHE_MANIFEST}",
)

require(
    sha256_file(CACHE_MANIFEST)
    == EXPECTED_CACHE_MANIFEST_SHA,
    "E11_10B cache-manifest SHA mismatch.",
)


cache_manifest = json.loads(
    CACHE_MANIFEST.read_text()
)


require(
    int(cache_manifest["total_cache_endpoints"])
    == 36,
    "Expected 36 cache endpoints.",
)


ablation_caches = [
    row
    for row in cache_manifest["endpoints"]
    if row["variant"] != "FULL"
]


require(
    len(ablation_caches) == 30,
    (
        "Expected 30 ablation caches; "
        f"found {len(ablation_caches)}"
    ),
)


# ======================================================================
# LOAD CANONICAL E9 ATTACKER LAUNCHER
# ======================================================================

E9_ATTACKER = Path(
    lock[
        "canonical_e9_attacker_launcher"
    ]
)


require(
    E9_ATTACKER.exists(),
    f"E9 attacker missing: {E9_ATTACKER}",
)

require(
    sha256_file(E9_ATTACKER)
    == lock[
        "canonical_e9_attacker_launcher_sha256"
    ],
    "Canonical E9 attacker SHA mismatch.",
)


e9_attack = import_module(
    "e11_e9_20_attack",
    E9_ATTACKER,
)


require(
    e9_attack.ATTACKER_SEED == 42,
    "Loaded E9 attacker seed != 42.",
)

require(
    e9_attack.TRAIN_INDEX_SHA
    == lock["train_indices_sha256"],
    "Loaded train-index SHA mismatch.",
)

require(
    e9_attack.VAL_INDEX_SHA
    == lock["val_indices_sha256"],
    "Loaded val-index SHA mismatch.",
)


wrapper = Path(
    e9_attack.WRAPPER
)


require(
    wrapper.exists(),
    f"Wrapper missing: {wrapper}",
)

require(
    sha256_file(wrapper)
    == lock[
        "canonical_final_zc_wrapper_sha256"
    ],
    "Final-ZC wrapper SHA mismatch.",
)


ATTACKERS = list(
    lock["attackers"]
)


require(
    ATTACKERS
    == [
        "RIDGE",
        "LOGREG",
        "MLP2",
        "MLP3",
        "KNN5",
    ],
    f"Unexpected attacker order: {ATTACKERS}",
)


# ======================================================================
# CACHE AUDIT
# ======================================================================

def verify_cache(cache_dir):

    expected = {

        "train_indices.npy":
            (30000,),

        "val_indices.npy":
            (10000,),

        "train_persona_labels.npy":
            (30000,),

        "val_persona_labels.npy":
            (10000,),

        "train_content_labels.npy":
            (30000,),

        "val_content_labels.npy":
            (10000,),

        "ZC_FINAL_ADVV2_train.npy":
            (30000, 128),

        "ZC_FINAL_ADVV2_val.npy":
            (10000, 128),
    }


    for name, shape in expected.items():

        path = cache_dir / name

        require(
            path.exists(),
            f"Missing cache file: {path}",
        )

        arr = np.load(
            path,
            mmap_mode="r",
        )

        require(
            tuple(arr.shape) == shape,
            (
                f"{path}: "
                f"{arr.shape} != {shape}"
            ),
        )


    require(
        sha256_file(
            cache_dir
            / "train_indices.npy"
        )
        == lock["train_indices_sha256"],
        "Train-index SHA mismatch.",
    )

    require(
        sha256_file(
            cache_dir
            / "val_indices.npy"
        )
        == lock["val_indices_sha256"],
        "Val-index SHA mismatch.",
    )


# ======================================================================
# BUILD 150-JOB PLAN
# ======================================================================

jobs = []


for cache_row in ablation_caches:

    architecture = cache_row[
        "architecture"
    ]

    seed = int(
        cache_row[
            "seed"
        ]
    )

    variant = cache_row[
        "variant"
    ]

    cache_dir = Path(
        cache_row[
            "cache_dir"
        ]
    )


    verify_cache(
        cache_dir
    )


    for attacker in ATTACKERS:

        jobs.append({

            "architecture":
                architecture,

            "seed":
                seed,

            "variant":
                variant,

            "attacker":
                attacker,

            "cache_dir":
                str(cache_dir),

            "cache_manifest":
                cache_row[
                    "cache_manifest"
                ],

            "cache_manifest_sha256":
                cache_row[
                    "cache_manifest_sha256"
                ],
        })


require(
    len(jobs) == 150,
    f"Expected 150 jobs; got {len(jobs)}",
)


job_keys = {
    (
        j["architecture"],
        j["seed"],
        j["variant"],
        j["attacker"],
    )
    for j in jobs
}


require(
    len(job_keys) == 150,
    "Duplicate attack jobs detected.",
)


# ======================================================================
# OUTPUT
# ======================================================================

RUN_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

LOG_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


console_lock = threading.Lock()


def safe_print(*args):

    with console_lock:
        print(
            *args,
            flush=True,
        )


# ======================================================================
# AUDIT COMPLETED RUN
# ======================================================================

def audit_completed_run(
    row,
    run_dir,
):

    metrics = (
        run_dir
        / "metrics.csv"
    )

    provenance_path = (
        run_dir
        / "E11_11B_provenance.json"
    )


    e9_attack.validate_metrics(
        metrics
    )


    require(
        provenance_path.exists(),
        (
            "Missing E11 attack provenance: "
            f"{provenance_path}"
        ),
    )


    p = json.loads(
        provenance_path.read_text()
    )


    require(
        p["architecture"]
        == row["architecture"],
        "Provenance architecture mismatch.",
    )

    require(
        int(p["seed"])
        == int(row["seed"]),
        "Provenance seed mismatch.",
    )

    require(
        p["variant"]
        == row["variant"],
        "Provenance variant mismatch.",
    )

    require(
        p["attacker"]
        == row["attacker"],
        "Provenance attacker mismatch.",
    )

    require(
        int(p["attacker_seed"])
        == 42,
        "Attacker RNG mismatch.",
    )

    require(
        p["representation"]
        == "ZC_FINAL_ADVV2",
        "Representation mismatch.",
    )

    require(
        Path(p["cache_dir"]).resolve()
        == Path(row["cache_dir"]).resolve(),
        "Cache provenance mismatch.",
    )

    require(
        p["cache_manifest_sha256"]
        == row["cache_manifest_sha256"],
        "Cache-manifest SHA mismatch.",
    )

    require(
        p["e11_11a_protocol_lock_sha256"]
        == EXPECTED_PROTOCOL_LOCK_SHA,
        "Protocol-lock provenance mismatch.",
    )

    require(
        p["attacker_algorithm_changed"]
        is False,
        "Attacker algorithm changed.",
    )

    require(
        p["attacker_hyperparameters_changed"]
        is False,
        "Attacker hyperparameters changed.",
    )

    require(
        p["architecture_specific_retuning"]
        is False,
        "Architecture retuning violation.",
    )

    require(
        p["seed_specific_retuning"]
        is False,
        "Seed retuning violation.",
    )

    require(
        p["validation_used_for_model_selection"]
        is False,
        "Validation-selection violation.",
    )

    require(
        p["legacy_test_used"]
        is False,
        "Legacy-test violation.",
    )

    require(
        p["project2_used"]
        is False,
        "Project2 violation.",
    )

    require(
        p["old_e10_used"]
        is False,
        "Old E10 violation.",
    )


    return {

        **row,

        "run_dir":
            str(run_dir),

        "metrics":
            str(metrics),

        "metrics_sha256":
            sha256_file(metrics),

        "provenance":
            str(provenance_path),

        "provenance_sha256":
            sha256_file(
                provenance_path
            ),
    }


# ======================================================================
# RUN ONE ATTACKER
# ======================================================================

def run_one(
    index,
    row,
):

    architecture = row[
        "architecture"
    ]

    seed = int(
        row[
            "seed"
        ]
    )

    variant = row[
        "variant"
    ]

    attacker = row[
        "attacker"
    ]

    cache_dir = Path(
        row[
            "cache_dir"
        ]
    )


    run_dir = (
        RUN_ROOT
        / architecture
        / f"S{seed}"
        / variant
        / attacker
    )


    metrics = (
        run_dir
        / "metrics.csv"
    )


    label = (
        f"{architecture} | "
        f"S{seed} | "
        f"{variant} | "
        f"{attacker}"
    )


    # ----------------------------------------------------------
    # Safe resume only from a completely valid run.
    # ----------------------------------------------------------

    if metrics.exists():

        try:

            result = (
                audit_completed_run(
                    row,
                    run_dir,
                )
            )

            safe_print(
                f"[{index:03d}/150] "
                f"AUDITED EXISTING | {label}"
            )

            return {

                **result,

                "status":
                    "AUDITED_EXISTING",
            }

        except Exception as exc:

            raise RuntimeError(
                (
                    "Existing attack output failed "
                    "audit; refusing overwrite:\n"
                    f"{run_dir}\n"
                    f"{exc}"
                )
            )


    # ----------------------------------------------------------
    # Partial directory is not silently overwritten.
    # ----------------------------------------------------------

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    existing = list(
        run_dir.iterdir()
    )


    require(
        len(existing) == 0,
        (
            "Non-empty partial run directory "
            "detected; refusing overwrite:\n"
            f"{run_dir}\n"
            f"{existing}"
        ),
    )


    verify_cache(
        cache_dir
    )


    # ----------------------------------------------------------
    # Canonical E9 command construction.
    # ----------------------------------------------------------

    (
        cmd,
        attacker_script,
        reference_command_path,
        original_cmd,
    ) = (
        e9_attack.build_wrapped_command(
            attacker,
            cache_dir,
            run_dir,
        )
    )


    require(
        Path(attacker_script).exists(),
        (
            "Canonical attacker script "
            f"missing: {attacker_script}"
        ),
    )


    # build_wrapped_command already forces seed 42.
    command_string = shlex.join(
        cmd
    )


    (
        run_dir
        / "command.txt"
    ).write_text(
        command_string
        + "\n"
    )


    provenance = {

        "experiment":
            "E11",

        "stage":
            "E11_11B_EXTERNAL_ATTACKS",

        "version":
            "V001",

        "architecture":
            architecture,

        "seed":
            seed,

        "variant":
            variant,

        "attacker":
            attacker,

        "attacker_seed":
            42,

        "representation":
            "ZC_FINAL_ADVV2",

        "cache_dir":
            str(cache_dir),

        "cache_manifest":
            row[
                "cache_manifest"
            ],

        "cache_manifest_sha256":
            row[
                "cache_manifest_sha256"
            ],

        "e11_11a_protocol_lock":
            str(PROTOCOL_LOCK),

        "e11_11a_protocol_lock_sha256":
            EXPECTED_PROTOCOL_LOCK_SHA,

        "e11_10b_cache_manifest":
            str(CACHE_MANIFEST),

        "e11_10b_cache_manifest_sha256":
            EXPECTED_CACHE_MANIFEST_SHA,

        "canonical_e9_attacker_launcher":
            str(E9_ATTACKER),

        "canonical_e9_attacker_launcher_sha256":
            lock[
                "canonical_e9_attacker_launcher_sha256"
            ],

        "wrapper":
            str(wrapper),

        "wrapper_sha256":
            sha256_file(wrapper),

        "original_attacker_script":
            str(attacker_script),

        "original_attacker_script_sha256":
            sha256_file(
                Path(attacker_script)
            ),

        "reference_command":
            str(reference_command_path),

        "reference_command_sha256":
            sha256_file(
                Path(reference_command_path)
            ),

        "original_reference_command":
            shlex.join(
                original_cmd
            ),

        "fixed_train_samples":
            30000,

        "fixed_val_samples":
            10000,

        "train_indices_sha256":
            lock[
                "train_indices_sha256"
            ],

        "val_indices_sha256":
            lock[
                "val_indices_sha256"
            ],

        "attacker_algorithm_changed":
            False,

        "attacker_hyperparameters_changed":
            False,

        "architecture_specific_retuning":
            False,

        "seed_specific_retuning":
            False,

        "validation_used_for_model_selection":
            False,

        "legacy_test_used":
            False,

        "project2_used":
            False,

        "old_e10_used":
            False,
    }


    provenance_path = (
        run_dir
        / "E11_11B_provenance.json"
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


    safe_print(
        f"[{index:03d}/150] "
        f"START | {label}"
    )


    with log_path.open(
        "w"
    ) as log:

        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )


    require(
        result.returncode == 0,
        (
            "External attack failed:\n"
            f"{label}\n"
            f"return_code="
            f"{result.returncode}\n"
            f"log={log_path}"
        ),
    )


    audited = (
        audit_completed_run(
            row,
            run_dir,
        )
    )


    safe_print(
        f"[{index:03d}/150] "
        f"PASS | {label}"
    )


    return {

        **audited,

        "status":
            "DONE",
    }


# ======================================================================
# PREFLIGHT
# ======================================================================

print("=" * 155)
print(
    "E11_11B — CURRENT ADV-v2 "
    "ABLATION FIXED EXTERNAL ATTACKS"
)
print("=" * 155)

print(
    "E11_11A LOCK                  : PASS"
)

print(
    "E11_10B CACHE MANIFEST        : PASS"
)

print(
    "CANONICAL E9 ATTACKER         : PASS"
)

print(
    "FINAL-ZC WRAPPER              : PASS"
)

print(
    "REPRESENTATION ENDPOINTS NEW  : 30"
)

print(
    "ATTACKERS PER ENDPOINT        : 5"
)

print(
    "NEW EXTERNAL ATTACKS          : 150"
)

print(
    "REUSED FULL ATTACKS           : 30"
)

print(
    "FINAL TOTAL RESULTS           : 180"
)

print(
    "ATTACKER RNG                  : 42"
)

print(
    "FIXED TRAIN                   : 30000"
)

print(
    "FIXED VAL                     : 10000"
)

print(
    "MAX PARALLEL                  : 3"
)

print(
    "SCHEDULER                     : BATCH-OF-3 FAIL-CLOSED"
)

print(
    "ATTACKER RETUNING             : FALSE"
)

print(
    "LEGACY TEST                   : FALSE"
)

print("=" * 155)


# ======================================================================
# BATCH PLAN
# ======================================================================

indexed_jobs = list(
    enumerate(
        jobs,
        start=1,
    )
)


batches = [

    indexed_jobs[
        i:i + MAX_PARALLEL
    ]

    for i in range(
        0,
        len(indexed_jobs),
        MAX_PARALLEL,
    )
]


require(
    len(batches) == 50,
    (
        f"Expected 50 batches; "
        f"got {len(batches)}"
    ),
)


all_results = []


# ======================================================================
# EXECUTE
# ======================================================================

for batch_no, batch in enumerate(
    batches,
    start=1,
):

    print()
    print("=" * 155)

    print(
        f"BATCH {batch_no:02d}/"
        f"{len(batches):02d}"
    )

    print(
        "JOBS:",
        [
            (
                row["architecture"],
                row["seed"],
                row["variant"],
                row["attacker"],
            )
            for _, row in batch
        ],
    )

    print("=" * 155)


    batch_results = []

    batch_errors = []


    with ThreadPoolExecutor(
        max_workers=len(batch)
    ) as executor:

        future_map = {

            executor.submit(
                run_one,
                index,
                row,
            ):
                (
                    index,
                    row,
                )

            for index, row in batch
        }


        for future in as_completed(
            future_map
        ):

            index, row = (
                future_map[
                    future
                ]
            )


            try:

                batch_results.append(
                    future.result()
                )

            except Exception as exc:

                batch_errors.append({

                    "index":
                        index,

                    "architecture":
                        row[
                            "architecture"
                        ],

                    "seed":
                        row[
                            "seed"
                        ],

                    "variant":
                        row[
                            "variant"
                        ],

                    "attacker":
                        row[
                            "attacker"
                        ],

                    "error":
                        repr(exc),
                })


    # ----------------------------------------------------------
    # No later batch is submitted on failure.
    # ----------------------------------------------------------

    if batch_errors:

        print()
        print("!" * 155)

        print(
            f"BATCH {batch_no:02d} FAILED"
        )

        print(
            json.dumps(
                batch_errors,
                indent=2,
            )
        )

        print(
            "NEXT BATCH LAUNCHED: FALSE"
        )

        print("!" * 155)

        raise RuntimeError(
            (
                "E11_11B batch failed. "
                "No subsequent batch launched."
            )
        )


    require(
        len(batch_results)
        == len(batch),
        "Batch result count mismatch.",
    )


    all_results.extend(
        batch_results
    )


    print(
        f"BATCH {batch_no:02d} "
        f"AUDIT: PASS "
        f"({len(batch_results)}/"
        f"{len(batch)})"
    )


# ======================================================================
# FINAL AUDIT
# ======================================================================

require(
    len(all_results) == 150,
    (
        f"Expected 150 results; "
        f"got {len(all_results)}"
    ),
)


final_keys = {

    (
        row["architecture"],
        int(row["seed"]),
        row["variant"],
        row["attacker"],
    )

    for row in all_results
}


require(
    len(final_keys) == 150,
    "Final attack result keys not unique.",
)


for row in all_results:

    run_dir = Path(
        row["run_dir"]
    )

    audited = audit_completed_run(
        row,
        run_dir,
    )

    require(
        audited[
            "metrics_sha256"
        ]
        == row[
            "metrics_sha256"
        ],
        "Post-run metrics SHA changed.",
    )


# ======================================================================
# FINAL 150-RUN MANIFEST
# ======================================================================

manifest = {

    "experiment":
        "E11",

    "stage":
        "E11_11B_EXTERNAL_ATTACKS",

    "version":
        "V001",

    "status":
        "COMPLETE",

    "e11_11a_protocol_lock":
        str(PROTOCOL_LOCK),

    "e11_11a_protocol_lock_sha256":
        EXPECTED_PROTOCOL_LOCK_SHA,

    "e11_10b_cache_manifest":
        str(CACHE_MANIFEST),

    "e11_10b_cache_manifest_sha256":
        EXPECTED_CACHE_MANIFEST_SHA,

    "canonical_e9_attacker_launcher":
        str(E9_ATTACKER),

    "canonical_e9_attacker_launcher_sha256":
        lock[
            "canonical_e9_attacker_launcher_sha256"
        ],

    "canonical_final_zc_wrapper":
        str(wrapper),

    "canonical_final_zc_wrapper_sha256":
        sha256_file(wrapper),

    "attacker_seed":
        42,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        lock[
            "train_indices_sha256"
        ],

    "val_indices_sha256":
        lock[
            "val_indices_sha256"
        ],

    "representation":
        "ZC_FINAL_ADVV2",

    "new_attack_results":
        150,

    "reused_full_results":
        30,

    "total_final_results_target":
        180,

    "max_parallel":
        3,

    "scheduler":
        "batch_of_3_fail_closed",

    "attacker_algorithm_changed":
        False,

    "attacker_hyperparameters_changed":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "validation_used_for_model_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "old_e10_used":
        False,

    "results":
        sorted(
            all_results,
            key=lambda r: (
                r["architecture"],
                int(r["seed"]),
                r["variant"],
                r["attacker"],
            ),
        ),
}


FINAL_MANIFEST.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


manifest_sha = (
    sha256_file(
        FINAL_MANIFEST
    )
)


FINAL_MANIFEST.with_suffix(
    ".sha256"
).write_text(
    (
        f"{manifest_sha}  "
        f"{FINAL_MANIFEST.name}\n"
    )
)


print()
print("=" * 155)
print(
    "E11_11B FINAL EXTERNAL "
    "ATTACK AUDIT"
)
print("=" * 155)

print(
    "NEW ATTACK RESULTS           : 150/150"
)

print(
    "REUSED FULL RESULTS          : 30"
)

print(
    "FINAL RESULTS TARGET         : 180"
)

print(
    "ATTACKERS                    : 5"
)

print(
    "ATTACKER RNG                 : 42"
)

print(
    "MAX CONCURRENT PROCESSES     : 3"
)

print(
    "SCHEDULER                    : BATCH-OF-3 FAIL-CLOSED"
)

print(
    "ATTACKER ALGORITHM CHANGED   : FALSE"
)

print(
    "ATTACKER HP RETUNING         : FALSE"
)

print(
    "ARCH RETUNING                : FALSE"
)

print(
    "SEED RETUNING                : FALSE"
)

print(
    "VALIDATION MODEL SELECTION   : FALSE"
)

print(
    "LEGACY TEST                  : FALSE"
)

print(
    "PROJECT2 USED                : FALSE"
)

print(
    "OLD E10 USED                 : FALSE"
)

print()
print(
    "NEW150 MANIFEST:"
)

print(
    FINAL_MANIFEST
)

print()
print(
    "NEW150 MANIFEST SHA256:"
)

print(
    manifest_sha
)

print()
print("=" * 155)
print(
    "FINAL: E11_11B ALL 150 "
    "NEW EXTERNAL ATTACKS PASS"
)
print("=" * 155)
