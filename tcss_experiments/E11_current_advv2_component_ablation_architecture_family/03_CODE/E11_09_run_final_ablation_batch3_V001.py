#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import hashlib
import json
import os
import subprocess
import sys
import threading

import torch


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E11 = (
    ROOT
    / "tai_experiments"
    / "E11_current_advv2_component_ablation_architecture_family"
)

TRAINER = (
    E11
    / "03_CODE"
    / "E11_05_train_current_advv2_ablation_from_E9_V003.py"
)

TRAINER_SHA_FILE = TRAINER.with_suffix(
    ".sha256"
)

SOURCE_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V003.json"
)

SEMANTIC_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V002.json"
)

ARTIFACT_MANIFEST = (
    E11
    / "01_PREFLIGHT"
    / "E11_01_E9_ARTIFACT_CHAINS_V003.json"
)

PROMOTED_FROZENGATE = (
    E11
    / "04_RUNS"
    / "E11_06_SINGLE_ENDPOINT_FROZENGATE_V001"
    / "GPT2_DECODER_ONLY"
    / "S42"
    / "FROZENGATE"
    / "selected_adaptive_epoch03.pt"
)

RUNROOT = (
    E11
    / "04_RUNS"
    / "E11_09_FINAL_CURRENT_ADVV2_ABLATIONS_V001"
)

LOGROOT = (
    E11
    / "logs"
    / "E11_09_FINAL_CURRENT_ADVV2_ABLATIONS_V001"
)

FINAL_MANIFEST = (
    E11
    / "04_RUNS"
    / "E11_09_FINAL_ENDPOINT_MANIFEST_V001.json"
)


# ======================================================================
# FROZEN PROVENANCE
# ======================================================================

EXPECTED_SOURCE_LOCK_SHA = (
    "dfa494725bf92d2494888e9b2c19b6ed"
    "83837ccce2d263486387077bec547296"
)

EXPECTED_SEMANTIC_LOCK_SHA = (
    "bb8b355b84b93cc0271d17e10044c7e6"
    "1fbc88f9c2e700edf3d3c87a0dff8b42"
)

EXPECTED_ARTIFACT_MANIFEST_SHA = (
    "5c40a2698d92aafc88a3c36d02cdd32a"
    "a293a010f14fba1df24f7eb67a64fe10"
)

EXPECTED_PROMOTED_FROZENGATE_SHA = (
    "b02af796131a98cec17d02e7a28fe2a3"
    "e7321a45dc71f8c6dcfae19255530a1c"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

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


def torch_load(path):

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def state_dict_equal(a, b):

    if set(a.keys()) != set(b.keys()):
        return False

    for key in a:

        if not torch.equal(
            a[key].cpu(),
            b[key].cpu(),
        ):
            return False

    return True


def read_trainer_sha():

    require(
        TRAINER_SHA_FILE.exists(),
        f"Trainer SHA file missing: {TRAINER_SHA_FILE}",
    )

    parts = (
        TRAINER_SHA_FILE
        .read_text()
        .strip()
        .split()
    )

    require(
        len(parts) >= 1,
        "Trainer SHA file malformed.",
    )

    value = parts[0]

    require(
        len(value) == 64,
        "Trainer SHA invalid.",
    )

    return value


def expected_semantics(variant):

    table = {

        "NOADV": {
            "critic_steps": 0,
            "lambda_adv": 0.0,
            "lambda_ref": 0.2,
            "lambda_zc_norm": 0.1,
            "gate_trainable": True,
        },

        "FIXEDCRITIC": {
            "critic_steps": 0,
            "lambda_adv": 0.4,
            "lambda_ref": 0.2,
            "lambda_zc_norm": 0.1,
            "gate_trainable": True,
        },

        "NOREF": {
            "critic_steps": 5,
            "lambda_adv": 0.4,
            "lambda_ref": 0.0,
            "lambda_zc_norm": 0.1,
            "gate_trainable": True,
        },

        "FROZENGATE": {
            "critic_steps": 5,
            "lambda_adv": 0.4,
            "lambda_ref": 0.2,
            "lambda_zc_norm": 0.1,
            "gate_trainable": False,
        },

        "NONORM": {
            "critic_steps": 5,
            "lambda_adv": 0.4,
            "lambda_ref": 0.2,
            "lambda_zc_norm": 0.0,
            "gate_trainable": True,
        },
    }

    return table[variant]


# ======================================================================
# LOAD E9 ARTIFACT CHAINS
# ======================================================================

artifact_manifest = json.loads(
    ARTIFACT_MANIFEST.read_text()
)


def get_chain(
    architecture,
    seed,
):

    matches = [
        row
        for row in artifact_manifest["chains"]
        if (
            row["architecture"] == architecture
            and
            int(row["seed"]) == int(seed)
        )
    ]

    require(
        len(matches) == 1,
        (
            "Artifact chain resolution failure: "
            f"{architecture} S{seed}; "
            f"matches={len(matches)}"
        ),
    )

    return matches[0]


# ======================================================================
# CHECKPOINT AUDIT
# ======================================================================

def audit_checkpoint(
    checkpoint_path,
    architecture,
    seed,
    variant,
):

    require(
        checkpoint_path.exists(),
        f"Missing checkpoint: {checkpoint_path}",
    )

    ckpt = torch_load(
        checkpoint_path
    )

    require(
        isinstance(ckpt, dict),
        "Checkpoint is not dict.",
    )

    require(
        ckpt.get("condition")
        == architecture,
        "Architecture mismatch.",
    )

    require(
        int(ckpt.get("seed"))
        == int(seed),
        "Seed mismatch.",
    )

    require(
        int(ckpt.get("epoch"))
        == 3,
        "Final epoch is not 3.",
    )

    require(
        ckpt.get("e11_ablation")
        == variant,
        "Ablation metadata mismatch.",
    )

    require(
        ckpt.get(
            "e11_semantic_lock_sha256"
        )
        == EXPECTED_SEMANTIC_LOCK_SHA,
        "Semantic-lock mismatch.",
    )

    require(
        ckpt.get(
            "e11_artifact_manifest_sha256"
        )
        == EXPECTED_ARTIFACT_MANIFEST_SHA,
        "Artifact-manifest mismatch.",
    )


    sem = ckpt.get(
        "e11_effective_semantics"
    )

    require(
        isinstance(sem, dict),
        "Effective semantics missing.",
    )

    expected = expected_semantics(
        variant
    )


    require(
        int(sem["critic_steps"])
        == expected["critic_steps"],
        "critic_steps mismatch.",
    )


    for key in [
        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
    ]:

        require(
            abs(
                float(sem[key])
                - float(expected[key])
            )
            < 1e-12,
            f"{key} mismatch.",
        )


    require(
        sem["gate_trainable"]
        is expected["gate_trainable"],
        "gate_trainable mismatch.",
    )


    require(
        ckpt.get(
            "legacy_test_used"
        ) is False,
        "Legacy-test violation.",
    )

    require(
        ckpt.get(
            "validation_used_for_selection"
        ) is False,
        "Validation-selection violation.",
    )

    require(
        ckpt.get(
            "post_test_retuning"
        ) is False,
        "Post-test retuning violation.",
    )

    require(
        ckpt.get(
            "e11_project2_used"
        ) is False,
        "Project2 violation.",
    )

    require(
        ckpt.get(
            "e11_old_e10_used"
        ) is False,
        "Old E10 violation.",
    )


    chain = get_chain(
        architecture,
        seed,
    )


    # ==============================================================
    # Strong behavioral checks for frozen critic variants
    # ==============================================================

    if variant in {
        "NOADV",
        "FIXEDCRITIC",
    }:

        require(
            ckpt.get(
                "e11_zero_step_critic_diagnostics"
            )
            == "frozen_main_forward_only",
            (
                "Zero-step critic diagnostic "
                "metadata missing."
            ),
        )

        initial_critic = torch_load(
            Path(
                chain[
                    "initial_critic"
                ][
                    "canonical_path"
                ]
            )
        )

        initial_state = (
            initial_critic[
                "model_state_dict"
            ]
        )

        final_state = (
            ckpt[
                "critic_state_dict"
            ]
        )

        require(
            state_dict_equal(
                initial_state,
                final_state,
            ),
            (
                f"{variant}: critic changed "
                "despite frozen-critic semantics."
            ),
        )


    # ==============================================================
    # Strong behavioral check for FROZENGATE
    # ==============================================================

    if variant == "FROZENGATE":

        require(
            ckpt.get(
                "e11_gate_in_optimizer"
            ) is False,
            (
                "FROZENGATE gate entered "
                "optimizer."
            ),
        )

        initial_gate_ckpt = torch_load(
            Path(
                chain[
                    "gate"
                ][
                    "canonical_path"
                ]
            )
        )

        initial_gate = (
            initial_gate_ckpt[
                "gate_logits"
            ]
            .cpu()
        )

        final_gate = (
            ckpt[
                "gate_logits"
            ]
            .cpu()
        )

        require(
            torch.equal(
                initial_gate,
                final_gate,
            ),
            "FROZENGATE gate tensor changed.",
        )


    return ckpt


# ======================================================================
# PRE-FLIGHT
# ======================================================================

print("=" * 150)
print(
    "E11_09 — FINAL CURRENT ADV-v2 "
    "ABLATION TRAINING — MAX 3 AT A TIME"
)
print("=" * 150)


require(
    MAX_PARALLEL == 3,
    "MAX_PARALLEL must be 3.",
)

require(
    sha256_file(SOURCE_LOCK)
    == EXPECTED_SOURCE_LOCK_SHA,
    "Source-lock SHA mismatch.",
)

require(
    sha256_file(SEMANTIC_LOCK)
    == EXPECTED_SEMANTIC_LOCK_SHA,
    "Semantic-lock SHA mismatch.",
)

require(
    sha256_file(ARTIFACT_MANIFEST)
    == EXPECTED_ARTIFACT_MANIFEST_SHA,
    "Artifact-manifest SHA mismatch.",
)


expected_trainer_sha = (
    read_trainer_sha()
)

actual_trainer_sha = (
    sha256_file(TRAINER)
)

require(
    actual_trainer_sha
    == expected_trainer_sha,
    "Trainer SHA mismatch.",
)


require(
    sha256_file(
        PROMOTED_FROZENGATE
    )
    == EXPECTED_PROMOTED_FROZENGATE_SHA,
    "Promoted FROZENGATE SHA mismatch.",
)


audit_checkpoint(
    PROMOTED_FROZENGATE,
    "GPT2_DECODER_ONLY",
    42,
    "FROZENGATE",
)


print(
    "SOURCE LOCK                    : PASS"
)

print(
    "SEMANTIC LOCK                  : PASS"
)

print(
    "ARTIFACT MANIFEST              : PASS"
)

print(
    "TRAINER V003 SHA               : PASS"
)

print(
    "PROMOTED FROZENGATE SHA        : PASS"
)

print(
    "PROMOTED FROZENGATE AUDIT      : PASS"
)

print(
    "MAX PARALLEL PROCESSES         : 3"
)

print(
    "NEXT-BATCH-ON-FAIL             : DISABLED"
)

print(
    "FULL RETRAINED                 : FALSE"
)

print(
    "LEGACY TEST USED               : FALSE"
)

print("=" * 150)


# ======================================================================
# BUILD FINAL 30-ENDPOINT PLAN
# ======================================================================

plan = []

for architecture in ARCHITECTURES:

    for seed in SEEDS:

        for variant in VARIANTS:

            promoted = (
                architecture
                == "GPT2_DECODER_ONLY"
                and
                seed == 42
                and
                variant == "FROZENGATE"
            )


            if promoted:

                output_dir = (
                    PROMOTED_FROZENGATE.parent
                )

                checkpoint = (
                    PROMOTED_FROZENGATE
                )

            else:

                output_dir = (
                    RUNROOT
                    / architecture
                    / f"S{seed}"
                    / variant
                )

                checkpoint = (
                    output_dir
                    / "selected_adaptive_epoch03.pt"
                )


            plan.append({

                "architecture":
                    architecture,

                "seed":
                    seed,

                "variant":
                    variant,

                "promoted":
                    promoted,

                "output_dir":
                    str(output_dir),

                "checkpoint":
                    str(checkpoint),
            })


require(
    len(plan) == 30,
    "Final plan is not 30 endpoints.",
)

require(
    sum(
        int(row["promoted"])
        for row in plan
    ) == 1,
    "Exactly one promoted endpoint required.",
)


train_plan = [
    row
    for row in plan
    if not row["promoted"]
]


require(
    len(train_plan) == 29,
    "Expected 29 V003 training endpoints.",
)


print(
    "TOTAL FINAL ENDPOINTS          : 30"
)

print(
    "PROMOTED V003 FROZENGATE       : 1"
)

print(
    "V003 ENDPOINTS TO TRAIN        : 29"
)

print(
    "V002 NOADV DRYRUN USED AS FINAL: FALSE"
)


# ======================================================================
# OUTPUT DIRECTORIES
# ======================================================================

RUNROOT.mkdir(
    parents=True,
    exist_ok=True,
)

LOGROOT.mkdir(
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
# ONE ENDPOINT
# ======================================================================

def run_endpoint(
    global_index,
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

    output_dir = Path(
        row[
            "output_dir"
        ]
    )

    checkpoint = Path(
        row[
            "checkpoint"
        ]
    )


    label = (
        f"{architecture} | "
        f"S{seed} | "
        f"{variant}"
    )


    # ----------------------------------------------------------
    # Restart-safe complete endpoint
    # ----------------------------------------------------------

    if checkpoint.exists():

        audit_checkpoint(
            checkpoint,
            architecture,
            seed,
            variant,
        )

        safe_print(
            f"[{global_index:02d}/29] "
            f"AUDITED EXISTING | {label}"
        )

        return {
            "status":
                "AUDITED_EXISTING",
            **row,
        }


    # ----------------------------------------------------------
    # Partial output is forbidden
    # ----------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing = list(
        output_dir.iterdir()
    )

    require(
        len(existing) == 0,
        (
            "Non-empty incomplete endpoint "
            "directory detected:\n"
            f"{output_dir}\n"
            f"{existing}"
        ),
    )


    log_path = (
        LOGROOT
        / (
            f"{architecture}_"
            f"S{seed}_"
            f"{variant}.log"
        )
    )


    env = os.environ.copy()

    env[
        "E11_ABLATION"
    ] = variant


    command = [
        sys.executable,
        str(TRAINER),

        "--condition",
        architecture,

        "--seed",
        str(seed),

        "--output-dir",
        str(output_dir),
    ]


    safe_print(
        f"[{global_index:02d}/29] "
        f"START | {label}"
    )


    with open(
        log_path,
        "w",
    ) as log:

        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )


        require(
            process.stdout
            is not None,
            "Training stdout unavailable.",
        )


        for line in process.stdout:

            log.write(
                line
            )

            log.flush()


            safe_print(
                (
                    f"[{global_index:02d}/29 "
                    f"{architecture} "
                    f"S{seed} "
                    f"{variant}] "
                    f"{line.rstrip()}"
                )
            )


        return_code = (
            process.wait()
        )


    require(
        return_code == 0,
        (
            f"Training failed: {label}\n"
            f"log={log_path}\n"
            f"return_code={return_code}"
        ),
    )


    require(
        checkpoint.exists(),
        (
            "Training returned success but "
            f"checkpoint is missing: {checkpoint}"
        ),
    )


    audit_checkpoint(
        checkpoint,
        architecture,
        seed,
        variant,
    )


    safe_print(
        f"[{global_index:02d}/29] "
        f"PASS | {label}"
    )


    return {
        "status":
            "TRAINED_AND_AUDITED",
        **row,
    }


# ======================================================================
# BATCH-OF-3 EXECUTION
# ======================================================================

indexed_plan = list(
    enumerate(
        train_plan,
        start=1,
    )
)


batches = [

    indexed_plan[
        i:i + MAX_PARALLEL
    ]

    for i in range(
        0,
        len(indexed_plan),
        MAX_PARALLEL,
    )
]


results = []


print()
print("=" * 150)
print(
    "BEGIN BATCHED PARALLEL TRAINING"
)
print("=" * 150)

print(
    "BATCH SIZE / MAX CONCURRENCY   : 3"
)

print(
    "NUMBER OF BATCHES              :",
    len(batches),
)

print("=" * 150)


for batch_number, batch in enumerate(
    batches,
    start=1,
):

    print()
    print("=" * 150)

    print(
        f"BATCH {batch_number:02d}/"
        f"{len(batches):02d}"
    )

    print(
        "JOBS:",
        [
            (
                row["architecture"],
                row["seed"],
                row["variant"],
            )
            for _, row in batch
        ],
    )

    print("=" * 150)


    batch_results = []

    batch_errors = []


    # Only this batch is submitted.
    # Therefore no fourth job can start before
    # every job in this batch has completed.
    with ThreadPoolExecutor(
        max_workers=len(batch)
    ) as executor:

        futures = {

            executor.submit(
                run_endpoint,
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
            futures
        ):

            index, row = (
                futures[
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

                    "error":
                        repr(exc),
                })


    # ----------------------------------------------------------
    # Fail closed BEFORE next batch
    # ----------------------------------------------------------

    if batch_errors:

        print()
        print("!" * 150)

        print(
            f"BATCH {batch_number:02d} FAILED"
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

        print("!" * 150)

        raise RuntimeError(
            (
                "E11 batch failed. "
                "No subsequent batch launched."
            )
        )


    require(
        len(batch_results)
        == len(batch),
        (
            "Batch result count mismatch."
        ),
    )


    results.extend(
        batch_results
    )


    print()
    print(
        f"BATCH {batch_number:02d} "
        f"AUDIT: PASS "
        f"({len(batch_results)}/"
        f"{len(batch)})"
    )


# ======================================================================
# ALL 29 V003 ENDPOINTS COMPLETE
# ======================================================================

require(
    len(results) == 29,
    (
        f"Expected 29 V003 endpoints; "
        f"got {len(results)}"
    ),
)


# ======================================================================
# FINAL 30-ENDPOINT AUDIT
# ======================================================================

final_rows = []


for row in plan:

    checkpoint = Path(
        row[
            "checkpoint"
        ]
    )

    ckpt = audit_checkpoint(
        checkpoint,
        row[
            "architecture"
        ],
        int(
            row[
                "seed"
            ]
        ),
        row[
            "variant"
        ],
    )


    final_rows.append({

        **row,

        "checkpoint_sha256":
            sha256_file(
                checkpoint
            ),

        "epoch":
            int(
                ckpt[
                    "epoch"
                ]
            ),

        "status":
            "PASS",
    })


require(
    len(final_rows) == 30,
    "Final audit count != 30.",
)


# ======================================================================
# FINAL MANIFEST
# ======================================================================

manifest = {

    "experiment":
        "E11",

    "stage":
        "E11_09_FINAL_CURRENT_ADVV2_ABLATIONS",

    "version":
        "V001",

    "max_parallel_training_processes":
        3,

    "scheduler":
        (
            "batch_of_3_wait_and_audit_"
            "before_next_batch"
        ),

    "trainer_v003":
        str(TRAINER),

    "trainer_v003_sha256":
        actual_trainer_sha,

    "source_lock_sha256":
        EXPECTED_SOURCE_LOCK_SHA,

    "semantic_lock_sha256":
        EXPECTED_SEMANTIC_LOCK_SHA,

    "artifact_manifest_sha256":
        EXPECTED_ARTIFACT_MANIFEST_SHA,

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants":
        VARIANTS,

    "total_final_ablation_endpoints":
        30,

    "promoted_frozengate_v003":
        1,

    "trained_or_audited_with_v003":
        29,

    "v002_noadv_dryrun_used_as_final":
        False,

    "full_reference_retrained":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "validation_used_for_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "old_e10_used":
        False,

    "endpoints":
        final_rows,
}


FINAL_MANIFEST.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


manifest_sha = sha256_file(
    FINAL_MANIFEST
)


FINAL_MANIFEST.with_suffix(
    ".sha256"
).write_text(
    (
        f"{manifest_sha}  "
        f"{FINAL_MANIFEST.name}\n"
    )
)


# ======================================================================
# FINAL
# ======================================================================

print()
print("=" * 150)
print(
    "E11_09 FINAL TRAINING AUDIT"
)
print("=" * 150)

print(
    "MAX CONCURRENT PROCESSES       : 3"
)

print(
    "SCHEDULER                      : BATCH-OF-3"
)

print(
    "FAIL-CLOSED BETWEEN BATCHES    : TRUE"
)

print(
    "FINAL ABLATION ENDPOINTS       : 30/30"
)

print(
    "PROMOTED V003 FROZENGATE       : 1"
)

print(
    "V003 TRAINED/AUDITED ENDPOINTS : 29/29"
)

print(
    "GPT2 ENDPOINTS                 : 15/15"
)

print(
    "BART ENDPOINTS                 : 15/15"
)

print(
    "NOADV                          : 6/6"
)

print(
    "FIXEDCRITIC                    : 6/6"
)

print(
    "NOREF                          : 6/6"
)

print(
    "FROZENGATE                     : 6/6"
)

print(
    "NONORM                         : 6/6"
)

print(
    "V002 NOADV DRYRUN USED FINAL   : FALSE"
)

print(
    "FULL REFERENCES RETRAINED      : FALSE"
)

print(
    "ARCH-SPECIFIC RETUNING         : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING         : FALSE"
)

print(
    "VALIDATION MODEL SELECTION     : FALSE"
)

print(
    "LEGACY TEST USED               : FALSE"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print(
    "OLD E10 USED                   : FALSE"
)

print()
print(
    "FINAL MANIFEST:"
)

print(
    FINAL_MANIFEST
)

print()
print(
    "FINAL MANIFEST SHA256:"
)

print(
    manifest_sha
)

print()
print("=" * 150)
print(
    "FINAL: E11 CURRENT ADV-v2 "
    "ABLATION TRAINING COMPLETE"
)
print("=" * 150)
