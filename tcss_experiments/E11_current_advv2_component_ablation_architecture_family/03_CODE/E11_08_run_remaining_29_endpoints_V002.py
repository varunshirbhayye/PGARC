#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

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
    / "E11_05_train_current_advv2_ablation_from_E9_V002.py"
)

TRAINER_SHA_FILE = (
    E11
    / "03_CODE"
    / "E11_05_train_current_advv2_ablation_from_E9_V002.sha256"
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

DRYRUN = (
    E11
    / "04_RUNS"
    / "E11_06_SINGLE_ENDPOINT_DRYRUN_V002"
    / "GPT2_DECODER_ONLY"
    / "S42"
    / "NOADV"
    / "selected_adaptive_epoch03.pt"
)

RUNROOT = (
    E11
    / "04_RUNS"
    / "E11_08_CURRENT_ADVV2_ABLATIONS_V001"
)

LOGROOT = (
    E11
    / "logs"
    / "E11_08_CURRENT_ADVV2_ABLATIONS_V001"
)

MANIFEST_OUT = (
    E11
    / "04_RUNS"
    / "E11_08_ENDPOINT_MANIFEST_V002.json"
)


# ======================================================================
# LOCKED SHAS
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

EXPECTED_DRYRUN_SHA = (
    "5adac863cd26c63511fe223f01059bec"
    "01d479232b94c6bfd22090f37c1e2638"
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


def load_expected_trainer_sha():

    require(
        TRAINER_SHA_FILE.exists(),
        (
            "Missing trainer SHA file: "
            f"{TRAINER_SHA_FILE}"
        ),
    )

    text = (
        TRAINER_SHA_FILE
        .read_text()
        .strip()
    )

    parts = text.split()

    require(
        len(parts) >= 1,
        "Trainer SHA file malformed.",
    )

    sha = parts[0]

    require(
        len(sha) == 64,
        "Trainer SHA length invalid.",
    )

    return sha


def assert_equal_states(
    initial_state,
    final_state,
):

    require(
        set(initial_state.keys())
        == set(final_state.keys()),
        "Critic state keys changed.",
    )

    for key in initial_state:

        require(
            torch.equal(
                initial_state[key].cpu(),
                final_state[key].cpu(),
            ),
            (
                "NOADV critic parameter changed: "
                f"{key}"
            ),
        )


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


def audit_checkpoint(
    path,
    arch,
    seed,
    variant,
):

    require(
        path.exists(),
        f"Missing checkpoint: {path}",
    )

    ckpt = torch_load(path)

    require(
        isinstance(ckpt, dict),
        f"Invalid checkpoint: {path}",
    )

    require(
        ckpt.get("condition")
        == arch,
        (
            f"{arch} S{seed} {variant}: "
            "architecture mismatch."
        ),
    )

    require(
        int(ckpt.get("seed"))
        == seed,
        (
            f"{arch} S{seed} {variant}: "
            "seed mismatch."
        ),
    )

    require(
        int(ckpt.get("epoch"))
        == 3,
        (
            f"{arch} S{seed} {variant}: "
            "epoch != 3."
        ),
    )

    require(
        ckpt.get("e11_ablation")
        == variant,
        (
            f"{arch} S{seed}: "
            "wrong ablation metadata."
        ),
    )

    require(
        ckpt.get(
            "e11_semantic_lock_sha256"
        )
        == EXPECTED_SEMANTIC_LOCK_SHA,
        (
            f"{arch} S{seed} {variant}: "
            "semantic lock mismatch."
        ),
    )

    require(
        ckpt.get(
            "e11_artifact_manifest_sha256"
        )
        == EXPECTED_ARTIFACT_MANIFEST_SHA,
        (
            f"{arch} S{seed} {variant}: "
            "artifact lock mismatch."
        ),
    )

    sem = ckpt.get(
        "e11_effective_semantics"
    )

    require(
        isinstance(sem, dict),
        "Missing effective semantics.",
    )

    expected = expected_semantics(
        variant
    )

    require(
        int(sem["critic_steps"])
        == expected["critic_steps"],
        (
            f"{arch} S{seed} {variant}: "
            "critic_steps mismatch."
        ),
    )

    for key in [
        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
    ]:

        require(
            abs(
                float(sem[key])
                - expected[key]
            )
            < 1e-12,
            (
                f"{arch} S{seed} {variant}: "
                f"{key} mismatch."
            ),
        )

    require(
        sem["gate_trainable"]
        is expected["gate_trainable"],
        (
            f"{arch} S{seed} {variant}: "
            "gate trainability mismatch."
        ),
    )

    require(
        ckpt.get(
            "validation_used_for_selection"
        )
        is False,
        "Validation-selection violation.",
    )

    require(
        ckpt.get(
            "legacy_test_used"
        )
        is False,
        "Legacy-test violation.",
    )

    require(
        ckpt.get(
            "post_test_retuning"
        )
        is False,
        "Post-test retuning violation.",
    )

    require(
        ckpt.get(
            "e11_project2_used"
        )
        is False,
        "Project2 violation.",
    )

    require(
        ckpt.get(
            "e11_old_e10_used"
        )
        is False,
        "Old E10 violation.",
    )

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
                f"{variant}: zero-step diagnostic "
                "metadata missing."
            ),
        )

    return ckpt


# ======================================================================
# PRE-FLIGHT
# ======================================================================

print("=" * 150)
print(
    "E11_08 — RUN REMAINING 29 CURRENT "
    "ADV-v2 COMPONENT-ABLATION ENDPOINTS"
)
print("=" * 150)


require(
    sha256_file(SOURCE_LOCK)
    == EXPECTED_SOURCE_LOCK_SHA,
    "E11 source lock SHA mismatch.",
)

require(
    sha256_file(SEMANTIC_LOCK)
    == EXPECTED_SEMANTIC_LOCK_SHA,
    "E11 semantic lock SHA mismatch.",
)

require(
    sha256_file(ARTIFACT_MANIFEST)
    == EXPECTED_ARTIFACT_MANIFEST_SHA,
    "Artifact manifest SHA mismatch.",
)


expected_trainer_sha = (
    load_expected_trainer_sha()
)

actual_trainer_sha = (
    sha256_file(TRAINER)
)

require(
    actual_trainer_sha
    == expected_trainer_sha,
    (
        "Trainer has changed since "
        "its V002 SHA was written."
    ),
)


require(
    sha256_file(DRYRUN)
    == EXPECTED_DRYRUN_SHA,
    "Verified dry-run checkpoint SHA changed.",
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
    "TRAINER SHA                    : PASS"
)

print(
    "VERIFIED DRY-RUN SHA           : PASS"
)


# ======================================================================
# STRONG DRY-RUN RE-AUDIT
# ======================================================================

manifest = json.loads(
    ARTIFACT_MANIFEST.read_text()
)

chain = None

for row in manifest["chains"]:

    if (
        row["architecture"]
        == "GPT2_DECODER_ONLY"
        and
        int(row["seed"]) == 42
    ):

        chain = row
        break

require(
    chain is not None,
    "GPT2 S42 artifact chain missing.",
)


dry_ckpt = audit_checkpoint(
    DRYRUN,
    "GPT2_DECODER_ONLY",
    42,
    "NOADV",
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

initial_state = initial_critic.get(
    "model_state_dict"
)

final_state = dry_ckpt.get(
    "critic_state_dict"
)

require(
    isinstance(initial_state, dict),
    "Initial critic state missing.",
)

require(
    isinstance(final_state, dict),
    "Dry-run critic state missing.",
)

assert_equal_states(
    initial_state,
    final_state,
)


print(
    "DRY-RUN SEMANTICS             : PASS"
)

print(
    "DRY-RUN CRITIC UNCHANGED      : PASS"
)

print(
    "DRY-RUN PROMOTED AS ENDPOINT  : TRUE"
)


# ======================================================================
# BUILD EXACT 30-CELL PLAN
# ======================================================================

plan = []

for arch in ARCHITECTURES:

    for seed in SEEDS:

        for variant in VARIANTS:

            promoted = (
                arch
                == "GPT2_DECODER_ONLY"
                and
                seed == 42
                and
                variant == "NOADV"
            )

            if promoted:

                final_checkpoint = (
                    DRYRUN
                )

                output_dir = (
                    DRYRUN.parent
                )

            else:

                output_dir = (
                    RUNROOT
                    / arch
                    / f"S{seed}"
                    / variant
                )

                final_checkpoint = (
                    output_dir
                    / "selected_adaptive_epoch03.pt"
                )

            plan.append({

                "architecture":
                    arch,

                "seed":
                    seed,

                "variant":
                    variant,

                "promoted_dryrun":
                    promoted,

                "output_dir":
                    str(output_dir),

                "final_checkpoint":
                    str(final_checkpoint),
            })


require(
    len(plan) == 30,
    f"Plan contains {len(plan)} cells, not 30.",
)

require(
    sum(
        row["promoted_dryrun"]
        for row in plan
    ) == 1,
    "Expected exactly one promoted dry-run.",
)


new_plan = [
    row
    for row in plan
    if not row[
        "promoted_dryrun"
    ]
]

require(
    len(new_plan) == 29,
    "Expected 29 new training cells.",
)


print(
    "TOTAL ABLATION CELLS           : 30"
)

print(
    "PROMOTED VERIFIED DRY-RUN      : 1"
)

print(
    "NEW TRAINING CELLS             : 29"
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
    "LEGACY TEST USED               : FALSE"
)

print("=" * 150)


# ======================================================================
# TRAIN REMAINING 29
#
# PARALLELISM POLICY:
# Maximum THREE training subprocesses are allowed concurrently.
#
# This changes ONLY scheduling.
#
# It does NOT change:
#   - architecture
#   - seed
#   - ablation
#   - optimizer
#   - loss
#   - epochs
#   - model initialization
#   - checkpoint selection
#   - probe protocol
# ======================================================================

MAX_PARALLEL = 3

require(
    MAX_PARALLEL == 3,
    "E11 launcher parallelism must be exactly 3.",
)


RUNROOT.mkdir(
    parents=True,
    exist_ok=True,
)

LOGROOT.mkdir(
    parents=True,
    exist_ok=True,
)


console_lock = (
    threading.Lock()
)


def safe_print(*args, **kwargs):

    with console_lock:

        print(
            *args,
            **kwargs,
            flush=True,
        )


def run_one_endpoint(
    index,
    row,
):

    arch = row[
        "architecture"
    ]

    seed = int(
        row["seed"]
    )

    variant = row[
        "variant"
    ]

    output_dir = Path(
        row["output_dir"]
    )

    final_checkpoint = Path(
        row["final_checkpoint"]
    )


    label = (
        f"{arch} | "
        f"S{seed} | "
        f"{variant}"
    )


    safe_print()
    safe_print(
        "=" * 150
    )

    safe_print(
        f"[{index:02d}/29] START | "
        f"{label}"
    )

    safe_print(
        "=" * 150
    )


    # ----------------------------------------------------------
    # Restart safety
    # ----------------------------------------------------------

    if final_checkpoint.exists():

        audit_checkpoint(
            final_checkpoint,
            arch,
            seed,
            variant,
        )

        safe_print(
            f"[{index:02d}/29] "
            f"SKIP AUDITED COMPLETE | "
            f"{label}"
        )

        return {

            "index":
                index,

            "architecture":
                arch,

            "seed":
                seed,

            "variant":
                variant,

            "status":
                "AUDITED_EXISTING",
        }


    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    existing = list(
        output_dir.iterdir()
    )


    require(
        not existing,
        (
            "Incomplete/non-empty output "
            "directory detected. "
            "Refusing overwrite:\n"
            f"{output_dir}\n"
            f"Contents={existing}"
        ),
    )


    log_path = (
        LOGROOT
        / (
            f"{arch}_"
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
        arch,

        "--seed",
        str(seed),

        "--output-dir",
        str(output_dir),
    ]


    safe_print(
        f"[{index:02d}/29] "
        f"OUTPUT  | {output_dir}"
    )

    safe_print(
        f"[{index:02d}/29] "
        f"LOG     | {log_path}"
    )


    # ----------------------------------------------------------
    # Launch one training subprocess
    # ----------------------------------------------------------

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
            (
                f"stdout unavailable: "
                f"{label}"
            ),
        )


        for line in process.stdout:

            log.write(
                line
            )

            log.flush()


            # Prefix terminal output so that three
            # simultaneous runs remain distinguishable.
            safe_print(
                (
                    f"[{index:02d}/29 "
                    f"{arch} "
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
            f"Training failed:\n"
            f"{label}\n"
            f"return_code={return_code}\n"
            f"log={log_path}"
        ),
    )


    require(
        final_checkpoint.exists(),
        (
            "Training finished successfully "
            "but final checkpoint is missing:\n"
            f"{final_checkpoint}"
        ),
    )


    # ----------------------------------------------------------
    # Immediate semantic audit
    # ----------------------------------------------------------

    audit_checkpoint(
        final_checkpoint,
        arch,
        seed,
        variant,
    )


    safe_print(
        f"[{index:02d}/29] "
        f"ENDPOINT AUDIT PASS | "
        f"{label}"
    )


    return {

        "index":
            index,

        "architecture":
            arch,

        "seed":
            seed,

        "variant":
            variant,

        "status":
            "TRAINED_AND_AUDITED",
    }


# ======================================================================
# THREE-WORKER EXECUTION
# ======================================================================

safe_print()
safe_print(
    "=" * 150
)

safe_print(
    "E11 PARALLEL EXECUTION"
)

safe_print(
    "=" * 150
)

safe_print(
    "MAX PARALLEL TRAINING PROCESSES : 3"
)

safe_print(
    "TOTAL NEW TRAINING CELLS        : 29"
)

safe_print(
    "MODEL/LOSS CHANGES              : FALSE"
)

safe_print(
    "ARCH-SPECIFIC RETUNING          : FALSE"
)

safe_print(
    "SEED-SPECIFIC RETUNING          : FALSE"
)

safe_print(
    "=" * 150
)


results = []

errors = []


executor = ThreadPoolExecutor(
    max_workers=MAX_PARALLEL
)


future_map = {

    executor.submit(
        run_one_endpoint,
        index,
        row,
    ):
        (
            index,
            row,
        )

    for index, row in enumerate(
        new_plan,
        start=1,
    )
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

        result = (
            future.result()
        )

        results.append(
            result
        )

    except Exception as exc:

        errors.append({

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


        safe_print()
        safe_print(
            "!" * 150
        )

        safe_print(
            f"[{index:02d}/29] FAILED | "
            f"{row['architecture']} | "
            f"S{row['seed']} | "
            f"{row['variant']}"
        )

        safe_print(
            repr(exc)
        )

        safe_print(
            "!" * 150
        )


# Allow already-running workers to finish.
# No additional workers beyond 3 were ever active.
executor.shutdown(
    wait=True
)


require(
    not errors,
    (
        "One or more E11 endpoints failed.\n"
        + json.dumps(
            errors,
            indent=2,
        )
    ),
)


require(
    len(results) == 29,
    (
        "Expected 29 completed/audited "
        f"jobs; received {len(results)}"
    ),
)


safe_print()
safe_print(
    "=" * 150
)

safe_print(
    "PARALLEL TRAINING STAGE COMPLETE"
)

safe_print(
    "=" * 150
)

safe_print(
    "MAX CONCURRENT PROCESSES        : 3"
)

safe_print(
    "COMPLETED/AUDITED JOBS          : 29/29"
)

safe_print(
    "FAILED JOBS                     : 0"
)

safe_print(
    "=" * 150
)


# ======================================================================
# FINAL 30-CELL AUDIT
# ======================================================================

final_rows = []

for row in plan:

    path = Path(
        row[
            "final_checkpoint"
        ]
    )

    ckpt = audit_checkpoint(
        path,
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
            sha256_file(path),

        "epoch":
            int(
                ckpt["epoch"]
            ),

        "status":
            "PASS",
    })


require(
    len(final_rows) == 30,
    "Final endpoint count != 30.",
)


# ======================================================================
# WRITE ENDPOINT MANIFEST
# ======================================================================

manifest_out = {

    "experiment":
        "E11",

    "stage":
        "E11_08_CURRENT_ADVV2_ABLATION_TRAINING",

    "version":
        "V002",

    "trainer":
        str(TRAINER),

    "trainer_sha256":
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

    "total_ablation_endpoints":
        30,

    "promoted_dryrun_endpoints":
        1,

    "newly_trained_endpoints":
        29,

    "max_parallel_training_processes":
        3,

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


MANIFEST_OUT.write_text(
    json.dumps(
        manifest_out,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


manifest_sha = sha256_file(
    MANIFEST_OUT
)


(
    MANIFEST_OUT.parent
    / "E11_08_ENDPOINT_MANIFEST_V002.sha256"
).write_text(
    f"{manifest_sha}  "
    f"{MANIFEST_OUT.name}\n"
)


print()
print("=" * 150)
print(
    "E11_08 FINAL TRAINING AUDIT"
)
print("=" * 150)

print(
    "TOTAL ABLATION ENDPOINTS       : 30/30"
)

print(
    "VERIFIED DRY-RUN PROMOTED      : 1"
)

print(
    "NEW ENDPOINTS TRAINED/AUDITED  : 29/29"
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
    "ENDPOINT MANIFEST:"
)

print(
    MANIFEST_OUT
)

print()
print(
    "ENDPOINT MANIFEST SHA256:"
)

print(
    manifest_sha
)

print()
print("=" * 150)
print(
    "FINAL: E11 CURRENT ADV-v2 "
    "COMPONENT-ABLATION TRAINING PASS"
)
print("=" * 150)
