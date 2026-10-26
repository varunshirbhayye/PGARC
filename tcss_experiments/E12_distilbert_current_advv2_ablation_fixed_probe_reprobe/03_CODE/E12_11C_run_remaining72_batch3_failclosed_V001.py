#!/usr/bin/env python3

from pathlib import Path
import concurrent.futures
import hashlib
import importlib.util
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

RUNNER = (
    E12
    / "03_CODE"
    / "E12_11B_run_new75_fixed_external_attackers_V001.py"
)

LOCK = (
    E12
    / "00_PROTOCOL"
    / "E12_11A_NEW75_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)

PILOT_STATUS = (
    E12
    / "07_SUMMARY"
    / "E12_11B_PILOT3_STATUS_V001.json"
)

PROGRESS = (
    E12
    / "07_SUMMARY"
    / "E12_11C_REMAINING72_BATCH3_STATUS_V001.json"
)


EXPECTED_RUNNER_SHA = (
    "d0f6f293a6bbe6dcb78ecc8a57bdc969d372dd284e24cfa56e91e80c0901b54f"
)

EXPECTED_LOCK_SHA = (
    "914f4ee45606652d1ad72a36137393bd5f73fd668bebbabbecac285172b1ec4d"
)

EXPECTED_PILOT_STATUS_SHA = (
    "3679e2be73810eeb73d59480e6993dcb440034138de4a4fce1d8b7f8c7cedca5"
)

MAX_CONCURRENT = 3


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


def import_runner():

    spec = importlib.util.spec_from_file_location(
        "e12_11b_locked_runner",
        RUNNER,
    )

    require(
        spec is not None
        and spec.loader is not None,
        "Could not import locked E12_11B runner.",
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def write_progress(payload):

    PROGRESS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROGRESS.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


print("=" * 130)
print(
    "E12_11C V001 — REMAINING 72 ATTACKS "
    "STRICT BATCH-OF-3 FAIL-CLOSED"
)
print("=" * 130)


# =====================================================================
# Frozen upstream identities
# =====================================================================

require(
    RUNNER.exists(),
    "E12_11B locked runner missing.",
)

require(
    sha256_file(RUNNER)
    == EXPECTED_RUNNER_SHA,
    "E12_11B runner SHA changed.",
)

require(
    LOCK.exists(),
    "E12_11A protocol lock missing.",
)

require(
    sha256_file(LOCK)
    == EXPECTED_LOCK_SHA,
    "E12_11A protocol lock SHA changed.",
)

require(
    PILOT_STATUS.exists(),
    "Pilot status missing.",
)

require(
    sha256_file(PILOT_STATUS)
    == EXPECTED_PILOT_STATUS_SHA,
    "Pilot status SHA changed.",
)


protocol = json.loads(
    LOCK.read_text()
)

pilot = json.loads(
    PILOT_STATUS.read_text()
)


require(
    protocol["status"] == "PASS",
    "E12_11A status != PASS.",
)

require(
    protocol["new_attack_cells"] == 75,
    "Protocol does not contain 75 cells.",
)

require(
    protocol[
        "maximum_concurrent_attacker_subprocesses"
    ] == 3,
    "Protocol concurrency != 3.",
)

require(
    pilot["mode"] == "pilot",
    "Pilot status mode mismatch.",
)

require(
    pilot["requested_cells"] == 3,
    "Pilot requested count != 3.",
)

require(
    pilot["completed_cells"] == 3,
    "Pilot completed count != 3.",
)

require(
    pilot["failed_cells"] == 0,
    "Pilot contains failures.",
)


print("E12_11B RUNNER SHA           : PASS")
print("E12_11A PROTOCOL LOCK        : PASS")
print("PILOT STATUS SHA             : PASS")
print("PILOT COMPLETION             : 3/3 PASS")


# =====================================================================
# Import the already validated attack implementation
# =====================================================================

runner = import_runner()


# =====================================================================
# Freeze pilot cells and remaining matrix
# =====================================================================

pilot_keys = {
    ("NOADV", 42, "RIDGE"),
    ("NOADV", 42, "LOGREG"),
    ("NOADV", 42, "MLP2"),
}


cells = protocol["cells"]

require(
    len(cells) == 75,
    f"Expected 75 protocol cells, found {len(cells)}.",
)


remaining = [
    cell
    for cell in cells
    if (
        cell["variant"],
        int(cell["model_seed"]),
        cell["attacker"],
    )
    not in pilot_keys
]


require(
    len(remaining) == 72,
    f"Expected exactly 72 remaining cells, found {len(remaining)}.",
)


remaining_ids = [
    cell["cell_id"]
    for cell in remaining
]

require(
    len(set(remaining_ids)) == 72,
    "Duplicate remaining cell IDs.",
)


print("TOTAL LOCKED CELLS           : 75")
print("VALIDATED PILOT CELLS        : 3")
print("REMAINING CELLS              : 72")
print("BATCH SIZE                   : 3")
print("NUMBER OF BATCHES            : 24")
print("MAX CONCURRENT ATTACKERS     : 3")
print("FAILURE POLICY               : STOP AFTER FIRST FAILED BATCH")
print("ATTACKER RNG                 : 42")
print("REPRESENTATION               : ZC_FINAL_ADVV2")
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("LEGACY TEST                  : FALSE")
print()


# =====================================================================
# Fixed batches — deterministic protocol order
# =====================================================================

batches = [
    remaining[i:i + 3]
    for i in range(
        0,
        len(remaining),
        3,
    )
]

require(
    len(batches) == 24,
    f"Expected 24 batches, found {len(batches)}.",
)

require(
    all(len(batch) == 3 for batch in batches),
    "Every batch must contain exactly three cells.",
)


all_results = []
completed_batches = 0
failed_batch = None


for batch_index, batch in enumerate(
    batches,
    start=1,
):

    print()
    print("=" * 130)
    print(
        f"BATCH {batch_index:02d}/24"
    )
    print("=" * 130)

    for cell in batch:
        print(
            f"QUEUED | "
            f"{cell['variant']:12s} | "
            f"S{cell['model_seed']} | "
            f"{cell['attacker']}"
        )

    print()


    # Only this batch's three jobs are submitted.
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT
    ) as executor:

        future_map = {
            executor.submit(
                runner.run_one,
                cell,
            ):
            cell
            for cell in batch
        }

        batch_results = []

        for future in concurrent.futures.as_completed(
            future_map
        ):

            result = future.result()

            batch_results.append(
                result
            )

            if result["status"] in {
                "DONE",
                "DONE_REUSED",
            }:

                print(
                    f"{result['status']:11s} | "
                    f"{result['variant']:12s} | "
                    f"S{result['model_seed']} | "
                    f"{result['attacker']:6s} | "
                    f"P={100*result['persona_accuracy']:.4f}% | "
                    f"C={100*result['content_accuracy']:.4f}%"
                )

            else:

                print(
                    f"FAILED      | "
                    f"{result['cell_id']} | "
                    f"{result.get('error')}"
                )


    batch_results = sorted(
        batch_results,
        key=lambda x: x["cell_id"],
    )

    all_results.extend(
        batch_results
    )


    failures = [
        r
        for r in batch_results
        if r["status"] == "FAILED"
    ]


    if failures:

        failed_batch = batch_index

        write_progress({

            "experiment":
                "E12",

            "stage":
                "E12_11C",

            "version":
                "V001",

            "status":
                "FAILED",

            "runner_sha256":
                EXPECTED_RUNNER_SHA,

            "e12_11a_lock_sha256":
                EXPECTED_LOCK_SHA,

            "pilot_status_sha256":
                EXPECTED_PILOT_STATUS_SHA,

            "pilot_cells_completed":
                3,

            "remaining_cells_requested":
                72,

            "completed_batches":
                completed_batches,

            "failed_batch":
                failed_batch,

            "maximum_concurrent_attackers":
                3,

            "results":
                all_results,
        })

        print()
        print(
            f"FAIL-CLOSED: stopping after "
            f"failed batch {batch_index:02d}."
        )

        print(
            "No later batch has been submitted."
        )

        sys.exit(1)


    require(
        len(batch_results) == 3,
        (
            f"Batch {batch_index}: "
            "result count != 3."
        ),
    )


    require(
        all(
            r["status"] in {
                "DONE",
                "DONE_REUSED",
            }
            for r in batch_results
        ),
        (
            f"Batch {batch_index}: "
            "not all cells completed."
        ),
    )


    completed_batches += 1


    write_progress({

        "experiment":
            "E12",

        "stage":
            "E12_11C",

        "version":
            "V001",

        "status":
            "RUNNING",

        "runner_sha256":
            EXPECTED_RUNNER_SHA,

        "e12_11a_lock_sha256":
            EXPECTED_LOCK_SHA,

        "pilot_status_sha256":
            EXPECTED_PILOT_STATUS_SHA,

        "pilot_cells_completed":
            3,

        "remaining_cells_requested":
            72,

        "completed_batches":
            completed_batches,

        "completed_remaining_cells":
            len(all_results),

        "maximum_concurrent_attackers":
            3,

        "results":
            all_results,
    })


    print(
        f"BATCH {batch_index:02d}/24: "
        "3/3 PASS"
    )


# =====================================================================
# Final matrix audit
# =====================================================================

require(
    completed_batches == 24,
    (
        "Completed-batch count "
        f"{completed_batches} != 24."
    ),
)

require(
    len(all_results) == 72,
    (
        "Completed remaining cells "
        f"{len(all_results)} != 72."
    ),
)


done_ids = {
    r["cell_id"]
    for r in all_results
    if r["status"] in {
        "DONE",
        "DONE_REUSED",
    }
}

require(
    done_ids == set(remaining_ids),
    "Final remaining-cell matrix mismatch.",
)


new_count = sum(
    r["status"] == "DONE"
    for r in all_results
)

reused_count = sum(
    r["status"] == "DONE_REUSED"
    for r in all_results
)


final_status = {

    "experiment":
        "E12",

    "stage":
        "E12_11C",

    "version":
        "V001",

    "status":
        "PASS",

    "decision":
        "REMAINING_72_ATTACK_CELLS_COMPLETE",

    "runner":
        str(RUNNER),

    "runner_sha256":
        EXPECTED_RUNNER_SHA,

    "e12_11a_lock":
        str(LOCK),

    "e12_11a_lock_sha256":
        EXPECTED_LOCK_SHA,

    "pilot_status":
        str(PILOT_STATUS),

    "pilot_status_sha256":
        EXPECTED_PILOT_STATUS_SHA,

    "validated_pilot_cells":
        3,

    "remaining_cells":
        72,

    "completed_remaining_cells":
        72,

    "newly_executed_remaining_cells":
        new_count,

    "reused_valid_remaining_cells":
        reused_count,

    "total_new_ablation_attack_cells_complete":
        75,

    "full_cells_reused":
        15,

    "total_final_evaluation_cells":
        90,

    "batches":
        24,

    "batch_size":
        3,

    "maximum_concurrent_attackers":
        3,

    "failure_policy":
        "FAIL_CLOSED_AFTER_EACH_THREE_CELL_BATCH",

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "model_training":
        False,

    "hyperparameter_retuning":
        False,

    "validation_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "e10_used":
        False,

    "results":
        sorted(
            all_results,
            key=lambda x: x["cell_id"],
        ),
}


write_progress(
    final_status
)


status_sha = sha256_file(
    PROGRESS
)

PROGRESS.with_suffix(
    ".sha256"
).write_text(
    f"{status_sha}  {PROGRESS.name}\n"
)


print()
print("=" * 130)
print("E12_11C FINAL")
print("=" * 130)

print("VALIDATED PILOT CELLS        : 3/3")
print("REMAINING CELLS              : 72/72 PASS")
print("BATCHES                      : 24/24 PASS")
print("FAILED CELLS                 : 0")
print("NEWLY EXECUTED               :", new_count)
print("VALID EXISTING REUSED        :", reused_count)
print("NEW ABLATION ATTACKS TOTAL   : 75/75")
print("FULL CELLS REUSED            : 15/15")
print("TOTAL FINAL CELLS            : 90/90")
print("MAX CONCURRENT ATTACKERS     : 3")
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("VALIDATION SELECTION         : FALSE")
print("LEGACY TEST                  : FALSE")
print("PROJECT2 / E10               : FALSE")

print()
print("STATUS:")
print(PROGRESS)

print()
print("STATUS SHA256:")
print(status_sha)

print()
print("=" * 130)
print(
    "FINAL: E12_11C REMAINING72 "
    "BATCH3 FAIL-CLOSED PASS"
)
print("=" * 130)
