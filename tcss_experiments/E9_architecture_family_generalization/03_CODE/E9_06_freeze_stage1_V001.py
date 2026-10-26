#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import math
import os
import statistics
import csv


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_04_STAGE1_V005"
)

PROTOCOL_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

OUT_JSON = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

OUT_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.sha256"
)

OUT_CSV = (
    E9
    / "06_TABLES"
    / "E9_STAGE1_RESULTS_V001.csv"
)

SUMMARY = (
    E9
    / "08_SUMMARY"
    / "E9_STAGE1_SUMMARY_V001.json"
)


CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def write_json(path, obj):

    path.write_text(
        json.dumps(
            obj,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# -----------------------------------------------------------------
# SAFETY
# -----------------------------------------------------------------

for path in [
    OUT_JSON,
    OUT_SHA,
    OUT_CSV,
    SUMMARY,
]:
    if path.exists():
        raise FileExistsError(
            f"Refusing overwrite: {path}"
        )


if not PROTOCOL_LOCK.exists():
    raise FileNotFoundError(
        PROTOCOL_LOCK
    )


protocol = json.loads(
    PROTOCOL_LOCK.read_text(
        encoding="utf-8"
    )
)


if protocol["status"] != "LOCKED_FOR_TRAINING":
    raise RuntimeError(
        "Pretraining protocol is not locked."
    )


if protocol["legacy_test_used"] is not False:
    raise RuntimeError(
        "Unexpected test use in protocol."
    )


# -----------------------------------------------------------------
# AUDIT ALL NINE RUNS
# -----------------------------------------------------------------

rows = []
condition_summary = {}
checkpoint_manifest = {}


for condition in CONDITIONS:

    accuracies = []
    orthogonality = []

    checkpoint_manifest[
        condition
    ] = {}


    for seed in SEEDS:

        run_dir = (
            RUN_ROOT
            / condition
            / f"S{seed}"
        )

        manifest_path = (
            run_dir
            / "run_manifest.json"
        )

        checkpoint_path = (
            run_dir
            / "selected_stage1_epoch04.pt"
        )

        history_path = (
            run_dir
            / "history.csv"
        )


        for path in [
            manifest_path,
            checkpoint_path,
            history_path,
        ]:
            if not path.exists():
                raise FileNotFoundError(path)


        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )


        if manifest["status"] != "PASS":
            raise RuntimeError(
                f"Non-PASS run: {condition} S{seed}"
            )


        if manifest["condition"] != condition:
            raise RuntimeError(
                f"Condition mismatch: {condition} S{seed}"
            )


        if int(manifest["seed"]) != seed:
            raise RuntimeError(
                f"Seed mismatch: {condition} S{seed}"
            )


        if int(manifest["selected_epoch"]) != 4:
            raise RuntimeError(
                f"Selected epoch mismatch: {condition} S{seed}"
            )


        if (
            manifest[
                "validation_used_for_epoch_selection"
            ]
            is not False
        ):
            raise RuntimeError(
                f"Validation-driven epoch selection detected: "
                f"{condition} S{seed}"
            )


        if manifest["legacy_test_used"] is not False:
            raise RuntimeError(
                f"Unexpected test use: {condition} S{seed}"
            )


        actual_checkpoint_sha = sha256(
            checkpoint_path
        )


        if (
            actual_checkpoint_sha
            !=
            manifest[
                "selected_checkpoint_sha256"
            ]
        ):
            raise RuntimeError(
                f"Checkpoint SHA mismatch: "
                f"{condition} S{seed}"
            )


        val_acc = float(
            manifest[
                "epoch4_val_accuracy"
            ]
        )

        train_acc = float(
            manifest[
                "epoch4_train_accuracy"
            ]
        )

        ortho = float(
            manifest[
                "epoch4_wp_orthogonality_fro"
            ]
        )


        for value, name in [
            (val_acc, "val_acc"),
            (train_acc, "train_acc"),
            (ortho, "orthogonality"),
        ]:
            if not math.isfinite(value):
                raise RuntimeError(
                    f"Non-finite {name}: {condition} S{seed}"
                )


        accuracies.append(
            val_acc
        )

        orthogonality.append(
            ortho
        )


        row = {
            "condition":
                condition,

            "seed":
                seed,

            "selected_epoch":
                4,

            "train_persona_accuracy":
                train_acc,

            "val_persona_accuracy":
                val_acc,

            "wp_orthogonality_fro":
                ortho,

            "checkpoint_sha256":
                actual_checkpoint_sha,

            "manifest_sha256":
                sha256(
                    manifest_path
                ),

            "history_sha256":
                sha256(
                    history_path
                ),
        }


        rows.append(
            row
        )


        checkpoint_manifest[
            condition
        ][
            f"S{seed}"
        ] = {
            "checkpoint":
                str(
                    checkpoint_path
                ),

            "checkpoint_sha256":
                actual_checkpoint_sha,

            "manifest":
                str(
                    manifest_path
                ),

            "manifest_sha256":
                sha256(
                    manifest_path
                ),

            "history":
                str(
                    history_path
                ),

            "history_sha256":
                sha256(
                    history_path
                ),
        }


    condition_summary[
        condition
    ] = {
        "val_persona_accuracy_mean":
            statistics.mean(
                accuracies
            ),

        "val_persona_accuracy_sd":
            statistics.stdev(
                accuracies
            ),

        "max_wp_orthogonality_fro":
            max(
                orthogonality
            ),

        "num_seeds":
            3,
    }


# -----------------------------------------------------------------
# CSV
# -----------------------------------------------------------------

with OUT_CSV.open(
    "x",
    newline="",
    encoding="utf-8",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    writer.writeheader()

    writer.writerows(
        rows
    )


# -----------------------------------------------------------------
# LOCK
# -----------------------------------------------------------------

stage1_lock = {

    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_STAGE1_LOCK_V001",

    "status":
        "STAGE1_FROZEN",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "stage1_execution":
        "E9_04_STAGE1_V005",

    "pretraining_protocol_lock":
        str(
            PROTOCOL_LOCK
        ),

    "pretraining_protocol_lock_sha256":
        sha256(
            PROTOCOL_LOCK
        ),

    "selection_policy":
        "FIXED_EPOCH_4_FOR_ALL_ARCHITECTURES_AND_SEEDS",

    "validation_used_for_epoch_selection":
        False,

    "legacy_test_used":
        False,

    "prior_E1_E8_modified":
        False,

    "conditions":
        condition_summary,

    "checkpoints":
        checkpoint_manifest,

    "stage1_interpretation_scope": (
        "Stage1 evaluates learning of a persona-enriched "
        "subspace under the common E9 protocol. "
        "Stage1 persona-classification accuracy is not "
        "interpreted as final privacy or final persona leakage."
    ),

    "future_changes_to_stage1":
        "PROHIBITED_WITHOUT_NEW_EXPLICIT_PROTOCOL_VERSION",
}


write_json(
    OUT_JSON,
    stage1_lock,
)


lock_sha = sha256(
    OUT_JSON
)


OUT_SHA.write_text(
    f"{lock_sha}  {OUT_JSON.name}\n",
    encoding="utf-8",
)


summary = {

    "status":
        "PASS",

    "stage1_lock_sha256":
        lock_sha,

    "conditions":
        condition_summary,

    "all_nine_runs_pass":
        True,

    "legacy_test_used":
        False,
}


write_json(
    SUMMARY,
    summary,
)


for path in [
    OUT_JSON,
    OUT_SHA,
    OUT_CSV,
    SUMMARY,
]:
    os.chmod(
        path,
        0o444,
    )


print("=" * 100)
print("E9 STAGE1 FREEZE: PASS")
print("=" * 100)

for condition, row in condition_summary.items():

    print()
    print(condition)

    print(
        "  Persona val mean:",
        100.0
        *
        row[
            "val_persona_accuracy_mean"
        ],
        "%"
    )

    print(
        "  Persona val SD  :",
        100.0
        *
        row[
            "val_persona_accuracy_sd"
        ],
        "pp"
    )

    print(
        "  Max ortho Fro   :",
        row[
            "max_wp_orthogonality_fro"
        ]
    )


print()
print(
    "STAGE1 LOCK SHA256:",
    lock_sha
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 100)
