#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import statistics
import csv
import os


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
    / "E9_08_CONTENT_BASELINE_V001"
)

STAGE2_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
)

STAGE2_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.sha256"
)

OUT = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.json"
)

OUT_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.sha256"
)

TABLE = (
    E9
    / "06_TABLES"
    / "E9_CONTENT_BASELINE_RESULTS_V001.csv"
)

SUMMARY = (
    E9
    / "08_SUMMARY"
    / "E9_CONTENT_BASELINE_SUMMARY_V001.json"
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


# ================================================================
# SAFETY
# ================================================================

for path in (
    OUT,
    OUT_SHA,
    TABLE,
    SUMMARY,
):
    if path.exists():

        raise FileExistsError(
            f"Refusing overwrite: {path}"
        )


if not STAGE2_LOCK.exists():
    raise FileNotFoundError(
        STAGE2_LOCK
    )


if not STAGE2_SHA.exists():
    raise FileNotFoundError(
        STAGE2_SHA
    )


stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


if (
    stage2["status"]
    !=
    "STAGE2_PROTOCOL_FROZEN"
):

    raise RuntimeError(
        "Stage2 protocol is not frozen."
    )


if stage2["legacy_test_used"] is not False:

    raise RuntimeError(
        "Stage2 protocol indicates test use."
    )


expected_stage2_sha = (
    STAGE2_SHA
    .read_text(
        encoding="utf-8"
    )
    .split()[0]
)


actual_stage2_sha = sha256(
    STAGE2_LOCK
)


if actual_stage2_sha != expected_stage2_sha:

    raise RuntimeError(
        "Stage2 protocol SHA mismatch."
    )


# ================================================================
# AUDIT ALL NINE RUNS
# ================================================================

rows = []
checkpoint_manifest = {}
condition_summary = {}


for condition in CONDITIONS:

    checkpoint_manifest[
        condition
    ] = {}

    accuracies = []
    losses = []
    norms = []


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
            / "selected_content_epoch05.pt"
        )

        history_path = (
            run_dir
            / "training_history.csv"
        )


        for path in (
            manifest_path,
            checkpoint_path,
            history_path,
        ):

            if not path.exists():

                raise FileNotFoundError(
                    path
                )


        m = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )


        if m["status"] != "PASS":

            raise RuntimeError(
                f"Non-PASS run: "
                f"{condition} S{seed}"
            )


        if m["condition"] != condition:

            raise RuntimeError(
                f"Condition mismatch: "
                f"{condition} S{seed}"
            )


        if int(m["seed"]) != seed:

            raise RuntimeError(
                f"Seed mismatch: "
                f"{condition} S{seed}"
            )


        if int(m["selected_epoch"]) != 5:

            raise RuntimeError(
                f"Selected epoch mismatch: "
                f"{condition} S{seed}"
            )


        if (
            m[
                "validation_used_for_epoch_selection"
            ]
            is not False
        ):

            raise RuntimeError(
                f"Validation selection detected: "
                f"{condition} S{seed}"
            )


        if m["legacy_test_used"] is not False:

            raise RuntimeError(
                f"Unexpected test use: "
                f"{condition} S{seed}"
            )


        if (
            m[
                "stage2_protocol_lock_sha256"
            ]
            !=
            actual_stage2_sha
        ):

            raise RuntimeError(
                f"Stage2 lock mismatch: "
                f"{condition} S{seed}"
            )


        ckpt_sha = sha256(
            checkpoint_path
        )


        if (
            ckpt_sha
            !=
            m[
                "selected_checkpoint_sha256"
            ]
        ):

            raise RuntimeError(
                f"Checkpoint SHA mismatch: "
                f"{condition} S{seed}"
            )


        acc = float(
            m[
                "epoch5_val_content_accuracy"
            ]
        )

        ce = float(
            m[
                "epoch5_val_content_ce"
            ]
        )

        norm = float(
            m[
                "epoch5_val_zc_norm_mean"
            ]
        )


        accuracies.append(
            acc
        )

        losses.append(
            ce
        )

        norms.append(
            norm
        )


        rows.append(
            {
                "condition":
                    condition,

                "seed":
                    seed,

                "selected_epoch":
                    5,

                "val_content_accuracy":
                    acc,

                "val_content_ce":
                    ce,

                "val_zc_norm_mean":
                    norm,

                "checkpoint_sha256":
                    ckpt_sha,

                "manifest_sha256":
                    sha256(
                        manifest_path
                    ),

                "history_sha256":
                    sha256(
                        history_path
                    ),
            }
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
                ckpt_sha,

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

        "val_content_accuracy_mean":
            float(
                statistics.mean(
                    accuracies
                )
            ),

        "val_content_accuracy_sd":
            float(
                statistics.stdev(
                    accuracies
                )
            ),

        "val_content_ce_mean":
            float(
                statistics.mean(
                    losses
                )
            ),

        "val_zc_norm_mean":
            float(
                statistics.mean(
                    norms
                )
            ),
    }


# ================================================================
# TABLE
# ================================================================

TABLE.parent.mkdir(
    parents=True,
    exist_ok=True,
)


with TABLE.open(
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


# ================================================================
# LOCK
# ================================================================

lock = {

    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_CONTENT_BASELINE_LOCK_V001",

    "status":
        "CONTENT_BASELINE_FROZEN",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "stage2_protocol_lock":
        str(
            STAGE2_LOCK
        ),

    "stage2_protocol_lock_sha256":
        actual_stage2_sha,

    "execution":
        "E9_08_CONTENT_BASELINE_V001",

    "selection_rule":
        "FIXED_EPOCH_5_FOR_ALL_ARCHITECTURES_AND_SEEDS",

    "validation_used_for_epoch_selection":
        False,

    "legacy_test_used":
        False,

    "architecture_specific_tuning":
        False,

    "conditions":
        condition_summary,

    "checkpoints":
        checkpoint_manifest,

    "future_changes":
        "PROHIBITED_WITHOUT_NEW_EXPLICIT_PROTOCOL_VERSION",
}


write_json(
    OUT,
    lock,
)


digest = sha256(
    OUT
)


OUT_SHA.write_text(
    f"{digest}  {OUT.name}\n",
    encoding="utf-8",
)


write_json(
    SUMMARY,
    {

        "status":
            "PASS",

        "content_baseline_lock_sha256":
            digest,

        "all_nine_runs_pass":
            True,

        "fixed_selected_epoch":
            5,

        "conditions":
            condition_summary,

        "legacy_test_used":
            False,
    },
)


for path in (
    OUT,
    OUT_SHA,
    TABLE,
    SUMMARY,
):

    os.chmod(
        path,
        0o444,
    )


print("=" * 105)
print("E9 CONTENT BASELINE FREEZE: PASS")
print("=" * 105)


for condition, result in condition_summary.items():

    print()
    print(condition)

    print(
        "  Content accuracy:",
        f"{100.0 * result['val_content_accuracy_mean']:.4f}% "
        f"± {100.0 * result['val_content_accuracy_sd']:.4f} pp"
    )

    print(
        "  Mean CE:",
        f"{result['val_content_ce_mean']:.6f}"
    )

    print(
        "  Mean zc norm:",
        f"{result['val_zc_norm_mean']:.4f}"
    )


print()
print(
    "LOCK SHA256:",
    digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 105)
