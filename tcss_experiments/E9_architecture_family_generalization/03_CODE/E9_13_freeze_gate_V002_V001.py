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
    / "E9_11_GATE_ONLY_V002"
)

TRAINER = (
    E9
    / "03_CODE"
    / "E9_11_train_gate_only_from_frozen_rep_V002.py"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

CONTENT_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_CONTENT_BASELINE_LOCK_V001.json"
)

STAGE2_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
)

OUT = (
    E9
    / "00_PROTOCOL"
    / "E9_GATE_LOCK_V002.json"
)

OUT_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_GATE_LOCK_V002.sha256"
)

TABLE = (
    E9
    / "06_TABLES"
    / "E9_GATE_V002_RESULTS_V001.csv"
)

SUMMARY = (
    E9
    / "08_SUMMARY"
    / "E9_GATE_V002_SUMMARY_V001.json"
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
# OUTPUT SAFETY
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


for path in (
    TRAINER,
    STAGE1_LOCK,
    CONTENT_LOCK,
    STAGE2_LOCK,
):
    if not path.exists():
        raise FileNotFoundError(path)


stage1 = json.loads(
    STAGE1_LOCK.read_text(
        encoding="utf-8"
    )
)

content = json.loads(
    CONTENT_LOCK.read_text(
        encoding="utf-8"
    )
)

stage2 = json.loads(
    STAGE2_LOCK.read_text(
        encoding="utf-8"
    )
)


if stage1["status"] != "STAGE1_FROZEN":
    raise RuntimeError(
        "Stage1 is not frozen."
    )

if (
    content["status"]
    !=
    "CONTENT_BASELINE_FROZEN"
):
    raise RuntimeError(
        "Content baseline is not frozen."
    )

if (
    stage2["status"]
    !=
    "STAGE2_PROTOCOL_FROZEN"
):
    raise RuntimeError(
        "Stage2 protocol is not frozen."
    )


for name, obj in (
    ("stage1", stage1),
    ("content", content),
    ("stage2", stage2),
):

    if obj["legacy_test_used"] is not False:

        raise RuntimeError(
            f"Unexpected test use in {name}."
        )


# ================================================================
# AUDIT NINE CANONICAL V002 GATE RUNS
# ================================================================

rows = []
checkpoints = {}
summaries = {}


for condition in CONDITIONS:

    checkpoints[
        condition
    ] = {}

    content_accs = []
    ref_kls = []
    ref_accs = []
    norms = []
    alpha_means = []
    alpha_maxs = []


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
            / "selected_gate_epoch04.pt"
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
                f"Non-PASS: {condition} S{seed}"
            )

        if m["version"] != "V002":
            raise RuntimeError(
                f"Not V002: {condition} S{seed}"
            )

        if m["condition"] != condition:
            raise RuntimeError(
                f"Condition mismatch: {condition} S{seed}"
            )

        if int(m["seed"]) != seed:
            raise RuntimeError(
                f"Seed mismatch: {condition} S{seed}"
            )

        if int(m["selected_epoch"]) != 4:
            raise RuntimeError(
                f"Epoch mismatch: {condition} S{seed}"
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

        if m["optimizer"] != "Adam":
            raise RuntimeError(
                f"Optimizer mismatch: "
                f"{condition} S{seed}"
            )

        if m["legacy_test_used"] is not False:
            raise RuntimeError(
                f"Unexpected test use: "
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


        # Verify matched upstream checkpoints.
        s1_expected = (
            stage1[
                "checkpoints"
            ][
                condition
            ][
                f"S{seed}"
            ][
                "checkpoint_sha256"
            ]
        )

        c_expected = (
            content[
                "checkpoints"
            ][
                condition
            ][
                f"S{seed}"
            ][
                "checkpoint_sha256"
            ]
        )


        if (
            m[
                "stage1_checkpoint_sha256"
            ]
            !=
            s1_expected
        ):
            raise RuntimeError(
                f"Stage1 dependency mismatch: "
                f"{condition} S{seed}"
            )


        if (
            m[
                "content_checkpoint_sha256"
            ]
            !=
            c_expected
        ):
            raise RuntimeError(
                f"Content dependency mismatch: "
                f"{condition} S{seed}"
            )


        ca = float(
            m[
                "epoch4_val_content_accuracy"
            ]
        )

        kl = float(
            m[
                "epoch4_val_reference_kl"
            ]
        )

        ra = float(
            m[
                "epoch4_val_reference_accuracy"
            ]
        )

        norm = float(
            m[
                "epoch4_val_zc_norm_mean"
            ]
        )

        am = float(
            m[
                "epoch4_alpha_mean"
            ]
        )

        ax = float(
            m[
                "epoch4_alpha_max"
            ]
        )


        content_accs.append(ca)
        ref_kls.append(kl)
        ref_accs.append(ra)
        norms.append(norm)
        alpha_means.append(am)
        alpha_maxs.append(ax)


        rows.append(
            {
                "condition":
                    condition,

                "seed":
                    seed,

                "selected_epoch":
                    4,

                "val_content_accuracy":
                    ca,

                "val_reference_kl":
                    kl,

                "val_reference_accuracy":
                    ra,

                "val_zc_norm_mean":
                    norm,

                "alpha_mean":
                    am,

                "alpha_max":
                    ax,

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


        checkpoints[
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


    summaries[
        condition
    ] = {

        "val_content_accuracy_mean":
            statistics.mean(
                content_accs
            ),

        "val_content_accuracy_sd":
            statistics.stdev(
                content_accs
            ),

        "reference_kl_mean":
            statistics.mean(
                ref_kls
            ),

        "reference_accuracy_mean":
            statistics.mean(
                ref_accs
            ),

        "zc_norm_mean":
            statistics.mean(
                norms
            ),

        "alpha_mean":
            statistics.mean(
                alpha_means
            ),

        "alpha_max_mean":
            statistics.mean(
                alpha_maxs
            ),
    }


# ================================================================
# CSV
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
    writer.writerows(rows)


# ================================================================
# CANONICAL GATE LOCK
# ================================================================

lock = {

    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_GATE_LOCK_V002",

    "status":
        "GATE_FROZEN",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "canonical_gate_execution":
        "E9_11_GATE_ONLY_V002",

    "superseded_execution":
        {

            "execution":
                "E9_11_GATE_ONLY_V001",

            "status":
                "PRESERVED_NOT_CANONICAL",

            "reason":
                (
                    "Frozen content extractor was placed "
                    "in train mode during gate optimization, "
                    "activating Dropout(0.1)."
                ),
        },

    "selection_rule":
        "FIXED_EPOCH_4_FOR_ALL_ARCHITECTURES_AND_SEEDS",

    "validation_used_for_epoch_selection":
        False,

    "architecture_specific_tuning":
        False,

    "legacy_test_used":
        False,

    "trainer":
        str(
            TRAINER
        ),

    "trainer_sha256":
        sha256(
            TRAINER
        ),

    "dependencies":
        {

            "stage1_lock":
                str(
                    STAGE1_LOCK
                ),

            "stage1_lock_sha256":
                sha256(
                    STAGE1_LOCK
                ),

            "content_lock":
                str(
                    CONTENT_LOCK
                ),

            "content_lock_sha256":
                sha256(
                    CONTENT_LOCK
                ),

            "stage2_protocol_lock":
                str(
                    STAGE2_LOCK
                ),

            "stage2_protocol_lock_sha256":
                sha256(
                    STAGE2_LOCK
                ),
        },

    "conditions":
        summaries,

    "checkpoints":
        checkpoints,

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

        "gate_lock_sha256":
            digest,

        "canonical_execution":
            "V002",

        "V001_status":
            "PRESERVED_NOT_CANONICAL",

        "all_nine_runs_pass":
            True,

        "fixed_selected_epoch":
            4,

        "conditions":
            summaries,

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


print("=" * 110)
print("E9 GATE V002 FREEZE: PASS")
print("=" * 110)


for condition, s in summaries.items():

    print()
    print(condition)

    print(
        "  Content:",
        f"{100*s['val_content_accuracy_mean']:.4f}% "
        f"± {100*s['val_content_accuracy_sd']:.4f} pp"
    )

    print(
        "  Ref KL:",
        f"{s['reference_kl_mean']:.6f}"
    )

    print(
        "  Alpha mean:",
        f"{s['alpha_mean']:.4f}"
    )

    print(
        "  Alpha max mean:",
        f"{s['alpha_max_mean']:.4f}"
    )


print()
print(
    "CANONICAL EXECUTION: V002"
)

print(
    "V001: PRESERVED_NOT_CANONICAL"
)

print(
    "LOCK SHA256:",
    digest
)

print(
    "LEGACY TEST USED: FALSE"
)

print("=" * 110)
