#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os

import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E9 = (
    TAI
    / "E9_architecture_family_generalization"
)


PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

OUT = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.json"
)

OUT_SHA = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE2_PROTOCOL_LOCK_V001.sha256"
)

SUMMARY = (
    E9
    / "08_SUMMARY"
    / "E9_STAGE2_PROTOCOL_AUDIT_V001.json"
)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def json_safe(obj):

    if isinstance(obj, dict):
        return {
            str(k): json_safe(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            json_safe(v)
            for v in obj
        ]

    if isinstance(obj, Path):
        return str(obj)

    return obj


def write_json(path, obj):

    path.write_text(
        json.dumps(
            json_safe(obj),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_checkpoint(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def assert_equal(
    actual,
    expected,
    label,
):

    if actual != expected:

        raise RuntimeError(
            f"{label}: expected {expected!r}, "
            f"got {actual!r}"
        )


def assert_float(
    actual,
    expected,
    label,
    tol=1e-12,
):

    if abs(
        float(actual)
        -
        float(expected)
    ) > tol:

        raise RuntimeError(
            f"{label}: expected {expected}, "
            f"got {actual}"
        )


# ================================================================
# OUTPUT SAFETY
# ================================================================

for path in (
    OUT,
    OUT_SHA,
    SUMMARY,
):
    if path.exists():
        raise FileExistsError(
            f"Refusing overwrite: {path}"
        )


# ================================================================
# E9 LOCK DEPENDENCIES
# ================================================================

for path in (
    PRETRAIN_LOCK,
    STAGE1_LOCK,
):
    if not path.exists():
        raise FileNotFoundError(path)


pretrain = json.loads(
    PRETRAIN_LOCK.read_text(
        encoding="utf-8"
    )
)

stage1 = json.loads(
    STAGE1_LOCK.read_text(
        encoding="utf-8"
    )
)


assert_equal(
    pretrain["status"],
    "LOCKED_FOR_TRAINING",
    "pretraining status",
)

assert_equal(
    pretrain["legacy_test_used"],
    False,
    "pretraining legacy_test_used",
)

assert_equal(
    stage1["status"],
    "STAGE1_FROZEN",
    "Stage1 status",
)

assert_equal(
    stage1["legacy_test_used"],
    False,
    "Stage1 legacy_test_used",
)


# ================================================================
# CANONICAL SOURCE FILES
# ================================================================

source_files = {

    "content_baseline":
        ROOT
        / "training"
        / "train_stage2_content_baseline.py",

    "gated_model":
        ROOT
        / "training"
        / "train_stage2_gated_teacher.py",

    "gate_only":
        ROOT
        / "training"
        / "train_stage2_gate_only.py",

    "linear_critic":
        ROOT
        / "diagnostics"
        / "diagnose_stage2_linear_critic.py",

    "linear_adv":
        ROOT
        / "training"
        / "train_stage2_linear_adv.py",
}


source_manifest = {}


for name, path in source_files.items():

    if not path.exists():
        raise FileNotFoundError(path)

    source_manifest[name] = {
        "path":
            str(path),

        "sha256":
            sha256(path),
    }


# ================================================================
# HISTORICAL PRODUCTION CHECKPOINTS
# ================================================================

reference = {}


for seed in (
    42,
    43,
    44,
):

    content_path = (
        ROOT
        / "results"
        / "stage2_content_baseline"
        / f"selected_content_baseline_seed{seed}.pt"
    )

    gate_path = (
        ROOT
        / "results"
        / "stage2_gated_teacher"
        / f"selected_gate_teacher_seed{seed}.pt"
    )

    if seed == 42:

        critic_path = (
            ROOT
            / "diagnostics"
            / "stage2_linear_critic_seed42"
            / "best_linear_critic.pt"
        )

    else:

        critic_path = (
            ROOT
            / "diagnostics"
            / f"stage2_linear_critic_seed{seed}_locked"
            / "best_linear_critic.pt"
        )

    final_path = (
        ROOT
        / "results"
        / "stage2_linear_adv"
        / f"selected_linear_adv_seed{seed}.pt"
    )


    content = load_checkpoint(
        content_path
    )

    gate = load_checkpoint(
        gate_path
    )

    critic = load_checkpoint(
        critic_path
    )

    final = load_checkpoint(
        final_path
    )


    # ------------------------------------------------------------
    # FIXED SELECTED EPOCHS
    # ------------------------------------------------------------

    assert_equal(
        int(content["epoch"]),
        5,
        f"S{seed} content epoch",
    )

    assert_equal(
        int(gate["epoch"]),
        4,
        f"S{seed} gate epoch",
    )

    assert_equal(
        int(critic["epoch"]),
        10,
        f"S{seed} critic epoch",
    )

    assert_equal(
        int(final["epoch"]),
        3,
        f"S{seed} final epoch",
    )


    cargs = content["args"]
    gargs = gate["args"]
    crargs = critic["args"]
    fargs = final["args"]


    # ------------------------------------------------------------
    # CONTENT BASELINE
    # ------------------------------------------------------------

    assert_equal(
        int(cargs["batch_size"]),
        64,
        f"S{seed} content batch",
    )

    assert_equal(
        int(cargs["max_length"]),
        128,
        f"S{seed} content max_length",
    )

    assert_equal(
        int(cargs["rep_dim"]),
        128,
        f"S{seed} content rep_dim",
    )

    assert_equal(
        int(cargs["content_hidden"]),
        256,
        f"S{seed} content hidden",
    )

    assert_float(
        cargs["dropout"],
        0.10,
        f"S{seed} content dropout",
    )

    assert_float(
        cargs["learning_rate"],
        1e-3,
        f"S{seed} content LR",
    )

    assert_float(
        cargs["weight_decay"],
        0.01,
        f"S{seed} content WD",
    )

    assert_float(
        cargs["grad_clip"],
        1.0,
        f"S{seed} content grad clip",
    )

    assert_float(
        cargs["lambda_zc_norm"],
        0.10,
        f"S{seed} content lambda norm",
    )

    assert_float(
        cargs["zc_norm_target"],
        1.0,
        f"S{seed} content norm target",
    )


    # ------------------------------------------------------------
    # GATE
    # ------------------------------------------------------------

    assert_equal(
        int(gargs["batch_size"]),
        64,
        f"S{seed} gate batch",
    )

    assert_equal(
        int(gargs["max_length"]),
        128,
        f"S{seed} gate max_length",
    )

    assert_float(
        gargs["gate_init"],
        -4.0,
        f"S{seed} gate init",
    )

    assert_float(
        gargs["gate_learning_rate"],
        1e-3,
        f"S{seed} gate LR",
    )

    assert_float(
        gargs["lambda_ref"],
        0.20,
        f"S{seed} gate lambda ref",
    )

    assert_float(
        gargs["lambda_zc_norm"],
        0.10,
        f"S{seed} gate lambda norm",
    )

    assert_float(
        gargs["zc_norm_target"],
        1.0,
        f"S{seed} gate norm target",
    )


    # ------------------------------------------------------------
    # LINEAR CRITIC
    # ------------------------------------------------------------

    assert_equal(
        int(crargs["batch_size"]),
        64,
        f"S{seed} critic representation batch",
    )

    assert_equal(
        int(crargs["critic_batch_size"]),
        1024,
        f"S{seed} critic batch",
    )

    assert_equal(
        int(crargs["critic_epochs"]),
        10,
        f"S{seed} critic epochs",
    )

    assert_float(
        crargs["critic_lr"],
        0.003,
        f"S{seed} critic LR",
    )

    assert_float(
        crargs["weight_decay"],
        0.01,
        f"S{seed} critic WD",
    )

    assert_float(
        crargs["lambda_ref"],
        0.20,
        f"S{seed} critic lambda ref",
    )

    assert_float(
        crargs["lambda_zc_norm"],
        0.10,
        f"S{seed} critic lambda norm",
    )

    assert_float(
        crargs["zc_norm_target"],
        1.0,
        f"S{seed} critic norm target",
    )

    assert_equal(
        int(crargs["gradient_batches"]),
        20,
        f"S{seed} critic gradient batches",
    )


    # ------------------------------------------------------------
    # FINAL ADAPTIVE ADVERSARY
    # ------------------------------------------------------------

    assert_equal(
        int(fargs["epochs"]),
        3,
        f"S{seed} final epochs",
    )

    assert_equal(
        int(fargs["batch_size"]),
        64,
        f"S{seed} final batch",
    )

    assert_equal(
        int(fargs["max_length"]),
        128,
        f"S{seed} final max_length",
    )

    assert_float(
        fargs["gate_lr"],
        0.001,
        f"S{seed} final gate LR",
    )

    assert_float(
        fargs["content_lr"],
        0.0001,
        f"S{seed} final content LR",
    )

    assert_float(
        fargs["critic_lr"],
        0.003,
        f"S{seed} final critic LR",
    )

    assert_equal(
        int(fargs["critic_steps"]),
        5,
        f"S{seed} final critic steps",
    )

    assert_float(
        fargs["weight_decay"],
        0.01,
        f"S{seed} final WD",
    )

    assert_float(
        fargs["grad_clip"],
        1.0,
        f"S{seed} final grad clip",
    )

    assert_float(
        fargs["lambda_ref"],
        0.20,
        f"S{seed} final lambda ref",
    )

    assert_float(
        fargs["lambda_zc_norm"],
        0.10,
        f"S{seed} final lambda norm",
    )

    assert_float(
        fargs["lambda_adv"],
        0.40,
        f"S{seed} final lambda adv",
    )

    assert_float(
        fargs["zc_norm_target"],
        1.0,
        f"S{seed} final norm target",
    )

    assert_equal(
        int(fargs["probe_train_samples"]),
        5000,
        f"S{seed} final probe train",
    )

    assert_equal(
        int(fargs["probe_val_samples"]),
        2000,
        f"S{seed} final probe val",
    )

    assert_equal(
        int(fargs["probe_batch_size"]),
        256,
        f"S{seed} final probe batch",
    )

    assert_equal(
        int(fargs["probe_seed_offset"]),
        17,
        f"S{seed} final probe offset",
    )


    reference[
        f"S{seed}"
    ] = {

        "content": {
            "path":
                str(content_path),

            "sha256":
                sha256(content_path),

            "epoch":
                int(content["epoch"]),
        },

        "gate": {
            "path":
                str(gate_path),

            "sha256":
                sha256(gate_path),

            "epoch":
                int(gate["epoch"]),
        },

        "critic": {
            "path":
                str(critic_path),

            "sha256":
                sha256(critic_path),

            "epoch":
                int(critic["epoch"]),
        },

        "final": {
            "path":
                str(final_path),

            "sha256":
                sha256(final_path),

            "epoch":
                int(final["epoch"]),
        },
    }


# ================================================================
# E9 FIXED STAGE2 PROTOCOL
# ================================================================

stage2_protocol = {

    "experiment":
        "E9_architecture_family_generalization",

    "lock":
        "E9_STAGE2_PROTOCOL_LOCK_V001",

    "status":
        "STAGE2_PROTOCOL_FROZEN",

    "scope":
        "TRAIN_AND_VALIDATION_ONLY",

    "legacy_test_used":
        False,

    "prior_E1_E8_modified":
        False,

    "dependencies": {

        "pretraining_lock":
            str(PRETRAIN_LOCK),

        "pretraining_lock_sha256":
            sha256(PRETRAIN_LOCK),

        "stage1_lock":
            str(STAGE1_LOCK),

        "stage1_lock_sha256":
            sha256(STAGE1_LOCK),
    },

    "conditions": [
        "DISTILBERT_ENCODER_ONLY",
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "seeds": [
        42,
        43,
        44,
    ],

    "input_protocol": {

        "representation":
            "Frozen E9 cached backbone representation",

        "hidden_dim":
            768,

        "scaling":
            "h_scaled = h / architecture_train_rms",

        "scale_source":
            "E9_PRETRAINING_PROTOCOL_LOCK_V001",

        "validation_statistics_used_for_scaling":
            False,

        "test_statistics_used_for_scaling":
            False,
    },

    "content_baseline": {

        "architecture":
            "Linear(768,256)->GELU->Dropout(0.1)->Linear(256,128)",

        "content_classifier":
            "Linear(128,50) on L2-normalized z_c",

        "epochs":
            5,

        "selected_epoch":
            5,

        "selection_rule":
            "FIXED_BEFORE_E9_STAGE2",

        "batch_size":
            64,

        "learning_rate":
            0.001,

        "weight_decay":
            0.01,

        "gradient_clip":
            1.0,

        "lambda_zc_norm":
            0.10,

        "zc_norm_target":
            1.0,
    },

    "gate_only": {

        "gate_dim":
            128,

        "gate_initialization":
            -4.0,

        "alpha":
            "sigmoid(gate_logits)",

        "persona_coordinates":
            "z_p = W_p h_scaled",

        "residual_hidden":
            "h_c = h_scaled - ((alpha * z_p) @ W_p)",

        "residual_persona_coordinates":
            "(1-alpha) * z_p",

        "reference_distribution":
            "softmax(frozen_persona_classifier((1-alpha)*z_p))",

        "trainable":
            [
                "gate_logits",
            ],

        "epochs":
            4,

        "selected_epoch":
            4,

        "selection_rule":
            "FIXED_BEFORE_E9_STAGE2",

        "batch_size":
            64,

        "gate_learning_rate":
            0.001,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "zc_norm_target":
            1.0,
    },

    "linear_critic_warmstart": {

        "architecture":
            "Linear(128,200)",

        "input":
            "L2-normalized z_c from fixed epoch-4 gate checkpoint",

        "epochs":
            10,

        "selected_epoch":
            10,

        "selection_rule":
            "FIXED_BEFORE_E9_STAGE2",

        "critic_batch_size":
            1024,

        "critic_learning_rate":
            0.003,

        "weight_decay":
            0.01,

        "gradient_batches":
            20,
    },

    "final_adaptive_adversarial": {

        "epochs":
            3,

        "selected_epoch":
            3,

        "selection_rule":
            "FIXED_BEFORE_E9_STAGE2",

        "batch_size":
            64,

        "gate_learning_rate":
            0.001,

        "content_learning_rate":
            0.0001,

        "critic_learning_rate":
            0.003,

        "critic_steps_per_main_step":
            5,

        "weight_decay":
            0.01,

        "gradient_clip":
            1.0,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "lambda_adv":
            0.40,

        "zc_norm_target":
            1.0,

        "critic_objective":
            "CE(critic(stopgrad(z_c_normalized)), persona_label)",

        "main_objective":
            (
                "content_CE + 0.10*norm_loss + "
                "0.20*reference_KL - 0.40*critic_CE"
            ),

        "optimization":
            (
                "5 adaptive critic updates followed by one "
                "gate/content main-model update"
            ),

        "literal_GRL":
            False,
    },

    "training_diagnostic_probes": {

        "train_samples":
            5000,

        "val_samples":
            2000,

        "batch_size":
            256,

        "seed_offset":
            17,

        "used_for_checkpoint_selection":
            False,
    },

    "external_evaluation": {

        "performed_during_training":
            False,

        "future_attackers": [
            "Ridge",
            "LogReg",
            "MLP2",
            "MLP3",
            "kNN5",
        ],

        "primary_persona_metric":
            "P_worst",

        "primary_content_metric":
            "C_best",
    },

    "historical_reference_checkpoints":
        reference,

    "canonical_source_manifest":
        source_manifest,

    "architecture_specific_tuning":
        False,

    "test_driven_changes":
        False,
}


write_json(
    OUT,
    stage2_protocol,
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

        "stage2_protocol_lock_sha256":
            digest,

        "historical_reference_seeds_verified":
            [
                42,
                43,
                44,
            ],

        "fixed_selected_epochs": {
            "content_baseline":
                5,

            "gate_only":
                4,

            "linear_critic":
                10,

            "final_adaptive":
                3,
        },

        "legacy_test_used":
            False,

        "architecture_specific_tuning":
            False,
    },
)


for path in (
    OUT,
    OUT_SHA,
    SUMMARY,
):
    os.chmod(
        path,
        0o444,
    )


print("=" * 100)
print("E9 STAGE2 PROTOCOL AUDIT: PASS")
print("=" * 100)

print(
    "Content baseline : fixed epoch 5"
)

print(
    "Gate only        : fixed epoch 4"
)

print(
    "Linear critic    : fixed epoch 10"
)

print(
    "Final Adv-v2     : fixed epoch 3"
)

print()
print(
    "lambda_adv       : 0.40"
)

print(
    "lambda_ref       : 0.20"
)

print(
    "lambda_norm      : 0.10"
)

print(
    "critic steps     : 5"
)

print(
    "architecture tuning: FALSE"
)

print(
    "legacy test used : FALSE"
)

print()
print(
    "LOCK SHA256:",
    digest
)

print("=" * 100)
