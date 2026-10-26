#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

sys.path.insert(
    0,
    str(ROOT / "training"),
)

import train_stage1_persona_subspace as stage1
import train_stage2_content_baseline as stage2base
import train_stage2_linear_adv as linear_adv


# ============================================================
# LOCKED E1 PROTOCOL
# ============================================================

TRAIN_SAMPLES = 30000
VAL_SAMPLES = 10000

PROBE_SEED_OFFSET = 17

BATCH_SIZE = 256
NUM_WORKERS = 2

PRIMARY_REPRESENTATIONS = [
    "H_RAW",
    "H_HARD_REMOVED",
    "ZC_CONTENT_ONLY",
    "ZC_GATE",
    "ZC_FINAL_ADVV2",
]

ALL_REPRESENTATIONS = [
    "H_RAW",
    "H_HARD_REMOVED",
    "ZP_STAGE1",

    "ZC_CONTENT_ONLY_RAW",
    "ZC_CONTENT_ONLY",

    "ZC_GATE_RAW",
    "ZC_GATE",

    "ZC_FINAL_ADVV2_RAW",
    "ZC_FINAL_ADVV2",
]


# ============================================================
# GENERAL UTILITIES
# ============================================================

def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(path)

    return torch.load(
        path,
        map_location="cpu",
    )


def sha256(path, chunk_size=16 * 1024 * 1024):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


# ============================================================
# STATE-DICT AUDITS
# ============================================================

FROZEN_PREFIXES = (
    "encoder.",
    "persona_subspace.",
    "persona_classifier.",
)


def audit_frozen_stage1_copy(
    teacher_state,
    candidate_state,
    candidate_name,
):
    checked = 0

    for key, teacher_tensor in teacher_state.items():

        if not key.startswith(FROZEN_PREFIXES):
            continue

        if key not in candidate_state:
            raise RuntimeError(
                f"{candidate_name}: missing frozen key {key}"
            )

        candidate_tensor = candidate_state[key]

        if not torch.equal(
            teacher_tensor.cpu(),
            candidate_tensor.cpu(),
        ):
            raise RuntimeError(
                f"{candidate_name}: frozen Stage-1 tensor "
                f"differs: {key}"
            )

        checked += 1

    if checked == 0:
        raise RuntimeError(
            f"{candidate_name}: no frozen tensors audited."
        )

    print(
        f"{candidate_name}: frozen Stage-1 identity PASS "
        f"({checked} tensors)"
    )

    return checked


def load_prefixed_module(
    module,
    state_dict,
    prefix,
):
    prefix_dot = prefix + "."

    extracted = {
        key[len(prefix_dot):]: value
        for key, value in state_dict.items()
        if key.startswith(prefix_dot)
    }

    if not extracted:
        raise RuntimeError(
            f"No state-dict entries found for prefix {prefix}"
        )

    module.load_state_dict(
        extracted,
        strict=True,
    )

    return module


# ============================================================
# STAGE-1 TEACHER
# ============================================================

def build_teacher(stage1_ckpt):

    a = stage1_ckpt["args"]

    teacher = stage1.PersonaSubspaceModel(
        model_name=str(
            a["model_name"]
        ),
        num_persona_classes=int(
            a["num_persona_classes"]
        ),
        freeze_layers=int(
            a.get(
                "freeze_layers",
                4,
            )
        ),
        rep_dim=int(
            a.get(
                "rep_dim",
                128,
            )
        ),
        classifier_hidden=int(
            a.get(
                "classifier_hidden",
                256,
            )
        ),
        dropout=float(
            a.get(
                "dropout",
                0.10,
            )
        ),
    )

    teacher.load_state_dict(
        stage1_ckpt["model_state_dict"],
        strict=True,
    )

    teacher.eval()

    return teacher


# ============================================================
# CONTENT MODULES FROM EXACT SELECTED CHECKPOINTS
# ============================================================

def build_content_extractor(state_dict):
    module = stage2base.ContentExtractor(
        input_dim=768,
        hidden_dim=256,
        output_dim=128,
        dropout=0.10,
    )

    load_prefixed_module(
        module,
        state_dict,
        "content_extractor",
    )

    module.eval()

    return module


def build_content_classifier(state_dict):
    module = nn.Linear(
        128,
        50,
    )

    load_prefixed_module(
        module,
        state_dict,
        "content_classifier",
    )

    module.eval()

    return module


# ============================================================
# DATA
# ============================================================

def build_datasets(
    data_dir,
    labels_dir,
):

    train_file = stage1.find_split_file(
        data_dir,
        "train",
    )

    val_file = stage1.find_split_file(
        data_dir,
        "val",
    )

    print("TRAIN FILE:", train_file)
    print("VAL FILE:", val_file)

    train_records = stage1.load_records(
        train_file
    )

    val_records = stage1.load_records(
        val_file
    )

    train_content = stage1.load_content_labels(
        labels_dir,
        "train",
    )

    val_content = stage1.load_content_labels(
        labels_dir,
        "val",
    )

    train_dataset = stage1.PersonaContentDataset(
        train_records,
        train_content,
    )

    val_dataset = stage1.PersonaContentDataset(
        val_records,
        val_content,
    )

    return (
        train_dataset,
        val_dataset,
        train_file,
        val_file,
    )


# ============================================================
# EXACT ADV-v2 REPRESENTATION FLOW
# ============================================================

def compute_representations(
    h,
    teacher,
    content_only_extractor,
    gate_extractor,
    final_extractor,
    gate_alpha,
    final_alpha,
):

    # --------------------------------------------------------
    # Stage-1 persona coordinates
    #
    # z_p = W_p h
    # --------------------------------------------------------

    z_p = teacher.persona_subspace(
        h
    )

    Wp = teacher.persona_subspace.weight

    # --------------------------------------------------------
    # Hard full-subspace removal
    #
    # h_removed = h - z_p W_p
    # --------------------------------------------------------

    h_hard_removed = (
        h
        - z_p @ Wp
    )

    # --------------------------------------------------------
    # Content-only representation
    # --------------------------------------------------------

    zc_content_raw = (
        content_only_extractor(
            h
        )
    )

    zc_content = F.normalize(
        zc_content_raw,
        p=2,
        dim=1,
    )

    # --------------------------------------------------------
    # Gate-only representation
    #
    # h_c = h - (alpha * z_p) W_p
    # --------------------------------------------------------

    removed_gate = (
        (
            z_p
            * gate_alpha.unsqueeze(0)
        )
        @ Wp
    )

    hc_gate = (
        h
        - removed_gate
    )

    zc_gate_raw = (
        gate_extractor(
            hc_gate
        )
    )

    zc_gate = F.normalize(
        zc_gate_raw,
        p=2,
        dim=1,
    )

    # --------------------------------------------------------
    # Final Adv-v2 representation
    # --------------------------------------------------------

    removed_final = (
        (
            z_p
            * final_alpha.unsqueeze(0)
        )
        @ Wp
    )

    hc_final = (
        h
        - removed_final
    )

    zc_final_raw = (
        final_extractor(
            hc_final
        )
    )

    zc_final = F.normalize(
        zc_final_raw,
        p=2,
        dim=1,
    )

    return {
        "H_RAW":
            h,

        "H_HARD_REMOVED":
            h_hard_removed,

        "ZP_STAGE1":
            z_p,

        "ZC_CONTENT_ONLY_RAW":
            zc_content_raw,

        "ZC_CONTENT_ONLY":
            zc_content,

        "ZC_GATE_RAW":
            zc_gate_raw,

        "ZC_GATE":
            zc_gate,

        "ZC_FINAL_ADVV2_RAW":
            zc_final_raw,

        "ZC_FINAL_ADVV2":
            zc_final,
    }


# ============================================================
# SPLIT EXTRACTION
# ============================================================

def extract_split(
    split_name,
    dataset,
    indices,
    tokenizer,
    max_length,
    device,
    teacher,
    content_only_extractor,
    gate_extractor,
    final_extractor,
    content_only_classifier,
    gate_classifier,
    final_classifier,
    final_critic,
    gate_alpha,
    final_alpha,
):

    subset = Subset(
        dataset,
        indices.tolist(),
    )

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        collate_fn=stage1.Collator(
            tokenizer,
            max_length,
        ),
    )

    buffers = {
        name: []
        for name in ALL_REPRESENTATIONS
    }

    diagnostics = {
        "n": 0,

        "stage1_persona_correct": 0,

        "content_only_content_correct": 0,
        "gate_content_correct": 0,
        "final_content_correct": 0,

        "final_internal_critic_correct": 0,
    }

    with torch.no_grad():


        for batch_number, batch in enumerate(
            loader,
            start=1,
        ):

            batch = stage1.move_batch(
                batch,
                device,
            )

            # Exact Stage-1 CLS representation.
            h = teacher.encode(
                batch["input_ids"],
                batch["attention_mask"],
            )

            reps = compute_representations(
                h=h,
                teacher=teacher,
                content_only_extractor=
                    content_only_extractor,
                gate_extractor=
                    gate_extractor,
                final_extractor=
                    final_extractor,
                gate_alpha=
                    gate_alpha,
                final_alpha=
                    final_alpha,
            )

            # --------------------------------------------
            # Native-model diagnostics
            # --------------------------------------------

            stage1_logits = (
                teacher.persona_classifier(
                    reps["ZP_STAGE1"]
                )
            )

            content_only_logits = (
                content_only_classifier(
                    reps["ZC_CONTENT_ONLY"]
                )
            )

            gate_logits = (
                gate_classifier(
                    reps["ZC_GATE"]
                )
            )

            final_content_logits = (
                final_classifier(
                    reps["ZC_FINAL_ADVV2"]
                )
            )

            final_critic_logits = (
                final_critic(
                    reps["ZC_FINAL_ADVV2"]
                )
            )

            n = batch[
                "persona_label"
            ].shape[0]

            diagnostics["n"] += n

            diagnostics[
                "stage1_persona_correct"
            ] += (
                stage1_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            diagnostics[
                "content_only_content_correct"
            ] += (
                content_only_logits.argmax(1)
                == batch["content_label"]
            ).sum().item()

            diagnostics[
                "gate_content_correct"
            ] += (
                gate_logits.argmax(1)
                == batch["content_label"]
            ).sum().item()

            diagnostics[
                "final_content_correct"
            ] += (
                final_content_logits.argmax(1)
                == batch["content_label"]
            ).sum().item()

            diagnostics[
                "final_internal_critic_correct"
            ] += (
                final_critic_logits.argmax(1)
                == batch["persona_label"]
            ).sum().item()

            # --------------------------------------------
            # Cache representations
            # --------------------------------------------

            for name, tensor in reps.items():

                array = (
                    tensor
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float32,
                        copy=False,
                    )
                )

                buffers[name].append(
                    array
                )

            seen = diagnostics["n"]

            if (
                batch_number % 25 == 0
                or seen == len(subset)
            ):
                print(
                    f"{split_name}: "
                    f"{seen}/{len(subset)}"
                )

    outputs = {}

    for name, pieces in buffers.items():

        outputs[name] = np.concatenate(
            pieces,
            axis=0,
        )

        if (
            outputs[name].shape[0]
            != len(indices)
        ):
            raise RuntimeError(
                f"{split_name}/{name}: "
                "sample count mismatch"
            )

        if not np.isfinite(
            outputs[name]
        ).all():
            raise RuntimeError(
                f"{split_name}/{name}: "
                "NaN/Inf detected"
            )

    n = diagnostics["n"]

    metrics = {
        "stage1_persona_accuracy":
            diagnostics[
                "stage1_persona_correct"
            ] / n,

        "content_only_native_content_accuracy":
            diagnostics[
                "content_only_content_correct"
            ] / n,

        "gate_native_content_accuracy":
            diagnostics[
                "gate_content_correct"
            ] / n,

        "final_advv2_native_content_accuracy":
            diagnostics[
                "final_content_correct"
            ] / n,

        # This is only the INTERNAL adaptive critic.
        # It is NOT P_worst and is NOT our final privacy claim.
        "final_advv2_internal_critic_persona_accuracy":
            diagnostics[
                "final_internal_critic_correct"
            ] / n,
    }

    return (
        outputs,
        metrics,
    )


# ============================================================
# CACHE AUDIT
# ============================================================

def audit_saved_cache(
    cache_dir,
):

    shapes = {}
    norm_stats = {}

    for rep in ALL_REPRESENTATIONS:

        shapes[rep] = {}
        norm_stats[rep] = {}

        for split in [
            "train",
            "val",
        ]:

            path = (
                cache_dir
                / f"{rep}_{split}.npy"
            )

            array = np.load(
                path,
                mmap_mode="r",
            )

            shapes[rep][split] = list(
                array.shape
            )

            norms = np.linalg.norm(
                np.asarray(array),
                axis=1,
            )

            norm_stats[rep][split] = {
                "mean":
                    float(norms.mean()),
                "std":
                    float(norms.std()),
                "min":
                    float(norms.min()),
                "max":
                    float(norms.max()),
            }

    expected_dimensions = {
        "H_RAW": 768,
        "H_HARD_REMOVED": 768,
        "ZP_STAGE1": 128,
        "ZC_CONTENT_ONLY_RAW": 128,
        "ZC_CONTENT_ONLY": 128,
        "ZC_GATE_RAW": 128,
        "ZC_GATE": 128,
        "ZC_FINAL_ADVV2_RAW": 128,
        "ZC_FINAL_ADVV2": 128,
    }

    for rep, dim in expected_dimensions.items():

        if shapes[rep]["train"] != [
            TRAIN_SAMPLES,
            dim,
        ]:
            raise RuntimeError(
                f"Bad train shape for {rep}: "
                f"{shapes[rep]['train']}"
            )

        if shapes[rep]["val"] != [
            VAL_SAMPLES,
            dim,
        ]:
            raise RuntimeError(
                f"Bad val shape for {rep}: "
                f"{shapes[rep]['val']}"
            )

    # Normalized z_c must have norm approximately 1.
    for rep in [
        "ZC_CONTENT_ONLY",
        "ZC_GATE",
        "ZC_FINAL_ADVV2",
    ]:

        for split in [
            "train",
            "val",
        ]:

            mean_norm = (
                norm_stats[
                    rep
                ][split]["mean"]
            )

            if abs(
                mean_norm - 1.0
            ) > 1e-4:
                raise RuntimeError(
                    f"{rep}/{split}: "
                    f"mean norm={mean_norm}"
                )

    return (
        shapes,
        norm_stats,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=[42, 43, 44],
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--cache-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    seed = args.seed

    set_seed(seed)

    run_dir = args.run_dir
    cache_dir = args.cache_dir

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        run_dir
        / "status.json"
    )

    save_json(
        status_path,
        {
            "experiment": "E1",
            "subexperiment": "E1_00",
            "seed": seed,
            "configuration":
                "REPCACHE_V001",
            "status": "RUNNING",
            "results_verified": False,
        },
    )

    try:

        print("=" * 90)
        print(
            "E1_00 — STANDARDIZED "
            "REPRESENTATION CACHE"
        )
        print("=" * 90)

        print("SEED:", seed)

        # ----------------------------------------------------
        # Exact selected checkpoints
        # ----------------------------------------------------

        stage1_path = (
            ROOT
            / "stage1_checkpoints"
            / (
                "selected_persona_teacher_"
                f"seed{seed}.pt"
            )
        )

        content_path = (
            ROOT
            / "results"
            / "stage2_content_baseline"
            / (
                "selected_content_baseline_"
                f"seed{seed}.pt"
            )
        )

        gate_path = (
            ROOT
            / "results"
            / "stage2_gated_teacher"
            / (
                "selected_gate_teacher_"
                f"seed{seed}.pt"
            )
        )

        final_path = (
            ROOT
            / "results"
            / "stage2_linear_adv"
            / (
                "selected_linear_adv_"
                f"seed{seed}.pt"
            )
        )

        checkpoint_paths = {
            "stage1":
                stage1_path,
            "content_only":
                content_path,
            "gate":
                gate_path,
            "final_advv2":
                final_path,
        }

        for name, path in (
            checkpoint_paths.items()
        ):
            print(
                f"{name}: {path}"
            )

            if not path.exists():
                raise FileNotFoundError(
                    path
                )

        # ----------------------------------------------------
        # Load checkpoints
        # ----------------------------------------------------

        stage1_ckpt = load_checkpoint(
            stage1_path
        )

        content_ckpt = load_checkpoint(
            content_path
        )

        gate_ckpt = load_checkpoint(
            gate_path
        )

        final_ckpt = load_checkpoint(
            final_path
        )

        print()
        print(
            "Selected epochs:"
        )

        print(
            "  Stage1:",
            stage1_ckpt.get("epoch"),
        )

        print(
            "  Content-only:",
            content_ckpt.get("epoch"),
        )

        print(
            "  Gate:",
            gate_ckpt.get("epoch"),
        )

        print(
            "  Final Adv-v2:",
            final_ckpt.get("epoch"),
        )

        # ----------------------------------------------------
        # Critical identity audit
        # ----------------------------------------------------

        teacher_state = (
            stage1_ckpt[
                "model_state_dict"
            ]
        )

        identity_counts = {}

        identity_counts[
            "content_only"
        ] = audit_frozen_stage1_copy(
            teacher_state,
            content_ckpt[
                "model_state_dict"
            ],
            "CONTENT_ONLY",
        )

        identity_counts[
            "gate"
        ] = audit_frozen_stage1_copy(
            teacher_state,
            gate_ckpt[
                "model_state_dict"
            ],
            "GATE",
        )

        identity_counts[
            "final_advv2"
        ] = audit_frozen_stage1_copy(
            teacher_state,
            final_ckpt[
                "model_state_dict"
            ],
            "FINAL_ADVV2",
        )

        # ----------------------------------------------------
        # Build exact modules
        # ----------------------------------------------------

        teacher = build_teacher(
            stage1_ckpt
        )

        content_only_extractor = (
            build_content_extractor(
                content_ckpt[
                    "model_state_dict"
                ]
            )
        )

        gate_extractor = (
            build_content_extractor(
                gate_ckpt[
                    "model_state_dict"
                ]
            )
        )

        final_extractor = (
            build_content_extractor(
                final_ckpt[
                    "model_state_dict"
                ]
            )
        )

        content_only_classifier = (
            build_content_classifier(
                content_ckpt[
                    "model_state_dict"
                ]
            )
        )

        gate_classifier = (
            build_content_classifier(
                gate_ckpt[
                    "model_state_dict"
                ]
            )
        )

        final_classifier = (
            build_content_classifier(
                final_ckpt[
                    "model_state_dict"
                ]
            )
        )

        final_critic = (
            linear_adv.LinearPersonaCritic(
                input_dim=128,
                num_persona_classes=200,
            )
        )

        final_critic.load_state_dict(
            final_ckpt[
                "critic_state_dict"
            ],
            strict=True,
        )

        final_critic.eval()

        gate_alpha = torch.sigmoid(
            gate_ckpt[
                "model_state_dict"
            ]["gate_logits"]
        )

        final_alpha = torch.sigmoid(
            final_ckpt[
                "model_state_dict"
            ]["gate_logits"]
        )

        # ----------------------------------------------------
        # Basis audit
        # ----------------------------------------------------

        Wp = (
            teacher
            .persona_subspace
            .weight
            .detach()
            .cpu()
            .numpy()
        )

        gram = (
            Wp
            @ Wp.T
        )

        basis_fro_error = float(
            np.linalg.norm(
                gram
                - np.eye(
                    Wp.shape[0]
                ),
                ord="fro",
            )
        )

        print(
            "Wp Frobenius error:",
            basis_fro_error,
        )

        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            "DEVICE:",
            device,
        )

        teacher.to(device)
        content_only_extractor.to(device)
        gate_extractor.to(device)
        final_extractor.to(device)

        content_only_classifier.to(device)
        gate_classifier.to(device)
        final_classifier.to(device)
        final_critic.to(device)

        gate_alpha = gate_alpha.to(
            device
        )

        final_alpha = final_alpha.to(
            device
        )

        teacher.eval()
        content_only_extractor.eval()
        gate_extractor.eval()
        final_extractor.eval()
        content_only_classifier.eval()
        gate_classifier.eval()
        final_classifier.eval()
        final_critic.eval()

        # ----------------------------------------------------
        # Dataset paths come from selected checkpoint
        # ----------------------------------------------------

        s1_args = stage1_ckpt[
            "args"
        ]

        data_dir = Path(
            s1_args["data_dir"]
        )

        labels_dir = Path(
            s1_args["labels_dir"]
        )

        model_name = str(
            s1_args["model_name"]
        )

        max_length = int(
            s1_args["max_length"]
        )

        (
            train_dataset,
            val_dataset,
            train_file,
            val_file,
        ) = build_datasets(
            data_dir,
            labels_dir,
        )

        print(
            "Full train size:",
            len(train_dataset),
        )

        print(
            "Full val size:",
            len(val_dataset),
        )

        # ----------------------------------------------------
        # Exact standardized sampling
        # ----------------------------------------------------

        train_sampling_seed = (
            seed
            + PROBE_SEED_OFFSET
        )

        val_sampling_seed = (
            seed
            + PROBE_SEED_OFFSET
            + 1000
        )

        train_indices = stage1.sample_indices(
            len(train_dataset),
            TRAIN_SAMPLES,
            train_sampling_seed,
        )

        val_indices = stage1.sample_indices(
            len(val_dataset),
            VAL_SAMPLES,
            val_sampling_seed,
        )

        if len(train_indices) != TRAIN_SAMPLES:
            raise RuntimeError(
                "Could not obtain requested "
                "30k train samples."
            )

        if len(val_indices) != VAL_SAMPLES:
            raise RuntimeError(
                "Could not obtain requested "
                "10k validation samples."
            )

        # ----------------------------------------------------
        # Save indices + labels
        # ----------------------------------------------------

        np.save(
            cache_dir
            / "train_indices.npy",
            train_indices,
        )

        np.save(
            cache_dir
            / "val_indices.npy",
            val_indices,
        )

        train_persona = (
            train_dataset
            .persona_labels[
                train_indices
            ]
        )

        val_persona = (
            val_dataset
            .persona_labels[
                val_indices
            ]
        )

        train_content = (
            train_dataset
            .content_labels[
                train_indices
            ]
        )

        val_content = (
            val_dataset
            .content_labels[
                val_indices
            ]
        )

        np.save(
            cache_dir
            / "train_persona_labels.npy",
            train_persona,
        )

        np.save(
            cache_dir
            / "val_persona_labels.npy",
            val_persona,
        )

        np.save(
            cache_dir
            / "train_content_labels.npy",
            train_content,
        )

        np.save(
            cache_dir
            / "val_content_labels.npy",
            val_content,
        )

        # ----------------------------------------------------
        # Tokenizer
        # ----------------------------------------------------

        tokenizer = (
            AutoTokenizer
            .from_pretrained(
                model_name,
                use_fast=True,
            )
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        print()
        print(
            "=" * 90
        )
        print(
            "EXTRACTING TRAIN"
        )
        print(
            "=" * 90
        )

        (
            train_reps,
            train_metrics,
        ) = extract_split(
            split_name="TRAIN",
            dataset=train_dataset,
            indices=train_indices,
            tokenizer=tokenizer,
            max_length=max_length,
            device=device,
            teacher=teacher,
            content_only_extractor=
                content_only_extractor,
            gate_extractor=
                gate_extractor,
            final_extractor=
                final_extractor,
            content_only_classifier=
                content_only_classifier,
            gate_classifier=
                gate_classifier,
            final_classifier=
                final_classifier,
            final_critic=
                final_critic,
            gate_alpha=
                gate_alpha,
            final_alpha=
                final_alpha,
        )

        for name, array in (
            train_reps.items()
        ):

            np.save(
                cache_dir
                / f"{name}_train.npy",
                array,
            )

        del train_reps

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        print()
        print(
            "=" * 90
        )
        print(
            "EXTRACTING VALIDATION"
        )
        print(
            "=" * 90
        )

        (
            val_reps,
            val_metrics,
        ) = extract_split(
            split_name="VAL",
            dataset=val_dataset,
            indices=val_indices,
            tokenizer=tokenizer,
            max_length=max_length,
            device=device,
            teacher=teacher,
            content_only_extractor=
                content_only_extractor,
            gate_extractor=
                gate_extractor,
            final_extractor=
                final_extractor,
            content_only_classifier=
                content_only_classifier,
            gate_classifier=
                gate_classifier,
            final_classifier=
                final_classifier,
            final_critic=
                final_critic,
            gate_alpha=
                gate_alpha,
            final_alpha=
                final_alpha,
        )

        for name, array in (
            val_reps.items()
        ):

            np.save(
                cache_dir
                / f"{name}_val.npy",
                array,
            )

        del val_reps

        # ----------------------------------------------------
        # Final cache audit
        # ----------------------------------------------------

        (
            representation_shapes,
            norm_stats,
        ) = audit_saved_cache(
            cache_dir
        )

        # ----------------------------------------------------
        # Checkpoint provenance
        # ----------------------------------------------------

        checkpoint_metadata = {}

        for name, path in (
            checkpoint_paths.items()
        ):

            print(
                f"Hashing {name}..."
            )

            checkpoint_metadata[
                name
            ] = {
                "path":
                    str(path),

                "size_bytes":
                    path.stat().st_size,

                "sha256":
                    sha256(path),
            }

        # ----------------------------------------------------
        # Manifest
        # ----------------------------------------------------

        manifest = {
            "experiment":
                "E1",

            "subexperiment":
                "E1_00",

            "configuration":
                "REPCACHE_V001",

            "seed":
                seed,

            "data": {
                "data_dir":
                    str(data_dir),

                "labels_dir":
                    str(labels_dir),

                "train_file":
                    str(train_file),

                "val_file":
                    str(val_file),

                "test_split_used":
                    False,
            },

            "sampling": {
                "train_samples":
                    TRAIN_SAMPLES,

                "val_samples":
                    VAL_SAMPLES,

                "train_sampling_seed":
                    train_sampling_seed,

                "val_sampling_seed":
                    val_sampling_seed,
            },

            "primary_representations":
                PRIMARY_REPRESENTATIONS,

            "all_cached_representations":
                ALL_REPRESENTATIONS,

            "zc_definition":
                "L2-normalized z_c",

            "selected_epochs": {
                "stage1":
                    stage1_ckpt.get(
                        "epoch"
                    ),

                "content_only":
                    content_ckpt.get(
                        "epoch"
                    ),

                "gate":
                    gate_ckpt.get(
                        "epoch"
                    ),

                "final_advv2":
                    final_ckpt.get(
                        "epoch"
                    ),
            },

            "frozen_identity_audit":
                identity_counts,

            "checkpoint_provenance":
                checkpoint_metadata,

            "basis_fro_error":
                basis_fro_error,

            "gate_alpha": {
                "mean":
                    float(
                        gate_alpha
                        .mean()
                        .item()
                    ),

                "min":
                    float(
                        gate_alpha
                        .min()
                        .item()
                    ),

                "max":
                    float(
                        gate_alpha
                        .max()
                        .item()
                    ),
            },

            "final_alpha": {
                "mean":
                    float(
                        final_alpha
                        .mean()
                        .item()
                    ),

                "min":
                    float(
                        final_alpha
                        .min()
                        .item()
                    ),

                "max":
                    float(
                        final_alpha
                        .max()
                        .item()
                    ),
            },

            "native_train_metrics":
                train_metrics,

            "native_val_metrics":
                val_metrics,

            "representation_shapes":
                representation_shapes,

            "norm_statistics":
                norm_stats,

            "status":
                "SUCCESS",
        }

        save_json(
            cache_dir
            / "cache_manifest.json",
            manifest,
        )

        save_json(
            run_dir
            / "metrics.json",
            {
                "basis_fro_error":
                    basis_fro_error,

                "native_train_metrics":
                    train_metrics,

                "native_val_metrics":
                    val_metrics,

                "representation_shapes":
                    representation_shapes,

                "norm_statistics":
                    norm_stats,
            },
        )

        save_json(
            status_path,
            {
                "experiment":
                    "E1",

                "subexperiment":
                    "E1_00",

                "seed":
                    seed,

                "configuration":
                    "REPCACHE_V001",

                "status":
                    "SUCCESS",

                "results_verified":
                    False,

                "cache_dir":
                    str(cache_dir),
            },
        )

        print()
        print(
            "=" * 90
        )
        print(
            "E1_00 CACHE SUCCESS"
        )
        print(
            "=" * 90
        )

        print(
            "SEED:",
            seed,
        )

        print(
            "VALIDATION NATIVE METRICS:"
        )

        for key, value in (
            val_metrics.items()
        ):
            print(
                f"  {key}: "
                f"{value:.6f}"
            )

        print()
        print(
            "PRIMARY REPRESENTATION SHAPES:"
        )

        for rep in (
            PRIMARY_REPRESENTATIONS
        ):
            print(
                f"  {rep}: "
                f"{representation_shapes[rep]}"
            )

    except Exception as exc:

        save_json(
            status_path,
            {
                "experiment":
                    "E1",

                "subexperiment":
                    "E1_00",

                "seed":
                    seed,

                "configuration":
                    "REPCACHE_V001",

                "status":
                    "FAILED",

                "results_verified":
                    False,

                "error":
                    repr(exc),
            },
        )

        traceback.print_exc()

        raise


if __name__ == "__main__":
    main()
