#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)

    return h.hexdigest()


def checkpoint_for_seed(seed, tai):

    if seed == 42:
        return (
            tai / "E2_baselines" / "runs"
            / "RUN_E2_06D_S42_MATCHED_HSIC_V001"
            / "selected_matched_hsic_seed42.pt"
        )

    return (
        tai / "E2_baselines" / "runs"
        / f"RUN_E2_06E_S{seed}_MATCHED_HSIC_V001"
        / f"selected_matched_hsic_seed{seed}.pt"
    )

def teacher_for_seed(seed):
    return (
        ROOT / "stage1_checkpoints"
        / f"selected_persona_teacher_seed{seed}.pt"
    )


def extract(
    model,
    dataset,
    indices,
    collator,
    batch_size,
    device,
):

    subset = Subset(
        dataset,
        indices.tolist(),
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    raw_chunks = []
    norm_chunks = []

    model.eval()
    model.frozen_eval()

    with torch.no_grad():

        for batch in loader:

            batch = stage1.move_batch(
                batch,
                device,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            raw_chunks.append(
                out["z_c"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            norm_chunks.append(
                out["z_c_normalized"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

    raw = np.concatenate(
        raw_chunks,
        axis=0,
    )

    normalized = np.concatenate(
        norm_chunks,
        axis=0,
    )

    return raw, normalized


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=[42, 43, 44],
    )

    parser.add_argument(
        "--e1-cache-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    args = parser.parse_args()

    seed = args.seed

    set_seed(seed)

    tai = ROOT / "tai_experiments"

    source_cache = (
        args.e1_cache_root
        / f"seed{seed}"
    )

    output_dir = (
        args.output_root
        / f"seed{seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = checkpoint_for_seed(
        seed,
        tai,
    )

    teacher_checkpoint = (
        teacher_for_seed(seed)
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing selected GRL checkpoint: "
            f"{checkpoint}"
        )

    if not teacher_checkpoint.exists():
        raise FileNotFoundError(
            f"Missing teacher checkpoint: "
            f"{teacher_checkpoint}"
        )

    # --------------------------------------------------------
    # Locked E1 sampling
    # --------------------------------------------------------

    train_indices = np.load(
        source_cache / "train_indices.npy"
    )

    val_indices = np.load(
        source_cache / "val_indices.npy"
    )

    train_persona = np.load(
        source_cache
        / "train_persona_labels.npy"
    )

    val_persona = np.load(
        source_cache
        / "val_persona_labels.npy"
    )

    train_content = np.load(
        source_cache
        / "train_content_labels.npy"
    )

    val_content = np.load(
        source_cache
        / "val_content_labels.npy"
    )

    assert len(train_indices) == 30000
    assert len(val_indices) == 10000

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    data_dir = (
        ROOT / "processed_data"
    )

    labels_dir = (
        ROOT / "content_labels"
    )

    train_records = stage1.load_records(
        stage1.find_split_file(
            data_dir,
            "train",
        )
    )

    val_records = stage1.load_records(
        stage1.find_split_file(
            data_dir,
            "val",
        )
    )

    train_content_full = (
        stage1.load_content_labels(
            labels_dir,
            "train",
        )
    )

    val_content_full = (
        stage1.load_content_labels(
            labels_dir,
            "val",
        )
    )

    train_dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content_full,
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content_full,
        )
    )

    # --------------------------------------------------------
    # Strict label-alignment checks
    # --------------------------------------------------------

    train_persona_dataset = np.asarray(
        train_dataset.persona_labels
    )[train_indices]

    val_persona_dataset = np.asarray(
        val_dataset.persona_labels
    )[val_indices]

    train_content_dataset = np.asarray(
        train_dataset.content_labels
    )[train_indices]

    val_content_dataset = np.asarray(
        val_dataset.content_labels
    )[val_indices]

    assert np.array_equal(
        train_persona,
        train_persona_dataset,
    )

    assert np.array_equal(
        val_persona,
        val_persona_dataset,
    )

    assert np.array_equal(
        train_content,
        train_content_dataset,
    )

    assert np.array_equal(
        val_content,
        val_content_dataset,
    )

    # --------------------------------------------------------
    # Teacher + GRL model
    # --------------------------------------------------------

    teacher = stage1.PersonaSubspaceModel(
        model_name="distilbert-base-uncased",
        num_persona_classes=200,
        freeze_layers=4,
        rep_dim=128,
        classifier_hidden=256,
        dropout=0.10,
    )

    teacher_ckpt = torch.load(
        teacher_checkpoint,
        map_location="cpu",
    )

    teacher.load_state_dict(
        teacher_ckpt["model_state_dict"]
    )

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    grl_ckpt = torch.load(
        checkpoint,
        map_location="cpu",
    )

    assert grl_ckpt.get("epoch") == 3
    assert grl_ckpt.get("seed") == seed

    model.load_state_dict(
        grl_ckpt["model_state_dict"],
        strict=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    collator = stage1.Collator(
        tokenizer,
        args.max_length,
    )

    print("=" * 80)
    print("E2_06F — ZC_HSIC CACHE")
    print("=" * 80)
    print("Seed:", seed)
    print("Checkpoint:", checkpoint)
    print("Device:", device)
    print(
        "Train/val:",
        len(train_indices),
        len(val_indices),
    )

    # --------------------------------------------------------
    # Extraction
    # --------------------------------------------------------

    train_raw, train_norm = extract(
        model,
        train_dataset,
        train_indices,
        collator,
        args.batch_size,
        device,
    )

    val_raw, val_norm = extract(
        model,
        val_dataset,
        val_indices,
        collator,
        args.batch_size,
        device,
    )

    assert train_raw.shape == (
        30000,
        128,
    )

    assert train_norm.shape == (
        30000,
        128,
    )

    assert val_raw.shape == (
        10000,
        128,
    )

    assert val_norm.shape == (
        10000,
        128,
    )

    assert np.isfinite(train_raw).all()
    assert np.isfinite(train_norm).all()
    assert np.isfinite(val_raw).all()
    assert np.isfinite(val_norm).all()

    train_norms = np.linalg.norm(
        train_norm,
        axis=1,
    )

    val_norms = np.linalg.norm(
        val_norm,
        axis=1,
    )

    max_norm_error = max(
        float(
            np.max(
                np.abs(
                    train_norms - 1.0
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    val_norms - 1.0
                )
            )
        ),
    )

    assert max_norm_error < 1e-5

    # --------------------------------------------------------
    # Save exact attacker cache
    # --------------------------------------------------------

    np.save(
        output_dir
        / "ZC_HSIC_RAW_train.npy",
        train_raw,
    )

    np.save(
        output_dir
        / "ZC_HSIC_RAW_val.npy",
        val_raw,
    )

    np.save(
        output_dir
        / "ZC_HSIC_train.npy",
        train_norm,
    )

    np.save(
        output_dir
        / "ZC_HSIC_val.npy",
        val_norm,
    )

    # Preserve exact E1 indices + labels.
    np.save(
        output_dir / "train_indices.npy",
        train_indices,
    )

    np.save(
        output_dir / "val_indices.npy",
        val_indices,
    )

    np.save(
        output_dir
        / "train_persona_labels.npy",
        train_persona,
    )

    np.save(
        output_dir
        / "val_persona_labels.npy",
        val_persona,
    )

    np.save(
        output_dir
        / "train_content_labels.npy",
        train_content,
    )

    np.save(
        output_dir
        / "val_content_labels.npy",
        val_content,
    )

    manifest = {
        "experiment": "E2",
        "subexperiment": "E2_06F",
        "baseline": "matched_HSIC",
        "representation": "ZC_HSIC",

        "seed": seed,

        "selected_epoch": 3,

        "checkpoint":
            str(checkpoint),

        "checkpoint_sha256":
            sha256_file(checkpoint),

        "train_samples":
            int(len(train_indices)),

        "val_samples":
            int(len(val_indices)),

        "stored_dimension": 128,

        "normalized_representation":
            True,

        "raw_representation_saved":
            True,

        "sampling_identical_to_E1":
            True,

        "persona_label_alignment":
            True,

        "content_label_alignment":
            True,

        "train_norm_mean":
            float(train_norms.mean()),

        "train_norm_std":
            float(train_norms.std()),

        "val_norm_mean":
            float(val_norms.mean()),

        "val_norm_std":
            float(val_norms.std()),

        "max_unit_norm_error":
            max_norm_error,

        "test_split_used":
            False,

        "status":
            "SUCCESS",

        "results_verified":
            False,
    }

    (
        output_dir
        / "cache_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        json.dumps(
            manifest,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
