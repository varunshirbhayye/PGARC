#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import json

import numpy as np
import torch

from transformers import AutoTokenizer


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
E1 = TAI / "E1_external_leakage"
E6 = TAI / "E6_generalization_robustness"

OUT = E6 / "cache" / "E6_04"

STAGE1_PATH = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)

spec = importlib.util.spec_from_file_location(
    "stage1_e604",
    STAGE1_PATH,
)

stage1 = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(stage1)


def load_ckpt(path):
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


for seed in [42,43,44]:

    cache = (
        E1 / "cache"
        / f"seed{seed}"
    )

    manifest = json.loads(
        (
            cache
            / "cache_manifest.json"
        ).read_text()
    )

    ckpt_path = Path(
        manifest[
            "checkpoint_provenance"
        ]["stage1"]["path"]
    )

    ckpt = load_ckpt(
        ckpt_path
    )

    a = ckpt["args"]

    model_name = str(
        a["model_name"]
    )

    max_length = int(
        a["max_length"]
    )

    data_dir = Path(
        a["data_dir"]
    )

    labels_dir = Path(
        a["labels_dir"]
    )

    train_file = (
        stage1.find_split_file(
            data_dir,
            "train",
        )
    )

    train_records = (
        stage1.load_records(
            train_file
        )
    )

    train_content_full = (
        stage1.load_content_labels(
            labels_dir,
            "train",
        )
    )

    dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content_full,
        )
    )

    train_indices = np.load(
        cache / "train_indices.npy"
    )

    cached_persona = np.load(
        cache
        / "train_persona_labels.npy"
    )

    cached_content = np.load(
        cache
        / "train_content_labels.npy"
    )

    assert train_indices.shape == (30000,)

    assert np.array_equal(
        dataset.persona_labels[
            train_indices
        ],
        cached_persona,
    )

    assert np.array_equal(
        dataset.content_labels[
            train_indices
        ],
        cached_content,
    )

    texts = [
        dataset.texts[int(i)]
        for i in train_indices
    ]

    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            model_name,
            use_fast=True,
        )
    )

    lengths = []

    for start in range(
        0,
        len(texts),
        512,
    ):

        encoded = tokenizer(
            texts[start:start+512],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="np",
        )

        lengths.extend(
            encoded[
                "attention_mask"
            ]
            .sum(axis=1)
            .astype(np.int64)
            .tolist()
        )

    lengths = np.asarray(
        lengths,
        dtype=np.int64,
    )

    assert lengths.shape == (30000,)
    assert lengths.max() <= max_length

    out = (
        OUT / f"seed{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        out
        / "train_token_lengths.npy",
        lengths,
    )

    np.save(
        out
        / "train_indices.npy",
        train_indices,
    )

    print()
    print(
        f"SEED {seed}: "
        f"train token length "
        f"{lengths.min()}-{lengths.max()}"
    )

    for name, mask in [
        (
            "SHORT",
            lengths <= 12,
        ),
        (
            "MEDIUM",
            (lengths >= 13)
            & (lengths <= 16),
        ),
        (
            "LONG",
            lengths >= 17,
        ),
    ]:

        print(
            f"  {name:6s}: "
            f"{int(mask.sum())}"
        )

print()
print("=" * 80)
print("E6_04 TRAIN LENGTH RECONSTRUCTION COMPLETE")
print("SEEDS       : 3 / 3")
print("E1 IDENTITY : PASS")
print("TEST USED   : FALSE")
print("=" * 80)
