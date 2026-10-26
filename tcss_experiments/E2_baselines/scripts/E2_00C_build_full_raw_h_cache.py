#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
)


MODEL_NAME = "distilbert-base-uncased"
HIDDEN_DIM = 768


def save_json(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        ) + "\n"
    )


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def tensor_state_hash(state):
    """
    Deterministic SHA256 over tensor names, shapes,
    dtypes and bytes.
    """

    h = hashlib.sha256()

    for name in sorted(state):

        tensor = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(
            name.encode()
        )

        h.update(
            str(tuple(tensor.shape)).encode()
        )

        h.update(
            str(tensor.dtype).encode()
        )

        h.update(
            tensor.numpy().tobytes()
        )

    return h.hexdigest()


def locate_checkpoint(root, seed):

    matches = list(
        root.rglob(
            f"selected_persona_teacher_seed{seed}.pt"
        )
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one Stage-1 checkpoint "
            f"for seed {seed}; found {len(matches)}:\n"
            + "\n".join(
                str(x)
                for x in matches
            )
        )

    return matches[0]


def load_checkpoint(path):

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


def get_encoder_state(checkpoint):

    state = checkpoint[
        "model_state_dict"
    ]

    encoder_state = {}

    prefix = "encoder."

    for key, value in state.items():

        if key.startswith(prefix):
            encoder_state[
                key[len(prefix):]
            ] = value

    if not encoder_state:
        raise RuntimeError(
            "No encoder.* tensors found "
            "in Stage-1 checkpoint."
        )

    return encoder_state


def load_reference_utils(reference_file):

    spec = (
        importlib.util.spec_from_file_location(
            "phase4h_reference",
            reference_file,
        )
    )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    required = [
        "load_records",
        "find_split_file",
        "load_content_labels",
        "PersonaContentDataset",
        "Collator",
    ]

    for name in required:

        if not hasattr(
            module,
            name,
        ):
            raise RuntimeError(
                f"Reference module missing: {name}"
            )

    return module


@torch.inference_mode()
def extract_split(
    encoder,
    dataset,
    tokenizer,
    collator_cls,
    output_path,
    batch_size,
    max_length,
    device,
):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
        collate_fn=collator_cls(
            tokenizer,
            max_length,
        ),
    )

    output = (
        np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.float32,
            shape=(
                len(dataset),
                HIDDEN_DIM,
            ),
        )
    )

    encoder.eval()

    cursor = 0

    start = time.time()

    for step, batch in enumerate(
        loader,
        start=1,
    ):

        input_ids = (
            batch["input_ids"]
            .to(
                device,
                non_blocking=True,
            )
        )

        attention_mask = (
            batch["attention_mask"]
            .to(
                device,
                non_blocking=True,
            )
        )

        result = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        h = (
            result
            .last_hidden_state[:, 0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        n = len(h)

        output[
            cursor:cursor+n
        ] = h

        cursor += n

        if (
            step == 1
            or step % 50 == 0
            or cursor == len(dataset)
        ):
            print(
                f"  {cursor:>7d}/"
                f"{len(dataset):<7d}"
                f"  elapsed="
                f"{time.time()-start:.1f}s",
                flush=True,
            )

    output.flush()

    if cursor != len(dataset):
        raise RuntimeError(
            f"Extraction length mismatch: "
            f"{cursor} != {len(dataset)}"
        )


def compare_e1_cache(
    full_train,
    full_val,
    full_persona_train,
    full_persona_val,
    full_content_train,
    full_content_val,
    e1_cache_root,
):

    results = {}

    for seed in [42, 43, 44]:

        base = (
            e1_cache_root
            / f"seed{seed}"
        )

        train_idx = np.load(
            base
            / "train_indices.npy"
        )

        val_idx = np.load(
            base
            / "val_indices.npy"
        )

        old_train = np.load(
            base
            / "H_RAW_train.npy",
            mmap_mode="r",
        )

        old_val = np.load(
            base
            / "H_RAW_val.npy",
            mmap_mode="r",
        )

        train_diff = float(
            np.max(
                np.abs(
                    np.asarray(
                        full_train[
                            train_idx
                        ]
                    )
                    -
                    np.asarray(
                        old_train
                    )
                )
            )
        )

        val_diff = float(
            np.max(
                np.abs(
                    np.asarray(
                        full_val[
                            val_idx
                        ]
                    )
                    -
                    np.asarray(
                        old_val
                    )
                )
            )
        )

        persona_train_ok = bool(
            np.array_equal(
                full_persona_train[
                    train_idx
                ],
                np.load(
                    base
                    / "train_persona_labels.npy"
                ),
            )
        )

        persona_val_ok = bool(
            np.array_equal(
                full_persona_val[
                    val_idx
                ],
                np.load(
                    base
                    / "val_persona_labels.npy"
                ),
            )
        )

        content_train_ok = bool(
            np.array_equal(
                full_content_train[
                    train_idx
                ],
                np.load(
                    base
                    / "train_content_labels.npy"
                ),
            )
        )

        content_val_ok = bool(
            np.array_equal(
                full_content_val[
                    val_idx
                ],
                np.load(
                    base
                    / "val_content_labels.npy"
                ),
            )
        )

        results[
            str(seed)
        ] = {
            "train_max_abs_diff":
                train_diff,

            "val_max_abs_diff":
                val_diff,

            "train_persona_labels_match":
                persona_train_ok,

            "val_persona_labels_match":
                persona_val_ok,

            "train_content_labels_match":
                content_train_ok,

            "val_content_labels_match":
                content_val_ok,

            "passed": bool(
                np.allclose(
                    np.asarray(full_train[train_idx]),
                    np.asarray(old_train),
                    atol=2e-5,
                    rtol=1e-5,
                )
                and np.allclose(
                    np.asarray(full_val[val_idx]),
                    np.asarray(old_val),
                    atol=2e-5,
                    rtol=1e-5,
                )
                and persona_train_ok
                and persona_val_ok
                and content_train_ok
                and content_val_ok
            ),
            "alignment_type":
                "numerical_equivalence_float32",
            "atol": 2e-5,
            "rtol": 1e-5,
        }

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--labels-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--e1-cache-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--reference-file",
        required=True,
        type=Path,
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

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        args.output_dir
        / "status.json"
    )

    save_json(
        status_path,
        {
            "experiment":
                "E2",
            "subexperiment":
                "E2_00C",
            "status":
                "RUNNING",
            "results_verified":
                False,
        },
    )

    print("=" * 80)
    print(
        "E2_00C — CANONICAL FULL RAW-H CACHE"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Check that Stage-1 encoder is actually identical
    # across seeds.
    # --------------------------------------------------------

    encoder_states = {}
    encoder_hashes = {}
    checkpoint_paths = {}

    for seed in [42, 43, 44]:

        ckpt_path = (
            locate_checkpoint(
                args.root,
                seed,
            )
        )

        checkpoint_paths[
            str(seed)
        ] = str(ckpt_path)

        checkpoint = (
            load_checkpoint(
                ckpt_path
            )
        )

        encoder_state = (
            get_encoder_state(
                checkpoint
            )
        )

        encoder_states[
            seed
        ] = encoder_state

        encoder_hashes[
            str(seed)
        ] = tensor_state_hash(
            encoder_state
        )

    unique_hashes = set(
        encoder_hashes.values()
    )

    if len(unique_hashes) != 1:

        raise RuntimeError(
            "Frozen Stage-1 encoder differs "
            "across seeds:\n"
            + json.dumps(
                encoder_hashes,
                indent=2,
            )
        )

    print(
        "Cross-seed encoder identity: PASS"
    )

    print(
        "Encoder SHA256:",
        encoder_hashes["42"],
    )

    # --------------------------------------------------------
    # Build exact frozen encoder from seed42 weights.
    # --------------------------------------------------------

    encoder = (
        AutoModel.from_pretrained(
            MODEL_NAME
        )
    )

    load_result = (
        encoder.load_state_dict(
            encoder_states[42],
            strict=True,
        )
    )

    print(
        "Encoder load:",
        load_result,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    encoder.to(
        device
    )

    encoder.eval()

    for parameter in (
        encoder.parameters()
    ):
        parameter.requires_grad = False

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME,
            use_fast=True,
        )
    )

    # --------------------------------------------------------
    # Reuse established dataset preprocessing.
    # --------------------------------------------------------

    ref = load_reference_utils(
        args.reference_file
    )

    train_records = (
        ref.load_records(
            ref.find_split_file(
                args.data_dir,
                "train",
            )
        )
    )

    val_records = (
        ref.load_records(
            ref.find_split_file(
                args.data_dir,
                "val",
            )
        )
    )

    train_content = (
        ref.load_content_labels(
            args.labels_dir,
            "train",
        )
    )

    val_content = (
        ref.load_content_labels(
            args.labels_dir,
            "val",
        )
    )

    train_dataset = (
        ref.PersonaContentDataset(
            train_records,
            train_content,
        )
    )

    val_dataset = (
        ref.PersonaContentDataset(
            val_records,
            val_content,
        )
    )

    if len(train_dataset) != 117676:
        raise RuntimeError(
            f"Unexpected train size: "
            f"{len(train_dataset)}"
        )

    if len(val_dataset) != 14667:
        raise RuntimeError(
            f"Unexpected val size: "
            f"{len(val_dataset)}"
        )

    # --------------------------------------------------------
    # Save full labels and indices.
    # --------------------------------------------------------

    persona_train = np.asarray(
        train_dataset.persona_labels,
        dtype=np.int64,
    )

    persona_val = np.asarray(
        val_dataset.persona_labels,
        dtype=np.int64,
    )

    content_train = np.asarray(
        train_dataset.content_labels,
        dtype=np.int64,
    )

    content_val = np.asarray(
        val_dataset.content_labels,
        dtype=np.int64,
    )

    np.save(
        args.output_dir
        / "train_indices.npy",
        np.arange(
            len(train_dataset),
            dtype=np.int64,
        ),
    )

    np.save(
        args.output_dir
        / "val_indices.npy",
        np.arange(
            len(val_dataset),
            dtype=np.int64,
        ),
    )

    np.save(
        args.output_dir
        / "train_persona_labels.npy",
        persona_train,
    )

    np.save(
        args.output_dir
        / "val_persona_labels.npy",
        persona_val,
    )

    np.save(
        args.output_dir
        / "train_content_labels.npy",
        content_train,
    )

    np.save(
        args.output_dir
        / "val_content_labels.npy",
        content_val,
    )

    # --------------------------------------------------------
    # Extract full H.
    # --------------------------------------------------------

    train_h_path = (
        args.output_dir
        / "H_RAW_FULL_train.npy"
    )

    val_h_path = (
        args.output_dir
        / "H_RAW_FULL_val.npy"
    )

    print()
    print(
        "Extracting FULL TRAIN H..."
    )

    extract_split(
        encoder=encoder,
        dataset=train_dataset,
        tokenizer=tokenizer,
        collator_cls=ref.Collator,
        output_path=train_h_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    print()
    print(
        "Extracting FULL VAL H..."
    )

    extract_split(
        encoder=encoder,
        dataset=val_dataset,
        tokenizer=tokenizer,
        collator_cls=ref.Collator,
        output_path=val_h_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
    )

    full_train = np.load(
        train_h_path,
        mmap_mode="r",
    )

    full_val = np.load(
        val_h_path,
        mmap_mode="r",
    )

    if full_train.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad train H shape: "
            f"{full_train.shape}"
        )

    if full_val.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad val H shape: "
            f"{full_val.shape}"
        )

    if not np.isfinite(
        full_train
    ).all():
        raise RuntimeError(
            "Non-finite train H."
        )

    if not np.isfinite(
        full_val
    ).all():
        raise RuntimeError(
            "Non-finite val H."
        )

    # --------------------------------------------------------
    # Critical provenance test:
    # sampled rows MUST reproduce E1.
    # --------------------------------------------------------

    alignment = (
        compare_e1_cache(
            full_train=full_train,
            full_val=full_val,
            full_persona_train=
                persona_train,
            full_persona_val=
                persona_val,
            full_content_train=
                content_train,
            full_content_val=
                content_val,
            e1_cache_root=
                args.e1_cache_root,
        )
    )

    if not all(
        x["passed"]
        for x in alignment.values()
    ):
        raise RuntimeError(
            "Full raw-H cache does not "
            "reproduce E1 cache:\n"
            + json.dumps(
                alignment,
                indent=2,
            )
        )

    print()
    print(
        "E1 alignment across seeds: PASS"
    )

    for seed, result in (
        alignment.items()
    ):
        print(
            f"seed{seed}: "
            f"train_diff="
            f"{result['train_max_abs_diff']:.3e} "
            f"val_diff="
            f"{result['val_max_abs_diff']:.3e}"
        )

    manifest = {
        "experiment":
            "E2",
        "subexperiment":
            "E2_00C",

        "model_name":
            MODEL_NAME,

        "pooling":
            "last_hidden_state[:,0]",

        "max_length":
            args.max_length,

        "dtype":
            "float32",

        "train_shape":
            list(full_train.shape),

        "val_shape":
            list(full_val.shape),

        "stage1_checkpoints":
            checkpoint_paths,

        "cross_seed_encoder_hashes":
            encoder_hashes,

        "cross_seed_encoder_identity":
            True,

        "e1_alignment":
            alignment,

        "test_split_used":
            False,

        "files": {
            "train_h":
                str(train_h_path),

            "val_h":
                str(val_h_path),
        },
    }

    save_json(
        args.output_dir
        / "cache_manifest.json",
        manifest,
    )

    save_json(
        status_path,
        {
            "experiment":
                "E2",
            "subexperiment":
                "E2_00C",
            "status":
                "SUCCESS",
            "results_verified":
                False,
            "cross_seed_encoder_identity":
                True,
            "e1_alignment_passed":
                True,
            "test_split_used":
                False,
        },
    )

    print()
    print("=" * 80)
    print(
        "E2_00C SUCCESS"
    )
    print("=" * 80)

    print(
        "Train H:",
        full_train.shape,
    )

    print(
        "Val H:",
        full_val.shape,
    )


if __name__ == "__main__":
    main()
