#!/usr/bin/env python3

from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone

import numpy as np
import torch

from transformers import (
    AutoModel,
    AutoTokenizer,
)


# =====================================================================
# FIXED E9 ROOTS
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E9 = (
    TAI
    / "E9_architecture_family_generalization"
)

DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_02_FROZEN_BACKBONE_REP_V001"
)


# =====================================================================
# EXACT LOCKED MODEL REVISIONS FROM E9 PREFLIGHT
# =====================================================================

MODEL_SPECS = {

    "DISTILBERT_ENCODER_ONLY": {
        "model":
            "distilbert/distilbert-base-uncased",

        "revision":
            "12040accade4e8a0f71eabdb258fecc2e7e948be",

        "family":
            "encoder_only",
    },

    "GPT2_DECODER_ONLY": {
        "model":
            "openai-community/gpt2",

        "revision":
            "607a30d783dfa663caf39e06633721c8d4cfcd7e",

        "family":
            "decoder_only",
    },

    "BART_ENCODER_DECODER": {
        "model":
            "facebook/bart-base",

        "revision":
            "aadd2ab0ae0c8268c7c9693540e9904811f36177",

        "family":
            "encoder_decoder",
    },
}


MAX_LENGTH = 128
HIDDEN_SIZE = 768


# =====================================================================
# HELPERS
# =====================================================================

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_json_records(path):

    text = Path(path).read_text(
        encoding="utf-8"
    ).strip()

    try:

        obj = json.loads(text)

        if isinstance(obj, list):
            return obj

        if isinstance(obj, dict):

            for key in [
                "data",
                "records",
                "examples",
                "items",
            ]:

                if (
                    key in obj
                    and isinstance(
                        obj[key],
                        list,
                    )
                ):
                    return obj[key]

    except json.JSONDecodeError:

        records = []

        for line in text.splitlines():

            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

        return records

    raise RuntimeError(
        f"Unsupported JSON structure: {path}"
    )


def masked_mean(
    hidden,
    attention_mask,
):

    mask = (
        attention_mask
        .to(hidden.dtype)
        .unsqueeze(-1)
    )

    numerator = (
        hidden * mask
    ).sum(
        dim=1
    )

    denominator = (
        mask.sum(dim=1)
        .clamp_min(1.0)
    )

    return (
        numerator
        / denominator
    )


def shift_right(
    input_ids,
    pad_token_id,
    decoder_start_token_id,
):

    shifted = input_ids.new_full(
        input_ids.shape,
        pad_token_id,
    )

    shifted[:, 1:] = (
        input_ids[:, :-1]
    )

    shifted[:, 0] = (
        decoder_start_token_id
    )

    return shifted


# =====================================================================
# BACKBONE WRAPPER
# =====================================================================

class FrozenSentenceBackbone:

    def __init__(
        self,
        condition,
        device,
    ):

        spec = MODEL_SPECS[
            condition
        ]

        self.condition = condition
        self.family = spec[
            "family"
        ]

        self.model_name = spec[
            "model"
        ]

        self.revision = spec[
            "revision"
        ]

        self.device = device


        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                self.model_name,
                revision=self.revision,
                trust_remote_code=False,
            )
        )


        if (
            self.family
            ==
            "decoder_only"
            and
            self.tokenizer.pad_token_id
            is None
        ):

            if (
                self.tokenizer.eos_token_id
                is None
            ):
                raise RuntimeError(
                    "GPT-2 has no usable "
                    "padding/EOS token."
                )

            self.tokenizer.pad_token = (
                self.tokenizer.eos_token
            )


        self.model = (
            AutoModel.from_pretrained(
                self.model_name,
                revision=self.revision,
                trust_remote_code=False,
                use_safetensors=True,
            )
        )


        self.model.to(
            self.device
        )

        self.model.eval()


        for parameter in (
            self.model.parameters()
        ):
            parameter.requires_grad = False


    @torch.inference_mode()
    def encode(
        self,
        texts,
    ):

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )


        input_ids = (
            batch["input_ids"]
            .to(self.device)
        )

        attention_mask = (
            batch["attention_mask"]
            .to(self.device)
        )


        # -------------------------------------------------------------
        # Encoder-only or decoder-only
        # -------------------------------------------------------------

        if self.family in {
            "encoder_only",
            "decoder_only",
        }:

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )

            hidden = (
                outputs.last_hidden_state
            )

            pool_mask = (
                attention_mask
            )


        # -------------------------------------------------------------
        # Full encoder-decoder BART representation
        # -------------------------------------------------------------

        elif (
            self.family
            ==
            "encoder_decoder"
        ):

            pad_id = (
                self.tokenizer.pad_token_id
            )

            start_id = getattr(
                self.model.config,
                "decoder_start_token_id",
                None,
            )


            if pad_id is None:
                raise RuntimeError(
                    "BART pad token missing."
                )

            if start_id is None:
                raise RuntimeError(
                    "BART decoder start token missing."
                )


            decoder_input_ids = (
                shift_right(
                    input_ids,
                    pad_id,
                    start_id,
                )
            )


            decoder_attention_mask = (
                decoder_input_ids
                .ne(pad_id)
                .long()
            )


            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=(
                    decoder_input_ids
                ),
                decoder_attention_mask=(
                    decoder_attention_mask
                ),
                use_cache=False,
                return_dict=True,
            )


            hidden = (
                outputs.last_hidden_state
            )

            pool_mask = (
                decoder_attention_mask
            )


        else:

            raise RuntimeError(
                self.family
            )


        pooled = masked_mean(
            hidden,
            pool_mask,
        )


        if (
            pooled.ndim != 2
            or
            pooled.shape[1]
            != HIDDEN_SIZE
        ):

            raise RuntimeError(
                f"Unexpected representation "
                f"shape {pooled.shape}"
            )


        if not torch.isfinite(
            pooled
        ).all():

            raise RuntimeError(
                "Non-finite representation found."
            )


        return (
            pooled
            .float()
            .cpu()
            .numpy()
        )


# =====================================================================
# SPLIT BUILDER
# =====================================================================

def build_split(
    encoder,
    split,
    records,
    batch_size,
    out_path,
):

    n = len(records)


    array = (
        np.lib.format.open_memmap(
            out_path,
            mode="w+",
            dtype=np.float32,
            shape=(
                n,
                HIDDEN_SIZE,
            ),
        )
    )


    for start in range(
        0,
        n,
        batch_size,
    ):

        end = min(
            start + batch_size,
            n,
        )


        texts = [
            str(
                records[i]["text"]
            )
            for i in range(
                start,
                end,
            )
        ]


        encoded = (
            encoder.encode(
                texts
            )
        )


        expected_shape = (
            end - start,
            HIDDEN_SIZE,
        )


        if (
            encoded.shape
            !=
            expected_shape
        ):
            raise RuntimeError(
                f"{split}: expected "
                f"{expected_shape}, "
                f"got {encoded.shape}"
            )


        array[
            start:end
        ] = encoded


        if (
            start == 0
            or
            end == n
            or
            end % 4096 < batch_size
        ):

            print(
                f"{split}: "
                f"{end}/{n}"
            )


    array.flush()

    del array


# =====================================================================
# MAIN
# =====================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=sorted(
            MODEL_SPECS
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )


    args = parser.parse_args()


    final_dir = (
        CACHE_ROOT
        / args.condition
    )

    temp_dir = (
        CACHE_ROOT
        / (
            ".TMP_"
            + args.condition
        )
    )


    if final_dir.exists():

        raise FileExistsError(
            f"Final cache already exists. "
            f"Refusing overwrite:\n"
            f"{final_dir}"
        )


    if temp_dir.exists():

        raise FileExistsError(
            f"Temporary cache directory "
            f"already exists. "
            f"Do not delete automatically:\n"
            f"{temp_dir}"
        )


    temp_dir.mkdir(
        parents=True,
        exist_ok=False,
    )


    train_path = (
        DATA / "train.json"
    )

    val_path = (
        DATA / "val.json"
    )


    # Explicitly no test.json access.
    train_records = (
        load_json_records(
            train_path
        )
    )

    val_records = (
        load_json_records(
            val_path
        )
    )


    print("=" * 100)
    print(
        "E9 FROZEN BACKBONE REPRESENTATION BUILD"
    )
    print("=" * 100)

    print(
        "Condition:",
        args.condition,
    )

    print(
        "Train records:",
        len(train_records),
    )

    print(
        "Val records:",
        len(val_records),
    )

    print(
        "Test accessed: FALSE"
    )


    if (
        len(train_records)
        !=
        117676
    ):
        raise RuntimeError(
            "Unexpected train count."
        )


    if (
        len(val_records)
        !=
        14667
    ):
        raise RuntimeError(
            "Unexpected val count."
        )


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Device:",
        device,
    )


    encoder = (
        FrozenSentenceBackbone(
            condition=args.condition,
            device=device,
        )
    )


    train_out = (
        temp_dir
        / "H_train.npy"
    )

    val_out = (
        temp_dir
        / "H_val.npy"
    )


    build_split(
        encoder,
        "train",
        train_records,
        args.batch_size,
        train_out,
    )


    build_split(
        encoder,
        "val",
        val_records,
        args.batch_size,
        val_out,
    )


    # ---------------------------------------------------------------
    # Post-write validation
    # ---------------------------------------------------------------

    H_train = np.load(
        train_out,
        mmap_mode="r",
    )

    H_val = np.load(
        val_out,
        mmap_mode="r",
    )


    if (
        H_train.shape
        !=
        (117676, 768)
    ):
        raise RuntimeError(
            H_train.shape
        )


    if (
        H_val.shape
        !=
        (14667, 768)
    ):
        raise RuntimeError(
            H_val.shape
        )


    # Sample finite checks without loading all into RAM.
    for name, arr in [
        (
            "train",
            H_train,
        ),
        (
            "val",
            H_val,
        ),
    ]:

        positions = np.linspace(
            0,
            len(arr) - 1,
            num=min(
                1024,
                len(arr),
            ),
            dtype=int,
        )


        sample = np.asarray(
            arr[positions]
        )


        if not np.isfinite(
            sample
        ).all():

            raise RuntimeError(
                f"{name}: non-finite values."
            )


        if float(
            sample.std()
        ) <= 0:

            raise RuntimeError(
                f"{name}: zero variation."
            )


    metadata = {
        "experiment":
            "E9_architecture_family_generalization",

        "artifact":
            "frozen_backbone_representations",

        "version":
            "V001",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "condition":
            args.condition,

        "family":
            MODEL_SPECS[
                args.condition
            ]["family"],

        "hf_model":
            MODEL_SPECS[
                args.condition
            ]["model"],

        "hf_revision":
            MODEL_SPECS[
                args.condition
            ]["revision"],

        "pooling":
            "masked_mean",

        "max_length":
            MAX_LENGTH,

        "dtype":
            "float32",

        "hidden_size":
            HIDDEN_SIZE,

        "batch_size":
            args.batch_size,

        "backbone_frozen":
            True,

        "backbone_eval_mode":
            True,

        "training_performed":
            False,

        "validation_metrics_computed":
            False,

        "test_accessed":
            False,

        "source_data": {
            "train": {
                "path":
                    str(train_path),

                "sha256":
                    sha256(
                        train_path
                    ),

                "records":
                    len(
                        train_records
                    ),
            },

            "val": {
                "path":
                    str(val_path),

                "sha256":
                    sha256(
                        val_path
                    ),

                "records":
                    len(
                        val_records
                    ),
            },
        },

        "representations": {
            "train": {
                "shape":
                    list(
                        H_train.shape
                    ),

                "sha256":
                    sha256(
                        train_out
                    ),
            },

            "val": {
                "shape":
                    list(
                        H_val.shape
                    ),

                "sha256":
                    sha256(
                        val_out
                    ),
            },
        },
    }


    metadata_path = (
        temp_dir
        / "METADATA_V001.json"
    )


    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


    del H_train
    del H_val
    del encoder

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    # Atomic finalization.
    temp_dir.rename(
        final_dir
    )


    for path in (
        final_dir.rglob("*")
    ):

        if path.is_file():
            path.chmod(
                0o444
            )


    final_dir.chmod(
        0o555
    )


    print()
    print("=" * 100)
    print("CACHE BUILD COMPLETE")
    print("=" * 100)

    print(
        "Condition:",
        args.condition,
    )

    print(
        "Final directory:",
        final_dir,
    )

    print(
        "TRAINING PERFORMED : FALSE"
    )

    print(
        "TEST ACCESSED      : FALSE"
    )


if __name__ == "__main__":
    main()
