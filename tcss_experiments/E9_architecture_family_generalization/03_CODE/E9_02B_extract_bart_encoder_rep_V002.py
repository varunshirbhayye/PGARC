#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import torch

from transformers import (
    AutoModel,
    AutoTokenizer,
)


# =====================================================================
# FROZEN CONFIG
# =====================================================================

MODEL_NAME = "facebook/bart-base"

MODEL_REVISION = (
    "aadd2ab0ae0c8268c7c9693540e9904811f36177"
)

HIDDEN_DIM = 768
MAX_LENGTH = 128


DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

OUT_ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200/"
    "tai_experiments/"
    "E9_architecture_family_generalization/"
    "05_CACHE/"
    "E9_02_FROZEN_BACKBONE_REP_V002/"
    "BART_ENCODER_SIDE"
)


# =====================================================================
# HELPERS
# =====================================================================

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


def load_records(path):

    text = path.read_text(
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
                        list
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

    denom = (
        mask.sum(
            dim=1
        )
        .clamp_min(
            1.0
        )
    )

    return (
        (
            hidden
            *
            mask
        ).sum(
            dim=1
        )
        /
        denom
    )


# =====================================================================
# ARGS
# =====================================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    required=True,
    choices=[
        "train",
        "val",
    ],
)

parser.add_argument(
    "--batch_size",
    type=int,
    default=64,
)

args = parser.parse_args()


# =====================================================================
# SAFETY
# =====================================================================

split_file = (
    DATA
    /
    f"{args.split}.json"
)

if not split_file.exists():
    raise FileNotFoundError(
        split_file
    )


OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


out_npy = (
    OUT_ROOT
    /
    f"H_RAW_{args.split}.npy"
)

metadata_path = (
    OUT_ROOT
    /
    f"H_RAW_{args.split}_metadata.json"
)


if (
    out_npy.exists()
    or
    metadata_path.exists()
):

    raise FileExistsError(
        "Output already exists. "
        "Refusing overwrite."
    )


# =====================================================================
# DATA
# =====================================================================

records = load_records(
    split_file
)

texts = [
    str(
        r["text"]
    )
    for r in records
]

n = len(
    texts
)


print("=" * 100)
print(
    "E9 V002 BART ENCODER REPRESENTATION EXTRACTION"
)
print("=" * 100)

print(
    "Split       :",
    args.split
)

print(
    "Examples    :",
    n
)

print(
    "Model       :",
    MODEL_NAME
)

print(
    "Revision    :",
    MODEL_REVISION
)

print(
    "Pooling     : masked_mean"
)

print(
    "Output      :",
    out_npy
)


# =====================================================================
# MODEL
# =====================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else
    "cpu"
)


tokenizer = (
    AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )
)


model = (
    AutoModel.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=False,
        use_safetensors=True,
    )
)


model.to(
    device
)

model.eval()


for p in model.parameters():
    p.requires_grad = False


# =====================================================================
# MEMMAP OUTPUT
# =====================================================================

arr = np.lib.format.open_memmap(
    out_npy,
    mode="w+",
    dtype=np.float32,
    shape=(
        n,
        HIDDEN_DIM,
    ),
)


# =====================================================================
# EXTRACTION
# =====================================================================

write_pos = 0


with torch.inference_mode():

    for start in range(
        0,
        n,
        args.batch_size,
    ):

        end = min(
            start
            +
            args.batch_size,
            n,
        )


        batch_texts = texts[
            start:end
        ]


        batch = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )


        input_ids = (
            batch[
                "input_ids"
            ].to(
                device
            )
        )

        attention_mask = (
            batch[
                "attention_mask"
            ].to(
                device
            )
        )


        # -------------------------------------------------------------
        # IMPORTANT:
        # Encoder side ONLY.
        #
        # We deliberately do not provide decoder_input_ids and do not
        # use BART decoder hidden states in the primary V002 condition.
        # -------------------------------------------------------------

        encoder_outputs = (
            model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
        )


        hidden = (
            encoder_outputs
            .last_hidden_state
        )


        if hidden.shape[-1] != HIDDEN_DIM:

            raise RuntimeError(
                f"Expected hidden dim {HIDDEN_DIM}, "
                f"got {hidden.shape}"
            )


        pooled = masked_mean(
            hidden,
            attention_mask,
        )


        if not torch.isfinite(
            pooled
        ).all():

            raise RuntimeError(
                "Non-finite pooled representation."
            )


        pooled_np = (
            pooled
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )


        arr[
            write_pos:
            write_pos
            +
            len(
                pooled_np
            )
        ] = pooled_np


        write_pos += len(
            pooled_np
        )


        if (
            start == 0
            or
            end == n
            or
            (start // args.batch_size)
            % 100
            == 0
        ):

            print(
                f"{end:>7d}/{n}"
            )


arr.flush()

del arr


if write_pos != n:

    raise RuntimeError(
        f"Expected {n} writes, got {write_pos}"
    )


# =====================================================================
# VERIFY
# =====================================================================

check = np.load(
    out_npy,
    mmap_mode="r",
)


if check.shape != (
    n,
    HIDDEN_DIM,
):

    raise RuntimeError(
        f"Unexpected saved shape {check.shape}"
    )


if not np.isfinite(
    check[
        :min(
            n,
            2048
        )
    ]
).all():

    raise RuntimeError(
        "Non-finite values in saved file."
    )


metadata = {
    "status":
        "PASS",

    "experiment":
        "E9",

    "version":
        "V002",

    "condition":
        "BART_ENCODER_SIDE",

    "architecture_family":
        "encoder_decoder",

    "hf_model":
        MODEL_NAME,

    "hf_revision":
        MODEL_REVISION,

    "representation":
        "masked_mean_final_encoder_hidden_state",

    "decoder_used_for_primary_representation":
        False,

    "split":
        args.split,

    "examples":
        n,

    "shape":
        list(
            check.shape
        ),

    "dtype":
        str(
            check.dtype
        ),

    "max_sequence_length":
        MAX_LENGTH,

    "batch_size":
        args.batch_size,

    "backbone_frozen":
        True,

    "training_performed":
        False,

    "test_data_used":
        False,

    "source_json":
        str(
            split_file
        ),

    "source_json_sha256":
        sha256(
            split_file
        ),

    "representation_sha256":
        sha256(
            out_npy
        ),
}


metadata_path.write_text(
    json.dumps(
        metadata,
        indent=2,
    )
    +
    "\n",
    encoding="utf-8",
)


# =====================================================================
# FREEZE
# =====================================================================

os.chmod(
    out_npy,
    0o444,
)

os.chmod(
    metadata_path,
    0o444,
)


print()
print("=" * 100)
print("EXTRACTION COMPLETE")
print("=" * 100)

print(
    "Shape  :",
    check.shape
)

print(
    "SHA256 :",
    metadata[
        "representation_sha256"
    ]
)

print(
    "READONLY: TRUE"
)

print(
    "TEST USED: FALSE"
)

print("=" * 100)
