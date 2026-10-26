#!/usr/bin/env python3

from pathlib import Path
import gc
import hashlib
import json
import platform
import sys

import numpy as np
import torch
import transformers

from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
)

try:
    from huggingface_hub import model_info
except Exception:
    model_info = None


# =====================================================================
# HARD-CODED E9 PREFLIGHT SCOPE
# =====================================================================

DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

TRAIN_JSON = DATA / "train.json"

OUT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200/"
    "tai_experiments/"
    "E9_architecture_family_generalization/"
    "01_PREFLIGHT/"
    "E9_01_ARCHITECTURE_PREFLIGHT_RESULT_V001.json"
)

MAX_LEN = 128

MODEL_SPECS = {
    "DISTILBERT_ENCODER_ONLY": {
        "hf_model": "distilbert/distilbert-base-uncased",
        "family": "encoder_only",
        "expected_model_type": "distilbert",
        "expected_is_encoder_decoder": False,
    },

    "GPT2_DECODER_ONLY": {
        "hf_model": "openai-community/gpt2",
        "family": "decoder_only",
        "expected_model_type": "gpt2",
        "expected_is_encoder_decoder": False,
    },

    "BART_ENCODER_DECODER": {
        "hf_model": "facebook/bart-base",
        "family": "encoder_decoder",
        "expected_model_type": "bart",
        "expected_is_encoder_decoder": True,
    },
}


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


def load_json_records(path):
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
                    and isinstance(obj[key], list)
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
        "Unsupported train.json structure."
    )


def hidden_size(config):
    for attr in [
        "hidden_size",
        "n_embd",
        "d_model",
        "dim",
    ]:
        value = getattr(
            config,
            attr,
            None,
        )

        if value is not None:
            return int(value)

    raise RuntimeError(
        "Could not determine hidden size."
    )


def masked_mean(
    hidden,
    mask,
):
    mask = mask.to(
        hidden.dtype
    ).unsqueeze(-1)

    denom = mask.sum(
        dim=1
    ).clamp_min(
        1.0
    )

    return (
        hidden * mask
    ).sum(
        dim=1
    ) / denom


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
        input_ids[:, :-1].clone()
    )

    shifted[:, 0] = (
        decoder_start_token_id
    )

    return shifted


def resolve_hf_sha(
    model_name,
    config,
):
    result = {
        "hub_model_info_sha": None,
        "transformers_commit_hash": getattr(
            config,
            "_commit_hash",
            None,
        ),
    }

    if model_info is not None:
        try:
            info = model_info(
                model_name
            )

            result[
                "hub_model_info_sha"
            ] = info.sha

        except Exception as exc:
            result[
                "hub_model_info_error"
            ] = repr(exc)

    return result


# =====================================================================
# SAFETY
# =====================================================================

if OUT.exists():
    raise FileExistsError(
        "Preflight result already exists. "
        "Refusing to overwrite."
    )

if not TRAIN_JSON.exists():
    raise FileNotFoundError(
        TRAIN_JSON
    )

records = load_json_records(
    TRAIN_JSON
)

texts = [
    str(r["text"])
    for r in records[:4]
]

if len(texts) != 4:
    raise RuntimeError(
        "Could not obtain four training texts."
    )


# =====================================================================
# ENVIRONMENT
# =====================================================================

result = {
    "status": "RUNNING",

    "scope": "PREFLIGHT_ONLY",

    "training_performed": False,

    "validation_metrics_computed": False,

    "test_data_used": False,

    "test_inference_performed": False,

    "environment": {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    },

    "data": {
        "train_json": str(
            TRAIN_JSON
        ),
        "train_json_sha256": sha256(
            TRAIN_JSON
        ),
        "train_records": len(
            records
        ),
        "sample_count": len(
            texts
        ),
    },

    "representation_protocol": {
        "max_sequence_length": MAX_LEN,
        "pooling": "masked_mean",
        "expected_hidden_dimension": 768,

        "bart_definition": (
            "Full encoder-decoder forward. "
            "Decoder inputs are the clean input IDs shifted right "
            "deterministically. Sentence representation is masked mean "
            "of the final decoder hidden states."
        ),

        "gpt2_definition": (
            "Masked mean of final causal decoder hidden states."
        ),

        "distilbert_definition": (
            "Masked mean of final encoder hidden states."
        ),
    },

    "models": {},
}


# =====================================================================
# MODEL PREFLIGHT
# =====================================================================

overall_pass = True


for key, spec in MODEL_SPECS.items():

    print()
    print("=" * 100)
    print(key)
    print("=" * 100)

    model_name = spec[
        "hf_model"
    ]

    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=False,
    )

    if key == "GPT2_DECODER_ONLY":

        if tokenizer.pad_token_id is None:

            if tokenizer.eos_token_id is None:
                raise RuntimeError(
                    "GPT-2 has neither pad nor EOS token."
                )

            tokenizer.pad_token = (
                tokenizer.eos_token
            )


    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=False,
        use_safetensors=True,
    )

    model.eval()

    for p in model.parameters():
        p.requires_grad = False


    hdim = hidden_size(
        config
    )

    model_type = str(
        config.model_type
    )

    is_enc_dec = bool(
        getattr(
            config,
            "is_encoder_decoder",
            False,
        )
    )


    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )


    with torch.no_grad():

        if key in {
            "DISTILBERT_ENCODER_ONLY",
            "GPT2_DECODER_ONLY",
        }:

            outputs = model(
                input_ids=batch[
                    "input_ids"
                ],
                attention_mask=batch[
                    "attention_mask"
                ],
                return_dict=True,
            )

            hidden = (
                outputs.last_hidden_state
            )

            pool_mask = batch[
                "attention_mask"
            ]

            encoder_shape = None


        elif key == "BART_ENCODER_DECODER":

            pad_id = (
                tokenizer.pad_token_id
            )

            start_id = getattr(
                config,
                "decoder_start_token_id",
                None,
            )

            if pad_id is None:
                raise RuntimeError(
                    "BART pad token ID missing."
                )

            if start_id is None:
                raise RuntimeError(
                    "BART decoder_start_token_id missing."
                )

            decoder_input_ids = (
                shift_right(
                    batch["input_ids"],
                    pad_id,
                    start_id,
                )
            )

            decoder_attention_mask = (
                decoder_input_ids
                .ne(
                    pad_id
                )
                .long()
            )

            outputs = model(
                input_ids=batch[
                    "input_ids"
                ],
                attention_mask=batch[
                    "attention_mask"
                ],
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

            encoder_shape = list(
                outputs
                .encoder_last_hidden_state
                .shape
            )

        else:
            raise RuntimeError(
                f"Unsupported condition {key}"
            )


        pooled = masked_mean(
            hidden,
            pool_mask,
        )


    checks = {
        "model_type_matches":
            (
                model_type
                ==
                spec[
                    "expected_model_type"
                ]
            ),

        "architecture_flag_matches":
            (
                is_enc_dec
                ==
                spec[
                    "expected_is_encoder_decoder"
                ]
            ),

        "hidden_dimension_is_768":
            (
                hdim
                ==
                768
            ),

        "hidden_output_dimension_is_768":
            (
                hidden.shape[-1]
                ==
                768
            ),

        "pooled_shape_correct":
            (
                list(
                    pooled.shape
                )
                ==
                [
                    len(texts),
                    768,
                ]
            ),

        "pooled_is_finite":
            bool(
                torch.isfinite(
                    pooled
                ).all()
            ),

        "pooled_has_variation":
            bool(
                pooled.std()
                >
                0
            ),
    }


    passed = all(
        checks.values()
    )

    overall_pass = (
        overall_pass
        and passed
    )


    resolved = resolve_hf_sha(
        model_name,
        config,
    )


    param_count = sum(
        p.numel()
        for p in model.parameters()
    )


    result[
        "models"
    ][key] = {
        "hf_model":
            model_name,

        "family":
            spec[
                "family"
            ],

        "model_type":
            model_type,

        "is_encoder_decoder":
            is_enc_dec,

        "hidden_dimension":
            hdim,

        "parameter_count":
            int(
                param_count
            ),

        "tokenizer_class":
            tokenizer.__class__.__name__,

        "model_class":
            model.__class__.__name__,

        "pad_token_id":
            tokenizer.pad_token_id,

        "eos_token_id":
            tokenizer.eos_token_id,

        "decoder_start_token_id":
            getattr(
                config,
                "decoder_start_token_id",
                None,
            ),

        "tokenized_shape":
            list(
                batch[
                    "input_ids"
                ].shape
            ),

        "hidden_shape":
            list(
                hidden.shape
            ),

        "encoder_hidden_shape":
            encoder_shape,

        "pooled_shape":
            list(
                pooled.shape
            ),

        "pooled_mean":
            float(
                pooled.mean()
            ),

        "pooled_std":
            float(
                pooled.std()
            ),

        "checks":
            checks,

        "pass":
            passed,

        "resolved_revision":
            resolved,
    }


    print(
        "model       :",
        model_name,
    )

    print(
        "class       :",
        model.__class__.__name__,
    )

    print(
        "model type  :",
        model_type,
    )

    print(
        "enc-dec     :",
        is_enc_dec,
    )

    print(
        "hidden dim  :",
        hdim,
    )

    print(
        "hidden      :",
        tuple(
            hidden.shape
        ),
    )

    print(
        "pooled      :",
        tuple(
            pooled.shape
        ),
    )

    print(
        "revision    :",
        resolved,
    )

    print(
        "PASS        :",
        passed,
    )


    del model
    del tokenizer
    del config
    del batch
    del outputs
    del hidden
    del pooled

    gc.collect()


# =====================================================================
# FINALIZE
# =====================================================================

result[
    "status"
] = (
    "PASS"
    if overall_pass
    else
    "FAIL"
)


OUT.write_text(
    json.dumps(
        result,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


print()
print("=" * 100)
print(
    "E9 ARCHITECTURE PREFLIGHT:",
    result["status"],
)
print("=" * 100)

print(
    "TRAINING PERFORMED      : FALSE"
)

print(
    "VALIDATION METRICS      : FALSE"
)

print(
    "TEST DATA USED          : FALSE"
)

print(
    "RESULT:",
    OUT,
)

if not overall_pass:
    raise SystemExit(1)
