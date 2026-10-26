#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
E1 = TAI / "E1_external_leakage"
E6 = TAI / "E6_generalization_robustness"

OUT_ROOT = E6 / "cache" / "E6_04"
TABLES = E6 / "tables"
SUMMARY = E6 / "summary"

for p in [
    OUT_ROOT,
    TABLES,
    SUMMARY,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# Import the exact production Stage-1 dataset implementation
# ============================================================

STAGE1_PATH = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)

spec = importlib.util.spec_from_file_location(
    "advv2_stage1",
    STAGE1_PATH,
)

stage1 = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    stage1
)


SEEDS = [42, 43, 44]
BATCH_SIZE = 512

distribution_rows = []
sample_rows = []

checkpoint_settings = []


def load_ckpt(path):
    """
    Compatible with PyTorch versions whose torch.load
    may or may not expose weights_only.
    """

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


print("=" * 100)
print("E6_04 — EXACT TOKEN-LENGTH RECONSTRUCTION")
print("=" * 100)


for seed in SEEDS:

    cache = (
        E1 / "cache"
        / f"seed{seed}"
    )

    manifest_path = (
        cache
        / "cache_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    # --------------------------------------------------------
    # Stage-1 checkpoint comes directly from E1 provenance
    # --------------------------------------------------------

    stage1_path = Path(
        manifest[
            "checkpoint_provenance"
        ][
            "stage1"
        ][
            "path"
        ]
    )

    if not stage1_path.exists():
        raise FileNotFoundError(
            stage1_path
        )

    ckpt = load_ckpt(
        stage1_path
    )

    if "args" not in ckpt:
        raise RuntimeError(
            f"No args found in {stage1_path}"
        )

    args = ckpt["args"]

    model_name = str(
        args["model_name"]
    )

    max_length = int(
        args["max_length"]
    )

    data_dir = Path(
        args["data_dir"]
    )

    labels_dir = Path(
        args["labels_dir"]
    )

    checkpoint_settings.append(
        {
            "seed": seed,
            "model_name": model_name,
            "max_length": max_length,
            "data_dir": str(data_dir),
            "labels_dir": str(labels_dir),
            "stage1_checkpoint":
                str(stage1_path),
            "stage1_epoch":
                int(
                    ckpt.get(
                        "epoch",
                        -1,
                    )
                ),
        }
    )

    print()
    print("=" * 84)
    print(f"SEED {seed}")
    print("=" * 84)
    print("Stage1 checkpoint :", stage1_path)
    print("Model name        :", model_name)
    print("Max length        :", max_length)
    print("Data dir          :", data_dir)
    print("Labels dir        :", labels_dir)

    # --------------------------------------------------------
    # Reconstruct exact validation dataset
    # --------------------------------------------------------

    val_file = stage1.find_split_file(
        data_dir,
        "val",
    )

    val_records = stage1.load_records(
        val_file
    )

    val_content_full = (
        stage1.load_content_labels(
            labels_dir,
            "val",
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content_full,
        )
    )

    # --------------------------------------------------------
    # Exact E1 sampled validation indices
    # --------------------------------------------------------

    val_indices = np.load(
        cache
        / "val_indices.npy"
    )

    cached_persona = np.load(
        cache
        / "val_persona_labels.npy"
    )

    cached_content = np.load(
        cache
        / "val_content_labels.npy"
    )

    assert val_indices.shape == (10000,)
    assert cached_persona.shape == (10000,)
    assert cached_content.shape == (10000,)

    reconstructed_persona = (
        val_dataset
        .persona_labels[
            val_indices
        ]
    )

    reconstructed_content = (
        val_dataset
        .content_labels[
            val_indices
        ]
    )

    assert np.array_equal(
        reconstructed_persona,
        cached_persona,
    ), (
        seed,
        "persona label mismatch"
    )

    assert np.array_equal(
        reconstructed_content,
        cached_content,
    ), (
        seed,
        "content label mismatch"
    )

    print(
        "Index/label identity: PASS"
    )

    # --------------------------------------------------------
    # Exact selected texts, in exact E1 cache order
    # --------------------------------------------------------

    texts = [
        val_dataset.texts[
            int(i)
        ]
        for i in val_indices
    ]

    assert len(texts) == 10000

    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            model_name,
            use_fast=True,
        )
    )

    token_lengths = []

    # Optional diagnostic:
    # lengths BEFORE truncation.
    untruncated_lengths = []

    for start in range(
        0,
        len(texts),
        BATCH_SIZE,
    ):

        batch_texts = texts[
            start:
            start + BATCH_SIZE
        ]

        # ====================================================
        # Exact model-visible preprocessing
        # ====================================================

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="np",
        )

        attention = (
            encoded[
                "attention_mask"
            ]
        )

        lengths = (
            attention.sum(
                axis=1
            )
        )

        token_lengths.extend(
            lengths.astype(
                np.int64
            ).tolist()
        )

        # ====================================================
        # Diagnostic only: original tokenized length before
        # model truncation. Not used as the primary E6_04
        # length definition.
        # ====================================================

        raw = tokenizer(
            batch_texts,
            padding=False,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=False,
        )

        untruncated_lengths.extend(
            [
                len(ids)
                for ids in raw[
                    "input_ids"
                ]
            ]
        )

    token_lengths = np.asarray(
        token_lengths,
        dtype=np.int64,
    )

    untruncated_lengths = np.asarray(
        untruncated_lengths,
        dtype=np.int64,
    )

    assert token_lengths.shape == (10000,)
    assert untruncated_lengths.shape == (10000,)

    assert int(
        token_lengths.min()
    ) >= 1

    assert int(
        token_lengths.max()
    ) <= max_length

    # --------------------------------------------------------
    # Save exact length artifacts
    # --------------------------------------------------------

    out = (
        OUT_ROOT
        / f"seed{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        out
        / "val_token_lengths.npy",
        token_lengths,
    )

    np.save(
        out
        / "val_untruncated_token_lengths.npy",
        untruncated_lengths,
    )

    np.save(
        out
        / "val_indices.npy",
        val_indices,
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    quantiles = {
        "q10":
            float(
                np.quantile(
                    token_lengths,
                    0.10,
                )
            ),

        "q25":
            float(
                np.quantile(
                    token_lengths,
                    0.25,
                )
            ),

        "q33":
            float(
                np.quantile(
                    token_lengths,
                    1.0 / 3.0,
                )
            ),

        "q50":
            float(
                np.quantile(
                    token_lengths,
                    0.50,
                )
            ),

        "q67":
            float(
                np.quantile(
                    token_lengths,
                    2.0 / 3.0,
                )
            ),

        "q75":
            float(
                np.quantile(
                    token_lengths,
                    0.75,
                )
            ),

        "q90":
            float(
                np.quantile(
                    token_lengths,
                    0.90,
                )
            ),
    }

    at_ceiling = int(
        np.sum(
            token_lengths
            == max_length
        )
    )

    originally_over_ceiling = int(
        np.sum(
            untruncated_lengths
            > max_length
        )
    )

    ceiling_fraction = float(
        at_ceiling
        / len(token_lengths)
    )

    originally_over_fraction = float(
        originally_over_ceiling
        / len(
            untruncated_lengths
        )
    )

    row = {
        "seed":
            seed,

        "samples":
            10000,

        "model_name":
            model_name,

        "max_length":
            max_length,

        "min":
            int(
                token_lengths.min()
            ),

        **quantiles,

        "max":
            int(
                token_lengths.max()
            ),

        "mean":
            float(
                token_lengths.mean()
            ),

        "sd":
            float(
                token_lengths.std(
                    ddof=1
                )
            ),

        "samples_at_max_length":
            at_ceiling,

        "fraction_at_max_length":
            ceiling_fraction,

        "samples_originally_over_max":
            originally_over_ceiling,

        "fraction_originally_over_max":
            originally_over_fraction,

        "untruncated_median":
            float(
                np.median(
                    untruncated_lengths
                )
            ),

        "untruncated_max":
            int(
                untruncated_lengths.max()
            ),
    }

    distribution_rows.append(
        row
    )

    for position in range(
        10000
    ):
        sample_rows.append(
            {
                "seed":
                    seed,

                "cache_position":
                    position,

                "dataset_index":
                    int(
                        val_indices[
                            position
                        ]
                    ),

                "token_length":
                    int(
                        token_lengths[
                            position
                        ]
                    ),

                "untruncated_token_length":
                    int(
                        untruncated_lengths[
                            position
                        ]
                    ),

                "was_truncated":
                    bool(
                        untruncated_lengths[
                            position
                        ]
                        > max_length
                    ),

                "persona_label":
                    int(
                        cached_persona[
                            position
                        ]
                    ),

                "content_label":
                    int(
                        cached_content[
                            position
                        ]
                    ),
            }
        )

    print(
        f"Processed length min/max : "
        f"{int(token_lengths.min())} / "
        f"{int(token_lengths.max())}"
    )

    print(
        f"Q10/Q25/Q33             : "
        f"{quantiles['q10']:.2f} / "
        f"{quantiles['q25']:.2f} / "
        f"{quantiles['q33']:.2f}"
    )

    print(
        f"Q50/Q67/Q75/Q90         : "
        f"{quantiles['q50']:.2f} / "
        f"{quantiles['q67']:.2f} / "
        f"{quantiles['q75']:.2f} / "
        f"{quantiles['q90']:.2f}"
    )

    print(
        f"At max_length            : "
        f"{at_ceiling}/10000 "
        f"({100*ceiling_fraction:.2f}%)"
    )

    print(
        f"Actually truncated       : "
        f"{originally_over_ceiling}/10000 "
        f"({100*originally_over_fraction:.2f}%)"
    )


# ============================================================
# Verify preprocessing configuration is identical across seeds
# ============================================================

settings = pd.DataFrame(
    checkpoint_settings
)

assert (
    settings[
        "model_name"
    ].nunique()
    == 1
), settings

assert (
    settings[
        "max_length"
    ].nunique()
    == 1
), settings

assert (
    settings[
        "data_dir"
    ].nunique()
    == 1
), settings

assert (
    settings[
        "labels_dir"
    ].nunique()
    == 1
), settings

model_name = str(
    settings[
        "model_name"
    ].iloc[0]
)

max_length = int(
    settings[
        "max_length"
    ].iloc[0]
)


# ============================================================
# Pooled 30k distribution
# ============================================================

samples = pd.DataFrame(
    sample_rows
)

assert len(samples) == 30000

pooled = (
    samples[
        "token_length"
    ]
    .to_numpy(
        dtype=np.int64
    )
)

pooled_raw = (
    samples[
        "untruncated_token_length"
    ]
    .to_numpy(
        dtype=np.int64
    )
)

pooled_quantiles = {
    "q10":
        float(
            np.quantile(
                pooled,
                0.10,
            )
        ),

    "q25":
        float(
            np.quantile(
                pooled,
                0.25,
            )
        ),

    "q33":
        float(
            np.quantile(
                pooled,
                1.0 / 3.0,
            )
        ),

    "q50":
        float(
            np.quantile(
                pooled,
                0.50,
            )
        ),

    "q67":
        float(
            np.quantile(
                pooled,
                2.0 / 3.0,
            )
        ),

    "q75":
        float(
            np.quantile(
                pooled,
                0.75,
            )
        ),

    "q90":
        float(
            np.quantile(
                pooled,
                0.90,
            )
        ),
}

pooled_at_ceiling = int(
    np.sum(
        pooled == max_length
    )
)

pooled_truncated = int(
    np.sum(
        pooled_raw > max_length
    )
)

pooled_row = {
    "seed":
        "POOLED",

    "samples":
        30000,

    "model_name":
        model_name,

    "max_length":
        max_length,

    "min":
        int(
            pooled.min()
        ),

    **pooled_quantiles,

    "max":
        int(
            pooled.max()
        ),

    "mean":
        float(
            pooled.mean()
        ),

    "sd":
        float(
            pooled.std(
                ddof=1
            )
        ),

    "samples_at_max_length":
        pooled_at_ceiling,

    "fraction_at_max_length":
        float(
            pooled_at_ceiling
            / 30000
        ),

    "samples_originally_over_max":
        pooled_truncated,

    "fraction_originally_over_max":
        float(
            pooled_truncated
            / 30000
        ),

    "untruncated_median":
        float(
            np.median(
                pooled_raw
            )
        ),

    "untruncated_max":
        int(
            pooled_raw.max()
        ),
}


# ============================================================
# Save tables
# ============================================================

distribution = pd.DataFrame(
    distribution_rows
    + [
        pooled_row
    ]
)

distribution_path = (
    TABLES
    / "E6_04_TOKEN_LENGTH_DISTRIBUTION_V001.csv"
)

distribution.to_csv(
    distribution_path,
    index=False,
)

sample_path = (
    TABLES
    / "E6_04_TOKEN_LENGTH_ALL30000_V001.csv"
)

samples.to_csv(
    sample_path,
    index=False,
)

settings_path = (
    TABLES
    / "E6_04_TOKENIZATION_SETTINGS_V001.csv"
)

settings.to_csv(
    settings_path,
    index=False,
)


# ============================================================
# Pre-audit summary
# ============================================================

summary = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_04",

    "phase":
        "token_length_pre_audit",

    "status":
        "DONE",

    "length_definition":
        "Number of non-padding tokens after the "
        "exact Stage-1 tokenizer, special-token "
        "addition, and truncation; computed as "
        "sum(attention_mask).",

    "model_name":
        model_name,

    "max_length":
        max_length,

    "seeds":
        SEEDS,

    "samples_per_seed":
        10000,

    "pooled_samples":
        30000,

    "indices_identical_to_E1":
        True,

    "persona_labels_identical_to_E1":
        True,

    "content_labels_identical_to_E1":
        True,

    "pooled_distribution":
        pooled_row,

    "bin_thresholds_locked":
        False,

    "leakage_results_inspected_for_binning":
        False,

    "model_retrained":
        False,

    "attacker_retrained":
        False,

    "test_split_used":
        False,
}

summary_path = (
    SUMMARY
    / "E6_04_LENGTH_PREAUDIT_STATUS_V001.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console summary
# ============================================================

show = distribution.copy()

show[
    "fraction_at_max_length"
] *= 100.0

show[
    "fraction_originally_over_max"
] *= 100.0

print()
print("=" * 100)
print("E6_04 TOKEN-LENGTH DISTRIBUTION — FINAL PRE-AUDIT")
print("=" * 100)

print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print()
print("=" * 100)
print("POOLED 30K VALIDATION LENGTH DISTRIBUTION")
print("=" * 100)

print("Model name             :", model_name)
print("Max length             :", max_length)
print("Min                    :", int(pooled.min()))

print(
    "Q10                    :",
    f"{pooled_quantiles['q10']:.2f}",
)

print(
    "Q25                    :",
    f"{pooled_quantiles['q25']:.2f}",
)

print(
    "Q33                    :",
    f"{pooled_quantiles['q33']:.2f}",
)

print(
    "Median                 :",
    f"{pooled_quantiles['q50']:.2f}",
)

print(
    "Q67                    :",
    f"{pooled_quantiles['q67']:.2f}",
)

print(
    "Q75                    :",
    f"{pooled_quantiles['q75']:.2f}",
)

print(
    "Q90                    :",
    f"{pooled_quantiles['q90']:.2f}",
)

print("Max                    :", int(pooled.max()))

print(
    "At model max length    :",
    f"{pooled_at_ceiling}/30000 "
    f"({100*pooled_at_ceiling/30000:.2f}%)",
)

print(
    "Actually truncated     :",
    f"{pooled_truncated}/30000 "
    f"({100*pooled_truncated/30000:.2f}%)",
)

print()
print("INDEX IDENTITY          : PASS")
print("PERSONA LABEL IDENTITY  : PASS")
print("CONTENT LABEL IDENTITY  : PASS")
print("BIN THRESHOLDS LOCKED   : FALSE")
print("LEAKAGE USED FOR BINS   : FALSE")
print("MODEL RETRAINED         : FALSE")
print("ATTACKER RETRAINED      : FALSE")
print("TEST USED               : FALSE")
print("=" * 100)
