#!/usr/bin/env python3

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset


NEW_ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

OLD_ROOT = Path(
    "/data/mtech/Varun/Project2/"
    "final_selected_model_component_ablation_distilbert_k200"
)

sys.path.insert(
    0,
    str(OLD_ROOT / "training"),
)

sys.path.insert(
    0,
    str(NEW_ROOT / "training"),
)

sys.path.insert(
    0,
    str(NEW_ROOT / "diagnostics"),
)

import train_stage_b as oldb
import train_stage1_persona_subspace as datautils
import train_stage2_gated_teacher as gated
import evaluate_stage2_gate_large_probe as probes


VARIANTS = [
    "full",
    "no_adv",
    "no_orth",
    "no_hsic",
    "no_content",
    "no_zc_norm",
]


def args_to_dict(x):

    if x is None:
        return {}

    if isinstance(x, dict):
        return dict(x)

    if hasattr(x, "__dict__"):
        return vars(x)

    raise TypeError(
        f"Unsupported checkpoint args type: {type(x)}"
    )


def infer_constructor_kwargs(
    checkpoint,
):

    state = checkpoint[
        "model_state_dict"
    ]

    saved = args_to_dict(
        checkpoint.get(
            "args",
            {},
        )
    )

    # Infer architecture dimensions directly
    # from checkpoint state where possible.
    persona_classifier_weight = (
        state[
            "persona_classifier.weight"
        ]
    )

    content_classifier_weight = (
        state[
            "content_classifier.weight"
        ]
    )

    rep_dim = int(
        persona_classifier_weight.shape[1]
    )

    num_persona_classes = int(
        persona_classifier_weight.shape[0]
    )

    num_content_classes = int(
        content_classifier_weight.shape[0]
    )

    canonical = {
        "model_name":
            saved.get(
                "model_name",
                "distilbert-base-uncased",
            ),

        "num_persona_classes":
            saved.get(
                "num_persona_classes",
                saved.get(
                    "k",
                    num_persona_classes,
                ),
            ),

        "num_content_classes":
            saved.get(
                "num_content_classes",
                num_content_classes,
            ),

        "freeze_layers":
            saved.get(
                "freeze_layers",
                4,
            ),

        "rep_dim":
            saved.get(
                "rep_dim",
                rep_dim,
            ),
    }

    sig = inspect.signature(
        oldb.ProbeAlignedAdvFTModel
    )

    kwargs = {}

    for name, param in (
        sig.parameters.items()
    ):

        if name in canonical:

            kwargs[name] = (
                canonical[name]
            )

        elif name in saved:

            kwargs[name] = (
                saved[name]
            )

        elif (
            param.default
            is not inspect._empty
        ):

            # Let constructor default apply.
            continue

        else:

            raise RuntimeError(
                "Cannot resolve required "
                f"constructor parameter: {name}. "
                f"Saved args keys: "
                f"{sorted(saved.keys())}"
            )

    return kwargs


def build_old_model(
    checkpoint,
    device,
):

    kwargs = (
        infer_constructor_kwargs(
            checkpoint
        )
    )

    print(
        "Constructor kwargs:",
        kwargs,
        flush=True,
    )

    model = (
        oldb.ProbeAlignedAdvFTModel(
            **kwargs
        )
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )

    model.to(device)
    model.eval()

    return model


def extract_old_representations(
    model,
    dataset,
    tokenizer,
    indices,
    batch_size,
    max_length,
    device,
):

    subset = Subset(
        dataset,
        [
            int(i)
            for i in indices
        ],
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=
            datautils.Collator(
                tokenizer,
                max_length,
            ),
        num_workers=2,
        pin_memory=True,
    )

    model.eval()

    h_values = []
    zc_values = []

    raw_zc_norm_sum = 0.0
    total = 0

    with torch.no_grad():

        for batch in loader:

            batch = (
                datautils.move_batch(
                    batch,
                    device,
                )
            )

            out = model.forward_base(
                batch["input_ids"],
                batch[
                    "attention_mask"
                ],
            )

            h_values.append(
                out["h"]
                .detach()
                .cpu()
                .numpy()
            )

            # IMPORTANT:
            # Standardized comparison uses exactly
            # the representation consumed by the
            # old content head/adversaries.
            zc_values.append(
                out[
                    "z_c_normalized"
                ]
                .detach()
                .cpu()
                .numpy()
            )

            raw_zc_norm_sum += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

            total += (
                out["z_c"].size(0)
            )

    return (
        np.concatenate(
            h_values,
            axis=0,
        ),
        np.concatenate(
            zc_values,
            axis=0,
        ),
        raw_zc_norm_sum
        / total,
    )


def run_probe_pair(
    x_train,
    y_train,
    x_val,
    y_val,
):

    ridge = probes.ridge_probe(
        x_train,
        y_train,
        x_val,
        y_val,
    )

    logreg = probes.logreg_probe(
        x_train,
        y_train,
        x_val,
        y_val,
    )

    return {
        "ridge":
            float(ridge),

        "logreg":
            float(logreg),

        "max":
            float(
                max(
                    ridge,
                    logreg,
                )
            ),
    }


def main():

    parser = argparse.ArgumentParser()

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
        "--old-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--variants",
        nargs="+",
        default=VARIANTS,
    )

    parser.add_argument(
        "--train-samples",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--val-samples",
        type=int,
        default=10000,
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

    parser.add_argument(
        "--seed-offset",
        type=int,
        default=17,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed = args.seed

    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 100)
    print(
        "STANDARDIZED OLD-ARCHITECTURE "
        f"EVALUATION — SEED {seed}"
    )
    print("=" * 100)

    print(
        "Device:",
        device,
        flush=True,
    )

    # ========================================================
    # DATA
    # ========================================================

    train_records = (
        datautils.load_records(
            datautils.find_split_file(
                args.data_dir,
                "train",
            )
        )
    )

    val_records = (
        datautils.load_records(
            datautils.find_split_file(
                args.data_dir,
                "val",
            )
        )
    )

    train_content_labels = (
        datautils.load_content_labels(
            args.labels_dir,
            "train",
        )
    )

    val_content_labels = (
        datautils.load_content_labels(
            args.labels_dir,
            "val",
        )
    )

    train_dataset = (
        datautils.PersonaContentDataset(
            train_records,
            train_content_labels,
        )
    )

    val_dataset = (
        datautils.PersonaContentDataset(
            val_records,
            val_content_labels,
        )
    )

    # EXACT same per-seed sampling
    # protocol used by Adv-v2.
    train_indices = (
        gated.sample_indices(
            len(train_dataset),
            args.train_samples,
            seed
            + args.seed_offset,
        )
    )

    val_indices = (
        gated.sample_indices(
            len(val_dataset),
            args.val_samples,
            seed
            + args.seed_offset
            + 1000,
        )
    )

    yp_train = (
        train_dataset
        .persona_labels[
            train_indices
        ]
    )

    yp_val = (
        val_dataset
        .persona_labels[
            val_indices
        ]
    )

    yc_train = (
        train_dataset
        .content_labels[
            train_indices
        ]
    )

    yc_val = (
        val_dataset
        .content_labels[
            val_indices
        ]
    )

    tokenizer = (
        datautils.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    rows = []

    # ========================================================
    # VARIANTS
    # ========================================================

    for variant in args.variants:

        print(
            "\n"
            + "=" * 100
        )

        print(
            f"SEED {seed} — "
            f"{variant.upper()}"
        )

        print(
            "=" * 100,
            flush=True,
        )

        checkpoint_path = (
            args.old_root
            / "results"
            / variant
            / f"seed{seed}"
            / "best_tradeoff_model.pt"
        )

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                checkpoint_path
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        print(
            "Selected old epoch:",
            checkpoint.get(
                "best_epoch",
                "unknown",
            ),
            flush=True,
        )

        model = build_old_model(
            checkpoint,
            device,
        )

        # ----------------------------------------------------
        # Extract train/val representations
        # ----------------------------------------------------

        print(
            "Extracting train representations...",
            flush=True,
        )

        (
            h_train,
            zc_train,
            train_raw_zc_norm,
        ) = (
            extract_old_representations(
                model,
                train_dataset,
                tokenizer,
                train_indices,
                args.batch_size,
                args.max_length,
                device,
            )
        )

        print(
            "Extracting validation representations...",
            flush=True,
        )

        (
            h_val,
            zc_val,
            val_raw_zc_norm,
        ) = (
            extract_old_representations(
                model,
                val_dataset,
                tokenizer,
                val_indices,
                args.batch_size,
                args.max_length,
                device,
            )
        )

        # ----------------------------------------------------
        # Persona probes
        # ----------------------------------------------------

        print(
            "Raw-h persona probes...",
            flush=True,
        )

        h_persona = run_probe_pair(
            h_train,
            yp_train,
            h_val,
            yp_val,
        )

        print(
            "z_c persona probes...",
            flush=True,
        )

        zc_persona = run_probe_pair(
            zc_train,
            yp_train,
            zc_val,
            yp_val,
        )

        # ----------------------------------------------------
        # Content probes
        # ----------------------------------------------------

        print(
            "Raw-h content probes...",
            flush=True,
        )

        h_content = run_probe_pair(
            h_train,
            yc_train,
            h_val,
            yc_val,
        )

        print(
            "z_c content probes...",
            flush=True,
        )

        zc_content = run_probe_pair(
            zc_train,
            yc_train,
            zc_val,
            yc_val,
        )

        row = {
            "seed":
                seed,

            "variant":
                variant,

            "selected_epoch":
                checkpoint.get(
                    "best_epoch",
                    np.nan,
                ),

            # Raw persona
            "h_persona_ridge":
                h_persona["ridge"],

            "h_persona_logreg":
                h_persona["logreg"],

            "h_persona_max":
                h_persona["max"],

            # zc persona
            "zc_persona_ridge":
                zc_persona["ridge"],

            "zc_persona_logreg":
                zc_persona["logreg"],

            "zc_persona_max":
                zc_persona["max"],

            "persona_reduction_vs_h":
                (
                    h_persona["max"]
                    - zc_persona["max"]
                ),

            # Raw content
            "h_content_ridge":
                h_content["ridge"],

            "h_content_logreg":
                h_content["logreg"],

            "h_content_max":
                h_content["max"],

            # zc content
            "zc_content_ridge":
                zc_content["ridge"],

            "zc_content_logreg":
                zc_content["logreg"],

            "zc_content_max":
                zc_content["max"],

            "content_retention_vs_h":
                (
                    zc_content["max"]
                    / h_content["max"]
                    if h_content["max"] > 0
                    else np.nan
                ),

            "train_raw_zc_norm":
                float(
                    train_raw_zc_norm
                ),

            "val_raw_zc_norm":
                float(
                    val_raw_zc_norm
                ),
        }

        rows.append(row)

        print(
            "\nRESULT:"
        )

        print(
            pd.DataFrame(
                [row]
            )[
                [
                    "seed",
                    "variant",
                    "selected_epoch",
                    "zc_persona_ridge",
                    "zc_persona_logreg",
                    "zc_persona_max",
                    "zc_content_ridge",
                    "zc_content_logreg",
                    "zc_content_max",
                    "persona_reduction_vs_h",
                    "content_retention_vs_h",
                    "val_raw_zc_norm",
                ]
            ].to_string(
                index=False
            ),
            flush=True,
        )

        # Save incrementally.
        pd.DataFrame(
            rows
        ).to_csv(
            args.output_dir
            / (
                f"old_standardized_"
                f"seed{seed}.csv"
            ),
            index=False,
        )

        del model
        del checkpoint
        del h_train
        del h_val
        del zc_train
        del zc_val

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        "\n"
        + "=" * 100
    )

    print(
        f"SEED {seed} COMPLETE"
    )

    print(
        "=" * 100
    )

    df = pd.DataFrame(rows)

    print(
        df[
            [
                "variant",
                "zc_persona_ridge",
                "zc_persona_logreg",
                "zc_persona_max",
                "zc_content_ridge",
                "zc_content_logreg",
                "zc_content_max",
                "val_raw_zc_norm",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
