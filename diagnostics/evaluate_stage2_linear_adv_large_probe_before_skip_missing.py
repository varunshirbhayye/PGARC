#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "diagnostics"))

import train_stage1_persona_subspace as stage1
import train_stage2_gated_teacher as gated
import evaluate_stage2_gate_large_probe as probeutils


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
        "--teacher-checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--gate-checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--linear-adv-checkpoint-dir",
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
        type=int,
        default=42,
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

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ========================================================
    # Data
    # ========================================================

    train_records = stage1.load_records(
        stage1.find_split_file(
            args.data_dir,
            "train",
        )
    )

    val_records = stage1.load_records(
        stage1.find_split_file(
            args.data_dir,
            "val",
        )
    )

    train_content_labels = (
        stage1.load_content_labels(
            args.labels_dir,
            "train",
        )
    )

    val_content_labels = (
        stage1.load_content_labels(
            args.labels_dir,
            "val",
        )
    )

    train_dataset = stage1.PersonaContentDataset(
        train_records,
        train_content_labels,
    )

    val_dataset = stage1.PersonaContentDataset(
        val_records,
        val_content_labels,
    )

    # EXACT same 30k / 10k sampling protocol.
    train_indices = gated.sample_indices(
        len(train_dataset),
        args.train_samples,
        args.seed + args.seed_offset,
    )

    val_indices = gated.sample_indices(
        len(val_dataset),
        args.val_samples,
        args.seed + args.seed_offset + 1000,
    )

    yp_train = (
        train_dataset.persona_labels[
            train_indices
        ]
    )

    yp_val = (
        val_dataset.persona_labels[
            val_indices
        ]
    )

    yc_train = (
        train_dataset.content_labels[
            train_indices
        ]
    )

    yc_val = (
        val_dataset.content_labels[
            val_indices
        ]
    )

    tokenizer = (
        stage1.AutoTokenizer.from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    # ========================================================
    # Stage-1 teacher
    # ========================================================

    teacher = stage1.PersonaSubspaceModel(
        model_name=
            "distilbert-base-uncased",
        num_persona_classes=200,
        freeze_layers=4,
        rep_dim=128,
        classifier_hidden=256,
        dropout=0.10,
    )

    teacher_ckpt = torch.load(
        args.teacher_checkpoint,
        map_location="cpu",
    )

    teacher.load_state_dict(
        teacher_ckpt["model_state_dict"]
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    teacher.to(device)
    teacher.encoder.eval()

    # ========================================================
    # Cache the same frozen h once
    # ========================================================

    print("Extracting frozen train h...")

    h_train = probeutils.extract_h(
        teacher.encoder,
        train_dataset,
        tokenizer,
        train_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    print("Extracting frozen validation h...")

    h_val = probeutils.extract_h(
        teacher.encoder,
        val_dataset,
        tokenizer,
        val_indices,
        args.batch_size,
        args.max_length,
        device,
    )

    # ========================================================
    # Raw h reference
    # ========================================================

    print("Running raw-h probes...")

    h_persona_ridge = (
        probeutils.ridge_probe(
            h_train,
            yp_train,
            h_val,
            yp_val,
        )
    )

    h_persona_logreg = (
        probeutils.logreg_probe(
            h_train,
            yp_train,
            h_val,
            yp_val,
        )
    )

    h_persona_max = max(
        h_persona_ridge,
        h_persona_logreg,
    )

    h_content_ridge = (
        probeutils.ridge_probe(
            h_train,
            yc_train,
            h_val,
            yc_val,
        )
    )

    h_content_logreg = (
        probeutils.logreg_probe(
            h_train,
            yc_train,
            h_val,
            yc_val,
        )
    )

    h_content_max = max(
        h_content_ridge,
        h_content_logreg,
    )

    print(
        "h persona max:",
        h_persona_max,
    )

    print(
        "h content max:",
        h_content_max,
    )

    # ========================================================
    # Gated model
    # ========================================================

    model = gated.Stage2GatedTeacher(
        teacher=teacher,
        num_content_classes=50,
        content_hidden=256,
        rep_dim=128,
        dropout=0.10,
        gate_init=-4.0,
    )

    model.to(device)

    # ========================================================
    # Checkpoints
    #
    # 0 = selected gate-only warm start
    # 1..3 = adaptive linear adversary
    # ========================================================

    checkpoints = [
        (
            "gate_only",
            0,
            args.gate_checkpoint,
        )
    ]

    for epoch in range(1, 4):

        p = (
            args.linear_adv_checkpoint_dir
            / f"epoch_{epoch:02d}_linear_adv.pt"
        )

        if not p.exists():
            raise FileNotFoundError(p)

        checkpoints.append(
            (
                "linear_adv",
                epoch,
                p,
            )
        )

    rows = []

    # ========================================================
    # Evaluate
    # ========================================================

    for stage_name, epoch, ckpt_path in checkpoints:

        print("\n" + "=" * 80)
        print(
            "Evaluating:",
            stage_name,
            "epoch",
            epoch,
        )
        print("=" * 80)

        ckpt = torch.load(
            ckpt_path,
            map_location="cpu",
        )

        model.load_state_dict(
            ckpt["model_state_dict"],
            strict=True,
        )

        model.to(device)
        model.eval()
        model.frozen_eval()

        (
            hc_train,
            zc_train,
            alpha,
        ) = probeutils.transform_h(
            model,
            h_train,
            args.batch_size,
            device,
        )

        (
            hc_val,
            zc_val,
            _,
        ) = probeutils.transform_h(
            model,
            h_val,
            args.batch_size,
            device,
        )

        # ----------------------------------------------------
        # Persona probes
        # ----------------------------------------------------

        hc_persona_ridge = (
            probeutils.ridge_probe(
                hc_train,
                yp_train,
                hc_val,
                yp_val,
            )
        )

        hc_persona_logreg = (
            probeutils.logreg_probe(
                hc_train,
                yp_train,
                hc_val,
                yp_val,
            )
        )

        hc_persona_max = max(
            hc_persona_ridge,
            hc_persona_logreg,
        )

        zc_persona_ridge = (
            probeutils.ridge_probe(
                zc_train,
                yp_train,
                zc_val,
                yp_val,
            )
        )

        zc_persona_logreg = (
            probeutils.logreg_probe(
                zc_train,
                yp_train,
                zc_val,
                yp_val,
            )
        )

        zc_persona_max = max(
            zc_persona_ridge,
            zc_persona_logreg,
        )

        # ----------------------------------------------------
        # Content probes
        # ----------------------------------------------------

        hc_content_ridge = (
            probeutils.ridge_probe(
                hc_train,
                yc_train,
                hc_val,
                yc_val,
            )
        )

        hc_content_logreg = (
            probeutils.logreg_probe(
                hc_train,
                yc_train,
                hc_val,
                yc_val,
            )
        )

        hc_content_max = max(
            hc_content_ridge,
            hc_content_logreg,
        )

        zc_content_ridge = (
            probeutils.ridge_probe(
                zc_train,
                yc_train,
                zc_val,
                yc_val,
            )
        )

        zc_content_logreg = (
            probeutils.logreg_probe(
                zc_train,
                yc_train,
                zc_val,
                yc_val,
            )
        )

        zc_content_max = max(
            zc_content_ridge,
            zc_content_logreg,
        )

        # ----------------------------------------------------
        # Training-time metrics, if available
        # ----------------------------------------------------

        epoch_metrics = ckpt.get(
            "epoch_metrics",
            {}
        )

        rows.append({
            "stage":
                stage_name,

            "epoch":
                epoch,

            "alpha_mean":
                float(alpha.mean()),

            "alpha_std":
                float(alpha.std()),

            "alpha_min":
                float(alpha.min()),

            "alpha_max":
                float(alpha.max()),

            # Persona
            "h_persona_ridge":
                h_persona_ridge,

            "h_persona_logreg":
                h_persona_logreg,

            "h_persona_max":
                h_persona_max,

            "hc_persona_ridge":
                hc_persona_ridge,

            "hc_persona_logreg":
                hc_persona_logreg,

            "hc_persona_max":
                hc_persona_max,

            "zc_persona_ridge":
                zc_persona_ridge,

            "zc_persona_logreg":
                zc_persona_logreg,

            "zc_persona_max":
                zc_persona_max,

            # Content
            "h_content_ridge":
                h_content_ridge,

            "h_content_logreg":
                h_content_logreg,

            "h_content_max":
                h_content_max,

            "hc_content_ridge":
                hc_content_ridge,

            "hc_content_logreg":
                hc_content_logreg,

            "hc_content_max":
                hc_content_max,

            "zc_content_ridge":
                zc_content_ridge,

            "zc_content_logreg":
                zc_content_logreg,

            "zc_content_max":
                zc_content_max,

            # Reductions / retention
            "zc_persona_reduction_vs_h":
                (
                    h_persona_max
                    - zc_persona_max
                ),

            "zc_content_retention_vs_h":
                (
                    zc_content_max
                    / h_content_max
                ),

            # Direct contribution relative to selected gate.
            # Filled after dataframe construction.
            "val_content_accuracy":
                epoch_metrics.get(
                    "val_content_accuracy",
                    np.nan,
                ),

            "val_critic_accuracy":
                epoch_metrics.get(
                    "val_critic_accuracy",
                    np.nan,
                ),

            "val_critic_ce":
                epoch_metrics.get(
                    "val_critic_ce",
                    np.nan,
                ),

            "val_zc_norm":
                epoch_metrics.get(
                    "val_zc_norm",
                    np.nan,
                ),
        })

    # ========================================================
    # Comparison to gate-only starting point
    # ========================================================

    df = pd.DataFrame(rows)

    gate_persona = float(
        df.iloc[0][
            "zc_persona_max"
        ]
    )

    gate_content = float(
        df.iloc[0][
            "zc_content_max"
        ]
    )

    df[
        "persona_change_vs_gate"
    ] = (
        df["zc_persona_max"]
        - gate_persona
    )

    df[
        "persona_reduction_vs_gate"
    ] = (
        gate_persona
        - df["zc_persona_max"]
    )

    df[
        "content_change_vs_gate"
    ] = (
        df["zc_content_max"]
        - gate_content
    )

    df[
        "content_retention_vs_gate"
    ] = (
        df["zc_content_max"]
        / gate_content
    )

    # Fixed, predeclared utility threshold.
    utility_floor = (
        0.99 * gate_content
    )

    df[
        "passes_99pct_gate_utility"
    ] = (
        df["zc_content_max"]
        >= utility_floor
    )

    out = (
        args.output_dir
        / "stage2_linear_adv_large_probe_results.csv"
    )

    df.to_csv(
        out,
        index=False,
    )

    # ========================================================
    # Print compact comparison
    # ========================================================

    print("\n" + "=" * 150)

    print(
        "Gate content-max utility floor "
        f"(99%): {utility_floor:.6f}"
    )

    print("=" * 150)

    cols = [
        "stage",
        "epoch",
        "alpha_mean",
        "alpha_max",
        "zc_persona_ridge",
        "zc_persona_logreg",
        "zc_persona_max",
        "persona_reduction_vs_gate",
        "zc_content_ridge",
        "zc_content_logreg",
        "zc_content_max",
        "content_retention_vs_gate",
        "passes_99pct_gate_utility",
        "val_critic_accuracy",
        "val_zc_norm",
    ]

    print(
        df[cols].to_string(
            index=False
        )
    )

    print("=" * 150)

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
