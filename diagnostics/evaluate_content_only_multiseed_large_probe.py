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
import evaluate_stage2_gate_large_probe as ev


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
        "--root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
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

    # ========================================================
    # DATA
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

    train_dataset = (
        stage1.PersonaContentDataset(
            train_records,
            train_content_labels,
        )
    )

    val_dataset = (
        stage1.PersonaContentDataset(
            val_records,
            val_content_labels,
        )
    )

    tokenizer = (
        stage1.AutoTokenizer
        .from_pretrained(
            "distilbert-base-uncased",
            use_fast=True,
        )
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 80)
    print(
        "TRUE CONTENT-ONLY 30K/10K "
        "MULTI-SEED EVALUATION"
    )
    print("=" * 80)

    print("Device:", device)

    rows = []

    # ========================================================
    # SEEDS
    # ========================================================

    for seed in args.seeds:

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"SEED {seed}"
        )

        print(
            "=" * 80
        )

        np.random.seed(seed)
        torch.manual_seed(seed)

        # ----------------------------------------------------
        # Exact same sampling rule used by previous
        # standardized probe for this seed.
        # ----------------------------------------------------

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

        yp_train = np.asarray(
            train_dataset.persona_labels
        )[train_indices]

        yp_val = np.asarray(
            val_dataset.persona_labels
        )[val_indices]

        yc_train = np.asarray(
            train_dataset.content_labels
        )[train_indices]

        yc_val = np.asarray(
            val_dataset.content_labels
        )[val_indices]

        # ----------------------------------------------------
        # Seed-specific Stage-1 teacher
        # ----------------------------------------------------

        teacher_path = (
            args.root
            / "stage1_checkpoints"
            / (
                f"selected_persona_teacher_"
                f"seed{seed}.pt"
            )
        )

        if not teacher_path.exists():

            raise FileNotFoundError(
                teacher_path
            )

        teacher = (
            stage1.PersonaSubspaceModel(
                model_name=
                    "distilbert-base-uncased",
                num_persona_classes=200,
                freeze_layers=4,
                rep_dim=128,
                classifier_hidden=256,
                dropout=0.10,
            )
        )

        teacher_ckpt = torch.load(
            teacher_path,
            map_location="cpu",
        )

        teacher.load_state_dict(
            teacher_ckpt[
                "model_state_dict"
            ]
        )

        teacher.to(device)
        teacher.encoder.eval()

        # ----------------------------------------------------
        # Extract the exact same frozen h used by the
        # standardized gate/ADV probes.
        # ----------------------------------------------------

        print(
            "Extracting train h..."
        )

        h_train = ev.extract_h(
            teacher.encoder,
            train_dataset,
            tokenizer,
            train_indices,
            args.batch_size,
            args.max_length,
            device,
        )

        print(
            "Extracting val h..."
        )

        h_val = ev.extract_h(
            teacher.encoder,
            val_dataset,
            tokenizer,
            val_indices,
            args.batch_size,
            args.max_length,
            device,
        )

        # ----------------------------------------------------
        # Construct the same Stage2GatedTeacher shell used
        # by the validated evaluator.
        #
        # Load the mature content-only checkpoint.
        # ----------------------------------------------------

        model = (
            gated.Stage2GatedTeacher(
                teacher=teacher,
                num_content_classes=50,
                content_hidden=256,
                rep_dim=128,
                dropout=0.10,
                gate_init=-4.0,
            )
        )

        content_path = (
            args.root
            / "results"
            / "stage2_content_baseline"
            / (
                f"selected_content_baseline_"
                f"seed{seed}.pt"
            )
        )

        if not content_path.exists():

            raise FileNotFoundError(
                content_path
            )

        content_ckpt = torch.load(
            content_path,
            map_location="cpu",
        )

        missing, unexpected = (
            model.load_state_dict(
                content_ckpt[
                    "model_state_dict"
                ],
                strict=False,
            )
        )

        if (
            set(missing)
            != {"gate_logits"}
        ):

            raise RuntimeError(
                f"Seed {seed}: "
                f"unexpected missing keys "
                f"{missing}"
            )

        if unexpected:

            raise RuntimeError(
                f"Seed {seed}: "
                f"unexpected state keys "
                f"{unexpected}"
            )

        model.to(device)

        # ----------------------------------------------------
        # TRUE CONTENT-ONLY:
        #
        # sigmoid(-1000) underflows to exactly zero in
        # float32.
        #
        # Therefore:
        #
        # alpha = 0
        # hc = h
        #
        # No persona attenuation is applied.
        # ----------------------------------------------------

        with torch.no_grad():

            model.gate_logits.fill_(
                -1000.0
            )

        model.eval()
        model.frozen_eval()

        alpha_direct = torch.sigmoid(
            model.gate_logits.detach()
        )

        print(
            "Direct alpha mean:",
            float(
                alpha_direct.mean()
            )
        )

        print(
            "Direct alpha max:",
            float(
                alpha_direct.max()
            )
        )

        if float(
            alpha_direct.max()
        ) != 0.0:

            raise RuntimeError(
                "Content-only gate did "
                "not evaluate to exactly zero."
            )

        # ----------------------------------------------------
        # Use SAME validated transform function as Gate/ADV.
        # ----------------------------------------------------

        (
            hc_train,
            zc_train,
            alpha,
        ) = ev.transform_h(
            model,
            h_train,
            args.batch_size,
            device,
        )

        (
            hc_val,
            zc_val,
            _,
        ) = ev.transform_h(
            model,
            h_val,
            args.batch_size,
            device,
        )

        if float(
            np.max(
                np.abs(
                    hc_train
                    - h_train
                )
            )
        ) > 1e-6:

            raise RuntimeError(
                f"Seed {seed}: hc != h "
                "in content-only evaluation."
            )

        print(
            "Verified hc == h."
        )

        # ----------------------------------------------------
        # Persona external probes
        # ----------------------------------------------------

        print(
            "Running persona Ridge..."
        )

        persona_ridge = (
            ev.ridge_probe(
                zc_train,
                yp_train,
                zc_val,
                yp_val,
            )
        )

        print(
            "Running persona LogReg..."
        )

        persona_logreg = (
            ev.logreg_probe(
                zc_train,
                yp_train,
                zc_val,
                yp_val,
            )
        )

        persona_max = max(
            persona_ridge,
            persona_logreg,
        )

        # ----------------------------------------------------
        # Content external probes
        # ----------------------------------------------------

        print(
            "Running content Ridge..."
        )

        content_ridge = (
            ev.ridge_probe(
                zc_train,
                yc_train,
                zc_val,
                yc_val,
            )
        )

        print(
            "Running content LogReg..."
        )

        content_logreg = (
            ev.logreg_probe(
                zc_train,
                yc_train,
                zc_val,
                yc_val,
            )
        )

        content_max = max(
            content_ridge,
            content_logreg,
        )

        row = {
            "seed":
                seed,

            "stage":
                "content_only",

            "epoch":
                5,

            "alpha_mean":
                float(
                    np.mean(alpha)
                ),

            "alpha_max":
                float(
                    np.max(alpha)
                ),

            "zc_persona_ridge":
                float(
                    persona_ridge
                ),

            "zc_persona_logreg":
                float(
                    persona_logreg
                ),

            "zc_persona_max":
                float(
                    persona_max
                ),

            "zc_content_ridge":
                float(
                    content_ridge
                ),

            "zc_content_logreg":
                float(
                    content_logreg
                ),

            "zc_content_max":
                float(
                    content_max
                ),
        }

        rows.append(row)

        print(
            "\nSeed result:"
        )

        print(
            pd.DataFrame(
                [row]
            ).to_string(
                index=False
            )
        )

        # Free seed-specific model memory.
        del model
        del teacher
        del h_train
        del h_val
        del hc_train
        del hc_val
        del zc_train
        del zc_val

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # SAVE
    # ========================================================

    df = pd.DataFrame(rows)

    out = (
        args.output_dir
        / "content_only_large_probe_multiseed.csv"
    )

    df.to_csv(
        out,
        index=False,
    )

    print(
        "\n"
        + "=" * 110
    )

    print(
        "TRUE CONTENT-ONLY RESULTS"
    )

    print(
        "=" * 110
    )

    print(
        df.to_string(
            index=False
        )
    )

    print(
        "\nSaved:",
        out
    )


if __name__ == "__main__":
    main()
