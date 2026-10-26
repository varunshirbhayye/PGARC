#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

LABEL_ROOT = (
    ROOT
    / "tai_experiments"
    / "E2_baselines"
    / "cache"
    / "full_raw_h"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "RANDOM_WP_TEACHER"
)

CKPT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "08_CHECKPOINTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "RANDOM_WP_TEACHER"
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False


class PersonaClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 200),
        )

    def forward(self, z):
        return self.net(z)


def retract_rows(weight):

    with torch.no_grad():

        q, _ = torch.linalg.qr(
            weight.T,
            mode="reduced",
        )

        weight.copy_(
            q.T
        )


def orthogonality_stats(weight):

    with torch.no_grad():

        eye = torch.eye(
            weight.shape[0],
            device=weight.device,
            dtype=weight.dtype,
        )

        err = (
            weight
            @ weight.T
            - eye
        )

        return (
            float(
                torch.norm(
                    err,
                    p="fro",
                ).item()
            ),
            float(
                err.abs()
                .max()
                .item()
            ),
        )


def load_locked_wp(path):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    state = ckpt[
        "wp_state_dict"
    ]

    candidates = [
        v
        for v in state.values()
        if (
            torch.is_tensor(v)
            and
            tuple(v.shape)
            == (128, 768)
        )
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely recover "
            "canonical Wp."
        )

    return (
        candidates[0]
        .detach()
        .float()
        .clone()
    )


@torch.no_grad()
def evaluate(
    H,
    y,
    scale,
    wp,
    classifier,
    device,
):

    wp.eval()
    classifier.eval()

    total = 0
    correct = 0
    loss_sum = 0.0

    for start in range(
        0,
        len(H),
        2048,
    ):

        stop = min(
            start + 2048,
            len(H),
        )

        h_np = np.array(
            H[start:stop],
            dtype=np.float32,
            copy=True,
        )

        h = (
            torch.from_numpy(h_np)
            .to(device)
            / scale
        )

        target = torch.from_numpy(
            np.asarray(
                y[start:stop],
                dtype=np.int64,
            )
        ).to(device)

        zp = wp(h)

        logits = classifier(
            zp
        )

        loss = F.cross_entropy(
            logits,
            target,
            reduction="sum",
        )

        loss_sum += float(
            loss.item()
        )

        correct += int(
            (
                logits.argmax(1)
                == target
            ).sum().item()
        )

        total += len(target)

    return {
        "loss":
            loss_sum / total,

        "accuracy":
            correct / total,
    }


def write_history(
    path,
    rows,
):

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=ARCHES,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=SEEDS,
    )

    args = parser.parse_args()

    pre = json.loads(
        PRETRAIN_LOCK.read_text()
    )

    stage1_lock = json.loads(
        STAGE1_LOCK.read_text()
    )

    cfg = pre[
        "stage1_protocol"
    ]

    # --------------------------------------------------------
    # Hard protocol checks
    # --------------------------------------------------------

    expected = {
        "input_dim": 768,
        "persona_dim": 128,
        "persona_classes": 200,
        "epochs": 4,
        "selected_epoch": 4,
        "batch_size": 64,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
    }

    for key, value in expected.items():

        actual = cfg[key]

        if isinstance(value, float):

            if not np.isclose(
                float(actual),
                value,
            ):
                raise RuntimeError(
                    f"{key}: "
                    f"{actual} != {value}"
                )

        elif actual != value:

            raise RuntimeError(
                f"{key}: "
                f"{actual} != {value}"
            )

    rep = pre[
        "representation_summary"
    ][
        args.condition
    ]

    H_train_path = Path(
        rep["train_path"]
    )

    H_val_path = Path(
        rep["val_path"]
    )

    if (
        sha256(H_train_path)
        !=
        rep["train"]["sha256"]
    ):
        raise RuntimeError(
            "Train H SHA mismatch."
        )

    if (
        sha256(H_val_path)
        !=
        rep["val"]["sha256"]
    ):
        raise RuntimeError(
            "Val H SHA mismatch."
        )

    scale = float(
        rep["frozen_train_rms"]
    )

    H_train = np.load(
        H_train_path,
        mmap_mode="r",
    )

    H_val = np.load(
        H_val_path,
        mmap_mode="r",
    )

    yp_train_path = (
        LABEL_ROOT
        / "train_persona_labels.npy"
    )

    yp_val_path = (
        LABEL_ROOT
        / "val_persona_labels.npy"
    )

    yp_train = np.load(
        yp_train_path,
        mmap_mode="r",
    )

    yp_val = np.load(
        yp_val_path,
        mmap_mode="r",
    )

    if H_train.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad train H: "
            f"{H_train.shape}"
        )

    if H_val.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad val H: "
            f"{H_val.shape}"
        )

    if yp_train.shape != (
        117676,
    ):
        raise RuntimeError(
            f"Bad train labels: "
            f"{yp_train.shape}"
        )

    if yp_val.shape != (
        14667,
    ):
        raise RuntimeError(
            f"Bad val labels: "
            f"{yp_val.shape}"
        )

    if (
        int(np.min(yp_train)) < 0
        or
        int(np.max(yp_train)) >= 200
    ):
        raise RuntimeError(
            "Persona labels outside [0,199]."
        )

    result_dir = (
        RESULT_ROOT
        / args.condition
        / f"S{args.seed}"
    )

    ckpt_dir = (
        CKPT_ROOT
        / args.condition
        / f"S{args.seed}"
    )

    done_path = (
        result_dir
        / "DONE.json"
    )

    if done_path.exists():

        print(
            f"[SKIP] {args.condition} "
            f"S{args.seed}: already done"
        )

        return

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Reproduce canonical Stage-1 initialization order.
    #
    # Historical V005:
    #   seed
    #   instantiate Wp
    #   instantiate classifier
    #   explicit orthogonal init of Wp
    #   retract rows
    #
    # We perform exactly that, then freeze Wp.
    # --------------------------------------------------------

    seed_everything(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    wp = nn.Linear(
        768,
        128,
        bias=False,
    ).to(device)

    classifier = (
        PersonaClassifier()
        .to(device)
    )

    with torch.no_grad():

        nn.init.orthogonal_(
            wp.weight
        )

    retract_rows(
        wp.weight
    )

    # RANDOM_WP defining intervention:
    # freeze the random initial orientation.
    for p in wp.parameters():
        p.requires_grad = False

    wp.eval()

    initial_random_wp = (
        wp.weight.detach()
        .cpu()
        .clone()
    )

    ortho_fro, ortho_max = (
        orthogonality_stats(
            wp.weight
        )
    )

    # Compare against the learned canonical Stage-1 Wp.
    locked_entry = (
        stage1_lock[
            "checkpoints"
        ][
            args.condition
        ][
            f"S{args.seed}"
        ]
    )

    learned_wp_path = Path(
        locked_entry[
            "checkpoint"
        ]
    )

    if (
        sha256(learned_wp_path)
        !=
        locked_entry[
            "checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Canonical Stage1 SHA mismatch."
        )

    learned_wp = load_locked_wp(
        learned_wp_path
    )

    random_projector = (
        initial_random_wp.T
        @ initial_random_wp
    )

    learned_projector = (
        learned_wp.T
        @ learned_wp
    )

    projector_distance_fro = float(
        torch.norm(
            random_projector
            - learned_projector,
            p="fro",
        ).item()
    )

    # --------------------------------------------------------
    # Canonical Stage-1 optimizer settings,
    # but classifier only because random Wp is frozen.
    # --------------------------------------------------------

    parameters = list(
        classifier.parameters()
    )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=0.001,
        weight_decay=0.01,
    )

    shuffle_rng = np.random.default_rng(
        args.seed
    )

    history = []

    print("=" * 120)
    print(
        "TCSS-14 CANONICAL RANDOM_WP TEACHER"
    )
    print("=" * 120)

    print(
        "Condition :",
        args.condition,
    )

    print(
        "Seed      :",
        args.seed,
    )

    print(
        "Scale     :",
        scale,
    )

    print(
        "Wp        : RANDOM ORTHONORMAL + FROZEN"
    )

    print(
        "Cp        : canonical Stage1 architecture"
    )

    print(
        "Optimizer : AdamW lr=1e-3 wd=0.01"
    )

    print(
        "Epochs    : 4 fixed"
    )

    print(
        "Test used : FALSE"
    )

    print("=" * 120)

    for epoch in range(
        1,
        5,
    ):

        wp.eval()
        classifier.train()

        permutation = (
            shuffle_rng.permutation(
                len(yp_train)
            )
        )

        permutation_sha = hashlib.sha256(
            np.ascontiguousarray(
                permutation.astype(
                    np.int64
                )
            ).tobytes()
        ).hexdigest()

        loss_sum = 0.0
        correct = 0
        total = 0

        for start in range(
            0,
            len(permutation),
            64,
        ):

            idx = permutation[
                start:
                start + 64
            ]

            h_np = np.array(
                H_train[idx],
                dtype=np.float32,
                copy=True,
            )

            h = (
                torch.from_numpy(
                    h_np
                ).to(device)
                / scale
            )

            target = (
                torch.from_numpy(
                    np.asarray(
                        yp_train[idx],
                        dtype=np.int64,
                    )
                )
                .to(device)
            )

            with torch.no_grad():

                zp = wp(
                    h
                )

            logits = classifier(
                zp
            )

            loss = F.cross_entropy(
                logits,
                target,
            )

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    f"Nonfinite loss "
                    f"epoch {epoch}"
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                parameters,
                1.0,
            )

            optimizer.step()

            n = len(target)

            loss_sum += (
                float(
                    loss.item()
                )
                * n
            )

            correct += int(
                (
                    logits.argmax(1)
                    == target
                ).sum().item()
            )

            total += n

        val = evaluate(
            H_val,
            yp_val,
            scale,
            wp,
            classifier,
            device,
        )

        current_fro, current_max = (
            orthogonality_stats(
                wp.weight
            )
        )

        wp_drift = float(
            torch.max(
                torch.abs(
                    wp.weight.detach().cpu()
                    -
                    initial_random_wp
                )
            ).item()
        )

        if wp_drift != 0.0:
            raise RuntimeError(
                "Random Wp changed despite "
                "being frozen."
            )

        row = {
            "epoch":
                epoch,

            "train_loss":
                loss_sum / total,

            "train_accuracy":
                correct / total,

            "val_loss":
                val["loss"],

            "val_accuracy":
                val["accuracy"],

            "wp_orthogonality_fro":
                current_fro,

            "wp_orthogonality_max_abs":
                current_max,

            "wp_max_abs_drift":
                wp_drift,

            "train_permutation_sha256":
                permutation_sha,
        }

        history.append(
            row
        )

        print(
            f"Epoch {epoch:02d} | "
            f"TrainAcc="
            f"{100*row['train_accuracy']:.4f}% | "
            f"ValAcc="
            f"{100*row['val_accuracy']:.4f}% | "
            f"OrthoFro="
            f"{current_fro:.3e} | "
            f"WpDrift="
            f"{wp_drift:.3e}"
        )

    history_path = (
        result_dir
        / "history.csv"
    )

    write_history(
        history_path,
        history,
    )

    ckpt_path = (
        ckpt_dir
        / "random_wp_teacher_epoch04.pt"
    )

    payload = {
        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "random_wp_persona_teacher",

        "version":
            "V001",

        "condition":
            args.condition,

        "seed":
            args.seed,

        "epoch":
            4,

        "input_scale":
            scale,

        "random_wp_state_dict":
            wp.state_dict(),

        "persona_classifier_state_dict":
            classifier.state_dict(),

        "source_stage1_execution":
            "E9_04_STAGE1_V005",

        "canonical_stage1_checkpoint":
            str(
                learned_wp_path
            ),

        "canonical_stage1_checkpoint_sha256":
            sha256(
                learned_wp_path
            ),

        "config": {
            "epochs": 4,
            "selected_epoch": 4,
            "batch_size": 64,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "optimizer": "AdamW",
            "wp_trainable": False,
            "wp_initialization":
                "canonical_stage1_initial_random_orthogonal_orientation",
            "classifier":
                "128->256->GELU->Dropout(0.1)->200",
        },

        "final_metrics":
            history[-1],

        "initial_wp_orthogonality_fro":
            ortho_fro,

        "initial_wp_orthogonality_max_abs":
            ortho_max,

        "projector_distance_to_learned_wp_fro":
            projector_distance_fro,

        "legacy_test_used":
            False,

        "validation_used_for_epoch_selection":
            False,
    }

    torch.save(
        payload,
        ckpt_path,
    )

    manifest = {
        "status":
            "PASS",

        "condition":
            args.condition,

        "seed":
            args.seed,

        "selected_epoch":
            4,

        "selection_rule":
            "FIXED_EPOCH_4_NO_VALIDATION_SELECTION",

        "checkpoint":
            str(
                ckpt_path
            ),

        "checkpoint_sha256":
            sha256(
                ckpt_path
            ),

        "history":
            str(
                history_path
            ),

        "history_sha256":
            sha256(
                history_path
            ),

        "val_persona_accuracy":
            history[-1][
                "val_accuracy"
            ],

        "wp_orthogonality_fro":
            history[-1][
                "wp_orthogonality_fro"
            ],

        "wp_max_abs_drift":
            history[-1][
                "wp_max_abs_drift"
            ],

        "projector_distance_to_learned_wp_fro":
            projector_distance_fro,

        "input_transform":
            "divide",

        "input_scale":
            scale,

        "legacy_test_used":
            False,
    }

    (
        result_dir
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    (
        result_dir
        / "DONE.json"
    ).write_text(
        json.dumps(
            {
                "status": "PASS",
                "condition":
                    args.condition,
                "seed":
                    args.seed,
                "legacy_test_used":
                    False,
            },
            indent=2,
        )
        + "\n"
    )

    print("=" * 120)
    print(
        "FINAL: PASS |",
        args.condition,
        f"S{args.seed}",
    )

    print(
        "Val persona accuracy:",
        f"{100*history[-1]['val_accuracy']:.4f}%"
    )

    print(
        "Projector distance "
        "random vs learned:",
        f"{projector_distance_fro:.6f}"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 120)


if __name__ == "__main__":
    main()
