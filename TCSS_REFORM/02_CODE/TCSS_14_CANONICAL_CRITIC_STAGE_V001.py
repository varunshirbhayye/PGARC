#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    TensorDataset,
    DataLoader,
)


# ======================================================================
# PATHS
# ======================================================================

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

GATE_RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "GATE_STAGE"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "CRITIC_STAGE"
)

CKPT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "08_CHECKPOINTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "CRITIC_STAGE"
)


ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

CONTROLS = [
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
]


# ======================================================================
# CANONICAL CRITIC PROTOCOL
# ======================================================================

CRITIC_EPOCHS = 10
CRITIC_BATCH_SIZE = 1024
CRITIC_LR = 0.003
WEIGHT_DECAY = 0.01

INPUT_DIM = 768
REP_DIM = 128
NUM_PERSONA = 200


# ======================================================================
# UTILITIES
# ======================================================================

def sha256(path):

    path = Path(path)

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

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():

        torch.backends.cuda.matmul.allow_tf32 = False


def scalar_scale(value):

    if torch.is_tensor(value):

        value = (
            value.detach()
            .cpu()
            .numpy()
        )

    arr = np.asarray(
        value,
        dtype=np.float64,
    ).reshape(-1)

    if arr.size != 1:

        raise RuntimeError(
            f"Expected scalar scale, got {arr.shape}"
        )

    value = float(arr[0])

    if (
        not np.isfinite(value)
        or value == 0.0
    ):
        raise RuntimeError(
            f"Invalid scale: {value}"
        )

    return value


def load_by_unique_shape(
    module,
    source_state,
    name,
):

    target_state = (
        module.state_dict()
    )

    source_items = [
        (k, v)
        for k, v
        in source_state.items()
        if torch.is_tensor(v)
    ]

    used = set()
    mapped = {}

    for target_key, target_value \
            in target_state.items():

        matches = []

        for i, (
            source_key,
            source_value,
        ) in enumerate(
            source_items
        ):

            if i in used:
                continue

            if (
                tuple(source_value.shape)
                ==
                tuple(target_value.shape)
            ):

                matches.append(
                    (
                        i,
                        source_key,
                        source_value,
                    )
                )

        if len(matches) != 1:

            raise RuntimeError(
                f"{name}: expected exactly one "
                f"tensor matching {target_key} "
                f"{tuple(target_value.shape)}, "
                f"found {len(matches)}"
            )

        i, _, value = matches[0]

        used.add(i)

        mapped[target_key] = (
            value.detach()
            .clone()
        )

    module.load_state_dict(
        mapped,
        strict=True,
    )


# ======================================================================
# MODELS
# ======================================================================

class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                768,
                256,
            ),
            nn.GELU(),
            nn.Dropout(
                0.10
            ),
            nn.Linear(
                256,
                128,
            ),
        )

    def forward(self, h):

        return self.net(h)


class LinearPersonaCritic(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(
            128,
            200,
        )

    def forward(self, z):

        return self.classifier(z)


# ======================================================================
# CONTROL ALPHA
# ======================================================================

def resolve_alpha(
    gate_ckpt,
    device,
):

    gate_type = (
        gate_ckpt[
            "gate_type"
        ]
    )

    if gate_type == "vector128":

        gate_logits = (
            gate_ckpt[
                "gate_logits"
            ]
            .detach()
            .to(
                device=device,
                dtype=torch.float32,
            )
            .clone()
        )

        if tuple(
            gate_logits.shape
        ) != (128,):

            raise RuntimeError(
                f"Expected vector gate "
                f"(128,), got "
                f"{tuple(gate_logits.shape)}"
            )

        alpha = torch.sigmoid(
            gate_logits
        )

    elif gate_type == "scalar":

        gate_logits = (
            gate_ckpt[
                "gate_logits"
            ]
            .detach()
            .to(
                device=device,
                dtype=torch.float32,
            )
            .reshape(())
            .clone()
        )

        alpha = torch.sigmoid(
            gate_logits
        )

    elif gate_type == "fixed_one":

        fixed = float(
            gate_ckpt[
                "alpha_fixed"
            ]
        )

        if not np.isclose(
            fixed,
            1.0,
        ):

            raise RuntimeError(
                "ALPHA1 checkpoint does not "
                "contain alpha_fixed=1."
            )

        alpha = torch.tensor(
            1.0,
            dtype=torch.float32,
            device=device,
        )

    else:

        raise RuntimeError(
            f"Unknown gate type: {gate_type}"
        )

    return (
        gate_type,
        alpha,
    )


# ======================================================================
# FIXED NORMALIZED z_c
# ======================================================================

@torch.no_grad()
def extract_fixed_zc(
    H,
    scale,
    wp,
    content_extractor,
    alpha,
    device,
    batch_size=2048,
):

    wp.eval()
    content_extractor.eval()

    if content_extractor.training:

        raise RuntimeError(
            "Frozen content extractor "
            "must remain in eval mode."
        )

    output = np.empty(
        (
            H.shape[0],
            128,
        ),
        dtype=np.float32,
    )

    for start in range(
        0,
        H.shape[0],
        batch_size,
    ):

        end = min(
            start + batch_size,
            H.shape[0],
        )

        h_np = np.array(
            H[start:end],
            dtype=np.float32,
            copy=True,
        )

        h = (
            torch.from_numpy(
                h_np
            )
            .to(
                device,
                non_blocking=True,
            )
        )

        # Canonical E9 train-RMS scaling.
        h = (
            h
            / scale
        )

        z_p = wp(
            h
        )

        removed_zp = (
            z_p
            * alpha
        )

        removed_h = (
            removed_zp
            @ wp.weight
        )

        h_c = (
            h
            - removed_h
        )

        z_c = content_extractor(
            h_c
        )

        z_c_normalized = (
            F.normalize(
                z_c,
                p=2,
                dim=1,
                eps=1e-12,
            )
        )

        if not torch.isfinite(
            z_c_normalized
        ).all():

            raise RuntimeError(
                "Nonfinite normalized z_c."
            )

        output[
            start:end
        ] = (
            z_c_normalized
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

    return output


# ======================================================================
# CRITIC EVALUATION
# ======================================================================

@torch.no_grad()
def evaluate_critic(
    critic,
    loader,
    device,
):

    critic.eval()

    total = 0
    correct = 0
    ce_sum = 0.0

    for z, y in loader:

        z = z.to(
            device,
            non_blocking=True,
        )

        y = y.to(
            device,
            non_blocking=True,
        )

        logits = critic(
            z
        )

        ce = F.cross_entropy(
            logits,
            y,
            reduction="sum",
        )

        ce_sum += float(
            ce.item()
        )

        correct += int(
            (
                logits.argmax(1)
                == y
            )
            .sum()
            .item()
        )

        total += int(
            y.numel()
        )

    return {
        "ce":
            ce_sum / total,

        "accuracy":
            correct / total,
    }


# ======================================================================
# MAIN
# ======================================================================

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

    parser.add_argument(
        "--control",
        required=True,
        choices=CONTROLS,
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Locked representations + labels
    # ------------------------------------------------------------------

    pretrain = json.loads(
        PRETRAIN_LOCK.read_text()
    )

    rep = (
        pretrain[
            "representation_summary"
        ][
            args.condition
        ]
    )

    train_rep_path = Path(
        rep["train_path"]
    )

    val_rep_path = Path(
        rep["val_path"]
    )

    if (
        sha256(train_rep_path)
        !=
        rep["train"]["sha256"]
    ):

        raise RuntimeError(
            "Train representation SHA mismatch."
        )

    if (
        sha256(val_rep_path)
        !=
        rep["val"]["sha256"]
    ):

        raise RuntimeError(
            "Val representation SHA mismatch."
        )

    H_train = np.load(
        train_rep_path,
        mmap_mode="r",
    )

    H_val = np.load(
        val_rep_path,
        mmap_mode="r",
    )

    if H_train.shape != (
        117676,
        768,
    ):

        raise RuntimeError(
            f"Unexpected train H: "
            f"{H_train.shape}"
        )

    if H_val.shape != (
        14667,
        768,
    ):

        raise RuntimeError(
            f"Unexpected val H: "
            f"{H_val.shape}"
        )

    label_root = Path(
        pretrain[
            "labels"
        ][
            "locked_labels_dir"
        ]
    )

    persona_train = np.load(
        label_root
        / "persona_labels_train.npy",
        mmap_mode="r",
    )

    persona_val = np.load(
        label_root
        / "persona_labels_val.npy",
        mmap_mode="r",
    )

    if persona_train.shape != (
        117676,
    ):

        raise RuntimeError(
            "Bad persona train labels."
        )

    if persona_val.shape != (
        14667,
    ):

        raise RuntimeError(
            "Bad persona val labels."
        )

    # ------------------------------------------------------------------
    # Canonical Stage-B gate checkpoint
    # ------------------------------------------------------------------

    gate_manifest_path = (
        GATE_RESULT_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
        / "run_manifest.json"
    )

    if not gate_manifest_path.exists():

        raise FileNotFoundError(
            gate_manifest_path
        )

    gate_manifest = json.loads(
        gate_manifest_path.read_text()
    )

    if (
        gate_manifest[
            "status"
        ]
        != "PASS"
    ):

        raise RuntimeError(
            "Gate-stage manifest is not PASS."
        )

    if (
        gate_manifest[
            "legacy_test_used"
        ]
        is not False
    ):

        raise RuntimeError(
            "Gate-stage legacy flag TRUE."
        )

    if int(
        gate_manifest[
            "selected_epoch"
        ]
    ) != 4:

        raise RuntimeError(
            "Gate stage did not select epoch 4."
        )

    gate_path = Path(
        gate_manifest[
            "checkpoint"
        ]
    )

    gate_sha = sha256(
        gate_path
    )

    if (
        gate_sha
        !=
        gate_manifest[
            "checkpoint_sha256"
        ]
    ):

        raise RuntimeError(
            "Gate checkpoint SHA mismatch."
        )

    gate_ckpt = torch.load(
        gate_path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        gate_ckpt[
            "control"
        ]
        != args.control
    ):

        raise RuntimeError(
            "Gate control mismatch."
        )

    if (
        gate_ckpt[
            "condition"
        ]
        != args.condition
    ):

        raise RuntimeError(
            "Gate condition mismatch."
        )

    if int(
        gate_ckpt[
            "seed"
        ]
    ) != args.seed:

        raise RuntimeError(
            "Gate seed mismatch."
        )

    if int(
        gate_ckpt[
            "epoch"
        ]
    ) != 4:

        raise RuntimeError(
            "Gate checkpoint is not epoch 4."
        )

    if (
        gate_ckpt.get(
            "legacy_test_used",
            True,
        )
        is not False
    ):

        raise RuntimeError(
            "Gate checkpoint legacy flag TRUE."
        )

    # ------------------------------------------------------------------
    # Scale
    # ------------------------------------------------------------------

    scale = scalar_scale(
        gate_ckpt[
            "input_scale"
        ]
    )

    locked_scale = float(
        rep[
            "frozen_train_rms"
        ]
    )

    if not np.isclose(
        scale,
        locked_scale,
        rtol=1e-6,
        atol=1e-8,
    ):

        raise RuntimeError(
            "Gate/pretraining scale mismatch."
        )

    # ------------------------------------------------------------------
    # Upstream frozen modules
    # ------------------------------------------------------------------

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
    ).to(
        device
    )

    content_extractor = (
        ContentExtractor()
        .to(
            device
        )
    )

    load_by_unique_shape(
        wp,
        gate_ckpt[
            "wp_state_dict"
        ],
        "Wp",
    )

    load_by_unique_shape(
        content_extractor,
        gate_ckpt[
            "content_extractor_state_dict"
        ],
        "ContentExtractor",
    )

    for module in (
        wp,
        content_extractor,
    ):

        for p in module.parameters():

            p.requires_grad = False

        module.eval()

    gate_type, alpha = (
        resolve_alpha(
            gate_ckpt,
            device,
        )
    )

    # ------------------------------------------------------------------
    # Forward preflight
    # ------------------------------------------------------------------

    with torch.inference_mode():

        h_test_np = np.array(
            H_train[:8],
            dtype=np.float32,
            copy=True,
        )

        h_test = (
            torch.from_numpy(
                h_test_np
            )
            .to(device)
            / scale
        )

        zp_test = wp(
            h_test
        )

        hc_test = (
            h_test
            -
            (
                zp_test
                * alpha
            )
            @ wp.weight
        )

        z_test = F.normalize(
            content_extractor(
                hc_test
            ),
            p=2,
            dim=1,
            eps=1e-12,
        )

        if z_test.shape != (
            8,
            128,
        ):

            raise RuntimeError(
                f"z_c preflight shape "
                f"{z_test.shape}"
            )

        if not torch.isfinite(
            z_test
        ).all():

            raise RuntimeError(
                "Nonfinite z_c preflight."
            )

    # ------------------------------------------------------------------
    # Output safety
    # ------------------------------------------------------------------

    run_dir = (
        RESULT_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
    )

    ckpt_dir = (
        CKPT_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
    )

    done_path = (
        run_dir
        / "DONE.json"
    )

    if done_path.exists():

        print(
            f"[SKIP] {args.control} | "
            f"{args.condition} | "
            f"S{args.seed}"
        )

        return

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 120)
    print(
        "TCSS-14 CANONICAL CRITIC STAGE V001"
    )
    print("=" * 120)

    print("Control       :", args.control)
    print("Condition     :", args.condition)
    print("Seed          :", args.seed)
    print("Gate type     :", gate_type)
    print("Scale         :", scale)
    print("Critic        : Linear(128,200)")
    print("Optimizer     : AdamW")
    print("LR            :", CRITIC_LR)
    print("Weight decay  :", WEIGHT_DECAY)
    print("Batch size    :", CRITIC_BATCH_SIZE)
    print("Epochs        :", CRITIC_EPOCHS)
    print("Selection     : FIXED EPOCH 10")
    print("Gradient clip : NONE")
    print("Legacy test   : FALSE")
    print("=" * 120)

    # ------------------------------------------------------------------
    # Cache fixed normalized z_c — historical E9 behavior
    # ------------------------------------------------------------------

    print(
        "\nExtracting fixed normalized train z_c...",
        flush=True,
    )

    z_train = extract_fixed_zc(
        H=H_train,
        scale=scale,
        wp=wp,
        content_extractor=
            content_extractor,
        alpha=alpha,
        device=device,
    )

    print(
        "Extracting fixed normalized val z_c...",
        flush=True,
    )

    z_val = extract_fixed_zc(
        H=H_val,
        scale=scale,
        wp=wp,
        content_extractor=
            content_extractor,
        alpha=alpha,
        device=device,
    )

    if z_train.shape != (
        117676,
        128,
    ):

        raise RuntimeError(
            f"Unexpected train z_c: "
            f"{z_train.shape}"
        )

    if z_val.shape != (
        14667,
        128,
    ):

        raise RuntimeError(
            f"Unexpected val z_c: "
            f"{z_val.shape}"
        )

    train_norm_mean = float(
        np.linalg.norm(
            z_train,
            axis=1,
        ).mean()
    )

    val_norm_mean = float(
        np.linalg.norm(
            z_val,
            axis=1,
        ).mean()
    )

    if abs(
        train_norm_mean
        - 1.0
    ) > 1e-4:

        raise RuntimeError(
            "Train z_c not unit norm."
        )

    if abs(
        val_norm_mean
        - 1.0
    ) > 1e-4:

        raise RuntimeError(
            "Val z_c not unit norm."
        )

    z_train_path = (
        run_dir
        / "ZC_NORMALIZED_train.npy"
    )

    z_val_path = (
        run_dir
        / "ZC_NORMALIZED_val.npy"
    )

    np.save(
        z_train_path,
        z_train,
    )

    np.save(
        z_val_path,
        z_val,
    )

    z_train_sha = sha256(
        z_train_path
    )

    z_val_sha = sha256(
        z_val_path
    )

    print(
        "Train z_c:",
        z_train.shape,
        "norm=",
        train_norm_mean,
    )

    print(
        "Val z_c  :",
        z_val.shape,
        "norm=",
        val_norm_mean,
    )

    # ------------------------------------------------------------------
    # Exact historical critic DataLoader protocol
    # ------------------------------------------------------------------

    y_train_np = np.array(
        persona_train,
        dtype=np.int64,
        copy=True,
    )

    y_val_np = np.array(
        persona_val,
        dtype=np.int64,
        copy=True,
    )

    train_dataset = TensorDataset(
        torch.from_numpy(
            z_train
        ),
        torch.from_numpy(
            y_train_np
        ),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(
            z_val
        ),
        torch.from_numpy(
            y_val_np
        ),
    )

    shuffle_generator = (
        torch.Generator()
    )

    shuffle_generator.manual_seed(
        args.seed
    )

    pin_memory = (
        device.type
        == "cuda"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=
            CRITIC_BATCH_SIZE,
        shuffle=True,
        generator=
            shuffle_generator,
        num_workers=0,
        pin_memory=
            pin_memory,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=
            CRITIC_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=
            pin_memory,
        drop_last=False,
    )

    # ------------------------------------------------------------------
    # Critic — exact RNG reset from historical E9
    # ------------------------------------------------------------------

    seed_everything(
        args.seed
    )

    critic = (
        LinearPersonaCritic()
        .to(device)
    )

    optimizer = torch.optim.AdamW(
        critic.parameters(),
        lr=CRITIC_LR,
        weight_decay=
            WEIGHT_DECAY,
    )

    history = []

    # ------------------------------------------------------------------
    # Fixed 10 epochs
    # ------------------------------------------------------------------

    for epoch in range(
        1,
        CRITIC_EPOCHS + 1,
    ):

        critic.train()

        total = 0
        correct = 0
        ce_sum = 0.0

        for z, y in train_loader:

            z = z.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = critic(
                z
            )

            ce = F.cross_entropy(
                logits,
                y,
            )

            if not torch.isfinite(
                ce
            ):

                raise RuntimeError(
                    f"Nonfinite critic CE "
                    f"epoch {epoch}."
                )

            ce.backward()

            # IMPORTANT:
            # No gradient clipping.
            # Historical E9 critic has none.

            optimizer.step()

            n = int(
                y.numel()
            )

            total += n

            correct += int(
                (
                    logits.argmax(1)
                    == y
                ).sum().item()
            )

            ce_sum += (
                float(
                    ce.item()
                )
                * n
            )

        train_ce = (
            ce_sum
            / total
        )

        train_accuracy = (
            correct
            / total
        )

        validation = evaluate_critic(
            critic,
            val_loader,
            device,
        )

        row = {
            "epoch":
                epoch,

            "train_ce":
                float(
                    train_ce
                ),

            "train_accuracy":
                float(
                    train_accuracy
                ),

            "val_ce":
                float(
                    validation["ce"]
                ),

            "val_accuracy":
                float(
                    validation[
                        "accuracy"
                    ]
                ),
        }

        history.append(
            row
        )

        checkpoint = {
            "experiment":
                "TCSS_14_CANONICAL_CONTROLS",

            "version":
                "V001",

            "stage":
                "canonical_linear_critic_warmstart",

            "control":
                args.control,

            "condition":
                args.condition,

            "seed":
                args.seed,

            "epoch":
                epoch,

            "model_state_dict":
                critic.state_dict(),

            "val_metrics": {
                "ce":
                    row[
                        "val_ce"
                    ],

                "accuracy":
                    row[
                        "val_accuracy"
                    ],
            },

            "config": {
                "input_dim":
                    128,

                "num_persona_classes":
                    200,

                "critic_batch_size":
                    CRITIC_BATCH_SIZE,

                "critic_epochs":
                    CRITIC_EPOCHS,

                "critic_lr":
                    CRITIC_LR,

                "weight_decay":
                    WEIGHT_DECAY,

                "selected_epoch":
                    10,

                "selection_rule":
                    "FIXED_EPOCH_10_NO_VALIDATION_SELECTION",

                "optimizer":
                    "AdamW",

                "gradient_clip":
                    None,
            },

            "gate_checkpoint":
                str(
                    gate_path
                ),

            "gate_checkpoint_sha256":
                gate_sha,

            "zc_train_sha256":
                z_train_sha,

            "zc_val_sha256":
                z_val_sha,

            "legacy_test_used":
                False,

            "validation_used_for_selection":
                False,

            "post_test_retuning":
                False,
        }

        checkpoint_path = (
            ckpt_dir
            / (
                f"epoch_{epoch:02d}"
                "_linear_critic.pt"
            )
        )

        torch.save(
            checkpoint,
            checkpoint_path,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train_acc="
            f"{100*train_accuracy:.4f}% | "
            f"train_ce="
            f"{train_ce:.6f} | "
            f"val_acc="
            f"{100*validation['accuracy']:.4f}% | "
            f"val_ce="
            f"{validation['ce']:.6f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    history_path = (
        run_dir
        / "linear_critic_history.csv"
    )

    with history_path.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_ce",
                "train_accuracy",
                "val_ce",
                "val_accuracy",
            ],
        )

        writer.writeheader()
        writer.writerows(
            history
        )

    # ------------------------------------------------------------------
    # FIXED epoch 10
    # ------------------------------------------------------------------

    source_checkpoint = (
        ckpt_dir
        / "epoch_10_linear_critic.pt"
    )

    selected_checkpoint = (
        ckpt_dir
        / "selected_critic_epoch10.pt"
    )

    if not source_checkpoint.exists():

        raise FileNotFoundError(
            source_checkpoint
        )

    if selected_checkpoint.exists():

        selected_checkpoint.unlink()

    shutil.copyfile(
        source_checkpoint,
        selected_checkpoint,
    )

    selected = torch.load(
        selected_checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    if int(
        selected["epoch"]
    ) != 10:

        raise RuntimeError(
            "Selected critic is not epoch 10."
        )

    selected_sha = sha256(
        selected_checkpoint
    )

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "CRITIC_STAGE",

        "version":
            "V001",

        "control":
            args.control,

        "condition":
            args.condition,

        "seed":
            args.seed,

        "architecture":
            "Linear(128,200)",

        "optimizer":
            "AdamW",

        "critic_epochs":
            10,

        "selected_epoch":
            10,

        "selection_rule":
            "FIXED_EPOCH_10_NO_VALIDATION_SELECTION",

        "validation_used_for_selection":
            False,

        "critic_batch_size":
            1024,

        "critic_learning_rate":
            0.003,

        "weight_decay":
            0.01,

        "gradient_clip":
            None,

        "gate_checkpoint":
            str(
                gate_path
            ),

        "gate_checkpoint_sha256":
            gate_sha,

        "input_train_representation":
            str(
                train_rep_path
            ),

        "input_train_representation_sha256":
            sha256(
                train_rep_path
            ),

        "input_val_representation":
            str(
                val_rep_path
            ),

        "input_val_representation_sha256":
            sha256(
                val_rep_path
            ),

        "input_scale":
            scale,

        "zc_normalized_train":
            str(
                z_train_path
            ),

        "zc_normalized_train_sha256":
            z_train_sha,

        "zc_normalized_val":
            str(
                z_val_path
            ),

        "zc_normalized_val_sha256":
            z_val_sha,

        "train_zc_norm_mean":
            train_norm_mean,

        "val_zc_norm_mean":
            val_norm_mean,

        "selected_checkpoint":
            str(
                selected_checkpoint
            ),

        "selected_checkpoint_sha256":
            selected_sha,

        "epoch10_train_ce":
            history[-1][
                "train_ce"
            ],

        "epoch10_train_accuracy":
            history[-1][
                "train_accuracy"
            ],

        "epoch10_val_ce":
            history[-1][
                "val_ce"
            ],

        "epoch10_val_accuracy":
            history[-1][
                "val_accuracy"
            ],

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,
    }

    manifest_path = (
        run_dir
        / "run_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    done = {
        "status":
            "PASS",

        "control":
            args.control,

        "condition":
            args.condition,

        "seed":
            args.seed,

        "selected_epoch":
            10,

        "legacy_test_used":
            False,
    }

    (
        run_dir
        / "DONE.json"
    ).write_text(
        json.dumps(
            done,
            indent=2,
        )
        + "\n"
    )

    print("=" * 120)

    print(
        "FINAL: PASS |",
        args.control,
        "|",
        args.condition,
        "|",
        f"S{args.seed}",
    )

    print(
        "Selected critic:",
        selected_checkpoint,
    )

    print(
        "SHA256:",
        selected_sha,
    )

    print(
        "VALIDATION USED FOR SELECTION: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 120)


if __name__ == "__main__":
    main()
