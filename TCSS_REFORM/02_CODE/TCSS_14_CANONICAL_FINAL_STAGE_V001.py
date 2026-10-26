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
from torch.utils.data import Dataset, DataLoader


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

GATE_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "GATE_STAGE"
)

CRITIC_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "CRITIC_STAGE"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FINAL_STAGE"
)

CKPT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "08_CHECKPOINTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "FINAL_STAGE"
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
# CANONICAL E9-16 PROTOCOL
# ======================================================================

EPOCHS = 3
BATCH_SIZE = 64
VAL_BATCH_SIZE = 256

CRITIC_STEPS = 5

GATE_LR = 0.001
CONTENT_LR = 0.0001
CRITIC_LR = 0.003

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

LAMBDA_ADV = 0.40
LAMBDA_REF = 0.20
LAMBDA_ZC_NORM = 0.10

ZC_NORM_TARGET = 1.0

NUM_PERSONA = 200
NUM_CONTENT = 50


# ======================================================================
# UTILITIES
# ======================================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def set_seed(seed):

    # Match historical E9-16.
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
            f"Expected scalar scale; got {arr.shape}"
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

    target = module.state_dict()

    source = [
        (k, v)
        for k, v in source_state.items()
        if torch.is_tensor(v)
    ]

    used = set()
    mapped = {}

    for tk, tv in target.items():

        matches = []

        for i, (sk, sv) in enumerate(
            source
        ):

            if i in used:
                continue

            if tuple(sv.shape) == tuple(
                tv.shape
            ):

                matches.append(
                    (i, sk, sv)
                )

        if len(matches) != 1:

            raise RuntimeError(
                f"{name}: {tk} "
                f"{tuple(tv.shape)} has "
                f"{len(matches)} matches"
            )

        i, _, value = matches[0]

        used.add(i)

        mapped[tk] = (
            value.detach()
            .clone()
        )

    module.load_state_dict(
        mapped,
        strict=True,
    )


# ======================================================================
# DATASET
# ======================================================================

class FrozenRepresentationDataset(Dataset):

    def __init__(
        self,
        h_path,
        persona_labels,
        content_labels,
        input_scale,
    ):

        self.H = np.load(
            h_path,
            mmap_mode="r",
        )

        self.yp = persona_labels
        self.yc = content_labels

        self.scale = float(
            input_scale
        )

        if not (
            len(self.H)
            ==
            len(self.yp)
            ==
            len(self.yc)
        ):

            raise RuntimeError(
                "Dataset length mismatch."
            )

    def __len__(self):

        return len(self.H)

    def __getitem__(self, idx):

        h = np.array(
            self.H[idx],
            dtype=np.float32,
            copy=True,
        )

        # Canonical E9 transform.
        h = h / self.scale

        return (
            torch.from_numpy(h),
            torch.tensor(
                int(self.yp[idx]),
                dtype=torch.long,
            ),
            torch.tensor(
                int(self.yc[idx]),
                dtype=torch.long,
            ),
        )


# ======================================================================
# MODELS
# ======================================================================

class PersonaClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 200),
        )

    def forward(self, z):

        return self.net(z)


class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 128),
        )

    def forward(self, h):

        return self.net(h)


class ContentClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(
            128,
            50,
        )

    def forward(self, z):

        return self.classifier(z)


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
# LOSSES
# ======================================================================

def reference_prior_kl(
    logits,
    persona_prior,
    eps=1e-8,
):

    log_q = F.log_softmax(
        logits,
        dim=1,
    )

    q = torch.exp(
        log_q
    )

    log_prior = torch.log(
        persona_prior.clamp_min(
            eps
        )
    )

    return torch.sum(
        q
        * (
            log_q
            - log_prior.unsqueeze(0)
        ),
        dim=1,
    ).mean()


def zc_norm_loss(
    z_c,
    target,
):

    norms = torch.norm(
        z_c,
        p=2,
        dim=1,
    )

    return (
        (
            norms - target
        ) ** 2
    ).mean()


# ======================================================================
# GATE / FORWARD
# ======================================================================

def get_alpha(
    control,
    gate_parameter,
    device,
):

    if control == "ALPHA1":

        return torch.tensor(
            1.0,
            dtype=torch.float32,
            device=device,
        )

    return torch.sigmoid(
        gate_parameter
    )


def forward_model(
    h,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    control,
    gate_parameter,
):

    z_p = wp(h)

    alpha = get_alpha(
        control,
        gate_parameter,
        h.device,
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

    residual_zp = (
        z_p
        * (
            1.0 - alpha
        )
    )

    ref_persona_logits = (
        persona_classifier(
            residual_zp
        )
    )

    z_c = content_extractor(
        h_c
    )

    z_c_normalized = F.normalize(
        z_c,
        p=2,
        dim=1,
        eps=1e-12,
    )

    content_logits = (
        content_classifier(
            z_c_normalized
        )
    )

    return {
        "z_p":
            z_p,

        "alpha":
            alpha,

        "h_c":
            h_c,

        "ref_persona_logits":
            ref_persona_logits,

        "z_c":
            z_c,

        "z_c_normalized":
            z_c_normalized,

        "content_logits":
            content_logits,
    }


# ======================================================================
# VALIDATION
# ======================================================================

@torch.no_grad()
def evaluate(
    loader,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    control,
    gate_parameter,
    critic,
    persona_prior,
    device,
):

    wp.eval()
    persona_classifier.eval()
    content_extractor.eval()
    content_classifier.eval()
    critic.eval()

    totals = {
        "n": 0,
        "content_ce": 0.0,
        "content_acc": 0,
        "ref_kl": 0.0,
        "ref_acc": 0,
        "critic_ce": 0.0,
        "critic_acc": 0,
        "main_loss": 0.0,
        "zc_norm": 0.0,
    }

    for h, yp, yc in loader:

        h = h.to(
            device,
            non_blocking=True,
        )

        yp = yp.to(
            device,
            non_blocking=True,
        )

        yc = yc.to(
            device,
            non_blocking=True,
        )

        out = forward_model(
            h,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            control,
            gate_parameter,
        )

        content_ce = F.cross_entropy(
            out["content_logits"],
            yc,
        )

        norm_loss = zc_norm_loss(
            out["z_c"],
            ZC_NORM_TARGET,
        )

        ref_loss = reference_prior_kl(
            out[
                "ref_persona_logits"
            ],
            persona_prior,
        )

        critic_logits = critic(
            out[
                "z_c_normalized"
            ]
        )

        critic_ce = F.cross_entropy(
            critic_logits,
            yp,
        )

        main_loss = (
            content_ce
            + LAMBDA_ZC_NORM
            * norm_loss
            + LAMBDA_REF
            * ref_loss
            - LAMBDA_ADV
            * critic_ce
        )

        n = int(
            yp.size(0)
        )

        totals["n"] += n

        totals["content_ce"] += (
            content_ce.item()
            * n
        )

        totals["content_acc"] += (
            (
                out[
                    "content_logits"
                ].argmax(1)
                == yc
            )
            .sum()
            .item()
        )

        totals["ref_kl"] += (
            ref_loss.item()
            * n
        )

        totals["ref_acc"] += (
            (
                out[
                    "ref_persona_logits"
                ].argmax(1)
                == yp
            )
            .sum()
            .item()
        )

        totals["critic_ce"] += (
            critic_ce.item()
            * n
        )

        totals["critic_acc"] += (
            (
                critic_logits.argmax(1)
                == yp
            )
            .sum()
            .item()
        )

        totals["main_loss"] += (
            main_loss.item()
            * n
        )

        totals["zc_norm"] += (
            torch.norm(
                out["z_c"],
                p=2,
                dim=1,
            )
            .sum()
            .item()
        )

    n = totals["n"]

    return {
        "content_accuracy":
            totals[
                "content_acc"
            ] / n,

        "content_ce":
            totals[
                "content_ce"
            ] / n,

        "reference_accuracy":
            totals[
                "ref_acc"
            ] / n,

        "reference_kl":
            totals[
                "ref_kl"
            ] / n,

        "critic_accuracy":
            totals[
                "critic_acc"
            ] / n,

        "critic_ce":
            totals[
                "critic_ce"
            ] / n,

        "main_loss":
            totals[
                "main_loss"
            ] / n,

        "zc_norm_mean":
            totals[
                "zc_norm"
            ] / n,
    }


def alpha_statistics(
    control,
    gate_parameter,
    device,
):

    alpha = get_alpha(
        control,
        gate_parameter,
        device,
    ).detach().reshape(-1)

    # Historical vector gate used alpha.std().
    # Scalar/fixed controls necessarily have zero
    # across-coordinate standard deviation.
    std = (
        float(
            alpha.std().item()
        )
        if alpha.numel() > 1
        else 0.0
    )

    return {
        "mean":
            float(
                alpha.mean().item()
            ),

        "std":
            std,

        "min":
            float(
                alpha.min().item()
            ),

        "max":
            float(
                alpha.max().item()
            ),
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

    # Historical E9-16 seeds once at run entry.
    set_seed(
        args.seed
    )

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

    h_train_path = Path(
        rep["train_path"]
    )

    h_val_path = Path(
        rep["val_path"]
    )

    if (
        sha256(h_train_path)
        !=
        rep["train"]["sha256"]
    ):
        raise RuntimeError(
            "Train representation SHA mismatch."
        )

    if (
        sha256(h_val_path)
        !=
        rep["val"]["sha256"]
    ):
        raise RuntimeError(
            "Val representation SHA mismatch."
        )

    # --------------------------------------------------------------
    # Locked labels
    # --------------------------------------------------------------

    label_root = Path(
        pretrain[
            "labels"
        ][
            "locked_labels_dir"
        ]
    )

    yp_train = np.load(
        label_root
        / "persona_labels_train.npy",
        mmap_mode="r",
    )

    yp_val = np.load(
        label_root
        / "persona_labels_val.npy",
        mmap_mode="r",
    )

    yc_train = np.load(
        label_root
        / "content_labels_train.npy",
        mmap_mode="r",
    )

    yc_val = np.load(
        label_root
        / "content_labels_val.npy",
        mmap_mode="r",
    )

    # --------------------------------------------------------------
    # Gate stage
    # --------------------------------------------------------------

    gate_manifest_path = (
        GATE_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
        / "run_manifest.json"
    )

    gate_manifest = json.loads(
        gate_manifest_path.read_text()
    )

    if gate_manifest["status"] != "PASS":
        raise RuntimeError(
            "Gate stage is not PASS."
        )

    if int(
        gate_manifest[
            "selected_epoch"
        ]
    ) != 4:
        raise RuntimeError(
            "Gate stage selected epoch != 4."
        )

    if (
        gate_manifest[
            "legacy_test_used"
        ]
        is not False
    ):
        raise RuntimeError(
            "Gate stage used legacy test."
        )

    gate_path = Path(
        gate_manifest[
            "checkpoint"
        ]
    )

    gate_sha = sha256(
        gate_path
    )

    if gate_sha != gate_manifest[
        "checkpoint_sha256"
    ]:
        raise RuntimeError(
            "Gate checkpoint SHA mismatch."
        )

    gate_ckpt = torch.load(
        gate_path,
        map_location="cpu",
        weights_only=False,
    )

    # --------------------------------------------------------------
    # Critic stage
    # --------------------------------------------------------------

    critic_manifest_path = (
        CRITIC_ROOT
        / args.control
        / args.condition
        / f"S{args.seed}"
        / "run_manifest.json"
    )

    critic_manifest = json.loads(
        critic_manifest_path.read_text()
    )

    if critic_manifest[
        "status"
    ] != "PASS":
        raise RuntimeError(
            "Critic stage is not PASS."
        )

    if int(
        critic_manifest[
            "selected_epoch"
        ]
    ) != 10:
        raise RuntimeError(
            "Critic stage selected epoch != 10."
        )

    if (
        critic_manifest[
            "legacy_test_used"
        ]
        is not False
    ):
        raise RuntimeError(
            "Critic stage used legacy test."
        )

    if (
        critic_manifest[
            "gate_checkpoint_sha256"
        ]
        != gate_sha
    ):
        raise RuntimeError(
            "Critic was not trained from "
            "this exact gate checkpoint."
        )

    critic_path = Path(
        critic_manifest[
            "selected_checkpoint"
        ]
    )

    critic_sha = sha256(
        critic_path
    )

    if (
        critic_sha
        !=
        critic_manifest[
            "selected_checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Critic checkpoint SHA mismatch."
        )

    critic_ckpt = torch.load(
        critic_path,
        map_location="cpu",
        weights_only=False,
    )

    # --------------------------------------------------------------
    # Scale
    # --------------------------------------------------------------

    input_scale = scalar_scale(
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
        input_scale,
        locked_scale,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Input scale mismatch."
        )

    # --------------------------------------------------------------
    # Instantiate in historical model order after run-level seeding.
    # --------------------------------------------------------------

    wp = nn.Linear(
        768,
        128,
        bias=False,
    )

    persona_classifier = (
        PersonaClassifier()
    )

    content_extractor = (
        ContentExtractor()
    )

    content_classifier = (
        ContentClassifier()
    )

    critic = (
        LinearPersonaCritic()
    )

    load_by_unique_shape(
        wp,
        gate_ckpt[
            "wp_state_dict"
        ],
        "Wp",
    )

    load_by_unique_shape(
        persona_classifier,
        gate_ckpt[
            "persona_classifier_state_dict"
        ],
        "PersonaClassifier",
    )

    load_by_unique_shape(
        content_extractor,
        gate_ckpt[
            "content_extractor_state_dict"
        ],
        "ContentExtractor",
    )

    load_by_unique_shape(
        content_classifier,
        gate_ckpt[
            "content_classifier_state_dict"
        ],
        "ContentClassifier",
    )

    load_by_unique_shape(
        critic,
        critic_ckpt[
            "model_state_dict"
        ],
        "Critic",
    )

    # Stage-1 components remain frozen.
    for p in wp.parameters():
        p.requires_grad = False

    for p in (
        persona_classifier.parameters()
    ):
        p.requires_grad = False

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    wp.to(device)
    persona_classifier.to(device)
    content_extractor.to(device)
    content_classifier.to(device)
    critic.to(device)

    wp.eval()
    persona_classifier.eval()

    # --------------------------------------------------------------
    # Control-specific gate initialization
    # --------------------------------------------------------------

    gate_parameter = None

    if args.control in (
        "RANDOM_WP",
        "SCALAR_ALPHA",
    ):

        source_gate = (
            gate_ckpt[
                "gate_logits"
            ]
        )

        if source_gate is None:
            raise RuntimeError(
                "Expected trainable gate logits."
            )

        gate_parameter = nn.Parameter(
            source_gate
            .detach()
            .to(
                device=device,
                dtype=torch.float32,
            )
            .clone()
        )

        if (
            args.control
            == "RANDOM_WP"
            and tuple(
                gate_parameter.shape
            ) != (128,)
        ):
            raise RuntimeError(
                "RANDOM_WP gate is not 128-D."
            )

        if (
            args.control
            == "SCALAR_ALPHA"
            and gate_parameter.numel()
            != 1
        ):
            raise RuntimeError(
                "SCALAR_ALPHA gate is not scalar."
            )

    elif args.control == "ALPHA1":

        if not np.isclose(
            float(
                gate_ckpt[
                    "alpha_fixed"
                ]
            ),
            1.0,
        ):
            raise RuntimeError(
                "ALPHA1 checkpoint does not "
                "contain fixed alpha=1."
            )

    # --------------------------------------------------------------
    # Persona prior — train only
    # --------------------------------------------------------------

    counts = np.bincount(
        np.asarray(
            yp_train,
            dtype=np.int64,
        ),
        minlength=NUM_PERSONA,
    ).astype(
        np.float64
    )

    counts += 1e-8

    persona_prior = torch.tensor(
        counts / counts.sum(),
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------------------
    # Datasets / loaders — exact E9-16 structure
    # --------------------------------------------------------------

    train_dataset = (
        FrozenRepresentationDataset(
            h_train_path,
            yp_train,
            yc_train,
            input_scale,
        )
    )

    val_dataset = (
        FrozenRepresentationDataset(
            h_val_path,
            yp_val,
            yc_val,
            input_scale,
        )
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # --------------------------------------------------------------
    # Trainability checks
    # --------------------------------------------------------------

    if any(
        p.requires_grad
        for p in wp.parameters()
    ):
        raise RuntimeError(
            "Wp unexpectedly trainable."
        )

    if any(
        p.requires_grad
        for p in persona_classifier.parameters()
    ):
        raise RuntimeError(
            "Persona teacher unexpectedly trainable."
        )

    content_params = [
        *list(
            content_extractor.parameters()
        ),
        *list(
            content_classifier.parameters()
        ),
    ]

    # Main optimizer differs ONLY where required by the intervention.
    if gate_parameter is not None:

        gate_params = [
            gate_parameter
        ]

        main_params = (
            gate_params
            + content_params
        )

        main_optimizer = (
            torch.optim.AdamW(
                [
                    {
                        "params":
                            gate_params,
                        "lr":
                            GATE_LR,
                    },
                    {
                        "params":
                            content_params,
                        "lr":
                            CONTENT_LR,
                    },
                ],
                weight_decay=
                    WEIGHT_DECAY,
            )
        )

    else:

        # ALPHA1: there is intentionally no trainable gate.
        gate_params = []

        main_params = (
            content_params
        )

        main_optimizer = (
            torch.optim.AdamW(
                [
                    {
                        "params":
                            content_params,
                        "lr":
                            CONTENT_LR,
                    }
                ],
                weight_decay=
                    WEIGHT_DECAY,
            )
        )

    critic_optimizer = (
        torch.optim.AdamW(
            critic.parameters(),
            lr=CRITIC_LR,
            weight_decay=
                WEIGHT_DECAY,
        )
    )

    # --------------------------------------------------------------
    # Output safety
    # --------------------------------------------------------------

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

    # --------------------------------------------------------------
    # Initial monitoring
    # --------------------------------------------------------------

    initial_val = evaluate(
        val_loader,
        wp,
        persona_classifier,
        content_extractor,
        content_classifier,
        args.control,
        gate_parameter,
        critic,
        persona_prior,
        device,
    )

    initial_alpha = (
        alpha_statistics(
            args.control,
            gate_parameter,
            device,
        )
    )

    print("=" * 120)
    print(
        "TCSS-14 CANONICAL FINAL STAGE V001"
    )
    print("=" * 120)
    print("Control      :", args.control)
    print("Condition    :", args.condition)
    print("Seed         :", args.seed)
    print("Device       :", device)
    print("Transform    : divide")
    print("Input scale  :", input_scale)
    print("Epochs       : 3 FIXED")
    print("Critic steps : 5")
    print("Gate LR      :", (
        GATE_LR
        if gate_parameter is not None
        else "N/A (fixed alpha=1)"
    ))
    print("Content LR   :", CONTENT_LR)
    print("Critic LR    :", CRITIC_LR)
    print("lambda_adv   :", LAMBDA_ADV)
    print("lambda_ref   :", LAMBDA_REF)
    print("lambda_norm  :", LAMBDA_ZC_NORM)
    print("Validation selection: FALSE")
    print("Legacy test used     : FALSE")
    print(
        "Initial | "
        f"C={100*initial_val['content_accuracy']:.4f}% | "
        f"Critic={100*initial_val['critic_accuracy']:.4f}% | "
        f"CE={initial_val['critic_ce']:.6f} | "
        f"RefKL={initial_val['reference_kl']:.6f} | "
        f"alpha={initial_alpha['mean']:.6f}"
    )
    print("=" * 120)

    history = []

    # ==============================================================
    # FIXED 3-EPOCH TRAINING
    # ==============================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        totals = {
            "n": 0,
            "content_ce": 0.0,
            "content_acc": 0,
            "ref_kl": 0.0,
            "ref_acc": 0,
            "critic_ce": 0.0,
            "critic_acc": 0,
            "main_loss": 0.0,
            "zc_norm": 0.0,
        }

        wp.eval()
        persona_classifier.eval()

        for h, yp, yc in train_loader:

            h = h.to(
                device,
                non_blocking=True,
            )

            yp = yp.to(
                device,
                non_blocking=True,
            )

            yc = yc.to(
                device,
                non_blocking=True,
            )

            # ======================================================
            # STEP A — adaptive critic
            # Historical E9 keeps content pathway in TRAIN mode.
            # Therefore dropout is active in every critic forward.
            # ======================================================

            content_extractor.train()
            content_classifier.train()

            critic.train()

            for p in critic.parameters():
                p.requires_grad = True

            critic_ce = None
            critic_logits = None

            for _ in range(
                CRITIC_STEPS
            ):

                critic_optimizer.zero_grad(
                    set_to_none=True
                )

                with torch.no_grad():

                    critic_out = (
                        forward_model(
                            h,
                            wp,
                            persona_classifier,
                            content_extractor,
                            content_classifier,
                            args.control,
                            gate_parameter,
                        )
                    )

                    z_detached = (
                        critic_out[
                            "z_c_normalized"
                        ].detach()
                    )

                critic_logits = critic(
                    z_detached
                )

                critic_ce = (
                    F.cross_entropy(
                        critic_logits,
                        yp,
                    )
                )

                if not torch.isfinite(
                    critic_ce
                ):
                    raise RuntimeError(
                        "Nonfinite critic CE."
                    )

                critic_ce.backward()

                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    GRAD_CLIP,
                )

                critic_optimizer.step()

            # ======================================================
            # STEP B — representation/main update
            # ======================================================

            content_extractor.train()
            content_classifier.train()

            critic.eval()

            for p in critic.parameters():
                p.requires_grad = False

            main_optimizer.zero_grad(
                set_to_none=True
            )

            out = forward_model(
                h,
                wp,
                persona_classifier,
                content_extractor,
                content_classifier,
                args.control,
                gate_parameter,
            )

            content_ce = (
                F.cross_entropy(
                    out[
                        "content_logits"
                    ],
                    yc,
                )
            )

            norm_loss = (
                zc_norm_loss(
                    out["z_c"],
                    ZC_NORM_TARGET,
                )
            )

            ref_loss = (
                reference_prior_kl(
                    out[
                        "ref_persona_logits"
                    ],
                    persona_prior,
                )
            )

            adv_logits = critic(
                out[
                    "z_c_normalized"
                ]
            )

            adv_ce = (
                F.cross_entropy(
                    adv_logits,
                    yp,
                )
            )

            main_loss = (
                content_ce
                + LAMBDA_ZC_NORM
                * norm_loss
                + LAMBDA_REF
                * ref_loss
                - LAMBDA_ADV
                * adv_ce
            )

            if not torch.isfinite(
                main_loss
            ):
                raise RuntimeError(
                    "Nonfinite main loss."
                )

            main_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                main_params,
                GRAD_CLIP,
            )

            main_optimizer.step()

            for p in critic.parameters():
                p.requires_grad = True

            # ======================================================
            # Logging — critic metrics from fifth critic step,
            # matching historical E9-16 behavior.
            # ======================================================

            n = int(
                yp.size(0)
            )

            totals["n"] += n

            totals["content_ce"] += (
                content_ce.item()
                * n
            )

            totals["content_acc"] += (
                (
                    out[
                        "content_logits"
                    ].argmax(1)
                    == yc
                )
                .sum()
                .item()
            )

            totals["ref_kl"] += (
                ref_loss.item()
                * n
            )

            totals["ref_acc"] += (
                (
                    out[
                        "ref_persona_logits"
                    ].argmax(1)
                    == yp
                )
                .sum()
                .item()
            )

            totals["critic_ce"] += (
                critic_ce.item()
                * n
            )

            totals["critic_acc"] += (
                (
                    critic_logits.argmax(1)
                    == yp
                )
                .sum()
                .item()
            )

            totals["main_loss"] += (
                main_loss.item()
                * n
            )

            totals["zc_norm"] += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        # Validation is MONITORING ONLY.
        val = evaluate(
            val_loader,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            args.control,
            gate_parameter,
            critic,
            persona_prior,
            device,
        )

        n_total = totals["n"]

        astats = alpha_statistics(
            args.control,
            gate_parameter,
            device,
        )

        row = {
            "epoch":
                epoch,

            "condition":
                args.condition,

            "seed":
                args.seed,

            "control":
                args.control,

            "train_content_accuracy":
                totals[
                    "content_acc"
                ] / n_total,

            "train_content_ce":
                totals[
                    "content_ce"
                ] / n_total,

            "train_reference_accuracy":
                totals[
                    "ref_acc"
                ] / n_total,

            "train_reference_kl":
                totals[
                    "ref_kl"
                ] / n_total,

            "train_critic_accuracy":
                totals[
                    "critic_acc"
                ] / n_total,

            "train_critic_ce":
                totals[
                    "critic_ce"
                ] / n_total,

            "train_main_loss":
                totals[
                    "main_loss"
                ] / n_total,

            "train_zc_norm":
                totals[
                    "zc_norm"
                ] / n_total,

            "val_content_accuracy":
                val[
                    "content_accuracy"
                ],

            "val_content_ce":
                val[
                    "content_ce"
                ],

            "val_reference_accuracy":
                val[
                    "reference_accuracy"
                ],

            "val_reference_kl":
                val[
                    "reference_kl"
                ],

            "val_critic_accuracy":
                val[
                    "critic_accuracy"
                ],

            "val_critic_ce":
                val[
                    "critic_ce"
                ],

            "val_main_loss":
                val[
                    "main_loss"
                ],

            "val_zc_norm":
                val[
                    "zc_norm_mean"
                ],

            "alpha_mean":
                astats["mean"],

            "alpha_std":
                astats["std"],

            "alpha_min":
                astats["min"],

            "alpha_max":
                astats["max"],
        }

        history.append(row)

        history_path = (
            run_dir
            / "training_history_adaptive_adv.csv"
        )

        with history_path.open(
            "w",
            newline="",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=list(
                    history[0].keys()
                ),
            )

            writer.writeheader()
            writer.writerows(
                history
            )

        checkpoint_payload = {
            "experiment":
                "TCSS_14_CANONICAL_CONTROLS",

            "version":
                "V001",

            "stage":
                "adaptive_adversarial_refinement",

            "control":
                args.control,

            "condition":
                args.condition,

            "seed":
                args.seed,

            "epoch":
                epoch,

            "input_transform":
                "divide",

            "input_scale":
                input_scale,

            "wp_state_dict":
                wp.state_dict(),

            "persona_classifier_state_dict":
                persona_classifier.state_dict(),

            "content_extractor_state_dict":
                content_extractor.state_dict(),

            "content_classifier_state_dict":
                content_classifier.state_dict(),

            "critic_state_dict":
                critic.state_dict(),

            "gate_type":
                (
                    "fixed_one"
                    if args.control == "ALPHA1"
                    else (
                        "scalar"
                        if args.control
                        == "SCALAR_ALPHA"
                        else "vector128"
                    )
                ),

            "gate_logits":
                (
                    None
                    if gate_parameter is None
                    else
                    gate_parameter
                    .detach()
                    .cpu()
                    .clone()
                ),

            "alpha_fixed":
                (
                    1.0
                    if args.control
                    == "ALPHA1"
                    else None
                ),

            "epoch_metrics":
                row,

            "gate_checkpoint":
                str(
                    gate_path
                ),

            "gate_checkpoint_sha256":
                gate_sha,

            "critic_warmstart_checkpoint":
                str(
                    critic_path
                ),

            "critic_warmstart_checkpoint_sha256":
                critic_sha,

            "config": {
                "epochs":
                    EPOCHS,

                "batch_size":
                    BATCH_SIZE,

                "critic_steps":
                    CRITIC_STEPS,

                "gate_lr":
                    (
                        GATE_LR
                        if gate_parameter
                        is not None
                        else None
                    ),

                "content_lr":
                    CONTENT_LR,

                "critic_lr":
                    CRITIC_LR,

                "weight_decay":
                    WEIGHT_DECAY,

                "grad_clip":
                    GRAD_CLIP,

                "lambda_adv":
                    LAMBDA_ADV,

                "lambda_ref":
                    LAMBDA_REF,

                "lambda_zc_norm":
                    LAMBDA_ZC_NORM,

                "zc_norm_target":
                    ZC_NORM_TARGET,
            },

            "validation_used_for_selection":
                False,

            "legacy_test_used":
                False,

            "post_test_retuning":
                False,
        }

        epoch_path = (
            ckpt_dir
            / (
                f"epoch_{epoch:02d}"
                "_adaptive_adv.pt"
            )
        )

        torch.save(
            checkpoint_payload,
            epoch_path,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"C={100*row['val_content_accuracy']:.4f}% | "
            f"Critic={100*row['val_critic_accuracy']:.4f}% | "
            f"CriticCE={row['val_critic_ce']:.6f} | "
            f"RefKL={row['val_reference_kl']:.6f} | "
            f"zNorm={row['val_zc_norm']:.4f} | "
            f"alpha={row['alpha_mean']:.6f}",
            flush=True,
        )

    # --------------------------------------------------------------
    # FIXED EPOCH 3 SELECTION
    # --------------------------------------------------------------

    source_path = (
        ckpt_dir
        / "epoch_03_adaptive_adv.pt"
    )

    selected_path = (
        ckpt_dir
        / "selected_adaptive_epoch03.pt"
    )

    if not source_path.exists():
        raise FileNotFoundError(
            source_path
        )

    if selected_path.exists():
        selected_path.unlink()

    shutil.copyfile(
        source_path,
        selected_path,
    )

    selected_sha = sha256(
        selected_path
    )

    history_path = (
        run_dir
        / "training_history_adaptive_adv.csv"
    )

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "FINAL_STAGE",

        "version":
            "V001",

        "control":
            args.control,

        "condition":
            args.condition,

        "seed":
            args.seed,

        "selected_epoch":
            3,

        "selection_rule":
            "FIXED_EPOCH_3_NO_VALIDATION_SELECTION",

        "validation_used_for_selection":
            False,

        "checkpoint":
            str(
                selected_path
            ),

        "checkpoint_sha256":
            selected_sha,

        "history":
            str(
                history_path
            ),

        "history_sha256":
            sha256(
                history_path
            ),

        "gate_checkpoint":
            str(
                gate_path
            ),

        "gate_checkpoint_sha256":
            gate_sha,

        "critic_warmstart_checkpoint":
            str(
                critic_path
            ),

        "critic_warmstart_checkpoint_sha256":
            critic_sha,

        "input_transform":
            "divide",

        "input_scale":
            input_scale,

        "final_val_content_accuracy":
            history[-1][
                "val_content_accuracy"
            ],

        "final_val_critic_accuracy":
            history[-1][
                "val_critic_accuracy"
            ],

        "final_val_critic_ce":
            history[-1][
                "val_critic_ce"
            ],

        "final_alpha_mean":
            history[-1][
                "alpha_mean"
            ],

        "legacy_test_used":
            False,

        "post_test_retuning":
            False,
    }

    (
        run_dir
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
        + "\n"
    )

    (
        run_dir
        / "DONE.json"
    ).write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "control":
                    args.control,

                "condition":
                    args.condition,

                "seed":
                    args.seed,

                "selected_epoch":
                    3,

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
        args.control,
        "|",
        args.condition,
        "|",
        f"S{args.seed}",
    )

    print(
        "Selected:",
        selected_path,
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
