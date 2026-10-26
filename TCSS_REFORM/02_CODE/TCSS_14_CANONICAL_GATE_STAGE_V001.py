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

HIST_GATE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_11_GATE_ONLY_V002"
)

RANDOM_TEACHER_RESULT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "RANDOM_WP_TEACHER"
)

RESULT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "GATE_STAGE"
)

CKPT_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "08_CHECKPOINTS"
    / "TCSS_14_CANONICAL_CONTROLS"
    / "GATE_STAGE"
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


# ================================================================
# Utilities
# ================================================================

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


def scalar_scale(x):

    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()

    arr = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    if arr.size != 1:
        raise RuntimeError(
            f"Expected scalar input_scale, got {arr.shape}"
        )

    value = float(arr[0])

    if not np.isfinite(value):
        raise RuntimeError(
            "Nonfinite input_scale."
        )

    if value == 0.0:
        raise RuntimeError(
            "Zero input_scale."
        )

    return value


def write_csv(path, rows):

    if not rows:
        raise RuntimeError(
            "No history rows."
        )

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


# ================================================================
# Modules — exact historical architectures
# ================================================================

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


class ContentExtractor(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.1),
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


def load_by_unique_shape(
    module,
    source_state,
    name,
):

    target = module.state_dict()

    source_items = [
        (k, v)
        for k, v in source_state.items()
        if torch.is_tensor(v)
    ]

    used = set()
    mapped = {}

    for target_key, target_value in target.items():

        matches = []

        for i, (
            source_key,
            source_value,
        ) in enumerate(source_items):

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
                f"{name}: target "
                f"{target_key} shape "
                f"{tuple(target_value.shape)} "
                f"has {len(matches)} matches."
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


# ================================================================
# Losses
# ================================================================

def zc_norm_loss(
    z_c,
    target=1.0,
):

    norms = torch.norm(
        z_c,
        p=2,
        dim=1,
    )

    return torch.mean(
        (
            norms
            - target
        ) ** 2
    )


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


# ================================================================
# Gate helper
# ================================================================

def get_alpha(
    control,
    gate_parameter,
    device,
):

    if control == "ALPHA1":

        return torch.ones(
            1,
            device=device,
            dtype=torch.float32,
        )

    return torch.sigmoid(
        gate_parameter
    )


def alpha_stats(alpha):

    flat = alpha.detach().reshape(-1)

    return {
        "alpha_mean":
            float(
                flat.mean().item()
            ),

        "alpha_std":
            float(
                flat.std(
                    unbiased=False
                ).item()
            ),

        "alpha_min":
            float(
                flat.min().item()
            ),

        "alpha_max":
            float(
                flat.max().item()
            ),
    }


# ================================================================
# Forward
# ================================================================

def forward_gate(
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
            1.0
            - alpha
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

        "residual_zp":
            residual_zp,

        "ref_persona_logits":
            ref_persona_logits,

        "z_c":
            z_c,

        "z_c_normalized":
            z_c_normalized,

        "content_logits":
            content_logits,
    }


# ================================================================
# Evaluation
# ================================================================

@torch.no_grad()
def evaluate(
    H,
    persona_labels,
    content_labels,
    scale,
    wp,
    persona_classifier,
    content_extractor,
    content_classifier,
    control,
    gate_parameter,
    persona_prior,
    lambda_ref,
    lambda_norm,
    norm_target,
    device,
):

    wp.eval()
    persona_classifier.eval()
    content_extractor.eval()
    content_classifier.eval()

    total = 0

    content_correct = 0
    reference_correct = 0

    content_ce_sum = 0.0
    ref_kl_sum = 0.0
    norm_loss_sum = 0.0
    total_loss_sum = 0.0
    norm_sum = 0.0

    for start in range(
        0,
        len(content_labels),
        2048,
    ):

        end = min(
            start + 2048,
            len(content_labels),
        )

        h_np = np.array(
            H[start:end],
            dtype=np.float32,
            copy=True,
        )

        p_np = np.array(
            persona_labels[start:end],
            dtype=np.int64,
            copy=True,
        )

        c_np = np.array(
            content_labels[start:end],
            dtype=np.int64,
            copy=True,
        )

        h = (
            torch.from_numpy(
                h_np
            ).to(device)
            / scale
        )

        p_target = (
            torch.from_numpy(
                p_np
            ).to(device)
        )

        c_target = (
            torch.from_numpy(
                c_np
            ).to(device)
        )

        out = forward_gate(
            h,
            wp,
            persona_classifier,
            content_extractor,
            content_classifier,
            control,
            gate_parameter,
        )

        content_ce = (
            F.cross_entropy(
                out[
                    "content_logits"
                ],
                c_target,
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

        norm_loss = (
            zc_norm_loss(
                out["z_c"],
                norm_target,
            )
        )

        loss = (
            content_ce
            +
            lambda_ref
            * ref_loss
            +
            lambda_norm
            * norm_loss
        )

        n = int(
            c_target.numel()
        )

        total += n

        content_correct += int(
            (
                out[
                    "content_logits"
                ].argmax(1)
                == c_target
            ).sum().item()
        )

        reference_correct += int(
            (
                out[
                    "ref_persona_logits"
                ].argmax(1)
                == p_target
            ).sum().item()
        )

        content_ce_sum += (
            float(
                content_ce.item()
            )
            * n
        )

        ref_kl_sum += (
            float(
                ref_loss.item()
            )
            * n
        )

        norm_loss_sum += (
            float(
                norm_loss.item()
            )
            * n
        )

        total_loss_sum += (
            float(
                loss.item()
            )
            * n
        )

        norm_sum += (
            torch.norm(
                out["z_c"],
                p=2,
                dim=1,
            )
            .sum()
            .item()
        )

    result = {
        "content_ce":
            content_ce_sum / total,

        "content_accuracy":
            content_correct / total,

        "reference_kl":
            ref_kl_sum / total,

        "reference_accuracy":
            reference_correct / total,

        "norm_loss":
            norm_loss_sum / total,

        "total_loss":
            total_loss_sum / total,

        "zc_norm_mean":
            norm_sum / total,
    }

    result.update(
        alpha_stats(
            get_alpha(
                control,
                gate_parameter,
                device,
            )
        )
    )

    return result


# ================================================================
# Main
# ================================================================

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

    train_path = Path(
        rep["train_path"]
    )

    val_path = Path(
        rep["val_path"]
    )

    if (
        sha256(train_path)
        != rep["train"]["sha256"]
    ):
        raise RuntimeError(
            "Train representation SHA mismatch."
        )

    if (
        sha256(val_path)
        != rep["val"]["sha256"]
    ):
        raise RuntimeError(
            "Val representation SHA mismatch."
        )

    H_train = np.load(
        train_path,
        mmap_mode="r",
    )

    H_val = np.load(
        val_path,
        mmap_mode="r",
    )

    if H_train.shape != (
        117676,
        768,
    ):
        raise RuntimeError(
            f"Bad H_train shape: "
            f"{H_train.shape}"
        )

    if H_val.shape != (
        14667,
        768,
    ):
        raise RuntimeError(
            f"Bad H_val shape: "
            f"{H_val.shape}"
        )

    # ------------------------------------------------------------
    # Locked E9 labels
    # ------------------------------------------------------------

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

    content_train = np.load(
        label_root
        / "content_labels_train.npy",
        mmap_mode="r",
    )

    content_val = np.load(
        label_root
        / "content_labels_val.npy",
        mmap_mode="r",
    )

    if not (
        len(persona_train)
        ==
        len(content_train)
        ==
        len(H_train)
        ==
        117676
    ):
        raise RuntimeError(
            "Train length mismatch."
        )

    if not (
        len(persona_val)
        ==
        len(content_val)
        ==
        len(H_val)
        ==
        14667
    ):
        raise RuntimeError(
            "Val length mismatch."
        )

    # ------------------------------------------------------------
    # Historical V002 gate is provenance anchor.
    # It gives exact Stage1/content dependencies.
    # ------------------------------------------------------------

    historical_gate_path = (
        HIST_GATE_ROOT
        / args.condition
        / f"S{args.seed}"
        / "selected_gate_epoch04.pt"
    )

    if not historical_gate_path.exists():
        raise FileNotFoundError(
            historical_gate_path
        )

    historical_gate = torch.load(
        historical_gate_path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        historical_gate.get("version")
        != "V002"
    ):
        raise RuntimeError(
            "Historical gate is not V002."
        )

    if int(
        historical_gate["epoch"]
    ) != 4:
        raise RuntimeError(
            "Historical gate is not epoch 4."
        )

    if (
        historical_gate[
            "condition"
        ]
        != args.condition
    ):
        raise RuntimeError(
            "Historical gate condition mismatch."
        )

    if int(
        historical_gate["seed"]
    ) != args.seed:
        raise RuntimeError(
            "Historical gate seed mismatch."
        )

    stage1_path = Path(
        historical_gate[
            "stage1_checkpoint"
        ]
    )

    content_path = Path(
        historical_gate[
            "content_checkpoint"
        ]
    )

    if (
        sha256(stage1_path)
        !=
        historical_gate[
            "stage1_checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Stage1 SHA mismatch."
        )

    if (
        sha256(content_path)
        !=
        historical_gate[
            "content_checkpoint_sha256"
        ]
    ):
        raise RuntimeError(
            "Content SHA mismatch."
        )

    stage1_ckpt = torch.load(
        stage1_path,
        map_location="cpu",
        weights_only=False,
    )

    content_ckpt = torch.load(
        content_path,
        map_location="cpu",
        weights_only=False,
    )

    scale_rep = float(
        rep[
            "frozen_train_rms"
        ]
    )

    scale_stage1 = scalar_scale(
        stage1_ckpt[
            "input_scale"
        ]
    )

    scale_content = scalar_scale(
        content_ckpt[
            "input_scale"
        ]
    )

    if not np.isclose(
        scale_rep,
        scale_stage1,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Representation/Stage1 scale mismatch."
        )

    if not np.isclose(
        scale_rep,
        scale_content,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise RuntimeError(
            "Representation/content scale mismatch."
        )

    scale = scale_rep

    # ------------------------------------------------------------
    # Protocol values from canonical historical checkpoint.
    # ------------------------------------------------------------

    hist_cfg = historical_gate[
        "config"
    ]

    EPOCHS = int(
        hist_cfg["epochs"]
    )

    SELECTED_EPOCH = int(
        hist_cfg["selected_epoch"]
    )

    BATCH_SIZE = int(
        hist_cfg["batch_size"]
    )

    GATE_INIT = float(
        hist_cfg["gate_init"]
    )

    GATE_LR = float(
        hist_cfg[
            "gate_learning_rate"
        ]
    )

    LAMBDA_REF = float(
        hist_cfg[
            "lambda_ref"
        ]
    )

    LAMBDA_NORM = float(
        hist_cfg[
            "lambda_zc_norm"
        ]
    )

    NORM_TARGET = float(
        hist_cfg[
            "zc_norm_target"
        ]
    )

    if EPOCHS != 4:
        raise RuntimeError(
            f"Gate epochs != 4: {EPOCHS}"
        )

    if SELECTED_EPOCH != 4:
        raise RuntimeError(
            "Gate selected epoch != 4."
        )

    if BATCH_SIZE != 64:
        raise RuntimeError(
            f"Gate batch != 64: {BATCH_SIZE}"
        )

    if not np.isclose(
        GATE_INIT,
        -4.0,
    ):
        raise RuntimeError(
            f"Gate init != -4: {GATE_INIT}"
        )

    if not np.isclose(
        GATE_LR,
        0.001,
    ):
        raise RuntimeError(
            "Gate LR mismatch."
        )

    if not np.isclose(
        LAMBDA_REF,
        0.2,
    ):
        raise RuntimeError(
            "lambda_ref mismatch."
        )

    if not np.isclose(
        LAMBDA_NORM,
        0.1,
    ):
        raise RuntimeError(
            "lambda_norm mismatch."
        )

    if not np.isclose(
        NORM_TARGET,
        1.0,
    ):
        raise RuntimeError(
            "norm target mismatch."
        )

    # ------------------------------------------------------------
    # Build model.
    # ------------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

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

    # Canonical content pathway for all controls.
    load_by_unique_shape(
        content_extractor,
        content_ckpt[
            "content_extractor_state_dict"
        ],
        "ContentExtractor",
    )

    load_by_unique_shape(
        content_classifier,
        content_ckpt[
            "content_classifier_state_dict"
        ],
        "ContentClassifier",
    )

    random_teacher_path = None
    random_teacher_sha = None

    if args.control == "RANDOM_WP":

        random_manifest_path = (
            RANDOM_TEACHER_RESULT
            / args.condition
            / f"S{args.seed}"
            / "run_manifest.json"
        )

        if not random_manifest_path.exists():
            raise FileNotFoundError(
                random_manifest_path
            )

        random_manifest = json.loads(
            random_manifest_path.read_text()
        )

        if (
            random_manifest["status"]
            != "PASS"
        ):
            raise RuntimeError(
                "Random teacher not PASS."
            )

        if (
            random_manifest[
                "legacy_test_used"
            ]
            is not False
        ):
            raise RuntimeError(
                "Random teacher legacy flag TRUE."
            )

        random_teacher_path = Path(
            random_manifest[
                "checkpoint"
            ]
        )

        random_teacher_sha = (
            random_manifest[
                "checkpoint_sha256"
            ]
        )

        if (
            sha256(random_teacher_path)
            != random_teacher_sha
        ):
            raise RuntimeError(
                "Random teacher SHA mismatch."
            )

        teacher_ckpt = torch.load(
            random_teacher_path,
            map_location="cpu",
            weights_only=False,
        )

        teacher_scale = scalar_scale(
            teacher_ckpt[
                "input_scale"
            ]
        )

        if not np.isclose(
            teacher_scale,
            scale,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise RuntimeError(
                "Random teacher scale mismatch."
            )

        load_by_unique_shape(
            wp,
            teacher_ckpt[
                "random_wp_state_dict"
            ],
            "RandomWp",
        )

        load_by_unique_shape(
            persona_classifier,
            teacher_ckpt[
                "persona_classifier_state_dict"
            ],
            "RandomPersonaClassifier",
        )

    else:

        load_by_unique_shape(
            wp,
            stage1_ckpt[
                "wp_state_dict"
            ],
            "CanonicalWp",
        )

        load_by_unique_shape(
            persona_classifier,
            stage1_ckpt[
                "persona_classifier_state_dict"
            ],
            "CanonicalPersonaClassifier",
        )

    wp.to(device)
    persona_classifier.to(device)
    content_extractor.to(device)
    content_classifier.to(device)

    # All historical gate-stage modules are frozen.
    for module in (
        wp,
        persona_classifier,
        content_extractor,
        content_classifier,
    ):

        for parameter in module.parameters():
            parameter.requires_grad = False

        module.eval()

    # ------------------------------------------------------------
    # Gate definition
    # ------------------------------------------------------------

    if args.control == "RANDOM_WP":

        gate_parameter = nn.Parameter(
            torch.full(
                (128,),
                GATE_INIT,
                dtype=torch.float32,
                device=device,
            )
        )

    elif args.control == "SCALAR_ALPHA":

        gate_parameter = nn.Parameter(
            torch.tensor(
                GATE_INIT,
                dtype=torch.float32,
                device=device,
            )
        )

    elif args.control == "ALPHA1":

        gate_parameter = None

    else:
        raise RuntimeError(
            args.control
        )

    # ------------------------------------------------------------
    # Persona prior — exact E9 rule
    # ------------------------------------------------------------

    counts = np.bincount(
        np.asarray(
            persona_train,
            dtype=np.int64,
        ),
        minlength=200,
    ).astype(
        np.float64
    )

    counts += 1e-8

    prior_np = (
        counts
        / counts.sum()
    )

    persona_prior = torch.tensor(
        prior_np,
        dtype=torch.float32,
        device=device,
    )

    # ------------------------------------------------------------
    # Optimizer — exact historical gate optimizer.
    # ALPHA1 has no gate parameter and therefore no optimizer.
    # ------------------------------------------------------------

    optimizer = None

    if gate_parameter is not None:

        optimizer = torch.optim.Adam(
            [gate_parameter],
            lr=GATE_LR,
        )

    # Historical source calls seed_everything here.
    seed_everything(
        args.seed
    )

    rng = np.random.default_rng(
        args.seed
    )

    # ------------------------------------------------------------
    # Output
    # ------------------------------------------------------------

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
        "TCSS-14 CANONICAL GATE CONTROL V001"
    )
    print("=" * 120)

    print("Control   :", args.control)
    print("Condition :", args.condition)
    print("Seed      :", args.seed)
    print("Scale     :", scale)
    print("Epochs    :", EPOCHS)
    print("Selection : FIXED EPOCH 4")
    print("Batch     :", BATCH_SIZE)

    if gate_parameter is None:
        print("Gate      : FIXED alpha=1")
        print("Optimizer : NONE")
    else:
        print(
            "Gate init :",
            GATE_INIT,
        )
        print(
            "Optimizer : Adam"
        )
        print(
            "Gate LR   :",
            GATE_LR,
        )

    print("lambda_ref :", LAMBDA_REF)
    print("lambda_norm:", LAMBDA_NORM)
    print("Legacy test: FALSE")
    print("=" * 120)

    history = []

    # ------------------------------------------------------------
    # Training — exact E9 gate data order.
    # ------------------------------------------------------------

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        wp.eval()
        persona_classifier.eval()
        content_extractor.eval()
        content_classifier.eval()

        if content_extractor.training:
            raise RuntimeError(
                "Content extractor entered train mode."
            )

        if content_classifier.training:
            raise RuntimeError(
                "Content classifier entered train mode."
            )

        permutation = rng.permutation(
            len(content_train)
        )

        permutation_sha = hashlib.sha256(
            np.ascontiguousarray(
                permutation.astype(
                    np.int64
                )
            ).tobytes()
        ).hexdigest()

        total = 0
        content_correct = 0
        reference_correct = 0

        content_ce_sum = 0.0
        ref_kl_sum = 0.0
        norm_loss_sum = 0.0
        total_loss_sum = 0.0
        norm_sum = 0.0

        for start in range(
            0,
            len(permutation),
            BATCH_SIZE,
        ):

            idx = permutation[
                start:
                start
                + BATCH_SIZE
            ]

            h_np = np.array(
                H_train[idx],
                dtype=np.float32,
                copy=True,
            )

            p_np = np.array(
                persona_train[idx],
                dtype=np.int64,
                copy=True,
            )

            c_np = np.array(
                content_train[idx],
                dtype=np.int64,
                copy=True,
            )

            h = (
                torch.from_numpy(
                    h_np
                ).to(device)
                / scale
            )

            p_target = (
                torch.from_numpy(
                    p_np
                ).to(device)
            )

            c_target = (
                torch.from_numpy(
                    c_np
                ).to(device)
            )

            if gate_parameter is None:

                with torch.no_grad():

                    out = forward_gate(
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
                            c_target,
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

                    norm_loss = (
                        zc_norm_loss(
                            out["z_c"],
                            NORM_TARGET,
                        )
                    )

                    loss = (
                        content_ce
                        +
                        LAMBDA_REF
                        * ref_loss
                        +
                        LAMBDA_NORM
                        * norm_loss
                    )

            else:

                optimizer.zero_grad(
                    set_to_none=True
                )

                out = forward_gate(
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
                        c_target,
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

                norm_loss = (
                    zc_norm_loss(
                        out["z_c"],
                        NORM_TARGET,
                    )
                )

                loss = (
                    content_ce
                    +
                    LAMBDA_REF
                    * ref_loss
                    +
                    LAMBDA_NORM
                    * norm_loss
                )

                if not torch.isfinite(
                    loss
                ):
                    raise RuntimeError(
                        f"Nonfinite gate loss "
                        f"at epoch {epoch}."
                    )

                loss.backward()

                if gate_parameter.grad is None:
                    raise RuntimeError(
                        "Gate gradient missing."
                    )

                if not torch.isfinite(
                    gate_parameter.grad
                ).all():
                    raise RuntimeError(
                        "Nonfinite gate gradient."
                    )

                optimizer.step()

            n = int(
                c_target.numel()
            )

            total += n

            content_correct += int(
                (
                    out[
                        "content_logits"
                    ].argmax(1)
                    == c_target
                ).sum().item()
            )

            reference_correct += int(
                (
                    out[
                        "ref_persona_logits"
                    ].argmax(1)
                    == p_target
                ).sum().item()
            )

            content_ce_sum += (
                float(
                    content_ce.item()
                )
                * n
            )

            ref_kl_sum += (
                float(
                    ref_loss.item()
                )
                * n
            )

            norm_loss_sum += (
                float(
                    norm_loss.item()
                )
                * n
            )

            total_loss_sum += (
                float(
                    loss.item()
                )
                * n
            )

            norm_sum += (
                torch.norm(
                    out["z_c"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        validation = evaluate(
            H=H_val,
            persona_labels=persona_val,
            content_labels=content_val,
            scale=scale,
            wp=wp,
            persona_classifier=
                persona_classifier,
            content_extractor=
                content_extractor,
            content_classifier=
                content_classifier,
            control=args.control,
            gate_parameter=
                gate_parameter,
            persona_prior=
                persona_prior,
            lambda_ref=
                LAMBDA_REF,
            lambda_norm=
                LAMBDA_NORM,
            norm_target=
                NORM_TARGET,
            device=device,
        )

        astats = alpha_stats(
            get_alpha(
                args.control,
                gate_parameter,
                device,
            )
        )

        row = {
            "epoch":
                epoch,

            "train_content_ce":
                content_ce_sum
                / total,

            "train_content_accuracy":
                content_correct
                / total,

            "train_reference_kl":
                ref_kl_sum
                / total,

            "train_reference_accuracy":
                reference_correct
                / total,

            "train_norm_loss":
                norm_loss_sum
                / total,

            "train_total_loss":
                total_loss_sum
                / total,

            "train_zc_norm_mean":
                norm_sum
                / total,

            "val_content_ce":
                validation[
                    "content_ce"
                ],

            "val_content_accuracy":
                validation[
                    "content_accuracy"
                ],

            "val_reference_kl":
                validation[
                    "reference_kl"
                ],

            "val_reference_accuracy":
                validation[
                    "reference_accuracy"
                ],

            "val_norm_loss":
                validation[
                    "norm_loss"
                ],

            "val_total_loss":
                validation[
                    "total_loss"
                ],

            "val_zc_norm_mean":
                validation[
                    "zc_norm_mean"
                ],

            "alpha_mean":
                astats[
                    "alpha_mean"
                ],

            "alpha_std":
                astats[
                    "alpha_std"
                ],

            "alpha_min":
                astats[
                    "alpha_min"
                ],

            "alpha_max":
                astats[
                    "alpha_max"
                ],

            "train_permutation_sha256":
                permutation_sha,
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
                "canonical_gate_control",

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
                scale,

            "wp_state_dict":
                wp.state_dict(),

            "persona_classifier_state_dict":
                persona_classifier.state_dict(),

            "content_extractor_state_dict":
                content_extractor.state_dict(),

            "content_classifier_state_dict":
                content_classifier.state_dict(),

            "gate_type":
                (
                    "fixed_one"
                    if args.control
                    == "ALPHA1"
                    else
                    (
                        "scalar"
                        if args.control
                        == "SCALAR_ALPHA"
                        else
                        "vector128"
                    )
                ),

            "gate_logits":
                (
                    None
                    if gate_parameter
                    is None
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

            "historical_gate_checkpoint":
                str(
                    historical_gate_path
                ),

            "historical_gate_checkpoint_sha256":
                sha256(
                    historical_gate_path
                ),

            "stage1_checkpoint":
                str(
                    stage1_path
                ),

            "stage1_checkpoint_sha256":
                sha256(
                    stage1_path
                ),

            "content_checkpoint":
                str(
                    content_path
                ),

            "content_checkpoint_sha256":
                sha256(
                    content_path
                ),

            "random_wp_teacher_checkpoint":
                (
                    None
                    if random_teacher_path
                    is None
                    else str(
                        random_teacher_path
                    )
                ),

            "random_wp_teacher_checkpoint_sha256":
                random_teacher_sha,

            "config": {
                "epochs":
                    EPOCHS,

                "selected_epoch":
                    SELECTED_EPOCH,

                "batch_size":
                    BATCH_SIZE,

                "gate_init":
                    GATE_INIT,

                "gate_learning_rate":
                    GATE_LR,

                "lambda_ref":
                    LAMBDA_REF,

                "lambda_zc_norm":
                    LAMBDA_NORM,

                "zc_norm_target":
                    NORM_TARGET,

                "optimizer":
                    (
                        "NONE"
                        if args.control
                        == "ALPHA1"
                        else "Adam"
                    ),

                "content_trainable":
                    False,

                "wp_trainable":
                    False,

                "persona_teacher_trainable":
                    False,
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
                "_gate_control.pt"
            )
        )

        torch.save(
            checkpoint,
            epoch_path,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"ValC="
            f"{100*row['val_content_accuracy']:.4f}% | "
            f"RefKL="
            f"{row['val_reference_kl']:.6f} | "
            f"zNorm="
            f"{row['val_zc_norm_mean']:.4f} | "
            f"alpha="
            f"{row['alpha_mean']:.6f}"
        )

    # ------------------------------------------------------------
    # Fixed epoch-4 selection
    # ------------------------------------------------------------

    source_path = (
        ckpt_dir
        / "epoch_04_gate_control.pt"
    )

    selected_path = (
        ckpt_dir
        / "selected_gate_epoch04.pt"
    )

    if not source_path.exists():
        raise FileNotFoundError(
            source_path
        )

    if selected_path.exists():
        selected_path.unlink()

    selected_path.write_bytes(
        source_path.read_bytes()
    )

    history_path = (
        run_dir
        / "history.csv"
    )

    write_csv(
        history_path,
        history,
    )

    manifest = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_CONTROLS",

        "stage":
            "GATE_STAGE",

        "version":
            "V001",

        "control":
            args.control,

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
                selected_path
            ),

        "checkpoint_sha256":
            sha256(
                selected_path
            ),

        "history":
            str(
                history_path
            ),

        "history_sha256":
            sha256(
                history_path
            ),

        "input_transform":
            "divide",

        "input_scale":
            scale,

        "final_val_content_accuracy":
            history[-1][
                "val_content_accuracy"
            ],

        "final_val_reference_kl":
            history[-1][
                "val_reference_kl"
            ],

        "final_alpha_mean":
            history[-1][
                "alpha_mean"
            ],

        "legacy_test_used":
            False,

        "validation_used_for_selection":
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
        "Selected checkpoint:",
        selected_path,
    )

    print(
        "SHA256:",
        sha256(
            selected_path
        ),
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
