from pathlib import Path
import argparse
import json
import math
import random
import re
import hashlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Paths / constants
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = ROOT / "tai_experiments" / "E9_architecture_family_generalization"

OUT_ROOT = (
    ROOT / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CONTROLS"
)

CKPT_ROOT = (
    ROOT / "TCSS_REFORM"
    / "08_CHECKPOINTS"
    / "TCSS_14_CONTROLS"
)

ARCHES = {
    "DistilBERT": "DISTILBERT_ENCODER_ONLY",
    "GPT2": "GPT2_DECODER_ONLY",
    "BART": "BART_ENCODER_SIDE",
}

CONTROLS = [
    "RANDOM_BOTTLENECK",
    "RANDOM_WP",
    "SCALAR_ALPHA",
    "ALPHA1",
    "FULL_REPLICA",
]

DP = 128
DC = 128
D = 768
HIDDEN = 256
KP = 200
KC = 50

BATCH_SIZE = 64

GATE_EPOCHS = 4
CRITIC_EPOCHS = 10
FINAL_EPOCHS = 3

LR_CONTENT = 1e-4
LR_GATE = 1e-3
LR_CRITIC = 3e-3

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

LAMBDA_CONTENT = 1.0
LAMBDA_NORM = 0.1
LAMBDA_REF = 0.2
LAMBDA_ADV = 0.4

CRITIC_STEPS = 5

EPS = 1e-12


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            x = f.read(1024 * 1024)
            if not x:
                break
            h.update(x)

    return h.hexdigest()


# ============================================================
# Model definitions
# ============================================================

class ContentExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(D, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, DC)

    def forward_pre(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

    def forward(self, x):
        pre = self.forward_pre(x)
        z = F.normalize(pre, p=2, dim=1)
        return pre, z


class ContentClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(DC, KC)

    def forward(self, z):
        return self.fc(z)


class PersonaClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(DP, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, KP)

    def forward(self, z):
        return self.fc2(
            F.relu(
                self.fc1(z)
            )
        )


class PersonaCritic(nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(DC, KP)

    def forward(self, z):
        return self.fc(z)


# ============================================================
# State-dict tensor discovery
# ============================================================

def recursive_tensors(obj, prefix=""):

    found = []

    if torch.is_tensor(obj):
        found.append(
            (
                prefix,
                obj.detach().cpu()
            )
        )

    elif isinstance(obj, dict):

        for k, v in obj.items():

            p = (
                f"{prefix}.{k}"
                if prefix
                else str(k)
            )

            found.extend(
                recursive_tensors(v, p)
            )

    return found


def find_unique_tensor(
    tensors,
    shape,
    preferred_tokens=None,
):

    candidates = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == tuple(shape)
    ]

    if preferred_tokens:

        preferred = [
            (k, t)
            for k, t in candidates
            if any(
                token.lower() in k.lower()
                for token in preferred_tokens
            )
        ]

        if len(preferred) == 1:
            return preferred[0]

        if len(preferred) > 1:
            candidates = preferred

    if len(candidates) != 1:

        raise RuntimeError(
            f"Expected unique tensor shape={shape}, "
            f"found={[k for k, _ in candidates]}"
        )

    return candidates[0]


def load_stage1_components(path, device):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    tensors = recursive_tensors(ckpt)

    wp_key, wp = find_unique_tensor(
        tensors,
        (DP, D),
        ["wp", "persona"],
    )

    # Persona head.
    w1_key, w1 = find_unique_tensor(
        tensors,
        (HIDDEN, DP),
        ["persona", "classifier", "cp"],
    )

    w2_key, w2 = find_unique_tensor(
        tensors,
        (KP, HIDDEN),
        ["persona", "classifier", "cp"],
    )

    # Biases are resolved by proximity/token preference.
    b1_candidates = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == (HIDDEN,)
        and (
            "persona" in k.lower()
            or "classifier" in k.lower()
            or "cp" in k.lower()
        )
    ]

    b2_candidates = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == (KP,)
    ]

    if len(b1_candidates) == 0:
        b1_key, b1 = find_unique_tensor(
            tensors,
            (HIDDEN,),
        )
    else:
        b1_key, b1 = b1_candidates[0]

    if len(b2_candidates) != 1:
        raise RuntimeError(
            f"Cannot uniquely identify Stage-1 persona bias: "
            f"{[k for k, _ in b2_candidates]}"
        )

    b2_key, b2 = b2_candidates[0]

    cp = PersonaClassifier()

    with torch.no_grad():

        cp.fc1.weight.copy_(w1)
        cp.fc1.bias.copy_(b1)

        cp.fc2.weight.copy_(w2)
        cp.fc2.bias.copy_(b2)

    cp.to(device)

    for p in cp.parameters():
        p.requires_grad_(False)

    wp = wp.float().to(device)

    return wp, cp, {
        "Wp": wp_key,
        "Cp_fc1_weight": w1_key,
        "Cp_fc1_bias": b1_key,
        "Cp_fc2_weight": w2_key,
        "Cp_fc2_bias": b2_key,
    }


def load_content_components(path, device):

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    tensors = recursive_tensors(ckpt)

    w1_key, w1 = find_unique_tensor(
        tensors,
        (HIDDEN, D),
        ["content", "extractor", "ec"],
    )

    w2_key, w2 = find_unique_tensor(
        tensors,
        (DC, HIDDEN),
        ["content", "extractor", "ec"],
    )

    wc_key, wc = find_unique_tensor(
        tensors,
        (KC, DC),
        ["content", "classifier", "cc"],
    )

    # Bias matching.
    b256 = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == (HIDDEN,)
        and (
            "content" in k.lower()
            or "extractor" in k.lower()
            or "ec" in k.lower()
        )
    ]

    b128 = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == (DC,)
        and (
            "content" in k.lower()
            or "extractor" in k.lower()
            or "ec" in k.lower()
        )
    ]

    b50 = [
        (k, t)
        for k, t in tensors
        if tuple(t.shape) == (KC,)
    ]

    if len(b256) < 1:
        raise RuntimeError(
            "Cannot identify content fc1 bias."
        )

    if len(b128) < 1:
        raise RuntimeError(
            "Cannot identify content fc2 bias."
        )

    if len(b50) != 1:
        raise RuntimeError(
            f"Cannot uniquely identify content classifier bias: "
            f"{[k for k, _ in b50]}"
        )

    b1_key, b1 = b256[0]
    b2_key, b2 = b128[0]
    bc_key, bc = b50[0]

    ec = ContentExtractor()
    cc = ContentClassifier()

    with torch.no_grad():

        ec.fc1.weight.copy_(w1)
        ec.fc1.bias.copy_(b1)

        ec.fc2.weight.copy_(w2)
        ec.fc2.bias.copy_(b2)

        cc.fc.weight.copy_(wc)
        cc.fc.bias.copy_(bc)

    ec.to(device)
    cc.to(device)

    return ec, cc, {
        "Ec_fc1_weight": w1_key,
        "Ec_fc1_bias": b1_key,
        "Ec_fc2_weight": w2_key,
        "Ec_fc2_bias": b2_key,
        "Cc_weight": wc_key,
        "Cc_bias": bc_key,
    }


# ============================================================
# Artifact discovery
# ============================================================

def find_hidden_array(
    arch_key,
    split,
    seed,
):
    """
    Return FULL frozen-backbone representations.

    IMPORTANT:
    Task-14 controls must be trained on the complete
    117676/14667 populations, NOT on E9 fixed-probe
    30000/10000 caches.
    """

    if split not in ("train", "val"):
        raise ValueError(split)

    if arch_key == "DISTILBERT_ENCODER_ONLY":

        path = (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "DISTILBERT_ENCODER_ONLY"
            / f"H_{split}.npy"
        )

    elif arch_key == "GPT2_DECODER_ONLY":

        path = (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / f"H_{split}.npy"
        )

    elif arch_key == "BART_ENCODER_SIDE":

        path = (
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / f"H_RAW_{split}.npy"
        )

    else:
        raise ValueError(
            f"Unknown architecture: {arch_key}"
        )

    if not path.exists():
        raise FileNotFoundError(path)

    arr = np.load(
        path,
        mmap_mode="r",
    )

    expected_n = (
        117676
        if split == "train"
        else 14667
    )

    expected_shape = (
        expected_n,
        D,
    )

    if tuple(arr.shape) != expected_shape:
        raise RuntimeError(
            f"FULL CACHE SHAPE ERROR: "
            f"{path} has {arr.shape}, "
            f"expected {expected_shape}"
        )

    return path



def find_label_array(
    split,
    label_type,
    n_expected,
):
    """
    Full-population labels shared by the E9 architectures.

    These correspond to the same processed train/val row
    ordering as the frozen backbone representation caches.
    """

    if split not in ("train", "val"):
        raise ValueError(split)

    if label_type not in (
        "persona",
        "content",
    ):
        raise ValueError(label_type)

    label_root = (
        ROOT
        / "tai_experiments"
        / "E2_baselines"
        / "cache"
        / "full_raw_h"
    )

    path = (
        label_root
        / f"{split}_{label_type}_labels.npy"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    arr = np.load(
        path,
        mmap_mode="r",
    )

    if tuple(arr.shape) != (n_expected,):
        raise RuntimeError(
            f"FULL LABEL SHAPE ERROR: "
            f"{path} has {arr.shape}, "
            f"expected {(n_expected,)}"
        )

    if label_type == "persona":
        max_classes = KP
    else:
        max_classes = KC

    sample = np.asarray(
        arr[:min(len(arr), 50000)]
    )

    if not np.issubdtype(
        sample.dtype,
        np.integer,
    ):
        if not np.allclose(
            sample,
            np.round(sample),
        ):
            raise RuntimeError(
                f"Non-integer labels: {path}"
            )

    unique = np.unique(sample)

    if (
        len(unique) < 2
        or len(unique) > max_classes
    ):
        raise RuntimeError(
            f"Unexpected labels in {path}: "
            f"classes={len(unique)}"
        )

    return path



def find_stage1_checkpoint(
    arch_key,
    seed,
):

    hits = [
        p for p in
        (E9 / "04_RUNS").rglob(
            "selected_stage1_epoch04.pt"
        )
        if arch_key in str(p)
        and f"S{seed}" in str(p)
    ]

    if len(hits) != 1:
        raise RuntimeError(
            f"Stage1 ambiguity "
            f"{arch_key} S{seed}: {hits}"
        )

    return hits[0]


def valid_content_checkpoint(path):

    try:
        obj = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        tensors = recursive_tensors(obj)

        shapes = [
            tuple(t.shape)
            for _, t in tensors
        ]

        return (
            (HIDDEN, D) in shapes
            and
            (DC, HIDDEN) in shapes
            and
            (KC, DC) in shapes
        )

    except Exception:
        return False


def find_content_checkpoint(
    arch_key,
    seed,
):

    candidates = []

    for p in (
        E9 / "04_RUNS"
    ).rglob("*.pt"):

        s = str(p)

        if arch_key not in s:
            continue

        if f"S{seed}" not in s:
            continue

        name = p.name.lower()

        score = 0

        if "content" in name:
            score += 5

        if "selected" in name:
            score += 5

        if "epoch05" in name or "epoch_05" in name:
            score += 5

        if "baseline" in s.lower():
            score += 3

        if score == 0:
            continue

        if valid_content_checkpoint(p):
            candidates.append(
                (
                    score,
                    str(p),
                    p,
                )
            )

    if not candidates:
        raise RuntimeError(
            f"Cannot find content baseline "
            f"{arch_key} S{seed}"
        )

    candidates.sort(reverse=True)

    top = candidates[0][0]

    best = [
        x[2]
        for x in candidates
        if x[0] == top
    ]

    if len(best) != 1:
        raise RuntimeError(
            f"Ambiguous content checkpoint "
            f"{arch_key} S{seed}: {best}"
        )

    return best[0]


# ============================================================
# Random orthonormal matrix
# ============================================================

def random_row_orthonormal(
    seed,
    device,
):

    gen = torch.Generator(
        device="cpu"
    )

    gen.manual_seed(seed)

    a = torch.randn(
        D,
        DP,
        generator=gen,
    )

    q, _ = torch.linalg.qr(
        a,
        mode="reduced",
    )

    # rows orthonormal: DP x D
    r = q.T.contiguous()

    return r.to(
        device=device,
        dtype=torch.float32,
    )


# ============================================================
# Control transform
# ============================================================

class ControlTransform(nn.Module):

    def __init__(
        self,
        control,
        learned_wp,
        random_wp,
    ):

        super().__init__()

        self.control = control

        self.register_buffer(
            "learned_wp",
            learned_wp.detach().clone(),
        )

        self.register_buffer(
            "random_wp",
            random_wp.detach().clone(),
        )

        if control in ("RANDOM_WP", "FULL_REPLICA"):

            self.g = nn.Parameter(
                torch.full(
                    (DP,),
                    -4.0,
                )
            )

        elif control == "SCALAR_ALPHA":

            self.g = nn.Parameter(
                torch.tensor(-4.0)
            )

        else:

            self.g = None

    def alpha(self):

        if self.control in ("RANDOM_WP", "FULL_REPLICA"):
            return torch.sigmoid(self.g)

        if self.control == "SCALAR_ALPHA":
            return torch.sigmoid(self.g)

        if self.control == "ALPHA1":
            return torch.ones(
                DP,
                device=self.learned_wp.device,
            )

        return None

    def forward(self, h):

        # ----------------------------------------------------
        # C1: random 128-D bottleneck.
        #
        # h -> random 128-D coordinates -> reconstruct into
        # the same random 128-D subspace -> canonical Ec.
        # ----------------------------------------------------
        if self.control == "RANDOM_BOTTLENECK":

            z = h @ self.random_wp.T

            hc = z @ self.random_wp

            return hc, None, None

        # ----------------------------------------------------
        # C0: FULL_REPLICA
        #
        # Canonical PGARC mechanism implemented entirely through
        # the Task-14 training path:
        #
        #   zp = learned_Wp h
        #   alpha = sigmoid(g) in R^128
        #   hc = h - Wp^T(alpha * zp)
        #
        # This is the implementation-parity control.
        # ----------------------------------------------------
        if self.control == "FULL_REPLICA":

            zp = h @ self.learned_wp.T

            alpha = torch.sigmoid(
                self.g
            )

            removed = (
                zp
                * alpha.unsqueeze(0)
            ) @ self.learned_wp

            hc = h - removed

            residual_zp = (
                zp
                * (
                    1.0
                    - alpha.unsqueeze(0)
                )
            )

            return (
                hc,
                zp,
                residual_zp,
            )

        # ----------------------------------------------------
        # C2: random orthonormal Wp + vector gate.
        # ----------------------------------------------------
        if self.control == "RANDOM_WP":

            zp = h @ self.random_wp.T

            alpha = torch.sigmoid(
                self.g
            )

            removed = (
                zp
                * alpha.unsqueeze(0)
            ) @ self.random_wp

            hc = h - removed

            residual_zp = (
                zp
                * (
                    1.0
                    - alpha.unsqueeze(0)
                )
            )

            return (
                hc,
                zp,
                residual_zp,
            )

        # ----------------------------------------------------
        # C3: learned Wp + one scalar alpha.
        # ----------------------------------------------------
        if self.control == "SCALAR_ALPHA":

            zp = h @ self.learned_wp.T

            alpha = torch.sigmoid(
                self.g
            )

            removed = (
                alpha
                * zp
            ) @ self.learned_wp

            hc = h - removed

            residual_zp = (
                (1.0 - alpha)
                * zp
            )

            return (
                hc,
                zp,
                residual_zp,
            )

        # ----------------------------------------------------
        # C4: alpha = 1 hard removal IN THE SAME PIPELINE.
        # ----------------------------------------------------
        if self.control == "ALPHA1":

            zp = h @ self.learned_wp.T

            removed = (
                zp
                @ self.learned_wp
            )

            hc = h - removed

            residual_zp = torch.zeros_like(
                zp
            )

            return (
                hc,
                zp,
                residual_zp,
            )

        raise ValueError(
            self.control
        )


# ============================================================
# Utilities
# ============================================================

def batches(
    n,
    batch_size,
    shuffle,
    seed,
):

    idx = np.arange(n)

    if shuffle:

        rng = np.random.default_rng(
            seed
        )

        rng.shuffle(idx)

    for start in range(
        0,
        n,
        batch_size,
    ):

        yield idx[
            start:start + batch_size
        ]


def to_batch(
    arr,
    idx,
    device,
    dtype=torch.float32,
):

    x = np.asarray(
        arr[idx]
    )

    return torch.as_tensor(
        x,
        device=device,
        dtype=dtype,
    )


def class_prior(
    y,
    n_classes,
    device,
):

    counts = np.bincount(
        np.asarray(y).astype(int),
        minlength=n_classes,
    ).astype(np.float64)

    p = counts / counts.sum()

    p = np.maximum(
        p,
        1e-12,
    )

    p /= p.sum()

    return torch.tensor(
        p,
        dtype=torch.float32,
        device=device,
    )


def norm_loss(pre):

    return (
        (
            torch.norm(
                pre,
                p=2,
                dim=1,
            )
            - 1.0
        ) ** 2
    ).mean()


def reference_loss(
    cp,
    residual_zp,
    prior,
):

    logits = cp(
        residual_zp
    )

    log_q = F.log_softmax(
        logits,
        dim=1,
    )

    q = log_q.exp()

    log_prior = torch.log(
        prior.unsqueeze(0)
    )

    return (
        q
        * (
            log_q
            - log_prior
        )
    ).sum(
        dim=1
    ).mean()


# ============================================================
# Random-Wp persona classifier
# ============================================================

def train_random_wp_persona_classifier(
    H_train,
    y_persona_train,
    random_wp,
    device,
    seed,
):

    cp = PersonaClassifier().to(
        device
    )

    opt = torch.optim.AdamW(
        cp.parameters(),
        lr=1e-3,
        weight_decay=WEIGHT_DECAY,
    )

    cp.train()

    for epoch in range(1, 5):

        losses = []

        for idx in batches(
            len(H_train),
            BATCH_SIZE,
            True,
            seed + 5000 + epoch,
        ):

            h = to_batch(
                H_train,
                idx,
                device,
            )

            yp = to_batch(
                y_persona_train,
                idx,
                device,
                torch.long,
            )

            with torch.no_grad():
                zp = (
                    h
                    @ random_wp.T
                )

            logits = cp(zp)

            loss = F.cross_entropy(
                logits,
                yp,
            )

            opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                cp.parameters(),
                GRAD_CLIP,
            )

            opt.step()

            losses.append(
                loss.item()
            )

        print(
            f"    random-Wp Cp "
            f"epoch={epoch} "
            f"loss={np.mean(losses):.6f}",
            flush=True,
        )

    cp.eval()

    for p in cp.parameters():
        p.requires_grad_(False)

    return cp


# ============================================================
# Gate/control adaptation
# ============================================================

def train_control_stage(
    control,
    transform,
    ec,
    cc,
    cp,
    prior,
    H_train,
    yc_train,
    device,
    seed,
):

    params = [
        {
            "params":
                ec.parameters(),
            "lr":
                LR_CONTENT,
        },
        {
            "params":
                cc.parameters(),
            "lr":
                LR_CONTENT,
        },
    ]

    if transform.g is not None:

        params.append({
            "params":
                [transform.g],
            "lr":
                LR_GATE,
        })

    opt = torch.optim.AdamW(
        params,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(
        1,
        GATE_EPOCHS + 1,
    ):

        transform.train()
        ec.train()
        cc.train()

        loss_values = []

        for idx in batches(
            len(H_train),
            BATCH_SIZE,
            True,
            seed + 10000 + epoch,
        ):

            h = to_batch(
                H_train,
                idx,
                device,
            )

            yc = to_batch(
                yc_train,
                idx,
                device,
                torch.long,
            )

            hc, zp, residual_zp = (
                transform(h)
            )

            pre, zc = ec(hc)

            logits = cc(zc)

            loss_content = (
                F.cross_entropy(
                    logits,
                    yc,
                )
            )

            loss = (
                LAMBDA_CONTENT
                * loss_content
                +
                LAMBDA_NORM
                * norm_loss(pre)
            )

            # Lref is meaningful only where we
            # have a valid persona classifier for
            # the relevant subspace.
            if (
                cp is not None
                and residual_zp is not None
                and control != "ALPHA1"
            ):

                loss_ref = reference_loss(
                    cp,
                    residual_zp,
                    prior,
                )

                loss = (
                    loss
                    +
                    LAMBDA_REF
                    * loss_ref
                )

            opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            trainable = (
                list(ec.parameters())
                + list(cc.parameters())
            )

            if transform.g is not None:
                trainable += [
                    transform.g
                ]

            torch.nn.utils.clip_grad_norm_(
                trainable,
                GRAD_CLIP,
            )

            opt.step()

            loss_values.append(
                loss.item()
            )

        if transform.g is None:
            alpha_msg = "fixed"
        else:
            a = torch.sigmoid(
                transform.g.detach()
            )

            if a.ndim == 0:
                alpha_msg = (
                    f"{a.item():.6f}"
                )
            else:
                alpha_msg = (
                    f"mean={a.mean().item():.6f},"
                    f"max={a.max().item():.6f}"
                )

        print(
            f"    control-stage "
            f"epoch={epoch}/{GATE_EPOCHS} "
            f"loss={np.mean(loss_values):.6f} "
            f"alpha={alpha_msg}",
            flush=True,
        )


# ============================================================
# Extract zc
# ============================================================

@torch.no_grad()
def extract_zc(
    transform,
    ec,
    H,
    device,
):

    transform.eval()
    ec.eval()

    chunks = []

    for idx in batches(
        len(H),
        2048,
        False,
        0,
    ):

        h = to_batch(
            H,
            idx,
            device,
        )

        hc, _, _ = transform(h)

        _, zc = ec(hc)

        chunks.append(
            zc.detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    return np.concatenate(
        chunks,
        axis=0,
    )


# ============================================================
# Critic training
# ============================================================

def train_critic(
    transform,
    ec,
    H_train,
    yp_train,
    H_val,
    yp_val,
    device,
    seed,
):

    critic = PersonaCritic().to(
        device
    )

    opt = torch.optim.AdamW(
        critic.parameters(),
        lr=LR_CRITIC,
        weight_decay=WEIGHT_DECAY,
    )

    best_ce = float("inf")
    best_state = None
    best_epoch = None

    transform.eval()
    ec.eval()

    for epoch in range(
        1,
        CRITIC_EPOCHS + 1,
    ):

        critic.train()

        train_losses = []

        for idx in batches(
            len(H_train),
            BATCH_SIZE,
            True,
            seed + 20000 + epoch,
        ):

            h = to_batch(
                H_train,
                idx,
                device,
            )

            yp = to_batch(
                yp_train,
                idx,
                device,
                torch.long,
            )

            with torch.no_grad():

                hc, _, _ = transform(h)

                _, zc = ec(hc)

            logits = critic(zc)

            loss = F.cross_entropy(
                logits,
                yp,
            )

            opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                critic.parameters(),
                GRAD_CLIP,
            )

            opt.step()

            train_losses.append(
                loss.item()
            )

        critic.eval()

        val_sum = 0.0
        val_n = 0

        with torch.no_grad():

            for idx in batches(
                len(H_val),
                512,
                False,
                0,
            ):

                h = to_batch(
                    H_val,
                    idx,
                    device,
                )

                yp = to_batch(
                    yp_val,
                    idx,
                    device,
                    torch.long,
                )

                hc, _, _ = transform(h)

                _, zc = ec(hc)

                logits = critic(zc)

                loss = F.cross_entropy(
                    logits,
                    yp,
                    reduction="sum",
                )

                val_sum += loss.item()
                val_n += len(idx)

        val_ce = (
            val_sum
            / val_n
        )

        print(
            f"    critic "
            f"epoch={epoch}/{CRITIC_EPOCHS} "
            f"trainCE={np.mean(train_losses):.6f} "
            f"valCE={val_ce:.6f}",
            flush=True,
        )

        if val_ce < best_ce:

            best_ce = val_ce
            best_epoch = epoch

            best_state = {
                k:
                    v.detach()
                    .cpu()
                    .clone()
                for k, v
                in critic.state_dict().items()
            }

    critic.load_state_dict(
        best_state
    )

    print(
        f"    critic selected "
        f"epoch={best_epoch} "
        f"valCE={best_ce:.6f}",
        flush=True,
    )

    return (
        critic,
        best_epoch,
        best_ce,
    )


# ============================================================
# Final adaptive refinement
# ============================================================

def final_refinement(
    control,
    transform,
    ec,
    cc,
    cp,
    critic,
    prior,
    H_train,
    yp_train,
    yc_train,
    device,
    seed,
):

    main_groups = [
        {
            "params":
                ec.parameters(),
            "lr":
                LR_CONTENT,
        },
        {
            "params":
                cc.parameters(),
            "lr":
                LR_CONTENT,
        },
    ]

    if transform.g is not None:

        main_groups.append({
            "params":
                [transform.g],
            "lr":
                LR_GATE,
        })

    main_opt = torch.optim.AdamW(
        main_groups,
        weight_decay=WEIGHT_DECAY,
    )

    critic_opt = torch.optim.AdamW(
        critic.parameters(),
        lr=LR_CRITIC,
        weight_decay=WEIGHT_DECAY,
    )

    history = []

    for epoch in range(
        1,
        FINAL_EPOCHS + 1,
    ):

        transform.train()
        ec.train()
        cc.train()
        critic.train()

        running = {
            "content": [],
            "adv": [],
            "main": [],
        }

        for idx in batches(
            len(H_train),
            BATCH_SIZE,
            True,
            seed + 30000 + epoch,
        ):

            h = to_batch(
                H_train,
                idx,
                device,
            )

            yp = to_batch(
                yp_train,
                idx,
                device,
                torch.long,
            )

            yc = to_batch(
                yc_train,
                idx,
                device,
                torch.long,
            )

            # ------------------------------------------
            # Critic refresh: 5 updates per main update.
            # ------------------------------------------

            with torch.no_grad():

                hc_det, _, _ = transform(h)

                _, zc_det = ec(hc_det)

                zc_det = zc_det.detach()

            for _ in range(
                CRITIC_STEPS
            ):

                critic_logits = critic(
                    zc_det
                )

                critic_loss = (
                    F.cross_entropy(
                        critic_logits,
                        yp,
                    )
                )

                critic_opt.zero_grad(
                    set_to_none=True
                )

                critic_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    GRAD_CLIP,
                )

                critic_opt.step()

            # ------------------------------------------
            # Main update.
            # ------------------------------------------

            for p in critic.parameters():
                p.requires_grad_(False)

            hc, zp, residual_zp = (
                transform(h)
            )

            pre, zc = ec(hc)

            content_logits = cc(zc)

            loss_content = (
                F.cross_entropy(
                    content_logits,
                    yc,
                )
            )

            adv_logits = critic(zc)

            loss_adv = (
                F.cross_entropy(
                    adv_logits,
                    yp,
                )
            )

            loss = (
                LAMBDA_CONTENT
                * loss_content
                +
                LAMBDA_NORM
                * norm_loss(pre)
                -
                LAMBDA_ADV
                * loss_adv
            )

            if (
                cp is not None
                and residual_zp is not None
                and control != "ALPHA1"
            ):

                loss_ref = reference_loss(
                    cp,
                    residual_zp,
                    prior,
                )

                loss = (
                    loss
                    +
                    LAMBDA_REF
                    * loss_ref
                )

            main_opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            trainable = (
                list(ec.parameters())
                + list(cc.parameters())
            )

            if transform.g is not None:
                trainable += [
                    transform.g
                ]

            torch.nn.utils.clip_grad_norm_(
                trainable,
                GRAD_CLIP,
            )

            main_opt.step()

            for p in critic.parameters():
                p.requires_grad_(True)

            running[
                "content"
            ].append(
                loss_content.item()
            )

            running[
                "adv"
            ].append(
                loss_adv.item()
            )

            running[
                "main"
            ].append(
                loss.item()
            )

        record = {
            "epoch":
                epoch,

            "content_loss":
                float(
                    np.mean(
                        running["content"]
                    )
                ),

            "adv_ce":
                float(
                    np.mean(
                        running["adv"]
                    )
                ),

            "main_loss":
                float(
                    np.mean(
                        running["main"]
                    )
                ),
        }

        if transform.g is not None:

            a = torch.sigmoid(
                transform.g.detach()
            )

            record[
                "alpha_mean"
            ] = float(
                a.mean().item()
            )

            record[
                "alpha_min"
            ] = float(
                a.min().item()
            )

            record[
                "alpha_max"
            ] = float(
                a.max().item()
            )

        history.append(
            record
        )

        print(
            "    final",
            json.dumps(record),
            flush=True,
        )

    return history


# ============================================================
# One control run
# ============================================================

def run_one(
    architecture,
    arch_key,
    seed,
    control,
    device,
):

    run_dir = (
        OUT_ROOT
        / architecture
        / f"S{seed}"
        / control
    )

    ckpt_dir = (
        CKPT_ROOT
        / architecture
        / f"S{seed}"
        / control
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    done = run_dir / "DONE.json"

    if done.exists():

        print(
            f"[SKIP] {architecture} "
            f"S{seed} {control} already complete.",
            flush=True,
        )

        return

    print()
    print("=" * 80)
    print(
        f"START {architecture} "
        f"S{seed} {control}"
    )
    print("=" * 80)

    start_time = time.time()

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    h_train_path = find_hidden_array(
        arch_key,
        "train",
        seed,
    )

    h_val_path = find_hidden_array(
        arch_key,
        "val",
        seed,
    )

    H_train = np.load(
        h_train_path,
        mmap_mode="r",
    )

    H_val = np.load(
        h_val_path,
        mmap_mode="r",
    )

    yp_train_path = find_label_array(
        "train",
        "persona",
        len(H_train),
    )

    yp_val_path = find_label_array(
        "val",
        "persona",
        len(H_val),
    )

    yc_train_path = find_label_array(
        "train",
        "content",
        len(H_train),
    )

    yc_val_path = find_label_array(
        "val",
        "content",
        len(H_val),
    )

    yp_train = np.load(
        yp_train_path,
        mmap_mode="r",
    )

    yp_val = np.load(
        yp_val_path,
        mmap_mode="r",
    )

    yc_train = np.load(
        yc_train_path,
        mmap_mode="r",
    )

    yc_val = np.load(
        yc_val_path,
        mmap_mode="r",
    )

    # --------------------------------------------------------
    # Existing canonical checkpoints
    # --------------------------------------------------------

    stage1_path = (
        find_stage1_checkpoint(
            arch_key,
            seed,
        )
    )

    content_path = (
        find_content_checkpoint(
            arch_key,
            seed,
        )
    )

    learned_wp, learned_cp, stage1_keys = (
        load_stage1_components(
            stage1_path,
            device,
        )
    )

    ec, cc, content_keys = (
        load_content_components(
            content_path,
            device,
        )
    )

    # --------------------------------------------------------
    # Deterministic random subspace
    # --------------------------------------------------------

    random_seed = (
        140000
        + seed
    )

    random_wp = (
        random_row_orthonormal(
            random_seed,
            device,
        )
    )

    transform = ControlTransform(
        control,
        learned_wp,
        random_wp,
    ).to(device)

    prior = class_prior(
        yp_train,
        KP,
        device,
    )

    # C2 requires a classifier appropriate to the
    # RANDOM subspace for Lref.
    if control == "RANDOM_WP":

        cp = (
            train_random_wp_persona_classifier(
                H_train,
                yp_train,
                random_wp,
                device,
                seed,
            )
        )

    elif control in [
        "SCALAR_ALPHA",
        "ALPHA1",
        "FULL_REPLICA",
    ]:

        cp = learned_cp

    else:

        cp = None

    # --------------------------------------------------------
    # Control/gate adaptation
    # --------------------------------------------------------

    train_control_stage(
        control,
        transform,
        ec,
        cc,
        cp,
        prior,
        H_train,
        yc_train,
        device,
        seed,
    )

    # --------------------------------------------------------
    # Critic
    # --------------------------------------------------------

    critic, critic_epoch, critic_val_ce = (
        train_critic(
            transform,
            ec,
            H_train,
            yp_train,
            H_val,
            yp_val,
            device,
            seed,
        )
    )

    # --------------------------------------------------------
    # Final adaptive refinement
    # --------------------------------------------------------

    history = final_refinement(
        control,
        transform,
        ec,
        cc,
        cp,
        critic,
        prior,
        H_train,
        yp_train,
        yc_train,
        device,
        seed,
    )

    # --------------------------------------------------------
    # Export final representations
    # --------------------------------------------------------

    print(
        "    extracting final zc_train...",
        flush=True,
    )

    zc_train = extract_zc(
        transform,
        ec,
        H_train,
        device,
    )

    print(
        "    extracting final zc_val...",
        flush=True,
    )

    zc_val = extract_zc(
        transform,
        ec,
        H_val,
        device,
    )

    np.save(
        run_dir / "zc_train.npy",
        zc_train,
    )

    np.save(
        run_dir / "zc_val.npy",
        zc_val,
    )

    # Save labels locally so fixed-probe evaluation
    # cannot accidentally pick another label version.
    np.save(
        run_dir / "yp_train.npy",
        np.asarray(
            yp_train,
            dtype=np.int64,
        )
    )

    np.save(
        run_dir / "yp_val.npy",
        np.asarray(
            yp_val,
            dtype=np.int64,
        )
    )

    np.save(
        run_dir / "yc_train.npy",
        np.asarray(
            yc_train,
            dtype=np.int64,
        )
    )

    np.save(
        run_dir / "yc_val.npy",
        np.asarray(
            yc_val,
            dtype=np.int64,
        )
    )

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    state = {
        "architecture":
            architecture,

        "arch_key":
            arch_key,

        "seed":
            seed,

        "control":
            control,

        "transform_state_dict":
            transform.state_dict(),

        "content_extractor_state_dict":
            ec.state_dict(),

        "content_classifier_state_dict":
            cc.state_dict(),

        "critic_state_dict":
            critic.state_dict(),

        "critic_selected_epoch":
            critic_epoch,

        "critic_validation_ce":
            critic_val_ce,

        "history":
            history,

        "random_wp_seed":
            random_seed,

        "stage1_checkpoint":
            str(stage1_path),

        "content_baseline_checkpoint":
            str(content_path),
    }

    torch.save(
        state,
        ckpt_dir / "final_control.pt",
    )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    elapsed = time.time() - start_time

    manifest = {
        "architecture":
            architecture,

        "arch_key":
            arch_key,

        "seed":
            seed,

        "control":
            control,

        "elapsed_seconds":
            elapsed,

        "H_train":
            str(h_train_path),

        "H_val":
            str(h_val_path),

        "yp_train":
            str(yp_train_path),

        "yp_val":
            str(yp_val_path),

        "yc_train":
            str(yc_train_path),

        "yc_val":
            str(yc_val_path),

        "stage1_checkpoint":
            str(stage1_path),

        "content_checkpoint":
            str(content_path),

        "stage1_tensor_keys":
            stage1_keys,

        "content_tensor_keys":
            content_keys,

        "random_wp_seed":
            random_seed,

        "batch_size":
            BATCH_SIZE,

        "gate_epochs":
            GATE_EPOCHS,

        "critic_epochs":
            CRITIC_EPOCHS,

        "final_epochs":
            FINAL_EPOCHS,

        "critic_steps":
            CRITIC_STEPS,

        "lr_content":
            LR_CONTENT,

        "lr_gate":
            LR_GATE,

        "lr_critic":
            LR_CRITIC,

        "weight_decay":
            WEIGHT_DECAY,

        "grad_clip":
            GRAD_CLIP,

        "lambda_content":
            LAMBDA_CONTENT,

        "lambda_norm":
            LAMBDA_NORM,

        "lambda_ref":
            LAMBDA_REF,

        "lambda_adv":
            LAMBDA_ADV,

        "legacy_test_used":
            False,
    }

    (
        run_dir / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    done.write_text(
        json.dumps(
            {
                "status":
                    "PASS",

                "elapsed_seconds":
                    elapsed,
            },
            indent=2,
        )
    )

    print(
        f"[DONE] {architecture} "
        f"S{seed} {control} "
        f"time={elapsed/60:.2f} min",
        flush=True,
    )

    # Free GPU between controls.
    del (
        transform,
        ec,
        cc,
        critic,
        learned_cp,
        learned_wp,
        random_wp,
        zc_train,
        zc_val,
    )

    torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=[42, 43, 44],
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--controls",
        nargs="*",
        default=CONTROLS,
        choices=CONTROLS,
    )

    parser.add_argument(
        "--arches",
        nargs="*",
        default=list(
            ARCHES.keys()
        ),
        choices=list(
            ARCHES.keys()
        ),
    )

    args = parser.parse_args()

    set_seed(
        args.seed
    )

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    device = torch.device(
        args.device
    )

    print(
        f"TCSS-14 seed process "
        f"seed={args.seed} "
        f"device={device}",
        flush=True,
    )

    print(
        f"Architectures={args.arches}",
        flush=True,
    )

    print(
        f"Controls={args.controls}",
        flush=True,
    )

    for architecture in args.arches:

        arch_key = ARCHES[
            architecture
        ]

        for control in args.controls:

            # Deterministic reset specific to run.
            run_seed = (
                args.seed
                + 1000
                * list(
                    ARCHES.keys()
                ).index(
                    architecture
                )
                + 100
                * CONTROLS.index(
                    control
                )
            )

            set_seed(
                run_seed
            )

            run_one(
                architecture,
                arch_key,
                args.seed,
                control,
                device,
            )

    seed_done = (
        OUT_ROOT
        / f"SEED_{args.seed}_ALL_CONTROLS_DONE.json"
    )

    seed_done.write_text(
        json.dumps(
            {
                "seed":
                    args.seed,

                "status":
                    "PASS",

                "architectures":
                    args.arches,

                "controls":
                    args.controls,

                "legacy_test_used":
                    False,
            },
            indent=2,
        )
    )

    print()
    print(
        f"SEED {args.seed}: "
        f"ALL REQUESTED TCSS-14 RUNS COMPLETE"
    )


if __name__ == "__main__":
    main()
