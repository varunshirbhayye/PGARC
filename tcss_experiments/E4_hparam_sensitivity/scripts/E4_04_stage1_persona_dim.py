#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Existing validated data pipeline
# ============================================================

def clean_text(text):
    import re
    return re.sub(r"\s+", " ", str(text)).strip()


def get_text(record):
    for key in ["text", "utterance", "sentence", "input"]:
        if key in record:
            return clean_text(record[key])

    raise KeyError(
        f"No text field found. Keys: {list(record.keys())}"
    )


def get_persona_label(record):
    for key in [
        "label",
        "persona_label",
        "cluster",
        "cluster_id",
        "pseudo_persona_label",
    ]:
        if key in record:
            return int(record[key])

    raise KeyError(
        f"No persona label field found. Keys: {list(record.keys())}"
    )


def load_records(path):
    raw = Path(path).read_text(
        encoding="utf-8",
        errors="ignore",
    ).strip()

    if not raw:
        return []

    if raw[0] == "[":
        return json.loads(raw)

    return [
        json.loads(line)
        for line in raw.splitlines()
        if line.strip()
    ]


def find_split_file(data_dir, split):
    data_dir = Path(data_dir)

    for name in [
        f"{split}.json",
        f"{split}.jsonl",
        f"{split}_data.json",
        f"{split}_data.jsonl",
    ]:
        path = data_dir / name

        if path.exists():
            return path

    matches = (
        sorted(data_dir.glob(f"*{split}*.json"))
        + sorted(data_dir.glob(f"*{split}*.jsonl"))
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {split} split in {data_dir}"
    )


def load_content_labels(labels_dir, split):
    path = Path(labels_dir) / f"content_labels_{split}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    if "index" in frame.columns:
        frame = frame.sort_values("index")

    if "content_label" in frame.columns:
        col = "content_label"
    elif "label" in frame.columns:
        col = "label"
    else:
        raise KeyError(
            f"No content label column found in {path}. "
            f"Columns: {list(frame.columns)}"
        )

    return frame[col].astype(int).to_numpy()


class PersonaContentDataset(Dataset):

    def __init__(self, records, content_labels):
        self.records = records

        self.content_labels = np.asarray(
            content_labels,
            dtype=np.int64,
        )

        if len(self.records) != len(self.content_labels):
            raise ValueError(
                "Record/content-label mismatch: "
                f"{len(self.records)} vs "
                f"{len(self.content_labels)}"
            )

        self.texts = [
            get_text(record)
            for record in self.records
        ]

        self.persona_labels = np.asarray(
            [
                get_persona_label(record)
                for record in self.records
            ],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return {
            "text": self.texts[index],
            "persona_label":
                int(self.persona_labels[index]),
            "content_label":
                int(self.content_labels[index]),
        }


class Collator:

    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        encoded = self.tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded["persona_label"] = torch.tensor(
            [
                item["persona_label"]
                for item in batch
            ],
            dtype=torch.long,
        )

        encoded["content_label"] = torch.tensor(
            [
                item["content_label"]
                for item in batch
            ],
            dtype=torch.long,
        )

        return encoded


def move_batch(batch, device):
    return {
        key: (
            value.to(device)
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


# ============================================================
# Adv-v2 Stage-1 Model
# ============================================================

class PersonaSubspaceModel(nn.Module):

    def __init__(
        self,
        model_name,
        num_persona_classes,
        freeze_layers=4,
        rep_dim=128,
        classifier_hidden=256,
        dropout=0.10,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_dim = self.encoder.config.hidden_size

        self.hidden_dim = hidden_dim
        self.rep_dim = rep_dim

        # ----------------------------------------------------
        # W_p: explicit persona-subspace projection
        #
        # Weight shape:
        #     [rep_dim, hidden_dim]
        #
        # z_p = W_p h
        # ----------------------------------------------------
        self.persona_subspace = nn.Linear(
            hidden_dim,
            rep_dim,
            bias=False,
        )

        # Start with approximately orthonormal rows.
        nn.init.orthogonal_(
            self.persona_subspace.weight
        )

        # Nonlinear classifier can be powerful without
        # destroying the linear interpretation of W_p.
        self.persona_classifier = nn.Sequential(
            nn.Linear(rep_dim, classifier_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                classifier_hidden,
                num_persona_classes,
            ),
        )

        self.freeze_lower_layers(freeze_layers)

    def freeze_lower_layers(self, freeze_layers):

        # Embeddings frozen.
        if hasattr(self.encoder, "embeddings"):
            for parameter in \
                    self.encoder.embeddings.parameters():
                parameter.requires_grad = False

        # DistilBERT path.
        if hasattr(self.encoder, "transformer"):
            layers = self.encoder.transformer.layer

        # BERT-like fallback.
        elif hasattr(self.encoder, "encoder"):
            layers = self.encoder.encoder.layer

        else:
            raise RuntimeError(
                "Could not locate transformer layers."
            )

        for layer in layers[:freeze_layers]:
            for parameter in layer.parameters():
                parameter.requires_grad = False

    def encode(self, input_ids, attention_mask):

        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Preserve the previously validated CLS pooling.
        h = output.last_hidden_state[:, 0]

        return h

    def forward(self, input_ids, attention_mask):

        h = self.encode(
            input_ids,
            attention_mask,
        )

        z_p = self.persona_subspace(h)

        persona_logits = self.persona_classifier(
            z_p
        )

        return {
            "h": h,
            "z_p": z_p,
            "persona_logits": persona_logits,
        }


# ============================================================
# Persona-subspace regularization
# ============================================================

def persona_basis_loss(model):
    """
    Encourage rows of W_p to form an orthonormal basis.

        W_p W_p^T ~= I

    Division by rep_dim keeps the scale interpretable
    across representation dimensions.
    """

    weight = model.persona_subspace.weight

    gram = weight @ weight.T

    identity = torch.eye(
        gram.size(0),
        device=gram.device,
        dtype=gram.dtype,
    )

    return torch.sum(
        (gram - identity) ** 2
    ) / gram.size(0)


def orthogonal_retraction(model):
    """
    Project W_p back to the row-orthonormal Stiefel manifold.

    W_p has shape [128, 768].
    QR is performed on W_p.T so the resulting columns are
    orthonormal; transposing back gives orthonormal rows:

        W_p W_p^T = I

    This is applied after each optimizer update.
    """
    with torch.no_grad():
        weight = model.persona_subspace.weight

        q, _ = torch.linalg.qr(
            weight.T,
            mode="reduced",
        )

        weight.copy_(q.T)


def basis_diagnostics(model):

    with torch.no_grad():
        weight = model.persona_subspace.weight

        gram = weight @ weight.T

        identity = torch.eye(
            gram.size(0),
            device=gram.device,
            dtype=gram.dtype,
        )

        diff = gram - identity

        fro_error = torch.norm(
            diff,
            p="fro",
        ).item()

        diag = torch.diagonal(gram)

        offdiag = (
            gram
            - torch.diag_embed(diag)
        )

        return {
            "basis_fro_error":
                float(fro_error),

            "basis_diag_mean":
                float(diag.mean().item()),

            "basis_diag_std":
                float(diag.std().item()),

            "basis_max_abs_offdiag":
                float(
                    offdiag.abs().max().item()
                ),
        }


# ============================================================
# Validation
# ============================================================

def run_validation(
    model,
    loader,
    device,
    lambda_basis,
):

    model.eval()

    total = 0
    correct = 0

    ce_sum = 0.0
    total_loss_sum = 0.0
    zp_norm_sum = 0.0

    with torch.no_grad():

        for batch in loader:

            batch = move_batch(
                batch,
                device,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            ce = F.cross_entropy(
                out["persona_logits"],
                batch["persona_label"],
            )

            basis = persona_basis_loss(model)

            total_loss = (
                ce
                + lambda_basis * basis
            )

            current = batch[
                "persona_label"
            ].size(0)

            total += current

            correct += (
                out["persona_logits"].argmax(dim=1)
                == batch["persona_label"]
            ).sum().item()

            ce_sum += (
                ce.item() * current
            )

            total_loss_sum += (
                total_loss.item() * current
            )

            zp_norm_sum += (
                torch.norm(
                    out["z_p"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

    result = {
        "persona_ce":
            ce_sum / max(total, 1),

        "total_loss":
            total_loss_sum / max(total, 1),

        "persona_accuracy":
            correct / max(total, 1),

        "zp_norm_mean":
            zp_norm_sum / max(total, 1),

        "basis_loss":
            float(
                persona_basis_loss(model).item()
            ),
    }

    result.update(
        basis_diagnostics(model)
    )

    return result


# ============================================================
# Fixed mini-probe monitoring
# ============================================================

def sample_indices(
    n,
    sample_size,
    seed,
):

    if (
        sample_size is None
        or sample_size <= 0
        or sample_size >= n
    ):
        return np.arange(n)

    rng = np.random.default_rng(seed)

    return np.sort(
        rng.choice(
            n,
            size=sample_size,
            replace=False,
        )
    )


def extract_h_zp(
    model,
    dataset,
    tokenizer,
    indices,
    batch_size,
    max_length,
    device,
):

    subset = [
        dataset[int(i)]
        for i in indices
    ]

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=Collator(
            tokenizer,
            max_length,
        ),
        num_workers=2,
        pin_memory=True,
    )

    model.eval()

    h_values = []
    zp_values = []
    h_removed_values = []

    with torch.no_grad():

        for batch in loader:

            batch = move_batch(
                batch,
                device,
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            h = out["h"]
            z_p = out["z_p"]

            # ------------------------------------------------
            # Explicit projection onto learned persona
            # subspace.
            #
            # W_p shape: [128, 768]
            # z_p = h W_p^T
            #
            # Because W_p has orthonormal rows:
            #
            # h_persona = z_p W_p
            # h_removed = h - h_persona
            # ------------------------------------------------

            W_p = model.persona_subspace.weight

            h_persona = z_p @ W_p

            h_removed = h - h_persona

            h_values.append(
                h.cpu().numpy()
            )

            zp_values.append(
                z_p.cpu().numpy()
            )

            h_removed_values.append(
                h_removed.cpu().numpy()
            )

    return (
        np.concatenate(
            h_values,
            axis=0,
        ),
        np.concatenate(
            zp_values,
            axis=0,
        ),
        np.concatenate(
            h_removed_values,
            axis=0,
        ),
    )


def ridge_probe(
    x_train,
    y_train,
    x_val,
    y_val,
):

    scaler = StandardScaler()

    x_train = scaler.fit_transform(
        x_train
    )

    x_val = scaler.transform(
        x_val
    )

    clf = RidgeClassifier()

    clf.fit(
        x_train,
        y_train,
    )

    pred = clf.predict(
        x_val
    )

    return float(
        accuracy_score(
            y_val,
            pred,
        )
    )


def run_mini_probe(
    model,
    train_dataset,
    val_dataset,
    tokenizer,
    args,
    device,
    train_indices,
    val_indices,
):

    h_train, zp_train, h_removed_train = extract_h_zp(
        model=model,
        dataset=train_dataset,
        tokenizer=tokenizer,
        indices=train_indices,
        batch_size=args.probe_batch_size,
        max_length=args.max_length,
        device=device,
    )

    h_val, zp_val, h_removed_val = extract_h_zp(
        model=model,
        dataset=val_dataset,
        tokenizer=tokenizer,
        indices=val_indices,
        batch_size=args.probe_batch_size,
        max_length=args.max_length,
        device=device,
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

    h_persona_accuracy = ridge_probe(
        h_train,
        yp_train,
        h_val,
        yp_val,
    )

    zp_persona_accuracy = ridge_probe(
        zp_train,
        yp_train,
        zp_val,
        yp_val,
    )

    h_content_accuracy = ridge_probe(
        h_train,
        yc_train,
        h_val,
        yc_val,
    )

    removed_persona_accuracy = ridge_probe(
        h_removed_train,
        yp_train,
        h_removed_val,
        yp_val,
    )

    removed_content_accuracy = ridge_probe(
        h_removed_train,
        yc_train,
        h_removed_val,
        yc_val,
    )

    return {
        "h_persona_ridge_accuracy":
            h_persona_accuracy,

        "zp_persona_ridge_accuracy":
            zp_persona_accuracy,

        "h_content_ridge_accuracy":
            h_content_accuracy,

        "h_removed_persona_ridge_accuracy":
            removed_persona_accuracy,

        "h_removed_content_ridge_accuracy":
            removed_content_accuracy,

        "persona_reduction_after_removal":
            h_persona_accuracy
            - removed_persona_accuracy,

        "content_delta_after_removal":
            removed_content_accuracy
            - h_content_accuracy,

        "content_retention_after_removal":
            (
                removed_content_accuracy
                / h_content_accuracy
                if h_content_accuracy > 0
                else float("nan")
            ),
    }


# ============================================================
# Freeze audit
# ============================================================

def freeze_audit(model):

    print("\nFREEZE AUDIT")
    print("-" * 60)

    if hasattr(model.encoder, "embeddings"):
        embedding_trainable = any(
            p.requires_grad
            for p in model.encoder.embeddings.parameters()
        )

        print(
            "Embeddings trainable:",
            embedding_trainable,
        )

    if hasattr(model.encoder, "transformer"):
        layers = model.encoder.transformer.layer
    else:
        layers = model.encoder.encoder.layer

    for i, layer in enumerate(layers):

        trainable = any(
            p.requires_grad
            for p in layer.parameters()
        )

        print(
            f"Transformer layer {i} trainable:",
            trainable,
        )

    print(
        "W_p trainable:",
        model.persona_subspace.weight.requires_grad,
    )

    print(
        "Persona classifier trainable:",
        any(
            p.requires_grad
            for p in
            model.persona_classifier.parameters()
        ),
    )


# ============================================================
# Smoke test
# ============================================================

def run_smoke_test(
    model,
    train_loader,
    device,
    lambda_basis,
):

    print("\n" + "=" * 80)
    print("ADV-v2 STAGE-1 SMOKE TEST")
    print("=" * 80)

    freeze_audit(model)

    model.train()

    # If all encoder parameters are frozen, keep the
    # encoder deterministic by disabling training-mode dropout.
    if not any(
        p.requires_grad
        for p in model.encoder.parameters()
    ):
        model.encoder.eval()

    batch = next(
        iter(train_loader)
    )

    batch = move_batch(
        batch,
        device,
    )

    out = model(
        batch["input_ids"],
        batch["attention_mask"],
    )

    ce = F.cross_entropy(
        out["persona_logits"],
        batch["persona_label"],
    )

    basis = persona_basis_loss(
        model
    )

    loss = (
        ce
        + lambda_basis * basis
    )

    model.zero_grad(
        set_to_none=True
    )

    loss.backward()

    wp_grad = (
        model.persona_subspace.weight.grad
    )

    classifier_grad_norm = 0.0

    for parameter in \
            model.persona_classifier.parameters():

        if parameter.grad is not None:
            classifier_grad_norm += (
                parameter.grad.norm().item() ** 2
            )

    classifier_grad_norm = (
        classifier_grad_norm ** 0.5
    )

    encoder_grad_norm = 0.0

    for parameter in model.encoder.parameters():

        if (
            parameter.requires_grad
            and parameter.grad is not None
        ):
            encoder_grad_norm += (
                parameter.grad.norm().item() ** 2
            )

    encoder_grad_norm = (
        encoder_grad_norm ** 0.5
    )

    print("\nSHAPES")
    print("h:", tuple(out["h"].shape))
    print("z_p:", tuple(out["z_p"].shape))
    print(
        "persona_logits:",
        tuple(
            out["persona_logits"].shape
        ),
    )

    print("\nLOSSES")
    print(
        "Persona CE:",
        float(ce.item()),
    )

    print(
        "Basis loss:",
        float(basis.item()),
    )

    print(
        "lambda_basis * basis:",
        float(
            lambda_basis
            * basis.item()
        ),
    )

    print(
        "Total loss:",
        float(loss.item()),
    )

    print("\nGRADIENT NORMS")

    print(
        "W_p grad norm:",
        (
            float(wp_grad.norm().item())
            if wp_grad is not None
            else None
        ),
    )

    print(
        "Persona classifier grad norm:",
        classifier_grad_norm,
    )

    print(
        "Trainable encoder grad norm:",
        encoder_grad_norm,
    )

    print("\nBASIS DIAGNOSTICS")

    print(
        json.dumps(
            basis_diagnostics(model),
            indent=2,
        )
    )

    finite = (
        torch.isfinite(loss).item()
        and wp_grad is not None
        and torch.isfinite(wp_grad).all().item()
    )

    print("\nFinite loss/gradients:", finite)

    if tuple(out["h"].shape[1:]) != (768,):
        raise RuntimeError(
            f"Expected h dim 768, got "
            f"{out['h'].shape}"
        )

    if tuple(out["z_p"].shape[1:]) != (model.rep_dim,):
        raise RuntimeError(
            f"Expected z_p dim 128, got "
            f"{out['z_p'].shape}"
        )

    if out["persona_logits"].shape[1] != 200:
        raise RuntimeError(
            "Expected 200 persona logits."
        )

    if not finite:
        raise RuntimeError(
            "Smoke test produced non-finite values."
        )

    print("\nSMOKE TEST PASSED")


# ============================================================
# Main
# ============================================================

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
        "--output-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--num-persona-classes",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--num-content-classes",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--freeze-layers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--rep-dim",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--classifier-hidden",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--lambda-basis",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--epoch-probe-train-samples",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--epoch-probe-val-samples",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--probe-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--probe-seed-offset",
        type=int,
        default=17,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--freeze-encoder-stage1",
        action="store_true",
        help="Freeze the complete encoder during Stage 1; train only W_p and persona classifier.",
    )

    parser.add_argument(
        "--hard-orthogonal-retraction",
        action="store_true",
        help="Retract W_p to row-orthonormal form after every optimizer step.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Lock canonical experiment settings
    # --------------------------------------------------------

    if args.num_persona_classes != 200:
        raise RuntimeError(
            "Adv-v2 Stage 1 requires Kp=200."
        )

    if args.num_content_classes != 50:
        raise RuntimeError(
            "Adv-v2 Stage 1 requires Kc=50."
        )

    if args.freeze_layers != 4:
        raise RuntimeError(
            "Adv-v2 Stage 1 requires F4."
        )

    if args.rep_dim not in {
        32, 64, 128, 256
    }:
        raise RuntimeError(
            "E4_04 requires persona dimension "
            "d_p in {32, 64, 128, 256}."
        )

    if args.batch_size != 64:
        raise RuntimeError(
            "Adv-v2 Stage 1 requires batch=64."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(args.seed)

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    train_file = find_split_file(
        args.data_dir,
        "train",
    )

    val_file = find_split_file(
        args.data_dir,
        "val",
    )

    train_records = load_records(
        train_file
    )

    val_records = load_records(
        val_file
    )

    train_content_labels = load_content_labels(
        args.labels_dir,
        "train",
    )

    val_content_labels = load_content_labels(
        args.labels_dir,
        "val",
    )

    train_dataset = PersonaContentDataset(
        train_records,
        train_content_labels,
    )

    val_dataset = PersonaContentDataset(
        val_records,
        val_content_labels,
    )

    # --------------------------------------------------------
    # Data audit
    # --------------------------------------------------------

    print("=" * 80)
    print("ADV-v2 Stage 1 — Persona Subspace Learning")
    print("=" * 80)

    print("Train file:", train_file)
    print("Val file:", val_file)

    print(
        "Train samples:",
        len(train_dataset),
    )

    print(
        "Validation samples:",
        len(val_dataset),
    )

    print(
        "Train persona classes:",
        len(
            np.unique(
                train_dataset.persona_labels
            )
        ),
    )

    print(
        "Validation persona classes:",
        len(
            np.unique(
                val_dataset.persona_labels
            )
        ),
    )

    print(
        "Train content classes:",
        len(
            np.unique(
                train_dataset.content_labels
            )
        ),
    )

    print(
        "Validation content classes:",
        len(
            np.unique(
                val_dataset.content_labels
            )
        ),
    )

    # --------------------------------------------------------
    # Tokenizer/loaders
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        use_fast=True,
    )

    collator = Collator(
        tokenizer,
        args.max_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = PersonaSubspaceModel(
        model_name=args.model_name,
        num_persona_classes=
            args.num_persona_classes,
        freeze_layers=args.freeze_layers,
        rep_dim=args.rep_dim,
        classifier_hidden=
            args.classifier_hidden,
        dropout=args.dropout,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)

    # --------------------------------------------------------
    # Adv-v2 Stage-1 frozen-encoder mode
    #
    # The constructor still preserves the canonical F4 setup,
    # but this optional Stage-1 schedule freezes the remaining
    # trainable encoder layers as well. This allows W_p to
    # discover persona structure already present in h instead
    # of making h increasingly persona-specialized.
    # --------------------------------------------------------

    if args.freeze_encoder_stage1:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False

    print("Device:", device)
    print(
        "Stage-1 encoder fully frozen:",
        args.freeze_encoder_stage1,
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print(
        "Initial basis diagnostics:",
        json.dumps(
            basis_diagnostics(model),
            indent=2,
        ),
    )

    # --------------------------------------------------------
    # Smoke-test mode
    # --------------------------------------------------------

    if args.smoke_test:

        run_smoke_test(
            model=model,
            train_loader=train_loader,
            device=device,
            lambda_basis=args.lambda_basis,
        )

        return

    # --------------------------------------------------------
    # Fixed mini-probe subsets
    # --------------------------------------------------------

    train_probe_indices = sample_indices(
        len(train_dataset),
        args.epoch_probe_train_samples,
        args.seed + args.probe_seed_offset,
    )

    val_probe_indices = sample_indices(
        len(val_dataset),
        args.epoch_probe_val_samples,
        args.seed
        + args.probe_seed_offset
        + 1000,
    )

    print("\nComputing pre-training mini-probe baseline...")

    initial_probe = run_mini_probe(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        args=args,
        device=device,
        train_indices=train_probe_indices,
        val_indices=val_probe_indices,
    )

    print(
        json.dumps(
            initial_probe,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        model.train()

        # A fully frozen encoder must remain in eval mode.
        # requires_grad=False freezes weights, but model.train()
        # would otherwise reactivate DistilBERT dropout.
        if args.freeze_encoder_stage1:
            model.encoder.eval()

        total = 0
        correct = 0

        ce_sum = 0.0
        basis_sum = 0.0
        total_loss_sum = 0.0
        zp_norm_sum = 0.0

        for batch in train_loader:

            batch = move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            out = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            persona_ce = F.cross_entropy(
                out["persona_logits"],
                batch["persona_label"],
            )

            basis = persona_basis_loss(
                model
            )

            loss = (
                persona_ce
                + args.lambda_basis * basis
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for p in model.parameters()
                    if p.requires_grad
                ],
                args.grad_clip,
            )

            optimizer.step()

            if args.hard_orthogonal_retraction:
                orthogonal_retraction(model)

            current = batch[
                "persona_label"
            ].size(0)

            total += current

            correct += (
                out["persona_logits"].argmax(dim=1)
                == batch["persona_label"]
            ).sum().item()

            ce_sum += (
                persona_ce.item()
                * current
            )

            basis_sum += (
                basis.item()
                * current
            )

            total_loss_sum += (
                loss.item()
                * current
            )

            zp_norm_sum += (
                torch.norm(
                    out["z_p"],
                    p=2,
                    dim=1,
                )
                .sum()
                .item()
            )

        train_metrics = {
            "train_persona_ce":
                ce_sum / total,

            "train_basis_loss":
                basis_sum / total,

            "train_total_loss":
                total_loss_sum / total,

            "train_persona_accuracy":
                correct / total,

            "train_zp_norm_mean":
                zp_norm_sum / total,
        }

        val_metrics = run_validation(
            model=model,
            loader=val_loader,
            device=device,
            lambda_basis=args.lambda_basis,
        )

        mini_probe = run_mini_probe(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            args=args,
            device=device,
            train_indices=train_probe_indices,
            val_indices=val_probe_indices,
        )

        content_delta = (
            mini_probe[
                "h_content_ridge_accuracy"
            ]
            - initial_probe[
                "h_content_ridge_accuracy"
            ]
        )

        row = {
            "epoch": epoch,
            "seed": args.seed,

            **train_metrics,

            "val_persona_ce":
                val_metrics[
                    "persona_ce"
                ],

            "val_total_loss":
                val_metrics[
                    "total_loss"
                ],

            "val_persona_accuracy":
                val_metrics[
                    "persona_accuracy"
                ],

            "val_zp_norm_mean":
                val_metrics[
                    "zp_norm_mean"
                ],

            "val_basis_loss":
                val_metrics[
                    "basis_loss"
                ],

            "basis_fro_error":
                val_metrics[
                    "basis_fro_error"
                ],

            "basis_diag_mean":
                val_metrics[
                    "basis_diag_mean"
                ],

            "basis_diag_std":
                val_metrics[
                    "basis_diag_std"
                ],

            "basis_max_abs_offdiag":
                val_metrics[
                    "basis_max_abs_offdiag"
                ],

            **mini_probe,

            "h_content_delta_vs_initial":
                content_delta,
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            args.output_dir
            / "training_history_stage1.csv",
            index=False,
        )

        checkpoint = {
            "epoch": epoch,
            "seed": args.seed,
            "model_state_dict":
                model.state_dict(),
            "args": vars(args),
            "initial_probe":
                initial_probe,
            "epoch_metrics":
                row,
        }

        torch.save(
            checkpoint,
            args.output_dir
            / f"epoch_{epoch:02d}_model.pt",
        )

        print(
            f"\nEpoch {epoch:02d} | "
            f"train_p={row['train_persona_accuracy']:.4f} | "
            f"val_p={row['val_persona_accuracy']:.4f} | "
            f"z_p_probe={row['zp_persona_ridge_accuracy']:.4f} | "
            f"h_content={row['h_content_ridge_accuracy']:.4f} | "
            f"content_delta={row['h_content_delta_vs_initial']:+.4f} | "
            f"basis={row['val_basis_loss']:.6f}"
        )

    # --------------------------------------------------------
    # No automatic best-checkpoint choice yet.
    #
    # We deliberately inspect Stage-1 trajectories before
    # fixing the checkpoint-selection rule.
    # --------------------------------------------------------

    final_payload = {
        "seed": args.seed,
        "initial_probe": initial_probe,
        "epochs": history,
        "selection_status":
            "NOT_SELECTED_YET_STAGE1_DIAGNOSTIC",
    }

    (
        args.output_dir
        / "stage1_training_summary.json"
    ).write_text(
        json.dumps(
            final_payload,
            indent=2,
            default=str,
        )
    )

    print("\n" + "=" * 80)
    print("Stage-1 training complete.")
    print(
        "No best checkpoint selected yet; "
        "all epoch checkpoints were retained."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
