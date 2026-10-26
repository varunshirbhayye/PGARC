#!/usr/bin/env python3

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class HSICDisentangleModel(nn.Module):
    def __init__(
        self,
        model_name,
        num_persona_classes,
        num_content_classes,
        freeze_layers,
        rep_dim=128,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.persona_proj = ProjectionHead(hidden, rep_dim)
        self.content_proj = ProjectionHead(hidden, rep_dim)

        self.persona_classifier = nn.Linear(rep_dim, num_persona_classes)
        self.content_classifier = nn.Linear(rep_dim, num_content_classes)

        self.freeze_lower_layers(freeze_layers)

    def freeze_lower_layers(self, freeze_layers):
        if hasattr(self.encoder, "embeddings"):
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False

        if hasattr(self.encoder, "transformer"):
            layers = self.encoder.transformer.layer
        elif hasattr(self.encoder, "encoder"):
            layers = self.encoder.encoder.layer
        else:
            raise RuntimeError("Could not locate transformer layers.")

        for layer in layers[:freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def encode(self, input_ids, attention_mask):
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        return output.last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask):
        h = self.encode(input_ids, attention_mask)

        z_p = self.persona_proj(h)
        z_c = self.content_proj(h)
        z_c_normalized = F.normalize(z_c, p=2, dim=1)

        return {
            "h": h,
            "z_p": z_p,
            "z_c": z_c,
            "z_c_normalized": z_c_normalized,
            "persona_logits": self.persona_classifier(z_p),
            "content_logits": self.content_classifier(z_c_normalized),
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def get_text(record):
    for key in ["text", "utterance", "sentence", "input"]:
        if key in record:
            return clean_text(record[key])

    raise KeyError(f"No text field found. Keys: {list(record.keys())}")


def get_persona_label(record):
    for key in ["label", "persona_label", "cluster", "cluster_id", "pseudo_persona_label"]:
        if key in record:
            return int(record[key])

    raise KeyError(f"No persona label field found. Keys: {list(record.keys())}")


def load_records(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore").strip()

    if not raw:
        return []

    if raw[0] == "[":
        return json.loads(raw)

    return [json.loads(line) for line in raw.splitlines() if line.strip()]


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

    raise FileNotFoundError(f"Could not find {split} split in {data_dir}")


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
            f"No content label column found in {path}. Columns: {list(frame.columns)}"
        )

    return frame[col].astype(int).to_numpy()


class PersonaContentDataset(Dataset):
    def __init__(self, records, content_labels):
        self.records = records
        self.content_labels = np.asarray(content_labels, dtype=np.int64)

        if len(self.records) != len(self.content_labels):
            raise ValueError(
                f"Record/content-label mismatch: {len(self.records)} vs {len(self.content_labels)}"
            )

        self.texts = [get_text(record) for record in self.records]
        self.persona_labels = np.asarray(
            [get_persona_label(record) for record in self.records],
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return {
            "text": self.texts[index],
            "persona_label": int(self.persona_labels[index]),
            "content_label": int(self.content_labels[index]),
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
            [item["persona_label"] for item in batch],
            dtype=torch.long,
        )

        encoded["content_label"] = torch.tensor(
            [item["content_label"] for item in batch],
            dtype=torch.long,
        )

        return encoded


def sample_indices(n, sample_size, seed):
    if sample_size is None or sample_size <= 0 or sample_size >= n:
        return np.arange(n)

    rng = np.random.default_rng(seed)

    return np.sort(rng.choice(n, size=sample_size, replace=False))


def pairwise_sq_dists(x):
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    dists = x_norm + x_norm.T - 2.0 * (x @ x.T)

    return torch.clamp(dists, min=0.0)


def normalized_hsic_rbf_delta(z, y, sigma=1.0, eps=1e-8):
    batch_size = z.size(0)

    if batch_size < 4:
        return z.new_tensor(0.0)

    dists = pairwise_sq_dists(z)
    kernel_z = torch.exp(-dists / (2.0 * sigma * sigma))

    y = y.view(-1, 1)
    kernel_y = (y == y.T).float()

    eye = torch.eye(batch_size, device=z.device, dtype=z.dtype)
    ones = torch.ones((batch_size, batch_size), device=z.device, dtype=z.dtype)
    center = eye - ones / batch_size

    kz_centered = center @ kernel_z @ center
    ky_centered = center @ kernel_y @ center

    numerator = torch.sum(kz_centered * ky_centered)
    denominator = (
        torch.norm(kz_centered, p="fro")
        * torch.norm(ky_centered, p="fro")
        + eps
    )

    return numerator / denominator


def orthogonality_loss(z_p, z_c):
    z_p_n = F.normalize(z_p, p=2, dim=1)
    z_c_n = F.normalize(z_c, p=2, dim=1)

    return torch.mean(torch.sum(z_p_n * z_c_n, dim=1) ** 2)


def zc_norm_loss(z_c, target):
    norms = torch.norm(z_c, p=2, dim=1)

    return torch.mean((norms - target) ** 2)


def move_batch(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def run_basic_validation(model, loader, device, args):
    model.eval()

    total = 0
    persona_correct = 0
    content_correct = 0

    sums = {
        "persona_loss": 0.0,
        "content_loss": 0.0,
        "hsic_loss": 0.0,
        "orth_loss": 0.0,
        "zc_norm_loss": 0.0,
        "total_loss": 0.0,
        "zc_norm_sum": 0.0,
    }

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)

            out = model(batch["input_ids"], batch["attention_mask"])

            persona_loss = F.cross_entropy(out["persona_logits"], batch["persona_label"])
            content_loss = F.cross_entropy(out["content_logits"], batch["content_label"])
            hsic_loss = normalized_hsic_rbf_delta(
                out["z_c_normalized"],
                batch["persona_label"],
                sigma=args.hsic_sigma,
            )
            orth_loss_value = orthogonality_loss(out["z_p"], out["z_c"])
            zc_norm_loss_value = zc_norm_loss(out["z_c"], args.zc_norm_target)

            total_loss = (
                persona_loss
                + args.lambda_content * content_loss
                + args.lambda_hsic * hsic_loss
                + args.lambda_orth * orth_loss_value
                + args.lambda_zc_norm * zc_norm_loss_value
            )

            batch_size = batch["persona_label"].size(0)
            total += batch_size

            persona_correct += (
                out["persona_logits"].argmax(dim=1) == batch["persona_label"]
            ).sum().item()

            content_correct += (
                out["content_logits"].argmax(dim=1) == batch["content_label"]
            ).sum().item()

            sums["persona_loss"] += persona_loss.item() * batch_size
            sums["content_loss"] += content_loss.item() * batch_size
            sums["hsic_loss"] += hsic_loss.item() * batch_size
            sums["orth_loss"] += orth_loss_value.item() * batch_size
            sums["zc_norm_loss"] += zc_norm_loss_value.item() * batch_size
            sums["total_loss"] += total_loss.item() * batch_size
            sums["zc_norm_sum"] += torch.norm(out["z_c"], p=2, dim=1).sum().item()

    result = {
        key: value / max(total, 1)
        for key, value in sums.items()
    }

    result["persona_accuracy"] = persona_correct / max(total, 1)
    result["content_accuracy"] = content_correct / max(total, 1)
    result["zc_norm_mean"] = result.pop("zc_norm_sum")

    return result


def extract_representations(model, dataset, tokenizer, indices, batch_size, max_length, device):
    subset = [dataset[int(i)] for i in indices]

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=Collator(tokenizer, max_length),
        num_workers=2,
        pin_memory=True,
    )

    model.eval()

    h_values = []
    zc_values = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)

            out = model(batch["input_ids"], batch["attention_mask"])

            h_values.append(out["h"].detach().cpu().numpy())
            zc_values.append(out["z_c_normalized"].detach().cpu().numpy())

    return np.concatenate(h_values, axis=0), np.concatenate(zc_values, axis=0)


def run_probe_suite(x_train, y_train, x_val, y_val):
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    results = {}

    ridge = RidgeClassifier()
    ridge.fit(x_train_scaled, y_train)
    results["RidgeClassifier"] = float(
        accuracy_score(y_val, ridge.predict(x_val_scaled))
    )

    logreg = LogisticRegression(
        max_iter=700,
        solver="lbfgs",
        n_jobs=-1,
        multi_class="auto",
    )
    logreg.fit(x_train_scaled, y_train)
    results["LogisticRegression"] = float(
        accuracy_score(y_val, logreg.predict(x_val_scaled))
    )

    results["MaxAccuracy"] = max(
        results["RidgeClassifier"],
        results["LogisticRegression"],
    )

    return results


def run_external_eval(
    model,
    train_dataset,
    val_dataset,
    tokenizer,
    args,
    device,
    train_samples,
    val_samples,
    seed_offset,
):
    train_indices = sample_indices(
        len(train_dataset),
        train_samples,
        args.seed + seed_offset,
    )

    val_indices = sample_indices(
        len(val_dataset),
        val_samples,
        args.seed + seed_offset + 1000,
    )

    h_train, zc_train = extract_representations(
        model,
        train_dataset,
        tokenizer,
        train_indices,
        args.probe_batch_size,
        args.max_length,
        device,
    )

    h_val, zc_val = extract_representations(
        model,
        val_dataset,
        tokenizer,
        val_indices,
        args.probe_batch_size,
        args.max_length,
        device,
    )

    y_persona_train = train_dataset.persona_labels[train_indices]
    y_persona_val = val_dataset.persona_labels[val_indices]

    y_content_train = train_dataset.content_labels[train_indices]
    y_content_val = val_dataset.content_labels[val_indices]

    raw_persona_probe = run_probe_suite(
        h_train,
        y_persona_train,
        h_val,
        y_persona_val,
    )

    normzc_persona_probe = run_probe_suite(
        zc_train,
        y_persona_train,
        zc_val,
        y_persona_val,
    )

    raw_content_probe = run_probe_suite(
        h_train,
        y_content_train,
        h_val,
        y_content_val,
    )

    normzc_content_probe = run_probe_suite(
        zc_train,
        y_content_train,
        zc_val,
        y_content_val,
    )

    zc_norms = np.linalg.norm(zc_val, axis=1)

    raw_leakage = raw_persona_probe["MaxAccuracy"]
    normzc_leakage = normzc_persona_probe["MaxAccuracy"]

    raw_content = raw_content_probe["MaxAccuracy"]
    normzc_content = normzc_content_probe["MaxAccuracy"]

    return {
        "probe_train_size": int(len(train_indices)),
        "probe_val_size": int(len(val_indices)),
        "raw_persona_probe": raw_persona_probe,
        "normzc_persona_probe": normzc_persona_probe,
        "raw_content_probe": raw_content_probe,
        "normzc_content_probe": normzc_content_probe,
        "raw_encoder_leakage_accuracy": raw_leakage,
        "normalized_zc_leakage_accuracy": normzc_leakage,
        "leakage_reduction_vs_raw": raw_leakage - normzc_leakage,
        "raw_content_accuracy": raw_content,
        "normalized_zc_content_accuracy": normzc_content,
        "content_retention_vs_raw": normzc_content / raw_content if raw_content > 0 else math.nan,
        "normalized_zc_norm_mean": float(zc_norms.mean()),
        "normalized_zc_norm_std": float(zc_norms.std()),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)

    parser.add_argument("--trial", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-name", required=True)

    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--freeze-layers", type=int, required=True)

    parser.add_argument("--lambda-hsic", type=float, required=True)
    parser.add_argument("--lambda-content", type=float, default=0.40)
    parser.add_argument("--lambda-orth", type=float, default=0.005)
    parser.add_argument("--lambda-zc-norm", type=float, default=0.010)
    parser.add_argument("--zc-norm-target", type=float, default=1.0)
    parser.add_argument("--hsic-sigma", type=float, default=1.0)

    parser.add_argument("--num-content-classes", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--probe-train-samples", type=int, default=30000)
    parser.add_argument("--probe-val-samples", type=int, default=10000)
    parser.add_argument("--epoch-probe-train-samples", type=int, default=5000)
    parser.add_argument("--epoch-probe-val-samples", type=int, default=2000)
    parser.add_argument("--probe-batch-size", type=int, default=256)

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    train_records = load_records(find_split_file(args.data_dir, "train"))
    val_records = load_records(find_split_file(args.data_dir, "val"))

    train_content_labels = load_content_labels(args.labels_dir, "train")
    val_content_labels = load_content_labels(args.labels_dir, "val")

    train_dataset = PersonaContentDataset(train_records, train_content_labels)
    val_dataset = PersonaContentDataset(val_records, val_content_labels)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=Collator(tokenizer, args.max_length),
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=Collator(tokenizer, args.max_length),
        num_workers=2,
        pin_memory=True,
    )

    model = HSICDisentangleModel(
        model_name=args.model_name,
        num_persona_classes=args.k,
        num_content_classes=args.num_content_classes,
        freeze_layers=args.freeze_layers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []
    best_score = -1e18
    best_epoch = None

    print("=" * 80)
    print("Final component ablation — Stage A")
    print("Trial:", args.trial)
    print("Model:", args.model_key)
    print("Variant:", args.variant)
    print("lambda_hsic:", args.lambda_hsic)
    print("Device:", device)
    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0

        train_sums = {
            "persona_loss": 0.0,
            "content_loss": 0.0,
            "hsic_loss": 0.0,
            "orth_loss": 0.0,
            "zc_norm_loss": 0.0,
            "total_loss": 0.0,
            "zc_norm_sum": 0.0,
        }

        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model(batch["input_ids"], batch["attention_mask"])

            persona_loss = F.cross_entropy(out["persona_logits"], batch["persona_label"])
            content_loss = F.cross_entropy(out["content_logits"], batch["content_label"])

            hsic_loss = normalized_hsic_rbf_delta(
                out["z_c_normalized"],
                batch["persona_label"],
                sigma=args.hsic_sigma,
            )

            orth_loss_value = orthogonality_loss(out["z_p"], out["z_c"])
            zc_norm_loss_value = zc_norm_loss(out["z_c"], args.zc_norm_target)

            total_loss = (
                persona_loss
                + args.lambda_content * content_loss
                + args.lambda_hsic * hsic_loss
                + args.lambda_orth * orth_loss_value
                + args.lambda_zc_norm * zc_norm_loss_value
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = batch["persona_label"].size(0)
            total += batch_size

            train_sums["persona_loss"] += persona_loss.item() * batch_size
            train_sums["content_loss"] += content_loss.item() * batch_size
            train_sums["hsic_loss"] += hsic_loss.item() * batch_size
            train_sums["orth_loss"] += orth_loss_value.item() * batch_size
            train_sums["zc_norm_loss"] += zc_norm_loss_value.item() * batch_size
            train_sums["total_loss"] += total_loss.item() * batch_size
            train_sums["zc_norm_sum"] += torch.norm(out["z_c"], p=2, dim=1).sum().item()

        train_record = {
            f"train_{key}": value / max(total, 1)
            for key, value in train_sums.items()
        }

        train_record["train_zc_norm_mean"] = train_record.pop("train_zc_norm_sum")

        val_record = {
            f"val_{key}": value
            for key, value in run_basic_validation(model, val_loader, device, args).items()
        }

        epoch_external = run_external_eval(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            args=args,
            device=device,
            train_samples=args.epoch_probe_train_samples,
            val_samples=args.epoch_probe_val_samples,
            seed_offset=17,
        )

        # Final locked checkpoint-selection rule.
        # Same privacy-utility criterion for every ablation.
        score = (
            epoch_external["normalized_zc_content_accuracy"]
            - epoch_external["normalized_zc_leakage_accuracy"]
            + 0.25 * epoch_external["leakage_reduction_vs_raw"]
        )

        record = {
            "epoch": epoch,
            "trial": args.trial,
            "model_key": args.model_key,
            "variant": args.variant,
            "lambda_hsic": args.lambda_hsic,
            **train_record,
            **val_record,
            "epoch_probe_raw_leakage": epoch_external["raw_encoder_leakage_accuracy"],
            "epoch_probe_normzc_leakage": epoch_external["normalized_zc_leakage_accuracy"],
            "epoch_probe_leakage_reduction_vs_raw": epoch_external["leakage_reduction_vs_raw"],
            "epoch_probe_normzc_content_accuracy": epoch_external["normalized_zc_content_accuracy"],
            "epoch_probe_content_retention_vs_raw": epoch_external["content_retention_vs_raw"],
            "selection_score": score,
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            args.output_dir / "training_history_stage_a.csv",
            index=False,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_record['train_total_loss']:.4f} | "
            f"val_persona={val_record['val_persona_accuracy']:.4f} | "
            f"val_content={val_record['val_content_accuracy']:.4f} | "
            f"mini_leak={epoch_external['normalized_zc_leakage_accuracy']:.4f} | "
            f"mini_content={epoch_external['normalized_zc_content_accuracy']:.4f} | "
            f"hsic={val_record['val_hsic_loss']:.6f} | "
            f"zc_norm={val_record['val_zc_norm_mean']:.4f} | "
            f"score={score:.4f}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "record": record,
                },
                args.output_dir / "best_tradeoff_model.pt",
            )

    if not (args.output_dir / "best_tradeoff_model.pt").exists():
        raise RuntimeError("No best checkpoint was saved.")

    checkpoint = torch.load(args.output_dir / "best_tradeoff_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    final_external = run_external_eval(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        args=args,
        device=device,
        train_samples=args.probe_train_samples,
        val_samples=args.probe_val_samples,
        seed_offset=999,
    )

    final_val = run_basic_validation(model, val_loader, device, args)

    final_metrics = {
        "phase": "final_component_ablation_stage_a",
        "trial": args.trial,
        "variant": args.variant,
        "model_key": args.model_key,
        "model_name": args.model_name,
        "k": args.k,
        "seed": args.seed,
        "freeze_layers": args.freeze_layers,
        "lambda_hsic": args.lambda_hsic,
        "lambda_content": args.lambda_content,
        "lambda_orth": args.lambda_orth,
        "lambda_zc_norm": args.lambda_zc_norm,
        "zc_norm_target": args.zc_norm_target,
        "hsic_sigma": args.hsic_sigma,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "val_persona_accuracy": final_val["persona_accuracy"],
        "val_content_head_accuracy": final_val["content_accuracy"],
        "val_hsic_loss": final_val["hsic_loss"],
        "val_zc_norm_mean": final_val["zc_norm_mean"],
        "raw_encoder_leakage_accuracy": final_external["raw_encoder_leakage_accuracy"],
        "normalized_zc_leakage_accuracy": final_external["normalized_zc_leakage_accuracy"],
        "leakage_reduction_vs_raw": final_external["leakage_reduction_vs_raw"],
        "raw_content_accuracy": final_external["raw_content_accuracy"],
        "normalized_zc_content_accuracy": final_external["normalized_zc_content_accuracy"],
        "content_retention_vs_raw": final_external["content_retention_vs_raw"],
        "normalized_zc_norm_mean": final_external["normalized_zc_norm_mean"],
        "normalized_zc_norm_std": final_external["normalized_zc_norm_std"],
        "probe_train_size": final_external["probe_train_size"],
        "probe_val_size": final_external["probe_val_size"],
    }

    pd.DataFrame([final_metrics]).to_csv(
        args.output_dir / "final_metrics_stage_a_val.csv",
        index=False,
    )

    payload = {
        "final_metrics": final_metrics,
        "final_external_eval": final_external,
        "final_validation": final_val,
        "history": history,
    }

    (args.output_dir / "evaluation_metrics_stage_a_val.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("=" * 80)
    print("Final Stage-A run complete")
    print(json.dumps(final_metrics, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    main()
