from pathlib import Path
import hashlib
import torch

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E3 = (
    ROOT
    / "tai_experiments"
    / "E3_component_ablations"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)
    return h.hexdigest()

def load(path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )

files = sorted(
    list(E3.rglob("*.pt"))
    + list(E3.rglob("*.pth"))
)

print("=" * 150)
print("E12_01 — E3 CHECKPOINT INVENTORY")
print("=" * 150)
print("TOTAL PT/PTH FILES:", len(files))

rows = []

for p in files:

    try:
        x = load(p)
    except Exception:
        continue

    if not isinstance(x, dict):
        continue

    seed = x.get(
        "seed",
        x.get("model_seed"),
    )

    variant = (
        x.get("ablation_mode")
        or x.get("e3_ablation")
        or x.get("ablation")
        or x.get("variant")
    )

    epoch = x.get("epoch")

    if (
        str(seed) in {"42", "43", "44"}
        and variant in {
            "full",
            "no_adv",
            "fixed_critic",
            "no_ref",
            "frozen_gate",
            "no_norm",
        }
    ):
        rows.append(
            (p, x, seed, variant, epoch)
        )

for p, x, seed, variant, epoch in rows:

    print("-" * 150)
    print("PATH    :", p)
    print("SHA256  :", sha256(p))
    print("SEED    :", seed)
    print("VARIANT :", variant)
    print("EPOCH   :", epoch)

    args = x.get("args", {})

    for key in [
        "epochs",
        "batch_size",
        "max_length",
        "gate_lr",
        "content_lr",
        "critic_lr",
        "critic_steps",
        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
        "zc_norm_target",
        "teacher_checkpoint",
        "gate_checkpoint",
        "critic_checkpoint",
        "output_dir",
    ]:
        if key in args:
            print(
                f"ARG {key:24s}:",
                args[key],
            )

    for key in [
        "adaptive_critic",
        "adversarial_objective_active",
        "gate_trainable",
        "effective_lambda_adv",
        "effective_lambda_ref",
        "effective_lambda_norm",
    ]:
        if key in x:
            print(
                f"{key:30s}:",
                x[key],
            )

    print(
        "HAS model_state_dict  :",
        "model_state_dict" in x,
    )

print("-" * 150)
print("MATCHING E3 CHECKPOINTS:", len(rows))

epoch3 = [
    r
    for r in rows
    if int(r[4] or -1) == 3
]

print("MATCHING EPOCH-3 CHECKPOINTS:", len(epoch3))

counts = {}

for _, _, seed, variant, epoch in epoch3:
    counts[
        (variant, int(seed))
    ] = (
        counts.get(
            (variant, int(seed)),
            0,
        )
        + 1
    )

print("UNIQUE VARIANT×SEED EPOCH3 CELLS:", len(counts))

duplicates = {
    k: v
    for k, v in counts.items()
    if v != 1
}

print("NON-UNIQUE CELLS:", duplicates)

print("=" * 150)
