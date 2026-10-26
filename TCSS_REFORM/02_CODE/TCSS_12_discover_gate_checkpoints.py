from pathlib import Path
import re
import json
import torch
import numpy as np

ROOT = Path("/data/mtech/Varun/Project3/adv_v2_persona_subspace_distilbert_k200")
OUT = ROOT / "TCSS_REFORM/03_RESULTS/TCSS_12_ALPHA"
OUT.mkdir(parents=True, exist_ok=True)

# Search experiment/checkpoint areas but skip the new TCSS result directory itself.
SEARCH_ROOTS = [
    ROOT / "outputs",
    ROOT / "tai_experiments",
    ROOT / "TCSS_REFORM/08_CHECKPOINTS",
]

EXTS = {".pt", ".pth", ".ckpt"}

# Gate-related state-dict key patterns.
# We intentionally avoid treating arbitrary 128-D biases as gate vectors.
GATE_PATTERNS = [
    re.compile(r"(^|\.)(gate_logits|gate_logit)(\.|$)", re.I),
    re.compile(r"(^|\.)(gate\.logits)(\.|$)", re.I),
    re.compile(r"(^|\.)(gates?)(\.|$)", re.I),
    re.compile(r"(^|\.)(alpha_logits?)(\.|$)", re.I),
]

def looks_gate_key(key):
    s = str(key)
    return any(p.search(s) for p in GATE_PATTERNS)

def collect_tensors(obj, prefix=""):
    """Recursively collect tensor-like state entries."""
    found = []

    if torch.is_tensor(obj):
        found.append((prefix, obj))

    elif isinstance(obj, dict):
        for k, v in obj.items():
            new_prefix = f"{prefix}.{k}" if prefix else str(k)
            found.extend(collect_tensors(v, new_prefix))

    return found

def infer_seed(path):
    s = str(path).lower()
    patterns = [
        r"seed[_\-]?(\d+)",
        r"\bs(\d{2})\b",
        r"[_\-](42|43|44)(?:[_\-.]|$)",
    ]
    for p in patterns:
        m = re.search(p, s)
        if m:
            return int(m.group(1))
    return None

def infer_epoch(path):
    s = str(path).lower()
    for p in [r"epoch[_\-]?(\d+)", r"\bep[_\-]?(\d+)"]:
        m = re.search(p, s)
        if m:
            return int(m.group(1))
    return None

def infer_arch(path):
    s = str(path).lower()
    if "distilbert" in s:
        return "DistilBERT"
    if "gpt2" in s or "gpt-2" in s:
        return "GPT2"
    if "bart" in s:
        return "BART"
    if "deberta" in s:
        return "DeBERTa"
    if re.search(r"(^|[/_\-])bert([/_\-]|$)", s):
        return "BERT"
    return "UNKNOWN"

def infer_stage(path):
    s = str(path).lower()
    if "gate" in s and "final" not in s and "refine" not in s:
        return "GATE"
    if "final" in s or "refine" in s or "full" in s:
        return "FINAL"
    if "critic" in s:
        return "CRITIC"
    return "UNKNOWN"

rows = []
errors = []

files = []
for sr in SEARCH_ROOTS:
    if not sr.exists():
        continue
    files.extend(
        p for p in sr.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS
    )

files = sorted(set(files))

print(f"Scanning {len(files)} checkpoint-like files...")

for idx, path in enumerate(files, 1):
    try:
        # weights_only=False is needed because historical checkpoints may
        # contain metadata dictionaries in addition to tensors.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        tensors = collect_tensors(ckpt)

        for key, tensor in tensors:
            if not looks_gate_key(key):
                continue

            x = tensor.detach().cpu().float().reshape(-1)

            # Canonical gate should have 128 entries.
            if x.numel() != 128:
                continue

            # Most historical checkpoints store logits g.
            # If a tensor is already entirely inside [0,1] and its name
            # explicitly contains alpha, treat it as alpha directly.
            if "alpha" in key.lower() and torch.all((x >= 0) & (x <= 1)):
                alpha = x.numpy()
                representation = "alpha"
            else:
                alpha = torch.sigmoid(x).numpy()
                representation = "logits_to_sigmoid"

            q = np.quantile(alpha, [0, .05, .25, .50, .75, .95, 1])

            row = {
                "path": str(path),
                "relative_path": str(path.relative_to(ROOT)),
                "key": key,
                "arch": infer_arch(path),
                "seed": infer_seed(path),
                "epoch_from_path": infer_epoch(path),
                "stage_from_path": infer_stage(path),
                "stored_as": representation,
                "n": int(alpha.size),
                "alpha_mean": float(alpha.mean()),
                "alpha_std": float(alpha.std(ddof=1)),
                "alpha_min": float(alpha.min()),
                "alpha_q05": float(q[1]),
                "alpha_q25": float(q[2]),
                "alpha_median": float(q[3]),
                "alpha_q75": float(q[4]),
                "alpha_q95": float(q[5]),
                "alpha_max": float(alpha.max()),
                "n_lt_001": int((alpha < 0.01).sum()),
                "n_lt_005": int((alpha < 0.05).sum()),
                "n_gt_050": int((alpha > 0.50).sum()),
                "n_gt_090": int((alpha > 0.90).sum()),
                "alpha_values": [float(v) for v in alpha],
            }
            rows.append(row)

    except Exception as e:
        errors.append({
            "path": str(path),
            "error": repr(e)
        })

# Sort to make inspection easier.
rows.sort(
    key=lambda r: (
        r["arch"],
        999 if r["seed"] is None else r["seed"],
        r["stage_from_path"],
        999 if r["epoch_from_path"] is None else r["epoch_from_path"],
        r["relative_path"],
        r["key"],
    )
)

json_path = OUT / "gate_checkpoint_discovery.json"
json_path.write_text(json.dumps(rows, indent=2))

err_path = OUT / "gate_checkpoint_discovery_errors.json"
err_path.write_text(json.dumps(errors, indent=2))

# Compact TSV for inspection.
tsv_path = OUT / "gate_checkpoint_discovery.tsv"
cols = [
    "arch",
    "seed",
    "stage_from_path",
    "epoch_from_path",
    "alpha_mean",
    "alpha_std",
    "alpha_min",
    "alpha_median",
    "alpha_max",
    "n_lt_005",
    "n_gt_050",
    "relative_path",
    "key",
]

with tsv_path.open("w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append(f"{v:.8f}")
            elif v is None:
                vals.append("")
            else:
                vals.append(str(v))
        f.write("\t".join(vals) + "\n")

print()
print("=== TCSS-12 GATE CHECKPOINT DISCOVERY ===")
print(f"checkpoint_files_scanned = {len(files)}")
print(f"gate_vectors_found       = {len(rows)}")
print(f"load_errors              = {len(errors)}")
print()

for r in rows:
    print(
        f"{r['arch']:10s} "
        f"seed={str(r['seed']):>4s} "
        f"stage={r['stage_from_path']:7s} "
        f"ep={str(r['epoch_from_path']):>4s} "
        f"mean={r['alpha_mean']:.6f} "
        f"min={r['alpha_min']:.6f} "
        f"med={r['alpha_median']:.6f} "
        f"max={r['alpha_max']:.6f}"
    )
    print(f"  {r['relative_path']}")
    print(f"  key={r['key']}")

print()
print(f"WROTE {tsv_path}")
print(f"WROTE {json_path}")
print(f"WROTE {err_path}")

if not rows:
    print()
    print("WARNING: No 128-D gate tensor was automatically identified.")
    print("This does NOT mean the gate is absent; checkpoint keys may use another name.")
