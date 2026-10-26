from pathlib import Path
import hashlib
import torch

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

EXCLUDE = [
    TAI / "E9_architecture_family_generalization",
    TAI / "E10_component_ablation_architecture_generalization",
    TAI / "E11_current_advv2_component_ablation_architecture_family",
    TAI / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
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


def excluded(path):
    s = str(path.resolve())
    return any(
        s.startswith(str(x.resolve()))
        for x in EXCLUDE
    )


files = []

for pattern in [
    "*.pt",
    "*.pth",
]:
    for p in ROOT.rglob(pattern):
        if excluded(p):
            continue
        files.append(p)


print("=" * 150)
print("E12_04 — CANDIDATE PRE-E9 DISTILBERT FULL REFERENCES")
print("=" * 150)

shown = 0

for p in sorted(set(files)):

    name = p.name.lower()
    path_text = str(p).lower()

    likely = any(
        token in path_text
        for token in [
            "adaptive",
            "adv_v2",
            "adv-v2",
            "final",
            "stage2",
        ]
    )

    if not likely:
        continue

    try:
        d = load(p)
    except Exception:
        continue

    if not isinstance(d, dict):
        continue

    seed = d.get(
        "seed",
        d.get("model_seed"),
    )

    epoch = d.get("epoch")

    # Focus on final/current-like endpoints.
    if str(seed) not in {"42", "43", "44"}:
        continue

    keys = set(d.keys())

    has_relevant_state = (
        "model_state_dict" in keys
        or "content_extractor_state_dict" in keys
        or "gate_logits" in keys
    )

    if not has_relevant_state:
        continue

    print("-" * 150)
    print("PATH   :", p)
    print("SHA256 :", sha256(p))
    print("SEED   :", seed)
    print("EPOCH  :", epoch)

    for k in [
        "condition",
        "ablation_mode",
        "adaptive_critic",
        "adversarial_objective_active",
        "gate_trainable",
        "validation_used_for_selection",
        "legacy_test_used",
        "post_test_retuning",
    ]:
        if k in d:
            print(f"{k:34s}:", d[k])

    print(
        "HAS model_state_dict             :",
        "model_state_dict" in keys,
    )
    print(
        "HAS wp_state_dict                :",
        "wp_state_dict" in keys,
    )
    print(
        "HAS content_extractor_state_dict :",
        "content_extractor_state_dict" in keys,
    )
    print(
        "HAS gate_logits                  :",
        "gate_logits" in keys,
    )

    args = d.get("args")

    if isinstance(args, dict):
        for k in [
            "teacher_checkpoint",
            "gate_checkpoint",
            "critic_checkpoint",
            "epochs",
            "lambda_adv",
            "lambda_ref",
            "lambda_zc_norm",
        ]:
            if k in args:
                print(f"ARG {k:30s}:", args[k])

    shown += 1

print("-" * 150)
print("CANDIDATES SHOWN:", shown)
print("=" * 150)
