#!/usr/bin/env python3

from pathlib import Path
import hashlib
import re


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E3 = (
    ROOT
    / "tai_experiments"
    / "E3_component_ablations"
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

E6 = (
    ROOT
    / "tai_experiments"
    / "E6_generalization_robustness"
    / "scripts"
    / "E6_05_stage2_ablation_V001.py"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def print_blocks(
    path,
    title,
    patterns,
    before=5,
    after=12,
):

    lines = path.read_text(
        errors="ignore"
    ).splitlines()

    compiled = [
        re.compile(p, re.I)
        for p in patterns
    ]

    hits = []

    for i, line in enumerate(lines):

        if any(
            p.search(line)
            for p in compiled
        ):
            hits.append(i)

    wanted = set()

    for i in hits:

        for j in range(
            max(0, i - before),
            min(len(lines), i + after + 1),
        ):
            wanted.add(j)

    print()
    print("=" * 150)
    print(title)
    print("=" * 150)
    print("PATH   :", path)
    print("SHA256 :", sha256_file(path))
    print()

    previous = None

    for j in sorted(wanted):

        if (
            previous is not None
            and
            j > previous + 1
        ):
            print("...")

        print(
            f"{j+1:5d}: {lines[j]}"
        )

        previous = j


# ----------------------------------------------------------------------
# E6: exact ablation semantics
# ----------------------------------------------------------------------

print_blocks(
    E6,
    "E6 — EXACT CURRENT ABLATION BRANCHES",
    [
        r'args\.ablation\s*==\s*"NOADV"',
        r'args\.ablation\s*==\s*"FIXEDCRITIC"',
        r'args\.ablation\s*==\s*"NOREF"',
        r'args\.ablation\s*==\s*"FROZENGATE"',
        r'args\.ablation\s*==\s*"NONORM"',
        r'critic_steps',
        r'lambda_adv',
        r'lambda_ref',
        r'lambda_zc_norm',
        r'gate_logits\.requires_grad',
    ],
    before=5,
    after=15,
)


# ----------------------------------------------------------------------
# E3: exact canonical DistilBERT ablation semantics
# ----------------------------------------------------------------------

print_blocks(
    E3,
    "E3 — EXACT CANONICAL ABLATION SEMANTICS",
    [
        r'ablation_mode',
        r'adaptive_critic',
        r'adversarial_objective_active',
        r'gate_trainable',
        r'effective_lambda_adv',
        r'effective_lambda_ref',
        r'effective_lambda_norm',
    ],
    before=5,
    after=15,
)


# ----------------------------------------------------------------------
# E9: exact architecture-generic model initialization / paths
# ----------------------------------------------------------------------

print_blocks(
    E9,
    "E9 — MODEL / ARTIFACT INITIALIZATION",
    [
        r'gate_checkpoint',
        r'critic_checkpoint',
        r'content_checkpoint',
        r'load_checkpoint',
        r'load_state_dict',
        r'gate_logits',
        r'ContentExtractor',
        r'ContentClassifier',
        r'LinearPersonaCritic',
        r'FrozenRepresentationDataset',
        r'input_transform',
        r'input_scale',
    ],
    before=6,
    after=16,
)


# ----------------------------------------------------------------------
# E9: optimizer definitions
# ----------------------------------------------------------------------

print_blocks(
    E9,
    "E9 — OPTIMIZERS / TRAINABLE PARAMETERS",
    [
        r'AdamW',
        r'gate_optimizer',
        r'content_optimizer',
        r'critic_optimizer',
        r'requires_grad',
        r'gate_lr',
        r'content_lr',
        r'critic_lr',
        r'weight_decay',
    ],
    before=6,
    after=18,
)


# ----------------------------------------------------------------------
# E9: critic update
# ----------------------------------------------------------------------

print_blocks(
    E9,
    "E9 — ADAPTIVE CRITIC UPDATE",
    [
        r'critic_steps',
        r'critic_optimizer\.zero_grad',
        r'critic_loss',
        r'critic_ce',
        r'\.detach\(',
        r'critic_optimizer\.step',
    ],
    before=8,
    after=20,
)


# ----------------------------------------------------------------------
# E9: main model objective / update
# ----------------------------------------------------------------------

print_blocks(
    E9,
    "E9 — MAIN ADV-v2 OBJECTIVE / UPDATE",
    [
        r'content_ce',
        r'norm_loss',
        r'ref_loss',
        r'adv_ce',
        r'main_loss',
        r'lambda_adv',
        r'lambda_ref',
        r'lambda_zc_norm',
        r'backward',
        r'clip_grad_norm',
    ],
    before=8,
    after=22,
)


# ----------------------------------------------------------------------
# E9: 3-epoch checkpointing / output
# ----------------------------------------------------------------------

print_blocks(
    E9,
    "E9 — CHECKPOINT SAVE / FINAL ENDPOINT",
    [
        r'torch\.save',
        r'selected_adaptive',
        r'epoch_metrics',
        r'validation_used_for_selection',
        r'post_test_retuning',
        r'legacy_test_used',
    ],
    before=8,
    after=22,
)


print()
print("=" * 150)
print("FINAL: E11 EXACT TRAINING LOGIC EXTRACTION PASS")
print("TRAINING EXECUTED : FALSE")
print("FILES MODIFIED    : FALSE")
print("PROJECT2 USED     : FALSE")
print("=" * 150)
