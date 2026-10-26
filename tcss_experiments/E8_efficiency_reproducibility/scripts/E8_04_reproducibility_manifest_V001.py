#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

try:
    import transformers
except Exception:
    transformers = None

try:
    import sklearn
except Exception:
    sklearn = None


# ============================================================
# Paths
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E6 = TAI / "E6_generalization_robustness"
E8 = TAI / "E8_efficiency_reproducibility"

TABLES = E8 / "tables"
SUMMARY = E8 / "summary"
MANIFESTS = E8 / "manifests"

for p in [
    TABLES,
    SUMMARY,
    MANIFESTS,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


SEEDS = [42, 43, 44]


# ============================================================
# SHA256
# ============================================================

def sha256_file(path):

    path = Path(path)

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                16 * 1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def make_record(
    path,
    role,
    required=True,
    **extra,
):

    path = Path(path)

    record = {
        "role": role,
        "path": str(path),
        "required": required,
        "exists": path.exists(),
        **extra,
    }

    if not path.exists():

        record[
            "size_bytes"
        ] = None

        record[
            "sha256"
        ] = None

        if required:
            raise FileNotFoundError(
                path
            )

        return record

    record[
        "size_bytes"
    ] = int(
        path.stat().st_size
    )

    record[
        "sha256"
    ] = sha256_file(
        path
    )

    return record


# ============================================================
# Environment
# ============================================================

environment = {
    "python":
        sys.version.replace(
            "\n",
            " "
        ),

    "platform":
        platform.platform(),

    "machine":
        platform.machine(),

    "numpy":
        np.__version__,

    "torch":
        torch.__version__,

    "cuda_available":
        torch.cuda.is_available(),

    "cuda_version":
        torch.version.cuda,

    "cudnn_version":
        (
            torch.backends.cudnn.version()
            if torch.backends.cudnn.is_available()
            else None
        ),

    "transformers":
        (
            transformers.__version__
            if transformers is not None
            else None
        ),

    "sklearn":
        (
            sklearn.__version__
            if sklearn is not None
            else None
        ),
}


if torch.cuda.is_available():

    environment[
        "gpus"
    ] = []

    for i in range(
        torch.cuda.device_count()
    ):

        props = (
            torch.cuda
            .get_device_properties(i)
        )

        environment[
            "gpus"
        ].append(
            {
                "index":
                    i,

                "name":
                    props.name,

                "total_memory_bytes":
                    int(
                        props.total_memory
                    ),

                "compute_capability":
                    f"{props.major}.{props.minor}",
            }
        )


# ============================================================
# Git provenance
# ============================================================

git_info = {
    "is_git_repository": False,
    "commit": None,
    "branch": None,
    "working_tree_clean": None,
}


probe = subprocess.run(
    [
        "git",
        "-C",
        str(ROOT),
        "rev-parse",
        "--is-inside-work-tree",
    ],
    capture_output=True,
    text=True,
)

if (
    probe.returncode == 0
    and probe.stdout.strip() == "true"
):

    git_info[
        "is_git_repository"
    ] = True

    commit = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "rev-parse",
            "HEAD",
        ],
        capture_output=True,
        text=True,
    )

    branch = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "rev-parse",
            "--abbrev-ref",
            "HEAD",
        ],
        capture_output=True,
        text=True,
    )

    status = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "status",
            "--porcelain",
        ],
        capture_output=True,
        text=True,
    )

    if commit.returncode == 0:
        git_info[
            "commit"
        ] = commit.stdout.strip()

    if branch.returncode == 0:
        git_info[
            "branch"
        ] = branch.stdout.strip()

    if status.returncode == 0:
        git_info[
            "working_tree_clean"
        ] = (
            status.stdout.strip()
            == ""
        )


# ============================================================
# Canonical source scripts
# ============================================================

script_specs = [
    (
        ROOT
        / "training"
        / "train_stage1_persona_subspace.py",
        "Production Stage-1 trainer",
    ),

    (
        ROOT
        / "training"
        / "train_stage2_gate_only.py",
        "Production gate trainer",
    ),

    (
        ROOT
        / "training"
        / "train_stage2_linear_adv.py",
        "Production final Adv-v2 trainer",
    ),

    (
        E6
        / "scripts"
        / "E6_01_stage2_content_baseline_V001.py",
        "E6_01 content baseline trainer",
    ),

    (
        E6
        / "scripts"
        / "E6_01_stage2_gate_only_V001.py",
        "E6_01 gate trainer",
    ),

    (
        E6
        / "scripts"
        / "E6_01_linear_critic_V001.py",
        "E6_01 adaptive critic trainer",
    ),

    (
        E6
        / "scripts"
        / "E6_01_stage2_linear_adv_V001.py",
        "E6_01 final Adv-v2 trainer",
    ),

    (
        E6
        / "scripts"
        / "E6_01_build_backbone_representation_cache_V001.py",
        "E6_01 representation cache builder",
    ),

    (
        E6
        / "scripts"
        / "E6_05_stage2_ablation_V001.py",
        "E6_05 cross-backbone ablation trainer",
    ),
]


script_records = [
    make_record(
        path,
        role,
        required=False,
    )
    for path, role in script_specs
]


# ============================================================
# Canonical E1 train / validation split identity
# ============================================================

split_records = []


split_files = [
    "train_indices.npy",
    "val_indices.npy",
    "train_persona_labels.npy",
    "val_persona_labels.npy",
    "train_content_labels.npy",
    "val_content_labels.npy",
]


for seed in SEEDS:

    cache = (
        E1
        / "cache"
        / f"seed{seed}"
    )

    for filename in split_files:

        split_records.append(
            make_record(
                cache / filename,
                f"Canonical split/label artifact: {filename}",
                required=True,
                seed=seed,
                filename=filename,
            )
        )


# ============================================================
# Verify index hashes across seeds
# ============================================================

split_identity = {}


for filename in [
    "train_indices.npy",
    "val_indices.npy",
]:

    hashes = {}

    for seed in SEEDS:

        p = (
            E1
            / "cache"
            / f"seed{seed}"
            / filename
        )

        hashes[
            str(seed)
        ] = sha256_file(p)

    split_identity[
        filename
    ] = {
        "hashes":
            hashes,

        "identical_across_seeds":
            len(
                set(
                    hashes.values()
                )
            )
            == 1,
    }


# ============================================================
# BERT / DeBERTa canonical E6_01 checkpoint chain
#
# 2 backbones x 3 seeds x 5 stages = 30 checkpoints
# ============================================================

stage_checkpoint = {
    "STAGE1":
        "selected_persona_teacher.pt",

    "CONTENT":
        "selected_content_baseline.pt",

    "GATE":
        "selected_gate_teacher.pt",

    "CRITIC":
        "best_linear_critic.pt",

    "FINAL":
        "selected_linear_adv.pt",
}


checkpoint_records = []
command_records = []


for backbone in [
    "BERT",
    "DEBERTA",
]:

    for seed in SEEDS:

        for stage, filename in (
            stage_checkpoint.items()
        ):

            run = (
                E6
                / "runs"
                / (
                    f"RUN_E6_01_{backbone}_"
                    f"S{seed}_{stage}_V001"
                )
            )

            checkpoint_records.append(
                make_record(
                    run / filename,
                    (
                        f"{backbone} seed {seed} "
                        f"{stage} selected checkpoint"
                    ),
                    required=True,
                    backbone=backbone,
                    seed=seed,
                    stage=stage,
                )
            )

            command_records.append(
                make_record(
                    run / "command.txt",
                    (
                        f"{backbone} seed {seed} "
                        f"{stage} canonical command"
                    ),
                    required=True,
                    backbone=backbone,
                    seed=seed,
                    stage=stage,
                )
            )


# ============================================================
# Add six E6_01 representation-cache commands
#
# 30 stage commands + 6 cache commands = 36 commands
# ============================================================

for backbone in [
    "BERT",
    "DEBERTA",
]:

    for seed in SEEDS:

        run = (
            E6
            / "runs"
            / (
                f"RUN_E6_01_{backbone}_"
                f"S{seed}_REPCACHE_V001"
            )
        )

        command_records.append(
            make_record(
                run / "command.txt",
                (
                    f"{backbone} seed {seed} "
                    f"REPCACHE canonical command"
                ),
                required=True,
                backbone=backbone,
                seed=seed,
                stage="REPCACHE",
            )
        )


# ============================================================
# DistilBERT E1 cache manifests
# ============================================================

distil_manifest_records = []


for seed in SEEDS:

    p = (
        E1
        / "cache"
        / f"seed{seed}"
        / "cache_manifest.json"
    )

    distil_manifest_records.append(
        make_record(
            p,
            f"DistilBERT seed {seed} E1 cache manifest",
            required=True,
            backbone="DISTILBERT",
            seed=seed,
        )
    )


# ============================================================
# Protocol lock hashes
# ============================================================

protocol_records = []


for p in sorted(
    TAI.rglob(
        "*PROTOCOL_LOCK*.json"
    )
):

    try:
        rel = p.relative_to(TAI)
    except Exception:
        continue

    protocol_records.append(
        make_record(
            p,
            "Experiment protocol lock",
            required=False,
            relative_path=str(rel),
        )
    )


# ============================================================
# Frozen Adv-v2 production configuration
# ============================================================

production_config = {
    "persona_dimension":
        128,

    "content_dimension":
        128,

    "persona_classes":
        200,

    "content_classes":
        50,

    "max_length":
        128,

    "batch_size":
        64,

    "gate_lr":
        1e-3,

    "content_lr":
        1e-4,

    "critic_lr":
        3e-3,

    "critic_steps":
        5,

    "weight_decay":
        0.01,

    "grad_clip":
        1.0,

    "lambda_ref":
        0.2,

    "lambda_zc_norm":
        0.1,

    "lambda_adv":
        0.4,

    "zc_norm_target":
        1.0,

    "final_epochs":
        3,

    "probe_train_samples":
        5000,

    "probe_val_samples":
        2000,

    "probe_seed_offset":
        17,

    "hard_orthogonal_retraction":
        True,

    "soft_basis_penalty_in_production":
        False,

    "adversarial_training":
        (
            "Alternating adaptive linear critic "
            "with negative adversarial CE; "
            "not literal GRL."
        ),
}


# ============================================================
# Save CSV manifests
# ============================================================

pd.DataFrame(
    script_records
).to_csv(
    TABLES
    / "E8_04_SCRIPT_SHA256_V001.csv",
    index=False,
)


pd.DataFrame(
    split_records
).to_csv(
    TABLES
    / "E8_04_SPLIT_LABEL_SHA256_V001.csv",
    index=False,
)


pd.DataFrame(
    checkpoint_records
).to_csv(
    TABLES
    / "E8_04_CANONICAL_CHECKPOINT_SHA256_V001.csv",
    index=False,
)


pd.DataFrame(
    command_records
).to_csv(
    TABLES
    / "E8_04_CANONICAL_COMMAND_SHA256_V001.csv",
    index=False,
)


pd.DataFrame(
    protocol_records
).to_csv(
    TABLES
    / "E8_04_PROTOCOL_SHA256_V001.csv",
    index=False,
)


# ============================================================
# Main reproducibility manifest
# ============================================================

manifest = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_04",

    "name":
        "reproducibility_and_provenance",

    "version":
        "V001",

    "status":
        "DONE",

    "hash_algorithm":
        "SHA256",

    "environment":
        environment,

    "git":
        git_info,

    "production_configuration":
        production_config,

    "canonical_scripts":
        script_records,

    "canonical_split_and_labels":
        split_records,

    "split_identity":
        split_identity,

    "canonical_E6_01_checkpoints":
        checkpoint_records,

    "canonical_E6_01_commands":
        command_records,

    "distilbert_E1_cache_manifests":
        distil_manifest_records,

    "protocol_locks":
        protocol_records,

    "canonical_checkpoint_count":
        len(
            checkpoint_records
        ),

    "canonical_command_count":
        len(
            command_records
        ),

    "split_label_record_count":
        len(
            split_records
        ),

    "script_record_count":
        len(
            script_records
        ),

    "protocol_record_count":
        len(
            protocol_records
        ),

    "model_retrained":
        False,

    "hyperparameter_retuning":
        False,

    "test_split_used":
        False,
}


manifest_path = (
    MANIFESTS
    / "E8_04_REPRODUCIBILITY_MANIFEST_V001.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
    )
    + "\n"
)


manifest_sha = sha256_file(
    manifest_path
)


digest_path = (
    MANIFESTS
    / "E8_04_REPRODUCIBILITY_MANIFEST_V001.sha256.json"
)

digest_path.write_text(
    json.dumps(
        {
            "manifest":
                str(
                    manifest_path
                ),

            "sha256":
                manifest_sha,
        },
        indent=2,
    )
    + "\n"
)


# ============================================================
# Hard audit
# ============================================================

assert len(
    checkpoint_records
) == 30

assert len(
    command_records
) == 36

assert len(
    split_records
) == 18

assert all(
    r[
        "exists"
    ]
    for r in checkpoint_records
)

assert all(
    r[
        "exists"
    ]
    for r in command_records
)

assert all(
    r[
        "exists"
    ]
    for r in split_records
)

assert all(
    r[
        "exists"
    ]
    for r in distil_manifest_records
)


final_status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_04",

    "status":
        "DONE",

    "canonical_checkpoint_hashes":
        len(
            checkpoint_records
        ),

    "canonical_command_hashes":
        len(
            command_records
        ),

    "split_label_hashes":
        len(
            split_records
        ),

    "script_hash_records":
        len(
            script_records
        ),

    "protocol_hash_records":
        len(
            protocol_records
        ),

    "train_indices_identical_across_seeds":
        split_identity[
            "train_indices.npy"
        ][
            "identical_across_seeds"
        ],

    "val_indices_identical_across_seeds":
        split_identity[
            "val_indices.npy"
        ][
            "identical_across_seeds"
        ],

    "manifest_sha256":
        manifest_sha,

    "git_repository":
        git_info[
            "is_git_repository"
        ],

    "git_commit":
        git_info[
            "commit"
        ],

    "working_tree_clean":
        git_info[
            "working_tree_clean"
        ],

    "model_retrained":
        False,

    "hyperparameter_retuning":
        False,

    "test_split_used":
        False,
}


(
    SUMMARY
    / "E8_04_FINAL_STATUS_V001.json"
).write_text(
    json.dumps(
        final_status,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 112)
print("E8_04 — REPRODUCIBILITY MANIFEST")
print("=" * 112)

print(
    "CANONICAL SCRIPT RECORDS :",
    len(
        script_records
    )
)

print(
    "CHECKPOINT SHA256        :",
    len(
        checkpoint_records
    )
)

print(
    "COMMAND SHA256           :",
    len(
        command_records
    )
)

print(
    "SPLIT/LABEL SHA256       :",
    len(
        split_records
    )
)

print(
    "PROTOCOL SHA256          :",
    len(
        protocol_records
    )
)

print(
    "TRAIN INDICES SAME SEEDS :",
    split_identity[
        "train_indices.npy"
    ][
        "identical_across_seeds"
    ]
)

print(
    "VAL INDICES SAME SEEDS   :",
    split_identity[
        "val_indices.npy"
    ][
        "identical_across_seeds"
    ]
)

print(
    "GIT REPOSITORY           :",
    git_info[
        "is_git_repository"
    ]
)

print(
    "GIT COMMIT               :",
    git_info[
        "commit"
    ]
)

print(
    "WORKING TREE CLEAN       :",
    git_info[
        "working_tree_clean"
    ]
)

print(
    "MANIFEST SHA256          :",
    manifest_sha
)


print()
print("=" * 112)
print("E8_04 AUDIT")
print("=" * 112)

print("HASH ALGORITHM             : SHA256")
print("CANONICAL CHECKPOINTS      : 30 / 30")
print("CANONICAL COMMANDS         : 36 / 36")
print("SPLIT/LABEL ARTIFACTS      : 18 / 18")
print("FULL EXPERIMENT TREE HASHED: FALSE")
print("MODEL RETRAINED            : FALSE")
print("RETUNING                   : FALSE")
print("TEST USED                  : FALSE")

print("=" * 112)
