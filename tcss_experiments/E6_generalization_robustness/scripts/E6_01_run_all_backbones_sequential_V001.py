#!/usr/bin/env python3

from pathlib import Path
import subprocess
import os
import sys
import json
import time
import shutil
import hashlib
import shlex
import warnings

import torch

warnings.filterwarnings(
    "ignore",
    message="You are using `torch.load`"
)

# ============================================================
# Paths
# ============================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E6 = (
    TAI
    / "E6_generalization_robustness"
)

SCRIPT_DIR = E6 / "scripts"
RUN_ROOT = E6 / "runs"
SUMMARY_DIR = E6 / "summary"

for p in [
    SCRIPT_DIR,
    RUN_ROOT,
    SUMMARY_DIR,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


DATA_DIR = ROOT / "processed_data"
LABELS_DIR = ROOT / "content_labels"

PYTHON = sys.executable


# ============================================================
# Experiment policy
# ============================================================

SEEDS = [42, 43, 44]

NEW_BACKBONES = [
    (
        "BERT",
        "bert-base-uncased",
    ),
    (
        "DEBERTA",
        "microsoft/deberta-base",
    ),
]

DISTILBERT_MODEL = "distilbert-base-uncased"

# There will NEVER be multiple training subprocesses.
MAX_GPU_PROCESSES = 1

# Free-memory threshold before starting the next GPU stage.
# Can be overridden:
#
#   MIN_FREE_MB=5000 python3 ...
#
REQUESTED_MIN_FREE_MB = int(
    os.environ.get(
        "MIN_FREE_MB",
        "6000",
    )
)

WAIT_SECONDS = int(
    os.environ.get(
        "GPU_WAIT_SECONDS",
        "60",
    )
)


# ============================================================
# Utilities
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_checkpoint(path):

    assert path.exists(), path

    return torch.load(
        path,
        map_location="cpu",
    )


def args_dict(checkpoint):

    a = checkpoint.get("args")

    if a is None:
        raise RuntimeError(
            "Checkpoint has no args metadata."
        )

    if isinstance(a, dict):
        return dict(a)

    return vars(a)


def req(d, key):

    if key not in d:
        raise RuntimeError(
            f"Required production argument "
            f"missing: {key}"
        )

    return d[key]


def write_json(path, obj):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str,
        )
        + "\n"
    )


def command_string(cmd):

    return " ".join(
        shlex.quote(str(x))
        for x in cmd
    )


# ============================================================
# GPU selection
# ============================================================

def query_gpus():

    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]

    text = subprocess.check_output(
        cmd,
        text=True,
    )

    rows = []

    for line in text.strip().splitlines():

        parts = [
            x.strip()
            for x in line.split(",")
        ]

        if len(parts) != 3:
            continue

        idx, free, total = map(
            int,
            parts,
        )

        rows.append({
            "index": idx,
            "free": free,
            "total": total,
        })

    if not rows:
        raise RuntimeError(
            "No NVIDIA GPU detected."
        )

    return rows


def choose_gpu():

    explicit = os.environ.get(
        "GPU_ID"
    )

    gpus = query_gpus()

    if explicit is not None:

        idx = int(explicit)

        matches = [
            x for x in gpus
            if x["index"] == idx
        ]

        if not matches:
            raise RuntimeError(
                f"GPU_ID={idx} not found."
            )

        return matches[0]

    # Otherwise use the currently freest GPU.
    return max(
        gpus,
        key=lambda x: x["free"],
    )


GPU_INFO = choose_gpu()
GPU_ID = GPU_INFO["index"]

# Avoid impossible threshold on smaller GPUs.
MIN_FREE_MB = min(
    REQUESTED_MIN_FREE_MB,
    max(
        1000,
        GPU_INFO["total"] - 1024,
    ),
)

CHILD_ENV = os.environ.copy()

# Child sees exactly one GPU.
CHILD_ENV[
    "CUDA_VISIBLE_DEVICES"
] = str(GPU_ID)

CHILD_ENV[
    "TOKENIZERS_PARALLELISM"
] = "false"

CHILD_ENV[
    "PYTHONUNBUFFERED"
] = "1"

CHILD_ENV[
    "OMP_NUM_THREADS"
] = CHILD_ENV.get(
    "OMP_NUM_THREADS",
    "4",
)

CHILD_ENV[
    "MKL_NUM_THREADS"
] = CHILD_ENV.get(
    "MKL_NUM_THREADS",
    "4",
)


def current_gpu_info():

    text = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(GPU_ID),
            "--query-gpu=memory.free,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()

    free, used, total = [
        int(x.strip())
        for x in text.split(",")
    ]

    return {
        "free": free,
        "used": used,
        "total": total,
    }


def wait_for_gpu(stage_label):

    while True:

        x = current_gpu_info()

        print(
            f"[GPU WAIT] {stage_label} | "
            f"GPU={GPU_ID} "
            f"free={x['free']} MB "
            f"used={x['used']} MB "
            f"required_free>={MIN_FREE_MB} MB",
            flush=True,
        )

        if x["free"] >= MIN_FREE_MB:

            print(
                "[GPU READY] Starting stage.",
                flush=True,
            )

            return

        print(
            f"[GPU BUSY] Waiting "
            f"{WAIT_SECONDS} seconds...",
            flush=True,
        )

        time.sleep(
            WAIT_SECONDS
        )


# ============================================================
# Production reference checkpoints
# ============================================================

REF_STAGE1 = (
    ROOT
    / "stage1_checkpoints"
    / "selected_persona_teacher_seed42.pt"
)

REF_CONTENT = (
    ROOT
    / "results"
    / "stage2_content_baseline"
    / "selected_content_baseline_seed42.pt"
)

REF_GATE = (
    ROOT
    / "results"
    / "stage2_gated_teacher"
    / "selected_gate_teacher_seed42.pt"
)

REF_CRITIC = (
    ROOT
    / "diagnostics"
    / "stage2_linear_critic_seed42"
    / "best_linear_critic.pt"
)

REF_FINAL = (
    ROOT
    / "results"
    / "stage2_linear_adv"
    / "selected_linear_adv_seed42.pt"
)

for p in [
    REF_STAGE1,
    REF_CONTENT,
    REF_GATE,
    REF_CRITIC,
    REF_FINAL,
]:
    assert p.exists(), p


stage1_ref = load_checkpoint(
    REF_STAGE1
)

content_ref = load_checkpoint(
    REF_CONTENT
)

gate_ref = load_checkpoint(
    REF_GATE
)

critic_ref = load_checkpoint(
    REF_CRITIC
)

final_ref = load_checkpoint(
    REF_FINAL
)


A_STAGE1 = args_dict(
    stage1_ref
)

A_CONTENT = args_dict(
    content_ref
)

A_GATE = args_dict(
    gate_ref
)

A_CRITIC = args_dict(
    critic_ref
)

A_FINAL = args_dict(
    final_ref
)


# ============================================================
# Fixed selected epochs inherited from production Adv-v2.
# ============================================================

STAGE1_SELECTED_EPOCH = int(
    stage1_ref["epoch"]
)

CONTENT_SELECTED_EPOCH = int(
    content_ref["epoch"]
)

GATE_SELECTED_EPOCH = int(
    gate_ref["epoch"]
)

FINAL_SELECTED_EPOCH = int(
    final_ref["epoch"]
)


# ============================================================
# Frozen configuration audit
# ============================================================

assert float(
    req(A_FINAL, "lambda_adv")
) == 0.40

assert int(
    req(A_FINAL, "critic_steps")
) == 5

assert float(
    req(A_FINAL, "lambda_ref")
) == 0.20

assert float(
    req(A_FINAL, "lambda_zc_norm")
) == 0.10

assert int(
    req(A_STAGE1, "rep_dim")
) == 128

assert bool(
    req(
        A_STAGE1,
        "freeze_encoder_stage1",
    )
) is True

assert bool(
    req(
        A_STAGE1,
        "hard_orthogonal_retraction",
    )
) is True

assert float(
    req(A_STAGE1, "lambda_basis")
) == 0.0


# ============================================================
# Generalized Stage-2 source creation
# ============================================================

SOURCE_MAP = {
    "E6_01_stage2_content_baseline_V001.py":
        ROOT
        / "training"
        / "train_stage2_content_baseline.py",

    "E6_01_stage2_gate_only_V001.py":
        ROOT
        / "training"
        / "train_stage2_gate_only.py",

    "E6_01_linear_critic_V001.py":
        ROOT
        / "diagnostics"
        / "diagnose_stage2_linear_critic.py",

    "E6_01_stage2_linear_adv_V001.py":
        ROOT
        / "training"
        / "train_stage2_linear_adv.py",
}


HELPER = r'''

# ============================================================
# E6_01 backbone resolver
# ============================================================

def resolve_teacher_backbone(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    checkpoint_args = checkpoint.get(
        "args"
    )

    if checkpoint_args is None:
        raise RuntimeError(
            "Stage-1 checkpoint has no args metadata."
        )

    if isinstance(checkpoint_args, dict):
        model_name = checkpoint_args.get(
            "model_name"
        )
    else:
        model_name = getattr(
            checkpoint_args,
            "model_name",
            None,
        )

    if not model_name:
        raise RuntimeError(
            "Could not recover model_name "
            "from Stage-1 checkpoint."
        )

    return str(model_name)

'''


def prepare_generalized_sources():

    manifest = {
        "experiment": "E6",
        "subexperiment": "E6_01",
        "production_sources_modified": False,
        "semantic_change":
            "Stage-2 backbone identity derived from "
            "Stage-1 teacher checkpoint.",
        "files": [],
        "test_split_used": False,
    }

    for dst_name, src in SOURCE_MAP.items():

        dst = SCRIPT_DIR / dst_name

        if dst.exists():

            text = dst.read_text()

            if (
                '"distilbert-base-uncased"'
                in text
            ):
                raise RuntimeError(
                    f"Existing E6 source still contains "
                    f"hard-coded DistilBERT: {dst}"
                )

            if (
                "resolve_teacher_backbone"
                not in text
            ):
                raise RuntimeError(
                    f"Existing E6 source is not "
                    f"the expected generalized version: {dst}"
                )

            print(
                f"[SOURCE REUSE] {dst.name}",
                flush=True,
            )

        else:

            text = src.read_text()

            needle = (
                '"distilbert-base-uncased"'
            )

            count = text.count(
                needle
            )

            if count != 2:
                raise RuntimeError(
                    f"{src}: expected exactly "
                    f"2 backbone hard-codes, "
                    f"found {count}"
                )

            marker = "\ndef main():"

            if text.count(marker) != 1:
                raise RuntimeError(
                    f"main() not uniquely found "
                    f"in {src}"
                )

            text = text.replace(
                marker,
                HELPER + marker,
                1,
            )

            parse_marker = (
                "    args = parser.parse_args()\n"
            )

            if (
                text.count(parse_marker)
                != 1
            ):
                raise RuntimeError(
                    f"parse_args() not uniquely "
                    f"found in {src}"
                )

            replacement = (
                "    args = parser.parse_args()\n"
                "\n"
                "    backbone_name = "
                "resolve_teacher_backbone(\n"
                "        args.teacher_checkpoint\n"
                "    )\n"
                "\n"
                "    print(\n"
                "        f\"E6_01 resolved backbone: "
                "{backbone_name}\"\n"
                "    )\n"
            )

            text = text.replace(
                parse_marker,
                replacement,
                1,
            )

            text = text.replace(
                needle,
                "backbone_name",
            )

            if needle in text:
                raise RuntimeError(
                    f"Backbone replacement failed: "
                    f"{src}"
                )

            dst.write_text(
                text
            )

            print(
                f"[SOURCE CREATED] {dst.name}",
                flush=True,
            )

        # compile check
        subprocess.run(
            [
                PYTHON,
                "-m",
                "py_compile",
                str(dst),
            ],
            check=True,
        )

        manifest["files"].append({
            "production_source":
                str(src),

            "production_sha256":
                sha256(src),

            "e6_source":
                str(dst),

            "e6_sha256":
                sha256(dst),
        })

    write_json(
        SUMMARY_DIR
        / "E6_01_BACKBONE_SOURCE_MANIFEST_V001.json",
        manifest,
    )


prepare_generalized_sources()


CONTENT_SCRIPT = (
    SCRIPT_DIR
    / "E6_01_stage2_content_baseline_V001.py"
)

GATE_SCRIPT = (
    SCRIPT_DIR
    / "E6_01_stage2_gate_only_V001.py"
)

CRITIC_SCRIPT = (
    SCRIPT_DIR
    / "E6_01_linear_critic_V001.py"
)

FINAL_SCRIPT = (
    SCRIPT_DIR
    / "E6_01_stage2_linear_adv_V001.py"
)

STAGE1_SCRIPT = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)


# ============================================================
# Stage execution
# ============================================================

def stage_status_path(run_dir):

    return (
        run_dir
        / "E6_STAGE_STATUS.json"
    )


def is_done(
    run_dir,
    canonical_file=None,
):

    p = stage_status_path(
        run_dir
    )

    if not p.exists():
        return False

    try:
        x = json.loads(
            p.read_text()
        )
    except Exception:
        return False

    if x.get("status") != "DONE":
        return False

    if canonical_file is not None:

        if not canonical_file.exists():
            return False

    return True


def run_stage(
    cmd,
    run_dir,
    label,
):

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        run_dir
        / "command.txt"
    ).write_text(
        command_string(cmd)
        + "\n"
    )

    write_json(
        stage_status_path(run_dir),
        {
            "experiment": "E6",
            "subexperiment": "E6_01",
            "label": label,
            "status": "RUNNING",
            "gpu_id": GPU_ID,
            "max_gpu_processes": 1,
            "test_split_used": False,
        },
    )

    wait_for_gpu(
        label
    )

    gpu_before = current_gpu_info()

    write_json(
        run_dir
        / "gpu_before.json",
        gpu_before,
    )

    log_path = (
        run_dir
        / "run.log"
    )

    print(
        "\n"
        + "=" * 100,
        flush=True,
    )

    print(
        f"START: {label}",
        flush=True,
    )

    print(
        command_string(cmd),
        flush=True,
    )

    print(
        "=" * 100,
        flush=True,
    )

    with open(
        log_path,
        "w",
        buffering=1,
    ) as log:

        result = subprocess.run(
            [
                str(x)
                for x in cmd
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=CHILD_ENV,
        )

    if result.returncode != 0:

        write_json(
            stage_status_path(run_dir),
            {
                "experiment": "E6",
                "subexperiment": "E6_01",
                "label": label,
                "status": "FAILED",
                "returncode":
                    result.returncode,
                "test_split_used":
                    False,
            },
        )

        print(
            f"FAILED: {label}",
            flush=True,
        )

        print(
            f"See: {log_path}",
            flush=True,
        )

        raise RuntimeError(
            f"Stage failed: {label}"
        )

    # Give CUDA process a moment to release memory.
    time.sleep(10)

    print(
        f"PROCESS COMPLETE: {label}",
        flush=True,
    )


def pick_epoch_checkpoint(
    run_dir,
    target_epoch,
    canonical_name,
):

    canonical = (
        run_dir
        / canonical_name
    )

    # If canonical already exists and validates, use it.
    if canonical.exists():

        x = load_checkpoint(
            canonical
        )

        if int(
            x.get("epoch", -1)
        ) == target_epoch:

            return canonical

    candidates = []

    for p in run_dir.rglob(
        "*.pt"
    ):

        if p == canonical:
            continue

        try:

            x = load_checkpoint(
                p
            )

        except Exception:
            continue

        if (
            int(
                x.get(
                    "epoch",
                    -999,
                )
            )
            == target_epoch
        ):

            if (
                "model_state_dict"
                in x
            ):
                candidates.append(
                    p
                )

    if not candidates:

        raise RuntimeError(
            f"No epoch-{target_epoch} "
            f"checkpoint found under {run_dir}"
        )

    def score(p):

        name = p.name.lower()

        value = 0

        for token in [
            f"epoch_{target_epoch:02d}",
            f"epoch{target_epoch:02d}",
            f"epoch_{target_epoch}",
            f"epoch{target_epoch}",
        ]:

            if token in name:
                value += 10

        if "selected" in name:
            value += 5

        return (
            value,
            p.stat().st_mtime,
        )

    candidates.sort(
        key=score,
        reverse=True,
    )

    chosen = candidates[0]

    shutil.copy2(
        chosen,
        canonical,
    )

    # Verify copied checkpoint.
    x = load_checkpoint(
        canonical
    )

    assert int(
        x["epoch"]
    ) == target_epoch

    print(
        f"[CHECKPOINT SELECTED] "
        f"epoch={target_epoch} "
        f"{chosen.name} -> {canonical.name}",
        flush=True,
    )

    return canonical


def mark_done(
    run_dir,
    label,
    canonical=None,
):

    obj = {
        "experiment": "E6",
        "subexperiment": "E6_01",
        "label": label,
        "status": "DONE",
        "gpu_id": GPU_ID,
        "max_gpu_processes": 1,
        "test_split_used": False,
    }

    if canonical is not None:
        obj[
            "canonical_checkpoint"
        ] = str(canonical)

    write_json(
        stage_status_path(run_dir),
        obj,
    )


# ============================================================
# Verify existing DistilBERT backbone
# ============================================================

def verify_distilbert():

    records = []

    for seed in SEEDS:

        teacher = (
            ROOT
            / "stage1_checkpoints"
            / f"selected_persona_teacher_seed{seed}.pt"
        )

        gate = (
            ROOT
            / "results"
            / "stage2_gated_teacher"
            / f"selected_gate_teacher_seed{seed}.pt"
        )

        final = (
            ROOT
            / "results"
            / "stage2_linear_adv"
            / f"selected_linear_adv_seed{seed}.pt"
        )

        assert teacher.exists(), teacher
        assert gate.exists(), gate
        assert final.exists(), final

        t = load_checkpoint(
            teacher
        )

        ta = args_dict(t)

        assert (
            str(ta["model_name"])
            == DISTILBERT_MODEL
        )

        records.append({
            "backbone": "DISTILBERT",
            "model_name":
                DISTILBERT_MODEL,
            "seed": seed,
            "policy":
                "REUSE_EXISTING",
            "teacher":
                str(teacher),
            "gate":
                str(gate),
            "final":
                str(final),
            "test_split_used":
                False,
        })

    write_json(
        SUMMARY_DIR
        / "E6_01_DISTILBERT_REUSE_MANIFEST_V001.json",
        {
            "records":
                records,
            "training_repeated":
                False,
            "test_split_used":
                False,
        },
    )

    print(
        "[DISTILBERT] "
        "Seeds 42/43/44 verified and reused.",
        flush=True,
    )


verify_distilbert()


# ============================================================
# Command builders
# ============================================================

def stage1_command(
    model_name,
    seed,
    run_dir,
):

    cmd = [
        PYTHON,
        str(STAGE1_SCRIPT),

        "--data-dir",
        str(DATA_DIR),

        "--labels-dir",
        str(LABELS_DIR),

        "--output-dir",
        str(run_dir),

        "--model-name",
        model_name,

        "--seed",
        str(seed),

        "--num-persona-classes",
        str(
            req(
                A_STAGE1,
                "num_persona_classes",
            )
        ),

        "--num-content-classes",
        str(
            req(
                A_STAGE1,
                "num_content_classes",
            )
        ),

        "--freeze-layers",
        str(
            req(
                A_STAGE1,
                "freeze_layers",
            )
        ),

        "--rep-dim",
        str(
            req(
                A_STAGE1,
                "rep_dim",
            )
        ),

        "--classifier-hidden",
        str(
            req(
                A_STAGE1,
                "classifier_hidden",
            )
        ),

        "--dropout",
        str(
            req(
                A_STAGE1,
                "dropout",
            )
        ),

        "--lambda-basis",
        str(
            req(
                A_STAGE1,
                "lambda_basis",
            )
        ),

        "--epochs",
        str(
            req(
                A_STAGE1,
                "epochs",
            )
        ),

        "--batch-size",
        str(
            req(
                A_STAGE1,
                "batch_size",
            )
        ),

        "--max-length",
        str(
            req(
                A_STAGE1,
                "max_length",
            )
        ),

        "--learning-rate",
        str(
            req(
                A_STAGE1,
                "learning_rate",
            )
        ),

        "--weight-decay",
        str(
            req(
                A_STAGE1,
                "weight_decay",
            )
        ),

        "--grad-clip",
        str(
            req(
                A_STAGE1,
                "grad_clip",
            )
        ),

        "--epoch-probe-train-samples",
        str(
            req(
                A_STAGE1,
                "epoch_probe_train_samples",
            )
        ),

        "--epoch-probe-val-samples",
        str(
            req(
                A_STAGE1,
                "epoch_probe_val_samples",
            )
        ),

        "--probe-batch-size",
        str(
            req(
                A_STAGE1,
                "probe_batch_size",
            )
        ),

        "--probe-seed-offset",
        str(
            req(
                A_STAGE1,
                "probe_seed_offset",
            )
        ),
    ]

    if bool(
        req(
            A_STAGE1,
            "freeze_encoder_stage1",
        )
    ):
        cmd.append(
            "--freeze-encoder-stage1"
        )

    if bool(
        req(
            A_STAGE1,
            "hard_orthogonal_retraction",
        )
    ):
        cmd.append(
            "--hard-orthogonal-retraction"
        )

    return cmd


def content_command(
    teacher,
    seed,
    run_dir,
):

    return [
        PYTHON,
        str(CONTENT_SCRIPT),

        "--data-dir",
        str(DATA_DIR),

        "--labels-dir",
        str(LABELS_DIR),

        "--teacher-checkpoint",
        str(teacher),

        "--output-dir",
        str(run_dir),

        "--seed",
        str(seed),

        "--epochs",
        str(
            req(
                A_CONTENT,
                "epochs",
            )
        ),

        "--batch-size",
        str(
            req(
                A_CONTENT,
                "batch_size",
            )
        ),

        "--max-length",
        str(
            req(
                A_CONTENT,
                "max_length",
            )
        ),

        "--rep-dim",
        str(
            req(
                A_CONTENT,
                "rep_dim",
            )
        ),

        "--content-hidden",
        str(
            req(
                A_CONTENT,
                "content_hidden",
            )
        ),

        "--dropout",
        str(
            req(
                A_CONTENT,
                "dropout",
            )
        ),

        "--learning-rate",
        str(
            req(
                A_CONTENT,
                "learning_rate",
            )
        ),

        "--weight-decay",
        str(
            req(
                A_CONTENT,
                "weight_decay",
            )
        ),

        "--grad-clip",
        str(
            req(
                A_CONTENT,
                "grad_clip",
            )
        ),

        "--lambda-zc-norm",
        str(
            req(
                A_CONTENT,
                "lambda_zc_norm",
            )
        ),

        "--zc-norm-target",
        str(
            req(
                A_CONTENT,
                "zc_norm_target",
            )
        ),

        "--epoch-probe-train-samples",
        str(
            req(
                A_CONTENT,
                "epoch_probe_train_samples",
            )
        ),

        "--epoch-probe-val-samples",
        str(
            req(
                A_CONTENT,
                "epoch_probe_val_samples",
            )
        ),

        "--probe-batch-size",
        str(
            req(
                A_CONTENT,
                "probe_batch_size",
            )
        ),

        "--probe-seed-offset",
        str(
            req(
                A_CONTENT,
                "probe_seed_offset",
            )
        ),
    ]


def gate_command(
    teacher,
    content,
    seed,
    run_dir,
):

    return [
        PYTHON,
        str(GATE_SCRIPT),

        "--data-dir",
        str(DATA_DIR),

        "--labels-dir",
        str(LABELS_DIR),

        "--teacher-checkpoint",
        str(teacher),

        "--content-checkpoint",
        str(content),

        "--output-dir",
        str(run_dir),

        "--seed",
        str(seed),

        "--epochs",
        str(
            req(
                A_GATE,
                "epochs",
            )
        ),

        "--batch-size",
        str(
            req(
                A_GATE,
                "batch_size",
            )
        ),

        "--max-length",
        str(
            req(
                A_GATE,
                "max_length",
            )
        ),

        "--gate-init",
        str(
            req(
                A_GATE,
                "gate_init",
            )
        ),

        "--gate-learning-rate",
        str(
            req(
                A_GATE,
                "gate_learning_rate",
            )
        ),

        "--lambda-ref",
        str(
            req(
                A_GATE,
                "lambda_ref",
            )
        ),

        "--lambda-zc-norm",
        str(
            req(
                A_GATE,
                "lambda_zc_norm",
            )
        ),

        "--zc-norm-target",
        str(
            req(
                A_GATE,
                "zc_norm_target",
            )
        ),

        "--probe-train-samples",
        str(
            req(
                A_GATE,
                "probe_train_samples",
            )
        ),

        "--probe-val-samples",
        str(
            req(
                A_GATE,
                "probe_val_samples",
            )
        ),

        "--probe-batch-size",
        str(
            req(
                A_GATE,
                "probe_batch_size",
            )
        ),

        "--probe-seed-offset",
        str(
            req(
                A_GATE,
                "probe_seed_offset",
            )
        ),
    ]


def critic_command(
    teacher,
    gate,
    seed,
    run_dir,
):

    return [
        PYTHON,
        str(CRITIC_SCRIPT),

        "--data-dir",
        str(DATA_DIR),

        "--labels-dir",
        str(LABELS_DIR),

        "--teacher-checkpoint",
        str(teacher),

        "--gate-checkpoint",
        str(gate),

        "--output-dir",
        str(run_dir),

        "--seed",
        str(seed),

        "--batch-size",
        str(
            req(
                A_CRITIC,
                "batch_size",
            )
        ),

        "--critic-batch-size",
        str(
            req(
                A_CRITIC,
                "critic_batch_size",
            )
        ),

        "--max-length",
        str(
            req(
                A_CRITIC,
                "max_length",
            )
        ),

        "--critic-lr",
        str(
            req(
                A_CRITIC,
                "critic_lr",
            )
        ),

        "--critic-epochs",
        str(
            req(
                A_CRITIC,
                "critic_epochs",
            )
        ),

        "--weight-decay",
        str(
            req(
                A_CRITIC,
                "weight_decay",
            )
        ),

        "--lambda-ref",
        str(
            req(
                A_CRITIC,
                "lambda_ref",
            )
        ),

        "--lambda-zc-norm",
        str(
            req(
                A_CRITIC,
                "lambda_zc_norm",
            )
        ),

        "--zc-norm-target",
        str(
            req(
                A_CRITIC,
                "zc_norm_target",
            )
        ),

        "--gradient-batches",
        str(
            req(
                A_CRITIC,
                "gradient_batches",
            )
        ),
    ]


def final_command(
    teacher,
    gate,
    critic,
    seed,
    run_dir,
):

    return [
        PYTHON,
        str(FINAL_SCRIPT),

        "--data-dir",
        str(DATA_DIR),

        "--labels-dir",
        str(LABELS_DIR),

        "--teacher-checkpoint",
        str(teacher),

        "--gate-checkpoint",
        str(gate),

        "--critic-checkpoint",
        str(critic),

        "--output-dir",
        str(run_dir),

        "--seed",
        str(seed),

        "--epochs",
        str(
            req(
                A_FINAL,
                "epochs",
            )
        ),

        "--batch-size",
        str(
            req(
                A_FINAL,
                "batch_size",
            )
        ),

        "--max-length",
        str(
            req(
                A_FINAL,
                "max_length",
            )
        ),

        "--gate-lr",
        str(
            req(
                A_FINAL,
                "gate_lr",
            )
        ),

        "--content-lr",
        str(
            req(
                A_FINAL,
                "content_lr",
            )
        ),

        "--critic-lr",
        str(
            req(
                A_FINAL,
                "critic_lr",
            )
        ),

        "--critic-steps",
        str(
            req(
                A_FINAL,
                "critic_steps",
            )
        ),

        "--weight-decay",
        str(
            req(
                A_FINAL,
                "weight_decay",
            )
        ),

        "--grad-clip",
        str(
            req(
                A_FINAL,
                "grad_clip",
            )
        ),

        "--lambda-ref",
        str(
            req(
                A_FINAL,
                "lambda_ref",
            )
        ),

        "--lambda-zc-norm",
        str(
            req(
                A_FINAL,
                "lambda_zc_norm",
            )
        ),

        "--lambda-adv",
        str(
            req(
                A_FINAL,
                "lambda_adv",
            )
        ),

        "--zc-norm-target",
        str(
            req(
                A_FINAL,
                "zc_norm_target",
            )
        ),

        "--probe-train-samples",
        str(
            req(
                A_FINAL,
                "probe_train_samples",
            )
        ),

        "--probe-val-samples",
        str(
            req(
                A_FINAL,
                "probe_val_samples",
            )
        ),

        "--probe-batch-size",
        str(
            req(
                A_FINAL,
                "probe_batch_size",
            )
        ),

        "--probe-seed-offset",
        str(
            req(
                A_FINAL,
                "probe_seed_offset",
            )
        ),
    ]


# ============================================================
# Master status
# ============================================================

MASTER_STATUS = {
    "experiment": "E6",
    "subexperiment": "E6_01",
    "name": "backbone_generalization",
    "execution_mode":
        "STRICTLY_SEQUENTIAL",
    "max_concurrent_gpu_processes":
        1,
    "gpu_id":
        GPU_ID,
    "min_free_memory_mb":
        MIN_FREE_MB,

    "frozen_configuration": {
        "lambda_adv":
            0.40,
        "critic_steps":
            5,
        "lambda_ref":
            0.20,
        "lambda_zc_norm":
            0.10,
        "persona_dim":
            128,
        "content_dim":
            128,
    },

    "distilbert":
        "REUSE_EXISTING",

    "new_backbones": [
        "bert-base-uncased",
        "microsoft/deberta-base",
    ],

    "seeds":
        SEEDS,

    "runs": [],

    "model_retuned":
        False,

    "test_split_used":
        False,

    "status":
        "RUNNING",
}


MASTER_PATH = (
    SUMMARY_DIR
    / "E6_01_MASTER_SEQUENTIAL_STATUS_V001.json"
)

write_json(
    MASTER_PATH,
    MASTER_STATUS,
)


# ============================================================
# Full sequential experiment
# ============================================================

print()
print("=" * 100)
print("E6_01 BACKBONE GENERALIZATION")
print("=" * 100)
print("Execution        : STRICTLY SEQUENTIAL")
print("GPU processes    : 1 maximum")
print("Physical GPU     :", GPU_ID)
print("Minimum free MB  :", MIN_FREE_MB)
print("DistilBERT       : reuse seeds 42/43/44")
print("BERT             : train seeds 42/43/44")
print("DeBERTa          : train seeds 42/43/44")
print("Test split       : FALSE")
print("=" * 100)
print()


for tag, model_name in NEW_BACKBONES:

    for seed in SEEDS:

        print()
        print("#" * 100)
        print(
            f"E6_01 {tag} SEED {seed}"
        )
        print("#" * 100)

        record = {
            "backbone": tag,
            "model_name": model_name,
            "seed": seed,
            "status": "RUNNING",
            "test_split_used": False,
        }

        MASTER_STATUS[
            "runs"
        ].append(record)

        write_json(
            MASTER_PATH,
            MASTER_STATUS,
        )

        # ----------------------------------------------------
        # Stage 1
        # ----------------------------------------------------

        stage1_dir = (
            RUN_ROOT
            / f"RUN_E6_01_{tag}_S{seed}_STAGE1_V001"
        )

        teacher = (
            stage1_dir
            / "selected_persona_teacher.pt"
        )

        if not is_done(
            stage1_dir,
            teacher,
        ):

            run_stage(
                stage1_command(
                    model_name,
                    seed,
                    stage1_dir,
                ),
                stage1_dir,
                f"{tag} S{seed} STAGE1",
            )

            teacher = pick_epoch_checkpoint(
                stage1_dir,
                STAGE1_SELECTED_EPOCH,
                "selected_persona_teacher.pt",
            )

            tx = load_checkpoint(
                teacher
            )

            ta = args_dict(
                tx
            )

            assert (
                str(
                    ta["model_name"]
                )
                == model_name
            )

            assert int(
                tx["seed"]
            ) == seed

            mark_done(
                stage1_dir,
                f"{tag} S{seed} STAGE1",
                teacher,
            )

        else:

            print(
                f"[RESUME SKIP] "
                f"{tag} S{seed} STAGE1",
                flush=True,
            )

        # ----------------------------------------------------
        # Content baseline
        # ----------------------------------------------------

        content_dir = (
            RUN_ROOT
            / f"RUN_E6_01_{tag}_S{seed}_CONTENT_V001"
        )

        content = (
            content_dir
            / "selected_content_baseline.pt"
        )

        if not is_done(
            content_dir,
            content,
        ):

            run_stage(
                content_command(
                    teacher,
                    seed,
                    content_dir,
                ),
                content_dir,
                f"{tag} S{seed} CONTENT",
            )

            content = pick_epoch_checkpoint(
                content_dir,
                CONTENT_SELECTED_EPOCH,
                "selected_content_baseline.pt",
            )

            mark_done(
                content_dir,
                f"{tag} S{seed} CONTENT",
                content,
            )

        else:

            print(
                f"[RESUME SKIP] "
                f"{tag} S{seed} CONTENT",
                flush=True,
            )

        # ----------------------------------------------------
        # Gate-only
        # ----------------------------------------------------

        gate_dir = (
            RUN_ROOT
            / f"RUN_E6_01_{tag}_S{seed}_GATE_V001"
        )

        gate = (
            gate_dir
            / "selected_gate_teacher.pt"
        )

        if not is_done(
            gate_dir,
            gate,
        ):

            run_stage(
                gate_command(
                    teacher,
                    content,
                    seed,
                    gate_dir,
                ),
                gate_dir,
                f"{tag} S{seed} GATE",
            )

            gate = pick_epoch_checkpoint(
                gate_dir,
                GATE_SELECTED_EPOCH,
                "selected_gate_teacher.pt",
            )

            mark_done(
                gate_dir,
                f"{tag} S{seed} GATE",
                gate,
            )

        else:

            print(
                f"[RESUME SKIP] "
                f"{tag} S{seed} GATE",
                flush=True,
            )

        # ----------------------------------------------------
        # Initial adaptive linear critic
        # ----------------------------------------------------

        critic_dir = (
            RUN_ROOT
            / f"RUN_E6_01_{tag}_S{seed}_CRITIC_V001"
        )

        critic = (
            critic_dir
            / "best_linear_critic.pt"
        )

        if not is_done(
            critic_dir,
            critic,
        ):

            run_stage(
                critic_command(
                    teacher,
                    gate,
                    seed,
                    critic_dir,
                ),
                critic_dir,
                f"{tag} S{seed} CRITIC",
            )

            if not critic.exists():

                found = list(
                    critic_dir.rglob(
                        "best_linear_critic.pt"
                    )
                )

                if len(found) != 1:
                    raise RuntimeError(
                        f"Could not locate unique "
                        f"best linear critic in "
                        f"{critic_dir}"
                    )

                if found[0] != critic:
                    shutil.copy2(
                        found[0],
                        critic,
                    )

            mark_done(
                critic_dir,
                f"{tag} S{seed} CRITIC",
                critic,
            )

        else:

            print(
                f"[RESUME SKIP] "
                f"{tag} S{seed} CRITIC",
                flush=True,
            )

        # ----------------------------------------------------
        # Final adaptive adversarial Adv-v2
        # ----------------------------------------------------

        final_dir = (
            RUN_ROOT
            / f"RUN_E6_01_{tag}_S{seed}_FINAL_V001"
        )

        final = (
            final_dir
            / "selected_linear_adv.pt"
        )

        if not is_done(
            final_dir,
            final,
        ):

            run_stage(
                final_command(
                    teacher,
                    gate,
                    critic,
                    seed,
                    final_dir,
                ),
                final_dir,
                f"{tag} S{seed} FINAL",
            )

            final = pick_epoch_checkpoint(
                final_dir,
                FINAL_SELECTED_EPOCH,
                "selected_linear_adv.pt",
            )

            fx = load_checkpoint(
                final
            )

            fa = args_dict(
                fx
            )

            assert float(
                fa["lambda_adv"]
            ) == 0.40

            assert int(
                fa["critic_steps"]
            ) == 5

            assert float(
                fa["lambda_ref"]
            ) == 0.20

            assert float(
                fa["lambda_zc_norm"]
            ) == 0.10

            assert int(
                fx["epoch"]
            ) == FINAL_SELECTED_EPOCH

            mark_done(
                final_dir,
                f"{tag} S{seed} FINAL",
                final,
            )

        else:

            print(
                f"[RESUME SKIP] "
                f"{tag} S{seed} FINAL",
                flush=True,
            )

        # ----------------------------------------------------
        # Seed complete
        # ----------------------------------------------------

        record.update({
            "status": "DONE",

            "teacher_checkpoint":
                str(teacher),

            "content_checkpoint":
                str(content),

            "gate_checkpoint":
                str(gate),

            "critic_checkpoint":
                str(critic),

            "final_checkpoint":
                str(final),
        })

        write_json(
            MASTER_PATH,
            MASTER_STATUS,
        )

        print()
        print(
            f"COMPLETE: {tag} S{seed}",
            flush=True,
        )

        print(
            "Sleeping 20 seconds before "
            "the next seed/backbone...",
            flush=True,
        )

        time.sleep(20)


# ============================================================
# Final verification
# ============================================================

expected_new = (
    len(NEW_BACKBONES)
    * len(SEEDS)
)

completed = [
    x for x in MASTER_STATUS["runs"]
    if x["status"] == "DONE"
]

assert len(completed) == expected_new

for r in completed:

    p = Path(
        r["final_checkpoint"]
    )

    assert p.exists()

    x = load_checkpoint(p)

    assert int(
        x["epoch"]
    ) == FINAL_SELECTED_EPOCH


MASTER_STATUS["status"] = "DONE"

MASTER_STATUS[
    "new_backbone_seed_runs_completed"
] = len(completed)

MASTER_STATUS[
    "expected_new_backbone_seed_runs"
] = expected_new

MASTER_STATUS[
    "all_new_training_completed"
] = True

MASTER_STATUS[
    "production_adv_v2_changed"
] = False

MASTER_STATUS[
    "test_split_used"
] = False

write_json(
    MASTER_PATH,
    MASTER_STATUS,
)


print()
print("=" * 100)
print("E6_01 BACKBONE TRAINING COMPLETE")
print("=" * 100)
print("DistilBERT seeds : 42,43,44 REUSED")
print("BERT seeds       : 42,43,44 DONE")
print("DeBERTa seeds    : 42,43,44 DONE")
print("New full chains  : 6 / 6")
print("GPU concurrency  : 1")
print("Model retuned    : FALSE")
print("Test split used  : FALSE")
print()
print("NEXT:")
print("  Build normalized final-zc caches")
print("  and run external attackers.")
print("=" * 100)
