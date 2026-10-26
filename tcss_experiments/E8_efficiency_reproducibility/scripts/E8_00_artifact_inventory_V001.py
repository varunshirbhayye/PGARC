#!/usr/bin/env python3

from pathlib import Path
import json
import os
import platform
import subprocess
import sys

import numpy as np
import torch

try:
    import transformers
except Exception:
    transformers = None

try:
    import pandas
except Exception:
    pandas = None

try:
    import sklearn
except Exception:
    sklearn = None


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E6 = TAI / "E6_generalization_robustness"

E8 = (
    TAI / "E8_efficiency_reproducibility"
)

SUMMARY = E8 / "summary"
MANIFESTS = E8 / "manifests"

SUMMARY.mkdir(
    parents=True,
    exist_ok=True
)

MANIFESTS.mkdir(
    parents=True,
    exist_ok=True
)


def human_bytes(n):

    units = [
        "B",
        "KB",
        "MB",
        "GB",
        "TB",
    ]

    x = float(n)

    for unit in units:

        if x < 1024.0:
            return f"{x:.2f} {unit}"

        x /= 1024.0

    return f"{x:.2f} PB"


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

    "processor":
        platform.processor(),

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

    "pandas":
        (
            pandas.__version__
            if pandas is not None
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
        "gpu_count"
    ] = torch.cuda.device_count()

    environment[
        "gpus"
    ] = [
        {
            "index": i,
            "name":
                torch.cuda.get_device_name(i),

            "total_memory_bytes":
                torch.cuda.get_device_properties(i).total_memory
        }

        for i in range(
            torch.cuda.device_count()
        )
    ]


# ============================================================
# Selected checkpoint inventory
# ============================================================

checkpoint_names = {
    "selected_persona_teacher.pt",
    "selected_content_baseline.pt",
    "selected_gate_teacher.pt",
    "best_linear_critic.pt",
    "selected_linear_adv.pt",
}


checkpoint_rows = []

for name in sorted(
    checkpoint_names
):

    for p in ROOT.rglob(name):

        try:
            rel = str(
                p.relative_to(ROOT)
            )
        except Exception:
            rel = str(p)

        checkpoint_rows.append(
            {
                "filename":
                    name,

                "path":
                    str(p),

                "relative_path":
                    rel,

                "size_bytes":
                    p.stat().st_size,

                "size":
                    human_bytes(
                        p.stat().st_size
                    )
            }
        )


checkpoint_rows.sort(
    key=lambda x: (
        x["filename"],
        x["relative_path"]
    )
)


# ============================================================
# DistilBERT E1 manifest audit
# ============================================================

e1_manifests = {}

for seed in [
    42,
    43,
    44,
]:

    p = (
        E1
        / "cache"
        / f"seed{seed}"
        / "cache_manifest.json"
    )

    if p.exists():

        try:
            e1_manifests[
                str(seed)
            ] = json.loads(
                p.read_text()
            )

        except Exception as e:

            e1_manifests[
                str(seed)
            ] = {
                "error":
                    repr(e)
            }


# ============================================================
# E6 canonical command inventory
# ============================================================

canonical_commands = {}

for backbone in [
    "BERT",
    "DEBERTA",
]:

    canonical_commands[
        backbone
    ] = {}

    for seed in [
        42,
        43,
        44,
    ]:

        canonical_commands[
            backbone
        ][
            str(seed)
        ] = {}

        for stage in [
            "STAGE1",
            "CONTENT",
            "GATE",
            "CRITIC",
            "FINAL",
            "REPCACHE",
        ]:

            run = (
                E6
                / "runs"
                / (
                    f"RUN_E6_01_{backbone}_"
                    f"S{seed}_{stage}_V001"
                )
            )

            command = (
                run / "command.txt"
            )

            canonical_commands[
                backbone
            ][
                str(seed)
            ][stage] = {
                "run_exists":
                    run.exists(),

                "command_exists":
                    command.exists(),

                "command":
                    (
                        command.read_text().strip()
                        if command.exists()
                        else None
                    )
            }


# ============================================================
# Runtime evidence scan
# ============================================================

runtime_keywords = [
    "elapsed",
    "wall time",
    "wall-time",
    "runtime",
    "duration",
    "seconds",
    "second",
    "epoch time",
    "time/epoch",
    "samples/s",
    "samples/sec",
    "it/s",
    "sec/it",
    "training time",
]


runtime_hits = []

MAX_RUNTIME_HITS = 150


for log in TAI.rglob("*.log"):

    if len(
        runtime_hits
    ) >= MAX_RUNTIME_HITS:
        break

    try:

        with log.open(
            "r",
            errors="replace"
        ) as f:

            for line_no, line in enumerate(
                f,
                start=1
            ):

                low = line.lower()

                if any(
                    k in low
                    for k in runtime_keywords
                ):

                    runtime_hits.append(
                        {
                            "file":
                                str(log),

                            "line":
                                line_no,

                            "text":
                                line.strip()[:500]
                        }
                    )

                    if len(
                        runtime_hits
                    ) >= MAX_RUNTIME_HITS:
                        break

    except Exception:
        pass


# ============================================================
# Disk usage
# ============================================================

def disk_usage(path):

    if not path.exists():
        return None

    result = subprocess.run(
        [
            "du",
            "-sb",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        return None

    try:
        n = int(
            result.stdout.split()[0]
        )

        return {
            "bytes":
                n,

            "human":
                human_bytes(n),
        }

    except Exception:
        return None


disk = {
    "project":
        disk_usage(ROOT),

    "tai_experiments":
        disk_usage(TAI),

    "E1":
        disk_usage(E1),

    "E6":
        disk_usage(E6),

    "E7":
        disk_usage(
            TAI
            / "E7_geometry_orthogonality"
        ),
}


# ============================================================
# Save inventory
# ============================================================

inventory = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_00",

    "name":
        "artifact_inventory",

    "status":
        "DONE",

    "environment":
        environment,

    "selected_checkpoint_candidates":
        checkpoint_rows,

    "selected_checkpoint_candidate_count":
        len(
            checkpoint_rows
        ),

    "E1_cache_manifests":
        e1_manifests,

    "E6_canonical_commands":
        canonical_commands,

    "runtime_evidence_hits":
        runtime_hits,

    "runtime_evidence_hit_count":
        len(
            runtime_hits
        ),

    "disk_usage":
        disk,

    "model_retrained":
        False,

    "test_split_used":
        False,
}


out = (
    MANIFESTS
    / "E8_00_ARTIFACT_INVENTORY_V001.json"
)

out.write_text(
    json.dumps(
        inventory,
        indent=2
    ) + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 110)
print("E8_00 — ENVIRONMENT")
print("=" * 110)

print(
    "Python       :",
    environment[
        "python"
    ]
)

print(
    "PyTorch      :",
    environment[
        "torch"
    ]
)

print(
    "Transformers :",
    environment[
        "transformers"
    ]
)

print(
    "CUDA         :",
    environment[
        "cuda_version"
    ]
)

print(
    "CUDA usable  :",
    environment[
        "cuda_available"
    ]
)

if environment.get(
    "gpus"
):

    for gpu in environment[
        "gpus"
    ]:

        print(
            f"GPU {gpu['index']}        : "
            f"{gpu['name']} | "
            f"{human_bytes(gpu['total_memory_bytes'])}"
        )


print()
print("=" * 110)
print("E8_00 — SELECTED CHECKPOINT CANDIDATES")
print("=" * 110)

print(
    "Candidate count:",
    len(
        checkpoint_rows
    )
)

for r in checkpoint_rows:

    print(
        f"{r['size']:>10s}  "
        f"{r['relative_path']}"
    )


print()
print("=" * 110)
print("E8_00 — RUNTIME EVIDENCE")
print("=" * 110)

print(
    "Runtime evidence hits:",
    len(
        runtime_hits
    )
)

for hit in runtime_hits[:40]:

    try:
        rel = Path(
            hit["file"]
        ).relative_to(ROOT)

    except Exception:
        rel = hit["file"]

    print(
        f"{rel}:{hit['line']} "
        f"{hit['text']}"
    )


print()
print("=" * 110)
print("E8_00 — DISK USAGE")
print("=" * 110)

for key, value in disk.items():

    print(
        f"{key:16s}:",
        (
            value["human"]
            if value
            else "N/A"
        )
    )


print()
print("=" * 110)
print("AUDIT")
print("=" * 110)

print(
    "CHECKPOINT CANDIDATES :",
    len(
        checkpoint_rows
    )
)

print(
    "RUNTIME EVIDENCE     :",
    len(
        runtime_hits
    )
)

print(
    "MODEL RETRAINED      : FALSE"
)

print(
    "TEST USED            : FALSE"
)

print(
    "INVENTORY FILE       :",
    out
)

print("=" * 110)
