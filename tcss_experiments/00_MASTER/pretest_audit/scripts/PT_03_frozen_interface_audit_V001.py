#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

SUMMARY = PT / "summary"
TABLES = PT / "tables"

SUMMARY.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# =====================================================================
# Helpers
# =====================================================================

def sha256_file(path, block=16 * 1024 * 1024):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:
            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def import_file(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


def signature_record(
    module,
    symbol,
):

    if not hasattr(module, symbol):

        return {
            "symbol": symbol,
            "exists": False,
            "signature": None,
            "source_line": None,
        }

    obj = getattr(
        module,
        symbol
    )

    try:
        sig = str(
            inspect.signature(obj)
        )
    except Exception:
        sig = None

    try:
        line = inspect.getsourcelines(
            obj
        )[1]
    except Exception:
        line = None

    return {
        "symbol": symbol,
        "exists": True,
        "signature": sig,
        "source_line": line,
    }


# =====================================================================
# Frozen protocol integrity
# =====================================================================

LOCK = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json"
)

DIGEST = (
    MASTER
    / "final_protocol"
    / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256"
)

if not LOCK.exists():
    raise FileNotFoundError(LOCK)

if not DIGEST.exists():
    raise FileNotFoundError(DIGEST)


expected_lock_hash = (
    DIGEST.read_text()
    .strip()
    .split()[0]
)

actual_lock_hash = sha256_file(
    LOCK
)

if actual_lock_hash != expected_lock_hash:

    raise RuntimeError(
        "FINAL PROTOCOL LOCK SHA256 MISMATCH"
    )


# =====================================================================
# PT_02 precondition
# =====================================================================

PT02 = (
    SUMMARY
    / "PT_02_TEST_SCHEMA_HASH_AUDIT_V001.json"
)

if not PT02.exists():
    raise FileNotFoundError(
        PT02
    )

pt02 = json.loads(
    PT02.read_text()
)

if pt02.get(
    "status"
) != "PASS":

    raise RuntimeError(
        f"PT_02 status is "
        f"{pt02.get('status')}"
    )


# Re-hash test file to ensure nothing changed since PT_02.
test_path = Path(
    pt02[
        "files"
    ][
        "test"
    ][
        "path"
    ]
)

expected_test_hash = (
    pt02[
        "files"
    ][
        "test"
    ][
        "sha256"
    ]
)

actual_test_hash = sha256_file(
    test_path
)

if (
    actual_test_hash
    != expected_test_hash
):

    raise RuntimeError(
        "TEST FILE CHANGED AFTER PT_02"
    )


# =====================================================================
# Production dependencies
# =====================================================================

source_paths = {

    "stage1":
        ROOT
        / "training"
        / "train_stage1_persona_subspace.py",

    "content_baseline":
        ROOT
        / "training"
        / "train_stage2_content_baseline.py",

    "gated_teacher":
        ROOT
        / "training"
        / "train_stage2_gated_teacher.py",

    "gate_only":
        ROOT
        / "training"
        / "train_stage2_gate_only.py",

    "linear_adv":
        ROOT
        / "training"
        / "train_stage2_linear_adv.py",

    "e1_cache_builder":
        TAI
        / "E1_external_leakage"
        / "scripts"
        / "E1_00_build_representation_cache.py",
}


for name, path in source_paths.items():

    if not path.exists():
        raise FileNotFoundError(
            f"{name}: {path}"
        )


# Ensure training modules can import one another.
training_dir = str(
    ROOT / "training"
)

if training_dir not in sys.path:
    sys.path.insert(
        0,
        training_dir,
    )


stage1 = import_file(
    "pt03_stage1",
    source_paths[
        "stage1"
    ],
)

content = import_file(
    "pt03_content",
    source_paths[
        "content_baseline"
    ],
)

gated = import_file(
    "pt03_gated",
    source_paths[
        "gated_teacher"
    ],
)

gate_only = import_file(
    "pt03_gate_only",
    source_paths[
        "gate_only"
    ],
)

linear_adv = import_file(
    "pt03_linear_adv",
    source_paths[
        "linear_adv"
    ],
)

e1 = import_file(
    "pt03_e1",
    source_paths[
        "e1_cache_builder"
    ],
)


# =====================================================================
# Source hashes
# =====================================================================

source_records = []


for name, path in source_paths.items():

    source_records.append(
        {
            "dependency":
                name,

            "path":
                str(path),

            "size_bytes":
                int(
                    path.stat().st_size
                ),

            "sha256":
                sha256_file(
                    path
                ),
        }
    )


# =====================================================================
# Critical Stage-1 data interfaces
# =====================================================================

stage1_symbols = [
    "load_records",
    "find_split_file",
    "load_content_labels",
    "PersonaContentDataset",
    "sample_indices",
]

stage1_interfaces = [
    signature_record(
        stage1,
        x,
    )
    for x in stage1_symbols
]


# Dataset constructor itself.
dataset_init = None

if hasattr(
    stage1,
    "PersonaContentDataset"
):

    dataset_init = signature_record(
        stage1.PersonaContentDataset,
        "__init__",
    )


# =====================================================================
# Critical model classes/functions
# =====================================================================

module_interfaces = {}


targets = {
    "content_baseline": [
        "ContentExtractor",
        "ContentClassifier",
    ],

    "gated_teacher": [
        "GatedPersonaRemoval",
    ],

    "linear_adv": [
        "LinearPersonaCritic",
    ],
}


modules = {
    "content_baseline":
        content,

    "gated_teacher":
        gated,

    "linear_adv":
        linear_adv,
}


for module_name, symbols in targets.items():

    module_interfaces[
        module_name
    ] = [
        signature_record(
            modules[
                module_name
            ],
            symbol,
        )
        for symbol in symbols
    ]


# =====================================================================
# E1 cache-builder defined functions
# =====================================================================

e1_functions = []


for name, obj in inspect.getmembers(
    e1,
    inspect.isfunction,
):

    # Only functions defined in the E1 builder itself.
    if (
        inspect.getmodule(obj)
        is e1
    ):

        try:
            sig = str(
                inspect.signature(
                    obj
                )
            )
        except Exception:
            sig = None

        try:
            line = inspect.getsourcelines(
                obj
            )[1]
        except Exception:
            line = None

        e1_functions.append(
            {
                "name":
                    name,

                "signature":
                    sig,

                "source_line":
                    line,
            }
        )


e1_functions = sorted(
    e1_functions,
    key=lambda x: (
        x["source_line"]
        if x["source_line"]
        is not None
        else 10**9
    ),
)


# =====================================================================
# Detect likely extraction/checkpoint functions
# =====================================================================

keywords = [
    "load",
    "checkpoint",
    "model",
    "extract",
    "representation",
    "dataset",
    "build",
    "evaluate",
    "metric",
]


candidate_e1_functions = []


for row in e1_functions:

    lname = row[
        "name"
    ].lower()

    if any(
        k in lname
        for k in keywords
    ):

        candidate_e1_functions.append(
            row
        )


# =====================================================================
# Save audit
# =====================================================================

audit = {

    "audit":
        "PT_03_FROZEN_IMPLEMENTATION_INTERFACE",

    "version":
        "V001",

    "status":
        "PASS",

    "final_protocol_lock_verified":
        True,

    "final_protocol_lock_sha256":
        actual_lock_hash,

    "test_file_sha256_verified":
        True,

    "test_file_sha256":
        actual_test_hash,

    "source_dependencies":
        source_records,

    "stage1_interfaces":
        stage1_interfaces,

    "persona_content_dataset_init":
        dataset_init,

    "model_interfaces":
        module_interfaces,

    "e1_defined_functions":
        e1_functions,

    "e1_candidate_test_reuse_functions":
        candidate_e1_functions,

    "test_file_read_by_pt03":
        False,

    "test_labels_inspected_by_pt03":
        False,

    "model_checkpoint_loaded":
        False,

    "model_inference":
        False,

    "representations_computed":
        False,

    "predictions_computed":
        False,

    "test_metrics_computed":
        False,

    "model_retrained":
        False,

    "protocol_modified":
        False,
}


out = (
    SUMMARY
    / "PT_03_FROZEN_INTERFACE_AUDIT_V001.json"
)

out.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


# =====================================================================
# Console
# =====================================================================

print()
print("=" * 112)
print("PT_03 — FROZEN IMPLEMENTATION INTERFACE AUDIT")
print("=" * 112)

print(
    "FINAL PROTOCOL SHA256       : PASS"
)

print(
    "TEST FILE SHA256            : PASS"
)

print()


print(
    "STAGE-1 DATA INTERFACES"
)

print("-" * 112)

for row in stage1_interfaces:

    print(
        f"{row['symbol']:30s} | "
        f"exists={str(row['exists']):5s} | "
        f"line={str(row['source_line']):>5s} | "
        f"{row['signature']}"
    )


print()
print(
    "PersonaContentDataset.__init__"
)

print("-" * 112)

print(
    dataset_init
)


print()
print(
    "MODEL INTERFACES"
)

print("-" * 112)

for module_name, rows in (
    module_interfaces.items()
):

    for row in rows:

        print(
            f"{module_name:20s} | "
            f"{row['symbol']:28s} | "
            f"exists={str(row['exists']):5s} | "
            f"line={str(row['source_line']):>5s} | "
            f"{row['signature']}"
        )


print()
print(
    "E1 CANDIDATE REUSABLE FUNCTIONS"
)

print("-" * 112)

for row in candidate_e1_functions:

    print(
        f"line={str(row['source_line']):>5s} | "
        f"{row['name']:40s} | "
        f"{row['signature']}"
    )


print()
print(
    "SOURCE DEPENDENCY HASHES"
)

print("-" * 112)

for row in source_records:

    print(
        f"{row['dependency']:20s} | "
        f"{row['sha256']}"
    )


print()
print("=" * 112)

print(
    "TEST FILE READ BY PT_03     : FALSE"
)

print(
    "TEST LABELS INSPECTED       : FALSE"
)

print(
    "CHECKPOINT LOADED           : FALSE"
)

print(
    "MODEL INFERENCE             : FALSE"
)

print(
    "REPRESENTATIONS COMPUTED    : FALSE"
)

print(
    "PREDICTIONS COMPUTED        : FALSE"
)

print(
    "TEST METRICS                : FALSE"
)

print(
    "MODEL RETRAINED             : FALSE"
)

print(
    "PROTOCOL MODIFIED           : FALSE"
)

print(
    "PT_03 STATUS                : PASS"
)

print("=" * 112)

print()
print("SAVED:", out)
