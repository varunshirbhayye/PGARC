#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import inspect


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
E3 = TAI / "E3_component_ablations"

E3_TRAINER = (
    E3
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

EXPECTED_E3_SHA = (
    "8938c9ab9d0efb74dfd10c9867f6bd032"
    "baeb974534974476eb4f673a0560673"
)


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    require(
        spec is not None
        and spec.loader is not None,
        f"Cannot import: {path}",
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


require(
    sha256_file(E3_TRAINER)
    == EXPECTED_E3_SHA,
    "E3 trainer SHA mismatch.",
)


e3 = import_module(
    "e12_e3_exact_source_v002",
    E3_TRAINER,
)


print("=" * 125)
print("E12_06B V002 — EXACT DISTILBERT EXPORT SOURCE")
print("=" * 125)

print("E3 TRAINER SHA : PASS")
print("E3 TRAINER     :", E3_TRAINER)


# =====================================================================
# Exact existing implementation
# =====================================================================

print()
print("=" * 125)
print("Stage2GatedTeacher.__init__")
print("=" * 125)

print(
    inspect.getsource(
        e3.gated.Stage2GatedTeacher.__init__
    )
)


print()
print("=" * 125)
print("Stage2GatedTeacher.forward")
print("=" * 125)

print(
    inspect.getsource(
        e3.gated.Stage2GatedTeacher.forward
    )
)


print()
print("=" * 125)
print("extract_representations")
print("=" * 125)

print(
    inspect.getsource(
        e3.gated.extract_representations
    )
)


print()
print("=" * 125)
print("PersonaContentDataset")
print("=" * 125)

print(
    inspect.getsource(
        e3.stage1.PersonaContentDataset
    )
)


# =====================================================================
# Locate exact source lines without assuming tokenizer class/syntax
# =====================================================================

lines = E3_TRAINER.read_text().splitlines()


search_terms = [
    "tokenizer",
    "from_pretrained",
    "PersonaContentDataset",
    "DataLoader",
    "Stage2GatedTeacher",
    "model.load_state_dict",
    "teacher =",
    "teacher_ckpt",
    "gate_ckpt",
]


hits = []


for i, line in enumerate(lines):

    lower = line.lower()

    if any(
        term.lower() in lower
        for term in search_terms
    ):
        hits.append(i)


require(
    hits,
    "No relevant source lines found.",
)


# Merge overlapping ±12-line windows.
ranges = []

for i in hits:

    start = max(
        0,
        i - 12,
    )

    end = min(
        len(lines),
        i + 13,
    )

    if (
        ranges
        and start <= ranges[-1][1]
    ):
        ranges[-1] = (
            ranges[-1][0],
            max(
                ranges[-1][1],
                end,
            ),
        )

    else:
        ranges.append(
            (start, end)
        )


print()
print("=" * 125)
print("EXACT E3 SOURCE RANGES RELEVANT TO EXPORT")
print("=" * 125)


for start, end in ranges:

    print()
    print("-" * 125)
    print(
        f"E3 SOURCE LINES "
        f"{start + 1}-{end}"
    )
    print("-" * 125)

    for j in range(
        start,
        end,
    ):
        print(
            f"{j + 1:04d}: "
            f"{lines[j]}"
        )


# =====================================================================
# Import provenance
# =====================================================================

print()
print("=" * 125)
print("MODULE SOURCES")
print("=" * 125)

print(
    "STAGE1:",
    Path(
        inspect.getfile(
            e3.stage1
        )
    ).resolve(),
)

print(
    "GATED :",
    Path(
        inspect.getfile(
            e3.gated
        )
    ).resolve(),
)


print()
print("=" * 125)
print(
    "FINAL: E12_06B V002 "
    "EXACT EXPORT SOURCE INSPECTION PASS"
)
print("=" * 125)
