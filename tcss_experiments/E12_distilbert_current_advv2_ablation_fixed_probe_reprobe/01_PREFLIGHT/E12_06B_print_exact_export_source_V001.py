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

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


e3 = import_module(
    "e12_e3_exact_source",
    E3_TRAINER,
)


print("=" * 120)
print(
    "E12_06B — EXACT DISTILBERT "
    "EXPORT SOURCE"
)
print("=" * 120)

print()
print(
    "E3 TRAINER SHA:"
)
print(
    sha256_file(
        E3_TRAINER
    )
)


print()
print("=" * 120)
print(
    "Stage2GatedTeacher.__init__"
)
print("=" * 120)

print(
    inspect.getsource(
        e3.gated
        .Stage2GatedTeacher
        .__init__
    )
)


print()
print("=" * 120)
print(
    "Stage2GatedTeacher.forward"
)
print("=" * 120)

print(
    inspect.getsource(
        e3.gated
        .Stage2GatedTeacher
        .forward
    )
)


print()
print("=" * 120)
print(
    "extract_representations"
)
print("=" * 120)

print(
    inspect.getsource(
        e3.gated
        .extract_representations
    )
)


print()
print("=" * 120)
print(
    "PersonaContentDataset"
)
print("=" * 120)

print(
    inspect.getsource(
        e3.stage1
        .PersonaContentDataset
    )
)


# ---------------------------------------------------------------
# Print exact E3 main() lines around tokenizer/dataset/model setup.
# ---------------------------------------------------------------

source_lines = (
    E3_TRAINER
    .read_text()
    .splitlines()
)


needles = [
    "AutoTokenizer.from_pretrained",
    "PersonaContentDataset(",
    "Stage2GatedTeacher(",
    "model.load_state_dict(",
]


seen_ranges = set()


for needle in needles:

    matches = [
        i
        for i, line
        in enumerate(source_lines)
        if needle in line
    ]

    if not matches:
        raise RuntimeError(
            f"Source token not found: {needle}"
        )

    for i in matches:

        start = max(
            0,
            i - 15,
        )

        end = min(
            len(source_lines),
            i + 25,
        )

        key = (
            start,
            end,
        )

        if key in seen_ranges:
            continue

        seen_ranges.add(
            key
        )

        print()
        print("=" * 120)

        print(
            f"E3 SOURCE LINES "
            f"{start + 1}-{end}"
        )

        print("=" * 120)

        for j in range(
            start,
            end,
        ):

            print(
                f"{j + 1:04d}: "
                f"{source_lines[j]}"
            )


print()
print("=" * 120)
print(
    "FINAL: E12_06B EXACT "
    "EXPORT SOURCE INSPECTION PASS"
)
print("=" * 120)
