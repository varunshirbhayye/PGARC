#!/usr/bin/env python3

import ast
import json
import re
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

OUT = ROOT / "results" / "ADV_V2_ARCHITECTURE_AUDIT.txt"


def line(char="=", n=110):
    return char * n


def safe_read(path):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        return f"<READ ERROR: {exc}>"


def source_block(lines, start, end):
    start = max(1, start)
    end = min(len(lines), end)

    result = []

    for i in range(start, end + 1):
        result.append(
            f"{i:05d}: {lines[i-1]}"
        )

    return "\n".join(result)


report = []

report.append(line())
report.append("ADV-v2 EXACT ARCHITECTURE / EXPERIMENT AUDIT")
report.append(line())
report.append(f"ROOT: {ROOT}")
report.append("")

# ================================================================
# 1. COMPLETE FILE INVENTORY
# ================================================================

report.append(line())
report.append("1. COMPLETE FILE INVENTORY")
report.append(line())

all_files = sorted(
    p for p in ROOT.rglob("*")
    if p.is_file()
)

for p in all_files:
    try:
        size = p.stat().st_size
    except Exception:
        size = -1

    report.append(
        f"{p.relative_to(ROOT)} | {size} bytes"
    )

# ================================================================
# 2. PYTHON ARCHITECTURE INVENTORY
# ================================================================

report.append("")
report.append(line())
report.append("2. PYTHON CLASSES / FUNCTIONS")
report.append(line())

python_files = sorted(
    (ROOT / "training").glob("*.py")
)

python_files += sorted(
    (ROOT / "diagnostics").glob("*.py")
)

for p in python_files:

    text = safe_read(p)

    report.append("")
    report.append("-" * 110)
    report.append(
        f"FILE: {p.relative_to(ROOT)}"
    )
    report.append("-" * 110)

    try:
        tree = ast.parse(text)
    except Exception as exc:
        report.append(
            f"AST PARSE ERROR: {exc}"
        )
        continue

    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]

    functions = [
        node
        for node in tree.body
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        )
    ]

    if classes:
        report.append("CLASSES:")
        for node in classes:
            report.append(
                f"  {node.name} "
                f"(lines {node.lineno}-{getattr(node, 'end_lineno', '?')})"
            )

    if functions:
        report.append("FUNCTIONS:")
        for node in functions:
            report.append(
                f"  {node.name} "
                f"(lines {node.lineno}-{getattr(node, 'end_lineno', '?')})"
            )

# ================================================================
# 3. IMPORTANT SOURCE BLOCKS
# ================================================================

report.append("")
report.append(line())
report.append("3. IMPORTANT ARCHITECTURE SOURCE BLOCKS")
report.append(line())

keywords = [
    "class PersonaSubspaceModel",
    "class ContentExtractor",
    "class Stage2ContentBaseline",
    "class Stage2GatedTeacher",
    "class Linear",
    "class Advers",
    "class Critic",
    "gate_logits",
    "persona_basis",
    "persona_proj",
    "content_extractor",
    "content_classifier",
    "adaptive",
    "adversary",
    "critic",
    "alpha",
    "def forward",
    "requires_grad",
    "optimizer",
    "cross_entropy",
    "lambda",
]

for p in python_files:

    text = safe_read(p)
    lines = text.splitlines()

    hits = []

    for i, s in enumerate(lines, 1):
        low = s.lower()

        if any(
            key.lower() in low
            for key in keywords
        ):
            hits.append(i)

    if not hits:
        continue

    report.append("")
    report.append("#" * 110)
    report.append(
        f"SOURCE HITS: {p.relative_to(ROOT)}"
    )
    report.append("#" * 110)

    # merge nearby regions
    regions = []

    for h in hits:
        a = max(1, h - 8)
        b = min(len(lines), h + 18)

        if not regions:
            regions.append([a, b])
        elif a <= regions[-1][1] + 3:
            regions[-1][1] = max(
                regions[-1][1],
                b,
            )
        else:
            regions.append([a, b])

    # Avoid producing an enormous report.
    for a, b in regions[:30]:
        report.append("")
        report.append(
            f"[lines {a}-{b}]"
        )
        report.append(
            source_block(lines, a, b)
        )

# ================================================================
# 4. ARGPARSE DEFAULTS / CLI OPTIONS
# ================================================================

report.append("")
report.append(line())
report.append("4. TRAINING CLI / HYPERPARAMETER DEFINITIONS")
report.append(line())

for p in python_files:

    text = safe_read(p)
    lines = text.splitlines()

    selected = []

    for i, s in enumerate(lines, 1):
        if (
            "add_argument" in s
            or "ArgumentParser" in s
        ):
            selected.append(i)

    if not selected:
        continue

    report.append("")
    report.append(
        f"FILE: {p.relative_to(ROOT)}"
    )

    for i in selected:
        a = max(1, i - 1)
        b = min(len(lines), i + 5)

        report.append(
            source_block(lines, a, b)
        )

# ================================================================
# 5. CHECKPOINT INVENTORY + STATE-DICT SHAPES
# ================================================================

report.append("")
report.append(line())
report.append("5. CHECKPOINT INVENTORY")
report.append(line())

checkpoint_files = sorted(
    list(ROOT.rglob("*.pt"))
    + list(ROOT.rglob("*.pth"))
)

for p in checkpoint_files:

    report.append("")
    report.append("-" * 110)
    report.append(
        f"CHECKPOINT: {p.relative_to(ROOT)}"
    )
    report.append("-" * 110)

    try:
        ckpt = torch.load(
            p,
            map_location="cpu",
        )
    except Exception as exc:
        report.append(
            f"LOAD ERROR: {exc}"
        )
        continue

    if isinstance(ckpt, dict):

        report.append(
            f"TOP LEVEL KEYS: {list(ckpt.keys())}"
        )

        for scalar_key in [
            "epoch",
            "seed",
            "best_epoch",
            "best_score",
        ]:
            if scalar_key in ckpt:
                report.append(
                    f"{scalar_key}: {ckpt[scalar_key]}"
                )

        if "args" in ckpt:
            report.append(
                "ARGS:"
            )

            args = ckpt["args"]

            if isinstance(args, dict):
                for k in sorted(args):
                    report.append(
                        f"  {k}: {args[k]}"
                    )
            else:
                report.append(
                    f"  {args}"
                )

        state = None

        for candidate in [
            "model_state_dict",
            "state_dict",
        ]:
            if candidate in ckpt:
                state = ckpt[candidate]
                break

        if state is None:
            if all(
                torch.is_tensor(v)
                for v in ckpt.values()
            ):
                state = ckpt

        if isinstance(state, dict):

            report.append(
                "MODEL STATE SHAPES:"
            )

            for key in sorted(state):
                value = state[key]

                if torch.is_tensor(value):
                    report.append(
                        f"  {key:75s} "
                        f"{tuple(value.shape)}"
                    )

        for adv_key in [
            "adversary_state_dict",
            "critic_state_dict",
        ]:

            if adv_key in ckpt:

                adv = ckpt[adv_key]

                report.append(
                    f"{adv_key.upper()}:"
                )

                if isinstance(adv, dict):
                    for key in sorted(adv):
                        value = adv[key]

                        if torch.is_tensor(value):
                            report.append(
                                f"  {key:75s} "
                                f"{tuple(value.shape)}"
                            )
                else:
                    report.append(
                        f"  {adv}"
                    )

    else:
        report.append(
            f"CHECKPOINT OBJECT TYPE: {type(ckpt)}"
        )

# ================================================================
# 6. CSV RESULT INVENTORY
# ================================================================

report.append("")
report.append(line())
report.append("6. CSV RESULT INVENTORY")
report.append(line())

csv_files = sorted(
    ROOT.rglob("*.csv")
)

for p in csv_files:

    report.append("")
    report.append("-" * 110)
    report.append(
        f"CSV: {p.relative_to(ROOT)}"
    )
    report.append("-" * 110)

    try:
        df = pd.read_csv(p)

        report.append(
            f"ROWS: {len(df)}"
        )

        report.append(
            "COLUMNS: "
            + ", ".join(df.columns)
        )

        if len(df):
            report.append(
                "LAST ROW:"
            )
            report.append(
                df.tail(1).to_string(index=False)
            )

    except Exception as exc:
        report.append(
            f"CSV ERROR: {exc}"
        )

# ================================================================
# 7. JSON RESULT INVENTORY
# ================================================================

report.append("")
report.append(line())
report.append("7. JSON RESULT INVENTORY")
report.append(line())

json_files = sorted(
    ROOT.rglob("*.json")
)

for p in json_files:

    report.append("")
    report.append("-" * 110)
    report.append(
        f"JSON: {p.relative_to(ROOT)}"
    )
    report.append("-" * 110)

    try:
        obj = json.loads(
            safe_read(p)
        )

        if isinstance(obj, dict):
            report.append(
                "TOP LEVEL KEYS: "
                + ", ".join(obj.keys())
            )

            for key in [
                "seed",
                "epoch",
                "selected_epoch",
                "persona_ridge",
                "persona_logreg",
                "pmax",
                "content_ridge",
                "content_logreg",
                "cmax",
                "alpha",
                "gate_alpha",
            ]:
                if key in obj:
                    report.append(
                        f"{key}: {obj[key]}"
                    )

    except Exception as exc:
        report.append(
            f"JSON ERROR: {exc}"
        )

# ================================================================
# 8. IMPORTANT RESULT / CHECKPOINT NAMES
# ================================================================

report.append("")
report.append(line())
report.append("8. ADV-v2 EXPERIMENT GROUPING")
report.append(line())

patterns = {
    "stage1": [
        "*stage1*",
        "*persona_subspace*",
    ],
    "content_baseline": [
        "*content_baseline*",
    ],
    "gate": [
        "*gate*",
        "*gated*",
    ],
    "adaptive_adversary": [
        "*adaptive*",
        "*advers*",
        "*critic*",
    ],
    "large_probe": [
        "*large_probe*",
        "*probe*",
    ],
}

for group, pats in patterns.items():

    found = set()

    for pat in pats:
        found.update(
            p
            for p in ROOT.rglob(pat)
            if p.is_file()
        )

    report.append("")
    report.append(
        f"{group.upper()}:"
    )

    if not found:
        report.append(
            "  <NONE FOUND>"
        )
    else:
        for p in sorted(found):
            report.append(
                f"  {p.relative_to(ROOT)}"
            )

# ================================================================
# WRITE
# ================================================================

OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print(line())
print("ADV-v2 audit complete")
print(line())
print("Saved:")
print(OUT)
print()
print("Total files      :", len(all_files))
print("Python files     :", len(python_files))
print("Checkpoint files :", len(checkpoint_files))
print("CSV files        :", len(csv_files))
print("JSON files       :", len(json_files))
