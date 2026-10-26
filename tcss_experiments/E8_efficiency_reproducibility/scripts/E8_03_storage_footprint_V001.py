#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import json
import os

import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E6 = TAI / "E6_generalization_robustness"
E7 = TAI / "E7_geometry_orthogonality"
E8 = TAI / "E8_efficiency_reproducibility"

TABLES = E8 / "tables"
SUMMARY = E8 / "summary"

TABLES.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)


SCOPES = {
    "E1": E1,
    "E6": E6,
    "E7": E7,
}


def human_bytes(n):

    x = float(n)

    for unit in [
        "B",
        "KB",
        "MB",
        "GB",
        "TB",
    ]:

        if x < 1024:
            return f"{x:.2f} {unit}"

        x /= 1024.0

    return f"{x:.2f} PB"


def category(path):

    suffix = path.suffix.lower()
    name = path.name.lower()

    if suffix in {
        ".pt",
        ".pth",
        ".bin",
        ".safetensors",
        ".ckpt",
    }:
        return "MODEL_CHECKPOINTS"

    if suffix in {
        ".npy",
        ".npz",
    }:
        return "REPRESENTATION_ARRAYS"

    if suffix in {
        ".csv",
        ".parquet",
        ".xlsx",
    }:
        return "RESULT_TABLES"

    if suffix in {
        ".png",
        ".jpg",
        ".jpeg",
        ".svg",
        ".pdf",
    }:
        return "FIGURES_REPORTS"

    if suffix in {
        ".py",
        ".sh",
        ".ipynb",
    }:
        return "CODE"

    if suffix in {
        ".log",
        ".out",
        ".err",
    }:
        return "LOGS"

    if suffix in {
        ".json",
        ".txt",
        ".yaml",
        ".yml",
    } or name == "command.txt":
        return "PROVENANCE_METADATA"

    return "OTHER"


def scan_scope(label, root):

    category_bytes = defaultdict(int)
    category_files = defaultdict(int)

    extension_bytes = defaultdict(int)
    extension_files = defaultdict(int)

    top_level_bytes = defaultdict(int)

    file_rows = []

    total_bytes = 0
    total_files = 0

    if not root.exists():
        return {
            "total_bytes": 0,
            "total_files": 0,
            "categories": [],
            "extensions": [],
            "top_level": [],
            "files": [],
        }

    for dirpath, _, filenames in os.walk(root):

        d = Path(dirpath)

        for filename in filenames:

            p = d / filename

            try:
                size = p.stat().st_size
            except Exception:
                continue

            total_bytes += size
            total_files += 1

            cat = category(p)

            category_bytes[cat] += size
            category_files[cat] += 1

            ext = (
                p.suffix.lower()
                if p.suffix
                else "<none>"
            )

            extension_bytes[ext] += size
            extension_files[ext] += 1

            try:
                rel = p.relative_to(root)
                top = rel.parts[0]
            except Exception:
                rel = p
                top = "<unknown>"

            top_level_bytes[top] += size

            file_rows.append(
                {
                    "scope": label,
                    "path": str(p),
                    "relative_path": str(rel),
                    "category": cat,
                    "extension": ext,
                    "size_bytes": size,
                }
            )

    categories = []

    for cat in sorted(category_bytes):

        b = category_bytes[cat]

        categories.append(
            {
                "scope": label,
                "category": cat,
                "files": category_files[cat],
                "bytes": b,
                "gb": b / 1024**3,
                "percent_of_scope":
                    (
                        b / total_bytes * 100
                        if total_bytes
                        else 0
                    ),
            }
        )

    extensions = []

    for ext in sorted(
        extension_bytes,
        key=lambda x: extension_bytes[x],
        reverse=True,
    ):

        b = extension_bytes[ext]

        extensions.append(
            {
                "scope": label,
                "extension": ext,
                "files": extension_files[ext],
                "bytes": b,
                "gb": b / 1024**3,
            }
        )

    top_level = []

    for name in sorted(
        top_level_bytes,
        key=lambda x: top_level_bytes[x],
        reverse=True,
    ):

        b = top_level_bytes[name]

        top_level.append(
            {
                "scope": label,
                "top_level_entry": name,
                "bytes": b,
                "gb": b / 1024**3,
                "percent_of_scope":
                    (
                        b / total_bytes * 100
                        if total_bytes
                        else 0
                    ),
            }
        )

    file_rows.sort(
        key=lambda x: x["size_bytes"],
        reverse=True,
    )

    return {
        "total_bytes": total_bytes,
        "total_files": total_files,
        "categories": categories,
        "extensions": extensions,
        "top_level": top_level,
        "files": file_rows,
    }


all_category_rows = []
all_extension_rows = []
all_top_rows = []
all_file_rows = []
scope_rows = []

scan_results = {}


for label, root in SCOPES.items():

    print(
        f"Scanning {label}: {root}"
    )

    result = scan_scope(
        label,
        root,
    )

    scan_results[label] = result

    scope_rows.append(
        {
            "scope": label,
            "path": str(root),
            "files": result["total_files"],
            "bytes": result["total_bytes"],
            "gb": result["total_bytes"] / 1024**3,
        }
    )

    all_category_rows.extend(
        result["categories"]
    )

    all_extension_rows.extend(
        result["extensions"]
    )

    all_top_rows.extend(
        result["top_level"]
    )

    all_file_rows.extend(
        result["files"]
    )


scope_df = pd.DataFrame(
    scope_rows
)

category_df = pd.DataFrame(
    all_category_rows
)

extension_df = pd.DataFrame(
    all_extension_rows
)

top_df = pd.DataFrame(
    all_top_rows
)

files_df = pd.DataFrame(
    all_file_rows
)


scope_df.to_csv(
    TABLES
    / "E8_03_SCOPE_STORAGE_V001.csv",
    index=False,
)

category_df.to_csv(
    TABLES
    / "E8_03_STORAGE_BY_CATEGORY_V001.csv",
    index=False,
)

extension_df.to_csv(
    TABLES
    / "E8_03_STORAGE_BY_EXTENSION_V001.csv",
    index=False,
)

top_df.to_csv(
    TABLES
    / "E8_03_STORAGE_BY_TOP_LEVEL_V001.csv",
    index=False,
)

files_df.head(
    100
).to_csv(
    TABLES
    / "E8_03_LARGEST_FILES_TOP100_V001.csv",
    index=False,
)


# ============================================================
# E6-specific largest run/cache directories
# ============================================================

def immediate_child_sizes(root):

    rows = []

    if not root.exists():
        return rows

    for child in root.iterdir():

        if not child.is_dir():
            continue

        total = 0
        files = 0

        for dirpath, _, filenames in os.walk(
            child
        ):

            for filename in filenames:

                p = Path(dirpath) / filename

                try:
                    total += p.stat().st_size
                    files += 1
                except Exception:
                    pass

        rows.append(
            {
                "parent": str(root),
                "directory": child.name,
                "files": files,
                "bytes": total,
                "gb": total / 1024**3,
            }
        )

    rows.sort(
        key=lambda x: x["bytes"],
        reverse=True,
    )

    return rows


e6_runs = immediate_child_sizes(
    E6 / "runs"
)

e6_cache = immediate_child_sizes(
    E6 / "cache"
)


pd.DataFrame(
    e6_runs
).to_csv(
    TABLES
    / "E8_03_E6_RUN_DIRECTORY_SIZES_V001.csv",
    index=False,
)

pd.DataFrame(
    e6_cache
).to_csv(
    TABLES
    / "E8_03_E6_CACHE_DIRECTORY_SIZES_V001.csv",
    index=False,
)


status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_03",

    "name":
        "storage_footprint",

    "status":
        "DONE",

    "scopes":
        {
            row["scope"]: {
                "bytes": int(row["bytes"]),
                "gb": float(row["gb"]),
                "files": int(row["files"]),
            }
            for row in scope_rows
        },

    "interpretation_constraint":
        "Experiment-directory footprint must not "
        "be interpreted as deployed Adv-v2 model size.",

    "model_retrained":
        False,

    "test_split_used":
        False,
}


(
    SUMMARY
    / "E8_03_FINAL_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 110)
print("E8_03 — SCOPE STORAGE")
print("=" * 110)

print(
    scope_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 110)
print("E8_03 — E6 STORAGE BY CATEGORY")
print("=" * 110)

e6_categories = category_df[
    category_df[
        "scope"
    ]
    == "E6"
].sort_values(
    "bytes",
    ascending=False,
)

print(
    e6_categories.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 110)
print("E8_03 — E6 TOP-LEVEL STORAGE")
print("=" * 110)

e6_top = top_df[
    top_df[
        "scope"
    ]
    == "E6"
].sort_values(
    "bytes",
    ascending=False,
)

print(
    e6_top.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 110)
print("E8_03 — LARGEST E6 CACHE DIRECTORIES")
print("=" * 110)

if e6_cache:

    print(
        pd.DataFrame(
            e6_cache[:20]
        ).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

else:
    print("No E6 cache directories found.")


print()
print("=" * 110)
print("AUDIT")
print("=" * 110)
print("STORAGE SCOPES ANALYZED : E1 / E6 / E7")
print("MODEL RETRAINED         : FALSE")
print("TEST USED               : FALSE")
print("DEPLOYED SIZE CLAIM     : NOT INFERRED FROM EXPERIMENT DIRECTORY")
print("=" * 110)
