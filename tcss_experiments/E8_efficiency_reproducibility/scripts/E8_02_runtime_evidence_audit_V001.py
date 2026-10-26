#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import re

import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E6 = (
    TAI / "E6_generalization_robustness"
)

E8 = (
    TAI / "E8_efficiency_reproducibility"
)

TABLES = E8 / "tables"
SUMMARY = E8 / "summary"

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Canonical BERT / DeBERTa E6_01 production runs
# ============================================================

BACKBONES = [
    "BERT",
    "DEBERTA",
]

SEEDS = [
    42,
    43,
    44,
]

STAGES = [
    "STAGE1",
    "CONTENT",
    "GATE",
    "CRITIC",
    "FINAL",
    "REPCACHE",
]


canonical_runs = []

for backbone in BACKBONES:

    for seed in SEEDS:

        for stage in STAGES:

            run = (
                E6
                / "runs"
                / (
                    f"RUN_E6_01_{backbone}_"
                    f"S{seed}_{stage}_V001"
                )
            )

            canonical_runs.append(
                {
                    "backbone": backbone,
                    "seed": seed,
                    "stage": stage,
                    "run_dir": run,
                }
            )


# ============================================================
# Runtime-like key/column names
# ============================================================

VALID_KEYS = {
    "elapsed",
    "elapsed_seconds",
    "elapsed_sec",
    "elapsed_time",
    "runtime",
    "runtime_seconds",
    "runtime_sec",
    "duration",
    "duration_seconds",
    "duration_sec",
    "wall_time",
    "wall_time_seconds",
    "wall_seconds",
    "training_time",
    "training_time_seconds",
    "epoch_time",
    "epoch_time_seconds",
    "time_seconds",
    "seconds",
}

INVALID_KEY_FRAGMENTS = {
    "timestamp",
    "datetime",
    "created",
    "modified",
    "timeout",
}


def key_is_runtime(key):

    k = str(key).strip().lower()

    if any(
        bad in k
        for bad in INVALID_KEY_FRAGMENTS
    ):
        return False

    if k in VALID_KEYS:
        return True

    if (
        (
            "elapsed" in k
            or "runtime" in k
            or "duration" in k
            or "wall_time" in k
            or "training_time" in k
            or "epoch_time" in k
        )
        and (
            "sec" in k
            or "time" in k
            or k in {
                "elapsed",
                "runtime",
                "duration",
            }
        )
    ):
        return True

    return False


def numeric_value(x):

    if isinstance(
        x,
        (int, float),
    ):
        return float(x)

    if not isinstance(
        x,
        str,
    ):
        return None

    s = x.strip()

    try:
        return float(s)

    except Exception:
        return None


# ============================================================
# JSON recursive extraction
# ============================================================

def walk_json(
    obj,
    source,
    prefix="",
):

    hits = []

    if isinstance(
        obj,
        dict,
    ):

        for key, value in obj.items():

            path = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            if key_is_runtime(
                key
            ):

                n = numeric_value(
                    value
                )

                hits.append(
                    {
                        "source_file":
                            str(source),

                        "source_type":
                            "JSON",

                        "field":
                            path,

                        "raw_value":
                            str(value),

                        "numeric_value":
                            n,
                    }
                )

            hits.extend(
                walk_json(
                    value,
                    source,
                    path,
                )
            )

    elif isinstance(
        obj,
        list,
    ):

        for i, value in enumerate(
            obj
        ):

            hits.extend(
                walk_json(
                    value,
                    source,
                    f"{prefix}[{i}]",
                )
            )

    return hits


# ============================================================
# Explicit textual timing patterns
# ============================================================

TEXT_PATTERNS = [
    (
        "elapsed_seconds",
        re.compile(
            r"\belapsed(?:[_ ]time)?\s*[:=]\s*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b",
            re.I,
        ),
    ),
    (
        "runtime_seconds",
        re.compile(
            r"\bruntime\s*[:=]\s*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b",
            re.I,
        ),
    ),
    (
        "duration_seconds",
        re.compile(
            r"\bduration\s*[:=]\s*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b",
            re.I,
        ),
    ),
    (
        "wall_time_seconds",
        re.compile(
            r"\bwall(?:[-_ ]clock)?(?:[_ ]time)?\s*[:=]\s*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b",
            re.I,
        ),
    ),
    (
        "epoch_time_seconds",
        re.compile(
            r"\bepoch(?:[_ ]time)?\s*[:=]\s*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|seconds)\b",
            re.I,
        ),
    ),
]


def scan_text_file(path):

    hits = []

    try:
        with path.open(
            "r",
            errors="replace",
        ) as f:

            for line_no, line in enumerate(
                f,
                start=1,
            ):

                for label, pattern in TEXT_PATTERNS:

                    m = pattern.search(
                        line
                    )

                    if m:

                        hits.append(
                            {
                                "source_file":
                                    str(path),

                                "source_type":
                                    "TEXT",

                                "field":
                                    label,

                                "raw_value":
                                    line.strip()[:500],

                                "numeric_value":
                                    float(
                                        m.group(1)
                                    ),

                                "line_number":
                                    line_no,
                            }
                        )

    except Exception:
        pass

    return hits


# ============================================================
# Scan one run
# ============================================================

def scan_run(info):

    run = info[
        "run_dir"
    ]

    base = {
        "backbone":
            info[
                "backbone"
            ],

        "seed":
            info[
                "seed"
            ],

        "stage":
            info[
                "stage"
            ],

        "run_dir":
            str(run),

        "run_exists":
            run.exists(),
    }

    rows = []

    if not run.exists():
        return rows

    # JSON
    for path in run.rglob(
        "*.json"
    ):

        try:
            obj = json.loads(
                path.read_text()
            )

            hits = walk_json(
                obj,
                path,
            )

            for hit in hits:
                rows.append(
                    {
                        **base,
                        **hit,
                    }
                )

        except Exception:
            pass

    # CSV
    for path in run.rglob(
        "*.csv"
    ):

        try:
            df = pd.read_csv(
                path
            )

            for col in df.columns:

                if not key_is_runtime(
                    col
                ):
                    continue

                for idx, value in enumerate(
                    df[col].tolist()
                ):

                    n = numeric_value(
                        value
                    )

                    rows.append(
                        {
                            **base,

                            "source_file":
                                str(path),

                            "source_type":
                                "CSV",

                            "field":
                                f"{col}[{idx}]",

                            "raw_value":
                                str(value),

                            "numeric_value":
                                n,

                            "line_number":
                                None,
                        }
                    )

        except Exception:
            pass

    # Text/log files
    text_candidates = []

    for pattern in [
        "*.log",
        "*.txt",
        "*.out",
    ]:

        text_candidates.extend(
            run.rglob(pattern)
        )

    seen = set()

    for path in text_candidates:

        if path in seen:
            continue

        seen.add(path)

        for hit in scan_text_file(
            path
        ):
            rows.append(
                {
                    **base,
                    **hit,
                }
            )

    return rows


# ============================================================
# Execute
# ============================================================

rows = []

for info in canonical_runs:

    rows.extend(
        scan_run(
            info
        )
    )


columns = [
    "backbone",
    "seed",
    "stage",
    "run_dir",
    "run_exists",
    "source_file",
    "source_type",
    "field",
    "raw_value",
    "numeric_value",
    "line_number",
]

if rows:

    df = pd.DataFrame(
        rows
    )

    for c in columns:

        if c not in df.columns:
            df[c] = None

    df = df[
        columns
    ]

else:

    df = pd.DataFrame(
        columns=columns
    )


out = (
    TABLES
    / "E8_02_RUNTIME_EVIDENCE_CANDIDATES_V001.csv"
)

df.to_csv(
    out,
    index=False,
)


# ============================================================
# Per-run evidence summary
# ============================================================

summary_rows = []

for info in canonical_runs:

    run_string = str(
        info[
            "run_dir"
        ]
    )

    g = df[
        df[
            "run_dir"
        ]
        == run_string
    ]

    numeric = g[
        g[
            "numeric_value"
        ].notna()
    ]

    summary_rows.append(
        {
            "backbone":
                info[
                    "backbone"
                ],

            "seed":
                info[
                    "seed"
                ],

            "stage":
                info[
                    "stage"
                ],

            "run_exists":
                info[
                    "run_dir"
                ].exists(),

            "runtime_evidence_rows":
                len(g),

            "numeric_runtime_evidence_rows":
                len(
                    numeric
                ),

            "has_explicit_runtime_evidence":
                len(
                    numeric
                ) > 0,
        }
    )


run_summary = pd.DataFrame(
    summary_rows
)

summary_path = (
    TABLES
    / "E8_02_RUNTIME_EVIDENCE_RUN_SUMMARY_V001.csv"
)

run_summary.to_csv(
    summary_path,
    index=False,
)


# ============================================================
# Status
# ============================================================

status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_02",

    "phase":
        "runtime_evidence_audit",

    "status":
        "AUDIT_DONE",

    "canonical_runs_scanned":
        len(
            canonical_runs
        ),

    "runtime_evidence_rows":
        len(df),

    "runs_with_numeric_runtime_evidence":
        int(
            run_summary[
                "has_explicit_runtime_evidence"
            ].sum()
        ),

    "file_mtime_used_as_runtime":
        False,

    "test_split_used":
        False,

    "candidate_table":
        str(out),

    "run_summary_table":
        str(summary_path),
}

(
    SUMMARY
    / "E8_02_RUNTIME_EVIDENCE_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2
    )
    + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 110)
print("E8_02 — CANONICAL RUNTIME EVIDENCE AUDIT")
print("=" * 110)

print(
    run_summary.to_string(
        index=False
    )
)

print()
print("=" * 110)
print("E8_02 — NUMERIC RUNTIME CANDIDATES")
print("=" * 110)

numeric = df[
    df[
        "numeric_value"
    ].notna()
]

if len(numeric) == 0:

    print(
        "No explicit numeric runtime evidence "
        "was recovered from canonical run artifacts."
    )

else:

    show = numeric[
        [
            "backbone",
            "seed",
            "stage",
            "source_type",
            "field",
            "numeric_value",
            "source_file",
        ]
    ]

    print(
        show.head(
            100
        ).to_string(
            index=False
        )
    )


print()
print("=" * 110)
print("AUDIT")
print("=" * 110)

print(
    "CANONICAL RUNS SCANNED        :",
    len(
        canonical_runs
    )
)

print(
    "RUNTIME EVIDENCE ROWS         :",
    len(df)
)

print(
    "RUNS WITH NUMERIC EVIDENCE    :",
    int(
        run_summary[
            "has_explicit_runtime_evidence"
        ].sum()
    )
)

print(
    "FILE MTIME USED AS RUNTIME    : FALSE"
)

print(
    "MODEL RETRAINED               : FALSE"
)

print(
    "TEST USED                     : FALSE"
)

print("=" * 110)
