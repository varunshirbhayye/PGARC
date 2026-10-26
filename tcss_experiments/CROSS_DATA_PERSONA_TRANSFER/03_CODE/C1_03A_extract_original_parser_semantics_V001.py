#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json
import re
import sys

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = ROOT / "tai_experiments" / "CROSS_DATA_PERSONA_TRANSFER"

SOURCE = (
    CDPT
    / "02_DATA_AUDIT"
    / "C1_02_ORIGINAL_PIPELINE_SNAPSHOT_V001.py"
)

EXPECTED_SHA = (
    "f2f19cde915f684acdfc7c6f6c0b87d6db84b012ea62a2116dde936b5684e30d"
)

OUT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"

REPORT = OUT / "C1_03A_ORIGINAL_PARSER_SEMANTICS_V001.txt"
INDEX = OUT / "C1_03A_ORIGINAL_PARSER_SEMANTICS_V001.json"
DECISION = SUMMARY / "C1_03A_PARSER_SEMANTICS_DECISION_V001.txt"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


if not SOURCE.exists():
    print(f"ERROR: missing source snapshot: {SOURCE}")
    sys.exit(2)

source_sha = sha256(SOURCE)

if source_sha != EXPECTED_SHA:
    print("ERROR: source SHA mismatch")
    print("expected:", EXPECTED_SHA)
    print("actual:  ", source_sha)
    sys.exit(2)

text = SOURCE.read_text(
    encoding="utf-8",
    errors="replace",
)

lines = text.splitlines()
tree = ast.parse(text)

# Keywords specifically chosen to locate dataset parsing semantics.
keywords = [
    "train_self_original",
    "valid_self_original",
    "your persona",
    "partner's persona",
    "persona",
    "speaker",
    "utterance",
    "dialogue",
    "block",
    "split",
    "\\t",
    "startswith",
    "line_no",
    "turn",
]


def source_block(node):
    start = node.lineno
    end = getattr(node, "end_lineno", start)

    body = "\n".join(
        f"{i:5d}: {lines[i-1]}"
        for i in range(start, end + 1)
    )

    return start, end, body


candidates = []

for node in ast.walk(tree):

    if not isinstance(
        node,
        (
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef,
        ),
    ):
        continue

    start, end, body = source_block(node)
    low = body.lower()

    hits = [
        k
        for k in keywords
        if k.lower() in low
    ]

    if hits:
        candidates.append(
            {
                "type": type(node).__name__,
                "name": node.name,
                "start": start,
                "end": end,
                "hits": hits,
                "score": len(hits),
                "body": body,
            }
        )


candidates.sort(
    key=lambda x: (
        -x["score"],
        x["start"],
    )
)

# Exact high-value lines outside functions as well.
line_hits = []

patterns = [
    r"train_self_original",
    r"valid_self_original",
    r"your persona",
    r"partner.?s persona",
    r"split\(",
    r"\\t",
    r"speaker",
    r"utterance",
    r"persona",
]

compiled = [
    re.compile(p, re.I)
    for p in patterns
]

for i, line in enumerate(lines, start=1):
    if any(p.search(line) for p in compiled):
        line_hits.append(
            {
                "line": i,
                "text": line,
            }
        )


result = {
    "status": "PASS",
    "source": str(SOURCE),
    "source_sha256": source_sha,
    "expected_sha256": EXPECTED_SHA,
    "hash_match": True,
    "candidate_blocks": [
        {
            "type": x["type"],
            "name": x["name"],
            "start": x["start"],
            "end": x["end"],
            "score": x["score"],
            "hits": x["hits"],
        }
        for x in candidates
    ],
    "line_hits": line_hits,
    "training_performed": False,
    "dataset_modified": False,
    "download_performed": False,
}

INDEX.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


report = []

report.append(
    "C1.03A ORIGINAL ADV-V2 PARSER SEMANTICS AUDIT"
)

report.append("=" * 80)

report.append(f"SOURCE={SOURCE}")
report.append(f"SHA256={source_sha}")
report.append("HASH_MATCH=True")
report.append("")

report.append("CANDIDATE FUNCTIONS / CLASSES")
report.append("-" * 80)

for x in candidates:
    report.append(
        f"{x['type']} {x['name']} "
        f"lines={x['start']}-{x['end']} "
        f"score={x['score']} "
        f"hits={','.join(x['hits'])}"
    )

report.append("")
report.append("HIGH-VALUE SOURCE LINES")
report.append("-" * 80)

for x in line_hits:
    report.append(
        f"{x['line']:5d}: {x['text']}"
    )

report.append("")
report.append("TOP RELEVANT SOURCE BLOCKS")
report.append("=" * 80)

# Save only top blocks to keep report readable.
for x in candidates[:8]:

    report.append("")
    report.append(
        f"[{x['type']}] {x['name']} "
        f"lines {x['start']}-{x['end']}"
    )

    report.append(
        f"HITS={','.join(x['hits'])}"
    )

    report.append("-" * 80)
    report.append(x["body"])


REPORT.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)


decision = []

decision.append(
    "C1.03A PARSER SEMANTICS DECISION"
)

decision.append("=" * 80)

if candidates:

    final = "PASS"

    decision.append("FINAL=PASS")
    decision.append(
        f"Verified source SHA: {source_sha}"
    )

    decision.append(
        f"Relevant source blocks found: {len(candidates)}"
    )

    decision.append(
        "Exact source semantics have been extracted for manual scientific review."
    )

    decision.append(
        "No speaker-to-profile mapping is authorized yet."
    )

else:

    final = "FAIL"

    decision.append("FINAL=FAIL")

    decision.append(
        "No relevant parser blocks could be identified."
    )


decision.append("")
decision.append("training_performed=False")
decision.append("dataset_modified=False")
decision.append("download_performed=False")
decision.append("persona_bank_authorized=False")

DECISION.write_text(
    "\n".join(decision) + "\n",
    encoding="utf-8",
)

print("\n".join(decision))

print("")
print("Most relevant source blocks:")
print("-" * 80)

for x in candidates[:12]:
    print(
        f"{x['name']}: "
        f"lines {x['start']}-{x['end']} "
        f"score={x['score']} "
        f"hits={','.join(x['hits'])}"
    )

print("")
print("Important parsing/source lines:")
print("-" * 80)

for x in line_hits[:80]:
    print(
        f"{x['line']:5d}: {x['text']}"
    )

if final != "PASS":
    sys.exit(2)
