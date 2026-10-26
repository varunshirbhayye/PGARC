#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import os
import re
import sys
from collections import Counter

ROOT = Path("/data/mtech/Varun/Project3/adv_v2_persona_subspace_distilbert_k200")
CDPT = ROOT / "tai_experiments" / "CROSS_DATA_PERSONA_TRANSFER"

OUTDIR = CDPT / "02_DATA_AUDIT"
SUMMARYDIR = CDPT / "07_SUMMARY"

PROV = (
    ROOT
    / "tai_experiments"
    / "00_MASTER"
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

# We audit the clean Project1 copy first.
# We do NOT use Project2/E10 as authority.
PERSONA_ROOT = Path(
    "/data/mtech/Varun/Project1/NLP_Project_V6/Persona-Chat/personachat"
)

FILES = [
    "train_self_original.txt",
    "valid_self_original.txt",
    "train_both_original.txt",
    "valid_both_original.txt",
    "train_self_revised.txt",
    "valid_self_revised.txt",
]

AUDIT_JSON = OUTDIR / "C1_01_PERSONACHAT_SCHEMA_AUDIT_V001.json"
AUDIT_TXT = OUTDIR / "C1_01_PERSONACHAT_SCHEMA_AUDIT_V001.txt"
SAMPLE_TXT = OUTDIR / "C1_01_PERSONACHAT_SAFE_SAMPLE_V001.txt"
SUMMARY_TXT = SUMMARYDIR / "C1_01_PERSONACHAT_DECISION_V001.txt"


def sha256(path: Path, block=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def recursively_find_keys(obj, wanted, prefix=""):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{prefix}.{k}" if prefix else k
            if k in wanted:
                found.append((here, v))
            found.extend(recursively_find_keys(v, wanted, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(recursively_find_keys(v, wanted, f"{prefix}[{i}]"))
    return found


def parse_personachat(path: Path):
    """
    Parses original ParlAI PersonaChat txt format conservatively.

    Conversation blocks restart when line number == 1.
    Persona lines normally look like:
      1 your persona: ...
      1 partner's persona: ...
    Dialogue lines normally contain TAB-separated turns.
    """
    stats = Counter()

    dialogue_count = 0
    current_has_content = False
    your_persona = []
    partner_persona = []
    current_turns = 0

    dialogue_persona_sizes = []
    dialogue_partner_persona_sizes = []
    dialogue_turn_counts = []

    safe_examples = []

    prev_num = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            stats["physical_lines"] += 1
            line = raw.rstrip("\n")

            m = re.match(r"^(\d+)\s(.*)$", line)
            if not m:
                stats["unparsed_lines"] += 1
                continue

            line_no = int(m.group(1))
            payload = m.group(2)

            # New dialogue starts whenever indexing restarts to 1,
            # except for the first line in the file.
            if line_no == 1 and current_has_content and prev_num is not None and prev_num != 1:
                dialogue_count += 1
                dialogue_persona_sizes.append(len(your_persona))
                dialogue_partner_persona_sizes.append(len(partner_persona))
                dialogue_turn_counts.append(current_turns)

                your_persona = []
                partner_persona = []
                current_turns = 0
                current_has_content = False

            current_has_content = True
            prev_num = line_no

            low = payload.lower()

            if low.startswith("your persona:"):
                text = payload.split(":", 1)[1].strip()
                your_persona.append(text)
                stats["your_persona_lines"] += 1

                if len(safe_examples) < 6:
                    safe_examples.append(("your_persona", text))
                continue

            if low.startswith("partner's persona:"):
                text = payload.split(":", 1)[1].strip()
                partner_persona.append(text)
                stats["partner_persona_lines"] += 1

                if len(safe_examples) < 6:
                    safe_examples.append(("partner_persona", text))
                continue

            if "\t" in payload:
                parts = payload.split("\t")
                current_turns += 1
                stats["dialogue_turn_lines"] += 1
                stats["tab_fields_total"] += len(parts)

                if len(safe_examples) < 12:
                    a = parts[0][:250]
                    b = parts[1][:250] if len(parts) > 1 else ""
                    safe_examples.append(("dialogue", f"A={a} || B={b}"))
            else:
                stats["non_tab_non_persona_lines"] += 1

    if current_has_content:
        dialogue_count += 1
        dialogue_persona_sizes.append(len(your_persona))
        dialogue_partner_persona_sizes.append(len(partner_persona))
        dialogue_turn_counts.append(current_turns)

    stats["dialogues"] = dialogue_count

    def basic_dist(values):
        if not values:
            return {
                "count": 0,
                "min": None,
                "max": None,
                "mean": None,
            }
        return {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / len(values),
        }

    return {
        "stats": dict(stats),
        "your_persona_per_dialogue": basic_dist(dialogue_persona_sizes),
        "partner_persona_per_dialogue": basic_dist(dialogue_partner_persona_sizes),
        "turns_per_dialogue": basic_dist(dialogue_turn_counts),
        "safe_examples": safe_examples,
    }


result = {
    "status": "PASS",
    "python": {
        "executable": sys.executable,
        "version": sys.version,
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
    },
    "rules": {
        "project2_used_as_authority": False,
        "e10_used_as_authority": False,
        "training_performed": False,
        "data_modified": False,
        "downloads_performed": False,
    },
    "provenance_file": {},
    "persona_root": str(PERSONA_ROOT),
    "files": {},
}

# ------------------------------------------------------------
# Provenance
# ------------------------------------------------------------

if not PROV.exists():
    result["status"] = "FAIL"
    result["provenance_file"]["exists"] = False
else:
    result["provenance_file"]["exists"] = True
    result["provenance_file"]["path"] = str(PROV)
    result["provenance_file"]["sha256"] = sha256(PROV)

    with PROV.open("r", encoding="utf-8") as f:
        prov = json.load(f)

    keys = recursively_find_keys(
        prov,
        {
            "original_personachat_preprocessing",
            "train_self_original.txt",
            "valid_self_original.txt",
            "raw_files",
            "source_files",
            "input_files",
        },
    )
    result["provenance_file"]["relevant_entries"] = [
        {"key": k, "value": v} for k, v in keys
    ]

# ------------------------------------------------------------
# PersonaChat files
# ------------------------------------------------------------

if not PERSONA_ROOT.exists():
    result["status"] = "FAIL"

for fname in FILES:
    p = PERSONA_ROOT / fname

    entry = {
        "path": str(p),
        "exists": p.exists(),
    }

    if p.exists():
        entry["bytes"] = p.stat().st_size
        entry["sha256"] = sha256(p)
        entry["schema"] = parse_personachat(p)

    result["files"][fname] = entry


# We require original self train + validation for the next stage.
required = ["train_self_original.txt", "valid_self_original.txt"]

for fname in required:
    if not result["files"][fname]["exists"]:
        result["status"] = "FAIL"


# ------------------------------------------------------------
# Human-readable audit
# ------------------------------------------------------------

AUDIT_JSON.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

lines = []
lines.append("C1.01 PERSONACHAT SCHEMA AUDIT")
lines.append("=" * 72)
lines.append(f"STATUS={result['status']}")
lines.append(f"PYTHON={result['python']['executable']}")
lines.append(f"VIRTUAL_ENV={result['python']['virtual_env']}")
lines.append(f"PERSONA_ROOT={PERSONA_ROOT}")
lines.append("")
lines.append("PROVENANCE")
lines.append("-" * 72)

if result["provenance_file"].get("exists"):
    lines.append(f"FILE={PROV}")
    lines.append(f"SHA256={result['provenance_file']['sha256']}")
    for x in result["provenance_file"].get("relevant_entries", []):
        lines.append(f"{x['key']} = {x['value']}")
else:
    lines.append("PROVENANCE_FILE_MISSING")

lines.append("")
lines.append("DATA FILES")
lines.append("-" * 72)

for fname, entry in result["files"].items():
    lines.append(f"\n[{fname}]")
    lines.append(f"exists={entry['exists']}")

    if entry["exists"]:
        lines.append(f"bytes={entry['bytes']}")
        lines.append(f"sha256={entry['sha256']}")

        schema = entry["schema"]
        s = schema["stats"]

        for key in [
            "physical_lines",
            "dialogues",
            "your_persona_lines",
            "partner_persona_lines",
            "dialogue_turn_lines",
            "unparsed_lines",
            "non_tab_non_persona_lines",
        ]:
            lines.append(f"{key}={s.get(key, 0)}")

        lines.append(
            "your_persona_per_dialogue="
            + json.dumps(schema["your_persona_per_dialogue"])
        )
        lines.append(
            "partner_persona_per_dialogue="
            + json.dumps(schema["partner_persona_per_dialogue"])
        )
        lines.append(
            "turns_per_dialogue="
            + json.dumps(schema["turns_per_dialogue"])
        )

lines.append("")
lines.append("C1.01 SAFETY")
lines.append("-" * 72)
lines.append("model_training_performed=False")
lines.append("data_modified=False")
lines.append("download_performed=False")
lines.append("Project2_used_as_authority=False")
lines.append("E10_used_as_authority=False")

AUDIT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------
# Safe structural sample
# ------------------------------------------------------------

sample_lines = [
    "C1.01 STRUCTURAL SAMPLE",
    "=" * 72,
    "Purpose: verify PersonaChat schema only.",
    "",
]

for fname in required:
    e = result["files"][fname]
    if not e["exists"]:
        continue

    sample_lines.append(f"[{fname}]")
    for typ, txt in e["schema"]["safe_examples"]:
        sample_lines.append(f"{typ}: {txt}")
    sample_lines.append("")

SAMPLE_TXT.write_text("\n".join(sample_lines), encoding="utf-8")


# ------------------------------------------------------------
# Decision
# ------------------------------------------------------------

train = result["files"]["train_self_original.txt"]
valid = result["files"]["valid_self_original.txt"]

decision = []

if result["status"] == "PASS":
    tstats = train["schema"]["stats"]
    vstats = valid["schema"]["stats"]

    persona_ok = (
        tstats.get("your_persona_lines", 0) > 0
        and vstats.get("your_persona_lines", 0) > 0
    )

    turns_ok = (
        tstats.get("dialogue_turn_lines", 0) > 0
        and vstats.get("dialogue_turn_lines", 0) > 0
    )

    if persona_ok and turns_ok:
        final = "PASS"
        statement = (
            "Original self PersonaChat files contain both explicit persona "
            "profile lines and dialogue-turn structure. They are suitable "
            "for the next provenance/split audit. Persona-bank construction "
            "is NOT yet authorized until C1 completes."
        )
    else:
        final = "FAIL"
        statement = (
            "Expected PersonaChat persona/dialogue structure was not verified."
        )
else:
    final = "FAIL"
    statement = "Required files or provenance checks failed."

decision.extend([
    "C1.01 PERSONACHAT DECISION",
    "=" * 72,
    f"FINAL={final}",
    statement,
    "",
    "No model training was performed.",
    "No PersonaChat file was modified.",
    "No DailyDialog data was downloaded.",
])

SUMMARY_TXT.write_text("\n".join(decision) + "\n", encoding="utf-8")

print("\n".join(lines))
print("")
print("\n".join(decision))

if final != "PASS":
    sys.exit(2)
