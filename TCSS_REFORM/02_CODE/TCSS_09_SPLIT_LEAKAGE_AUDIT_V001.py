#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import re


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

DATA = ROOT / "processed_data"

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_09_SPLIT_LEAKAGE_AUDIT"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_records(path):

    x = json.loads(
        path.read_text()
    )

    if not isinstance(x, list):
        raise RuntimeError(
            f"{path} is not a JSON list"
        )

    return x


def detect_text_key(records):

    candidates = [
        "text",
        "utterance",
        "sentence",
        "content",
        "response",
        "message",
    ]

    if not records:
        return None

    keys = set()

    for r in records[:100]:
        keys.update(
            r.keys()
        )

    for key in candidates:
        if key in keys:
            return key

    return None


def normalize_text(x):

    x = str(x)

    x = x.strip().lower()

    x = re.sub(
        r"\s+",
        " ",
        x,
    )

    return x


# ============================================================
# Discover available splits
# ============================================================

candidate_files = {
    "train": DATA / "train.json",
    "val": DATA / "val.json",
    "test": DATA / "test.json",
}

split_files = {
    name: path
    for name, path
    in candidate_files.items()
    if path.exists()
}

if "train" not in split_files:
    raise FileNotFoundError(
        DATA / "train.json"
    )

if "val" not in split_files:
    raise FileNotFoundError(
        DATA / "val.json"
    )

print("=" * 120)
print("TCSS-09 SPLIT LEAKAGE AUDIT V001")
print("=" * 120)

print(
    "Splits found:",
    ", ".join(
        split_files.keys()
    )
)

# ============================================================
# Load and validate
# ============================================================

records = {}
text_keys = {}

for split, path in split_files.items():

    rs = load_records(
        path
    )

    records[split] = rs

    if not rs:
        raise RuntimeError(
            f"{split}: empty split"
        )

    required = {
        "speaker_id",
        "dialogue_id",
    }

    missing = required - set(
        rs[0].keys()
    )

    if missing:
        raise RuntimeError(
            f"{split}: missing keys "
            f"{sorted(missing)}"
        )

    text_keys[split] = (
        detect_text_key(rs)
    )

    print()
    print(
        f"{split.upper():6s} | "
        f"records={len(rs):7d} | "
        f"text_key={text_keys[split]} | "
        f"sha256={sha256(path)}"
    )


# ============================================================
# Construct split-level sets
# ============================================================

speaker_sets = {}
dialogue_sets = {}
text_sets_exact = {}
text_sets_norm = {}

dialogue_to_speakers = {}
dialogue_to_records = {}

for split, rs in records.items():

    speaker_sets[split] = {
        str(r["speaker_id"])
        for r in rs
    }

    dialogue_sets[split] = {
        str(r["dialogue_id"])
        for r in rs
    }

    d2s = defaultdict(set)
    d2r = defaultdict(int)

    for r in rs:

        d = str(
            r["dialogue_id"]
        )

        s = str(
            r["speaker_id"]
        )

        d2s[d].add(s)
        d2r[d] += 1

    dialogue_to_speakers[
        split
    ] = d2s

    dialogue_to_records[
        split
    ] = d2r

    text_key = text_keys[
        split
    ]

    if text_key is None:

        text_sets_exact[
            split
        ] = set()

        text_sets_norm[
            split
        ] = set()

    else:

        exact = set()
        norm = set()

        for r in rs:

            value = r.get(
                text_key
            )

            if value is None:
                continue

            value = str(
                value
            ).strip()

            if not value:
                continue

            exact.add(
                value
            )

            norm.add(
                normalize_text(value)
            )

        text_sets_exact[
            split
        ] = exact

        text_sets_norm[
            split
        ] = norm


# ============================================================
# Split summaries
# ============================================================

split_summary = {}

for split in split_files:

    rs = records[
        split
    ]

    split_summary[
        split
    ] = {
        "records":
            len(rs),

        "unique_speakers":
            len(
                speaker_sets[split]
            ),

        "unique_dialogues":
            len(
                dialogue_sets[split]
            ),

        "unique_exact_texts":
            len(
                text_sets_exact[split]
            ),

        "unique_normalized_texts":
            len(
                text_sets_norm[split]
            ),

        "text_key":
            text_keys[split],

        "source_file":
            str(
                split_files[split]
            ),

        "source_sha256":
            sha256(
                split_files[split]
            ),
    }


# ============================================================
# Pairwise overlaps
# ============================================================

names = list(
    split_files.keys()
)

pair_rows = []

overlap_dialogue_rows = []

pairwise = {}

for i in range(
    len(names)
):

    for j in range(
        i + 1,
        len(names)
    ):

        a = names[i]
        b = names[j]

        speaker_overlap = (
            speaker_sets[a]
            &
            speaker_sets[b]
        )

        dialogue_overlap = (
            dialogue_sets[a]
            &
            dialogue_sets[b]
        )

        exact_text_overlap = (
            text_sets_exact[a]
            &
            text_sets_exact[b]
        )

        norm_text_overlap = (
            text_sets_norm[a]
            &
            text_sets_norm[b]
        )

        # Number of utterance records in each split whose
        # dialogue ID appears in the other split.
        a_records_in_shared_dialogues = sum(
            1
            for r in records[a]
            if str(
                r["dialogue_id"]
            ) in dialogue_overlap
        )

        b_records_in_shared_dialogues = sum(
            1
            for r in records[b]
            if str(
                r["dialogue_id"]
            ) in dialogue_overlap
        )

        key = f"{a}__{b}"

        pairwise[key] = {
            "split_a":
                a,

            "split_b":
                b,

            "speaker_overlap_count":
                len(
                    speaker_overlap
                ),

            "dialogue_overlap_count":
                len(
                    dialogue_overlap
                ),

            "exact_text_overlap_count":
                len(
                    exact_text_overlap
                ),

            "normalized_text_overlap_count":
                len(
                    norm_text_overlap
                ),

            "split_a_shared_dialogue_records":
                a_records_in_shared_dialogues,

            "split_b_shared_dialogue_records":
                b_records_in_shared_dialogues,

            "split_a_shared_dialogue_record_pct":
                (
                    100.0
                    * a_records_in_shared_dialogues
                    / len(records[a])
                ),

            "split_b_shared_dialogue_record_pct":
                (
                    100.0
                    * b_records_in_shared_dialogues
                    / len(records[b])
                ),

            "split_a_dialogues_shared_pct":
                (
                    100.0
                    * len(dialogue_overlap)
                    / len(dialogue_sets[a])
                ),

            "split_b_dialogues_shared_pct":
                (
                    100.0
                    * len(dialogue_overlap)
                    / len(dialogue_sets[b])
                ),
        }

        pair_rows.append(
            pairwise[key]
        )

        for d in sorted(
            dialogue_overlap
        ):

            speakers_a = sorted(
                dialogue_to_speakers[
                    a
                ][d]
            )

            speakers_b = sorted(
                dialogue_to_speakers[
                    b
                ][d]
            )

            overlap_dialogue_rows.append({
                "split_a":
                    a,

                "split_b":
                    b,

                "dialogue_id":
                    d,

                "speakers_a":
                    "|".join(
                        speakers_a
                    ),

                "speakers_b":
                    "|".join(
                        speakers_b
                    ),

                "same_speaker_across_splits":
                    bool(
                        set(speakers_a)
                        &
                        set(speakers_b)
                    ),

                "records_a":
                    dialogue_to_records[
                        a
                    ][d],

                "records_b":
                    dialogue_to_records[
                        b
                    ][d],
            })


# ============================================================
# Triple overlap if train/val/test all exist
# ============================================================

triple = {}

if all(
    x in split_files
    for x in (
        "train",
        "val",
        "test",
    )
):

    triple_speakers = (
        speaker_sets["train"]
        &
        speaker_sets["val"]
        &
        speaker_sets["test"]
    )

    triple_dialogues = (
        dialogue_sets["train"]
        &
        dialogue_sets["val"]
        &
        dialogue_sets["test"]
    )

    triple = {
        "speaker_overlap_all_three":
            len(
                triple_speakers
            ),

        "dialogue_overlap_all_three":
            len(
                triple_dialogues
            ),
    }


# ============================================================
# Global split-disjointness conclusions
# ============================================================

all_speaker_pairwise_zero = all(
    row[
        "speaker_overlap_count"
    ] == 0
    for row in pair_rows
)

all_dialogue_pairwise_zero = all(
    row[
        "dialogue_overlap_count"
    ] == 0
    for row in pair_rows
)

all_exact_text_pairwise_zero = all(
    row[
        "exact_text_overlap_count"
    ] == 0
    for row in pair_rows
)


audit = {
    "status":
        "PASS",

    "experiment":
        "TCSS_09_SPLIT_LEAKAGE_AUDIT",

    "version":
        "V001",

    "analysis_only":
        True,

    "model_training_performed":
        False,

    "model_retraining_performed":
        False,

    "split_summary":
        split_summary,

    "pairwise_overlap":
        pairwise,

    "triple_overlap":
        triple,

    "conclusions": {
        "speaker_disjoint":
            all_speaker_pairwise_zero,

        "dialogue_disjoint":
            all_dialogue_pairwise_zero,

        "exact_text_disjoint":
            all_exact_text_pairwise_zero,

        "speaker_split_interpretation":
            (
                "speaker-disjoint"
                if all_speaker_pairwise_zero
                else
                "speaker-overlap-present"
            ),

        "dialogue_split_interpretation":
            (
                "dialogue-independent"
                if all_dialogue_pairwise_zero
                else
                "dialogue-overlap-present"
            ),
    },
}


# ============================================================
# Save JSON
# ============================================================

json_path = (
    OUT
    / "split_leakage_audit.json"
)

json_path.write_text(
    json.dumps(
        audit,
        indent=2,
    )
    + "\n"
)


# ============================================================
# Save pairwise CSV
# ============================================================

pair_csv = (
    OUT
    / "pairwise_overlap.csv"
)

with pair_csv.open(
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            pair_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        pair_rows
    )


# ============================================================
# Save all shared-dialogue IDs
# ============================================================

dialogue_csv = (
    OUT
    / "overlapping_dialogues.csv"
)

if overlap_dialogue_rows:

    with dialogue_csv.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                overlap_dialogue_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            overlap_dialogue_rows
        )


# ============================================================
# Human-readable report
# ============================================================

lines = []

lines.append(
    "TCSS-09 SPLIT LEAKAGE AUDIT V001"
)

lines.append(
    "=" * 80
)

lines.append("")

for split, x in split_summary.items():

    lines.append(
        f"{split.upper()}: "
        f"records={x['records']} | "
        f"speakers={x['unique_speakers']} | "
        f"dialogues={x['unique_dialogues']} | "
        f"text_key={x['text_key']}"
    )

lines.append("")

for row in pair_rows:

    lines.append(
        f"{row['split_a']} vs "
        f"{row['split_b']}:"
    )

    lines.append(
        f"  speaker overlap       = "
        f"{row['speaker_overlap_count']}"
    )

    lines.append(
        f"  dialogue overlap      = "
        f"{row['dialogue_overlap_count']}"
    )

    lines.append(
        f"  exact text overlap    = "
        f"{row['exact_text_overlap_count']}"
    )

    lines.append(
        f"  normalized text overlap = "
        f"{row['normalized_text_overlap_count']}"
    )

    lines.append(
        f"  {row['split_a']} records "
        f"in shared dialogues = "
        f"{row['split_a_shared_dialogue_records']} "
        f"("
        f"{row['split_a_shared_dialogue_record_pct']:.4f}%"
        f")"
    )

    lines.append(
        f"  {row['split_b']} records "
        f"in shared dialogues = "
        f"{row['split_b_shared_dialogue_records']} "
        f"("
        f"{row['split_b_shared_dialogue_record_pct']:.4f}%"
        f")"
    )

    lines.append("")

lines.append(
    "FINAL INTERPRETATION"
)

lines.append(
    "-" * 80
)

lines.append(
    "Speaker-disjoint: "
    + str(
        all_speaker_pairwise_zero
    )
)

lines.append(
    "Dialogue-disjoint: "
    + str(
        all_dialogue_pairwise_zero
    )
)

lines.append(
    "Exact-text-disjoint: "
    + str(
        all_exact_text_pairwise_zero
    )
)

report_path = (
    OUT
    / "summary.txt"
)

report_path.write_text(
    "\n".join(lines)
    + "\n"
)


# ============================================================
# Print
# ============================================================

print()
print("=" * 120)
print("PAIRWISE OVERLAP RESULTS")
print("=" * 120)

for row in pair_rows:

    print(
        f"{row['split_a']:5s} vs "
        f"{row['split_b']:5s} | "
        f"speaker={row['speaker_overlap_count']:6d} | "
        f"dialogue={row['dialogue_overlap_count']:6d} | "
        f"exact_text={row['exact_text_overlap_count']:6d} | "
        f"norm_text={row['normalized_text_overlap_count']:6d}"
    )

    print(
        f"    shared-dialogue records: "
        f"{row['split_a']}="
        f"{row['split_a_shared_dialogue_records']} "
        f"("
        f"{row['split_a_shared_dialogue_record_pct']:.3f}%"
        f"), "
        f"{row['split_b']}="
        f"{row['split_b_shared_dialogue_records']} "
        f"("
        f"{row['split_b_shared_dialogue_record_pct']:.3f}%"
        f")"
    )

print()
print("=" * 120)
print("FINAL")
print("=" * 120)

print(
    "Speaker-disjoint :",
    all_speaker_pairwise_zero,
)

print(
    "Dialogue-disjoint:",
    all_dialogue_pairwise_zero,
)

print(
    "Exact-text-disjoint:",
    all_exact_text_pairwise_zero,
)

if triple:
    print(
        "All-three speaker overlap :",
        triple[
            "speaker_overlap_all_three"
        ],
    )

    print(
        "All-three dialogue overlap:",
        triple[
            "dialogue_overlap_all_three"
        ],
    )

print()
print(
    "Saved:",
    json_path,
)

print(
    "Saved:",
    pair_csv,
)

print(
    "Saved:",
    report_path,
)

if overlap_dialogue_rows:
    print(
        "Saved:",
        dialogue_csv,
    )

print("=" * 120)
