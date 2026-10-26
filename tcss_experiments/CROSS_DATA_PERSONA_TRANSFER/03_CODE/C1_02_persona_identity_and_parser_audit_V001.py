#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import ast
import hashlib
import json
import re
import shutil
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = ROOT / "tai_experiments" / "CROSS_DATA_PERSONA_TRANSFER"

PERSONA_ROOT = Path(
    "/data/mtech/Varun/Project1/NLP_Project_V6/"
    "Persona-Chat/personachat"
)

PROVENANCE = (
    ROOT
    / "tai_experiments"
    / "00_MASTER"
    / "final_protocol"
    / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json"
)

ORIGINAL_PIPELINE = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "persona_full_pipeline.py"
)

EXPECTED_PIPELINE_SHA = (
    "f2f19cde915f684acdfc7c6f6c0b87d"
    "6db84b012ea62a2116dde936b5684e30d"
)

OUT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"

JSON_OUT = OUT / "C1_02_PERSONA_IDENTITY_AUDIT_V001.json"
TXT_OUT = OUT / "C1_02_PERSONA_IDENTITY_AUDIT_V001.txt"

PROFILE_TABLE = (
    OUT / "C1_02_PERSONA_PROFILE_FREQUENCY_V001.tsv"
)

OVERLAP_TABLE = (
    OUT / "C1_02_TRAIN_VALID_PROFILE_OVERLAP_V001.tsv"
)

PARSER_HITS = (
    OUT / "C1_02_ORIGINAL_PIPELINE_RELEVANT_SOURCE_V001.txt"
)

PIPELINE_SNAPSHOT = (
    OUT / "C1_02_ORIGINAL_PIPELINE_SNAPSHOT_V001.py"
)

DECISION = (
    SUMMARY / "C1_02_PERSONA_IDENTITY_DECISION_V001.txt"
)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def normalise_sentence(x):
    return " ".join(x.strip().lower().split())


def profile_key(lines):
    """
    Identity key based only on explicit persona sentences.

    Sorting makes profile identity invariant to sentence order.
    """
    clean = sorted(
        normalise_sentence(x)
        for x in lines
        if x.strip()
    )
    text = "\n".join(clean)
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def parse_personachat(path):
    """
    Parse original ParlAI PersonaChat text blocks.

    We intentionally preserve the first two tab-separated dialogue fields
    without assigning semantic speaker identities yet. C1.02 must discover
    speaker semantics from the recorded preprocessing source instead of
    assuming them.
    """

    conversations = []

    current = {
        "your_persona": [],
        "partner_persona": [],
        "turns": [],
    }

    started = False
    prev_num = None

    def finish():
        nonlocal current

        if (
            current["your_persona"]
            or current["partner_persona"]
            or current["turns"]
        ):
            conversations.append(current)

        current = {
            "your_persona": [],
            "partner_persona": [],
            "turns": [],
        }

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:

        for raw in f:
            line = raw.rstrip("\n")

            m = re.match(r"^(\d+)\s(.*)$", line)

            if not m:
                raise ValueError(
                    f"Unparseable PersonaChat line: {line[:200]}"
                )

            line_no = int(m.group(1))
            payload = m.group(2)

            if (
                line_no == 1
                and started
                and prev_num is not None
                and prev_num != 1
            ):
                finish()

            started = True
            prev_num = line_no

            low = payload.lower()

            if low.startswith("your persona:"):
                current["your_persona"].append(
                    payload.split(":", 1)[1].strip()
                )
                continue

            if low.startswith("partner's persona:"):
                current["partner_persona"].append(
                    payload.split(":", 1)[1].strip()
                )
                continue

            if "\t" in payload:
                fields = payload.split("\t")

                current["turns"].append(
                    {
                        "line_no": line_no,
                        "field0": fields[0],
                        "field1": (
                            fields[1]
                            if len(fields) > 1
                            else ""
                        ),
                        "n_fields": len(fields),
                    }
                )
                continue

            raise ValueError(
                "Unexpected non-persona/non-dialogue payload: "
                + payload[:200]
            )

    finish()

    return conversations


def profile_stats(conversations):
    counts = Counter()

    for c in conversations:
        key = profile_key(c["your_persona"])
        counts[key] += 1

    return counts


def compare_self_and_both(self_convs, both_convs):
    result = {
        "same_dialogue_count":
            len(self_convs) == len(both_convs),

        "self_dialogues":
            len(self_convs),

        "both_dialogues":
            len(both_convs),

        "your_persona_mismatch_dialogues": 0,
        "turn_count_mismatch_dialogues": 0,
        "turn_text_mismatch_dialogues": 0,
        "both_missing_partner_profile": 0,
    }

    for s, b in zip(self_convs, both_convs):

        if (
            [normalise_sentence(x)
             for x in s["your_persona"]]
            !=
            [normalise_sentence(x)
             for x in b["your_persona"]]
        ):
            result[
                "your_persona_mismatch_dialogues"
            ] += 1

        if len(s["turns"]) != len(b["turns"]):
            result[
                "turn_count_mismatch_dialogues"
            ] += 1
        else:
            mismatch = False

            for ts, tb in zip(
                s["turns"],
                b["turns"],
            ):
                if (
                    ts["field0"] != tb["field0"]
                    or
                    ts["field1"] != tb["field1"]
                ):
                    mismatch = True
                    break

            if mismatch:
                result[
                    "turn_text_mismatch_dialogues"
                ] += 1

        if not b["partner_persona"]:
            result[
                "both_missing_partner_profile"
            ] += 1

    return result


def describe_counts(counts):
    vals = list(counts.values())

    if not vals:
        return {}

    return {
        "unique_profiles": len(vals),
        "dialogues": sum(vals),
        "min_dialogues_per_profile": min(vals),
        "max_dialogues_per_profile": max(vals),
        "mean_dialogues_per_profile":
            sum(vals) / len(vals),

        "profiles_seen_once":
            sum(1 for x in vals if x == 1),

        "profiles_seen_multiple_times":
            sum(1 for x in vals if x > 1),
    }


def relevant_source_blocks(path):
    source = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    tree = ast.parse(source)

    keywords = (
        "persona",
        "speaker",
        "train_self_original",
        "valid_self_original",
        "split",
        "train_test_split",
        "kmeans",
        "pca",
        "block",
        "utterance",
    )

    blocks = []

    lines = source.splitlines()

    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            start = node.lineno
            end = getattr(
                node,
                "end_lineno",
                start,
            )

            block = "\n".join(
                lines[start - 1:end]
            )

            hay = (
                node.name.lower()
                + "\n"
                + block.lower()
            )

            if any(
                k.lower() in hay
                for k in keywords
            ):
                blocks.append(
                    {
                        "type":
                            type(node).__name__,
                        "name":
                            node.name,
                        "start":
                            start,
                        "end":
                            end,
                        "source":
                            block,
                    }
                )

    # Also save exact keyword-hit lines.
    hit_lines = []

    for i, line in enumerate(
        lines,
        start=1,
    ):
        low = line.lower()

        if any(
            k.lower() in low
            for k in keywords
        ):
            hit_lines.append(
                (i, line)
            )

    return blocks, hit_lines


result = {
    "status": "PASS",

    "rules": {
        "training_performed": False,
        "download_performed": False,
        "dataset_modified": False,
        "test_used_for_selection": False,

        "Project2_general_outputs_used_as_authority":
            False,

        "Project2_original_parser_used_only_because_"
        "Project3_provenance_explicitly_records_it":
            True,
    },

    "files": {},
    "self_vs_both": {},
    "profile_identity": {},
    "original_pipeline": {},
}


# ============================================================
# Verify provenance and original parser
# ============================================================

if not PROVENANCE.exists():
    result["status"] = "FAIL"
    result["provenance_error"] = "missing"

else:
    result["files"]["provenance"] = {
        "path": str(PROVENANCE),
        "sha256": sha256(PROVENANCE),
    }


if not ORIGINAL_PIPELINE.exists():

    result["status"] = "FAIL"

    result["original_pipeline"][
        "exists"
    ] = False

else:
    pipe_sha = sha256(
        ORIGINAL_PIPELINE
    )

    result["original_pipeline"] = {
        "exists": True,
        "path": str(ORIGINAL_PIPELINE),
        "sha256": pipe_sha,
        "expected_sha256":
            EXPECTED_PIPELINE_SHA,

        "hash_match":
            pipe_sha
            == EXPECTED_PIPELINE_SHA,
    }

    if pipe_sha != EXPECTED_PIPELINE_SHA:
        result["status"] = "FAIL"

    else:
        shutil.copy2(
            ORIGINAL_PIPELINE,
            PIPELINE_SNAPSHOT,
        )

        blocks, hits = (
            relevant_source_blocks(
                ORIGINAL_PIPELINE
            )
        )

        result["original_pipeline"][
            "relevant_blocks"
        ] = [
            {
                "type": x["type"],
                "name": x["name"],
                "start": x["start"],
                "end": x["end"],
            }
            for x in blocks
        ]

        src_lines = []

        src_lines.append(
            "C1.02 ORIGINAL ADV-V2 "
            "PREPROCESSING SOURCE AUDIT"
        )

        src_lines.append("=" * 78)

        src_lines.append(
            f"SOURCE={ORIGINAL_PIPELINE}"
        )

        src_lines.append(
            f"SHA256={pipe_sha}"
        )

        src_lines.append(
            f"EXPECTED={EXPECTED_PIPELINE_SHA}"
        )

        src_lines.append(
            "HASH_MATCH=True"
        )

        src_lines.append("")

        src_lines.append(
            "KEYWORD HIT LINES"
        )

        src_lines.append("-" * 78)

        for lineno, line in hits:
            src_lines.append(
                f"{lineno}: {line}"
            )

        src_lines.append("")

        src_lines.append(
            "RELEVANT AST BLOCKS"
        )

        src_lines.append("=" * 78)

        for x in blocks:
            src_lines.append(
                ""
            )

            src_lines.append(
                f"[{x['type']}] "
                f"{x['name']} "
                f"lines "
                f"{x['start']}-{x['end']}"
            )

            src_lines.append(
                "-" * 78
            )

            src_lines.append(
                x["source"]
            )

        PARSER_HITS.write_text(
            "\n".join(src_lines)
            + "\n",
            encoding="utf-8",
        )


# ============================================================
# Load canonical PersonaChat copies
# ============================================================

paths = {
    "train_self":
        PERSONA_ROOT
        / "train_self_original.txt",

    "valid_self":
        PERSONA_ROOT
        / "valid_self_original.txt",

    "train_both":
        PERSONA_ROOT
        / "train_both_original.txt",

    "valid_both":
        PERSONA_ROOT
        / "valid_both_original.txt",
}


for name, path in paths.items():

    if not path.exists():

        result["status"] = "FAIL"

        result["files"][name] = {
            "exists": False
        }

    else:

        result["files"][name] = {
            "exists": True,
            "path": str(path),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }


if result["status"] != "FAIL":

    train_self = parse_personachat(
        paths["train_self"]
    )

    valid_self = parse_personachat(
        paths["valid_self"]
    )

    train_both = parse_personachat(
        paths["train_both"]
    )

    valid_both = parse_personachat(
        paths["valid_both"]
    )


    # ========================================================
    # self vs both equivalence
    # ========================================================

    result["self_vs_both"]["train"] = (
        compare_self_and_both(
            train_self,
            train_both,
        )
    )

    result["self_vs_both"]["valid"] = (
        compare_self_and_both(
            valid_self,
            valid_both,
        )
    )


    # ========================================================
    # Profile identities
    # ========================================================

    train_counts = profile_stats(
        train_self
    )

    valid_counts = profile_stats(
        valid_self
    )

    train_keys = set(
        train_counts
    )

    valid_keys = set(
        valid_counts
    )

    overlap = (
        train_keys
        & valid_keys
    )


    result["profile_identity"] = {
        "definition":
            "SHA256(sorted normalized "
            "explicit 'your persona' "
            "sentences)",

        "train":
            describe_counts(
                train_counts
            ),

        "valid":
            describe_counts(
                valid_counts
            ),

        "train_valid_unique_profile_overlap":
            len(overlap),

        "train_unique_profiles":
            len(train_keys),

        "valid_unique_profiles":
            len(valid_keys),

        "profile_disjoint_official_files":
            len(overlap) == 0,
    }


    # ========================================================
    # Write frequency table
    # ========================================================

    with PROFILE_TABLE.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "split\tprofile_hash\t"
            "dialogue_count\n"
        )

        for split, counts in [
            ("train", train_counts),
            ("valid", valid_counts),
        ]:

            for key, count in sorted(
                counts.items()
            ):
                f.write(
                    f"{split}\t"
                    f"{key}\t"
                    f"{count}\n"
                )


    # ========================================================
    # Write overlap table
    # ========================================================

    with OVERLAP_TABLE.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "profile_hash\t"
            "train_dialogues\t"
            "valid_dialogues\n"
        )

        for key in sorted(overlap):
            f.write(
                f"{key}\t"
                f"{train_counts[key]}\t"
                f"{valid_counts[key]}\n"
            )


# ============================================================
# Save machine-readable result
# ============================================================

JSON_OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# ============================================================
# Human readable report
# ============================================================

txt = []

txt.append(
    "C1.02 PERSONA IDENTITY + "
    "ORIGINAL PREPROCESSING AUDIT"
)

txt.append("=" * 78)

txt.append(
    f"STATUS={result['status']}"
)

txt.append("")


txt.append(
    "ORIGINAL PREPROCESSING SOURCE"
)

txt.append("-" * 78)

for k, v in (
    result
    .get(
        "original_pipeline",
        {}
    )
    .items()
):

    if k != "relevant_blocks":
        txt.append(
            f"{k}={v}"
        )


txt.append("")

txt.append(
    "SELF VS BOTH EQUIVALENCE"
)

txt.append("-" * 78)

for split in [
    "train",
    "valid",
]:

    txt.append(
        f"[{split}]"
    )

    for k, v in (
        result
        .get(
            "self_vs_both",
            {}
        )
        .get(
            split,
            {}
        )
        .items()
    ):
        txt.append(
            f"{k}={v}"
        )


txt.append("")

txt.append(
    "PERSONA PROFILE IDENTITY"
)

txt.append("-" * 78)

for k, v in (
    result
    .get(
        "profile_identity",
        {}
    )
    .items()
):
    txt.append(
        f"{k}={v}"
    )


txt.append("")

txt.append(
    "SAFETY"
)

txt.append("-" * 78)

txt.append(
    "training_performed=False"
)

txt.append(
    "download_performed=False"
)

txt.append(
    "dataset_modified=False"
)

txt.append(
    "test_used_for_selection=False"
)


TXT_OUT.write_text(
    "\n".join(txt)
    + "\n",
    encoding="utf-8",
)


# ============================================================
# Decision
# ============================================================

decision = []

decision.append(
    "C1.02 PERSONA IDENTITY DECISION"
)

decision.append("=" * 78)


if result["status"] == "PASS":

    tr_equiv = (
        result["self_vs_both"]["train"]
    )

    va_equiv = (
        result["self_vs_both"]["valid"]
    )

    equivalence_ok = (
        tr_equiv[
            "same_dialogue_count"
        ]
        and
        va_equiv[
            "same_dialogue_count"
        ]
        and
        tr_equiv[
            "your_persona_mismatch_dialogues"
        ] == 0
        and
        va_equiv[
            "your_persona_mismatch_dialogues"
        ] == 0
        and
        tr_equiv[
            "turn_count_mismatch_dialogues"
        ] == 0
        and
        va_equiv[
            "turn_count_mismatch_dialogues"
        ] == 0
        and
        tr_equiv[
            "turn_text_mismatch_dialogues"
        ] == 0
        and
        va_equiv[
            "turn_text_mismatch_dialogues"
        ] == 0
    )

    parser_ok = (
        result[
            "original_pipeline"
        ].get(
            "hash_match",
            False,
        )
    )


    if equivalence_ok and parser_ok:

        final = "PASS"

        decision.append(
            "FINAL=PASS"
        )

        decision.append(
            "Original preprocessing source "
            "hash is verified."
        )

        decision.append(
            "Self/both original files are "
            "dialogue-equivalent for the "
            "audited first two turn fields."
        )

        decision.append(
            "Persona-profile repetition and "
            "official train/valid overlap "
            "statistics are now recorded."
        )

        decision.append(
            "Next step must inspect the "
            "verified parser semantics before "
            "authorizing persona-bank "
            "construction."
        )

    else:

        final = "FAIL"

        decision.append(
            "FINAL=FAIL"
        )

        decision.append(
            "Parser hash or self/both "
            "equivalence check failed."
        )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "Required source or dataset "
        "validation failed."
    )


decision.append("")

decision.append(
    "No model training was performed."
)

decision.append(
    "No dataset was modified."
)

decision.append(
    "No DailyDialog download occurred."
)

decision.append(
    "Persona-bank construction remains "
    "NOT AUTHORIZED."
)


DECISION.write_text(
    "\n".join(decision)
    + "\n",
    encoding="utf-8",
)

print(
    "\n".join(txt)
)

print("")

print(
    "\n".join(decision)
)


if final != "PASS":
    sys.exit(2)
