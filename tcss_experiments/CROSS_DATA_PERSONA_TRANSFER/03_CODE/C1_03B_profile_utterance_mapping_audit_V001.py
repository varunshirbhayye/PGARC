#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import re
import sys

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = ROOT / "tai_experiments" / "CROSS_DATA_PERSONA_TRANSFER"

DATA = Path(
    "/data/mtech/Varun/Project1/NLP_Project_V6/"
    "Persona-Chat/personachat"
)

OUT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"

REPORT = OUT / "C1_03B_PROFILE_UTTERANCE_MAPPING_AUDIT_V001.txt"
JSON_OUT = OUT / "C1_03B_PROFILE_UTTERANCE_MAPPING_AUDIT_V001.json"
PROFILE_TABLE = OUT / "C1_03B_BOTH_SIDE_PROFILE_COUNTS_V001.tsv"
DIALOGUE_TABLE = OUT / "C1_03B_DIALOGUE_MAPPING_COUNTS_V001.tsv"
DECISION = SUMMARY / "C1_03B_PROFILE_UTTERANCE_MAPPING_DECISION_V001.txt"

FILES = {
    "train": DATA / "train_both_original.txt",
    "valid": DATA / "valid_both_original.txt",
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm(x):
    return " ".join(x.strip().lower().split())


def profile_hash(sentences):
    clean = sorted(norm(x) for x in sentences if x.strip())
    return hashlib.sha256(
        "\n".join(clean).encode("utf-8")
    ).hexdigest()


def parse(path, split):
    dialogues = []

    cur = None
    previous_number = None

    def new_dialogue():
        return {
            "split": split,
            "dialogue_index": len(dialogues),
            "your_persona": [],
            "partner_persona": [],
            "turns": [],
        }

    def finish():
        nonlocal cur
        if cur is not None:
            if (
                cur["your_persona"]
                or cur["partner_persona"]
                or cur["turns"]
            ):
                dialogues.append(cur)
        cur = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")

            m = re.match(r"^(\d+)\s(.*)$", line)
            if not m:
                raise RuntimeError(
                    f"Unparseable line: {line[:200]}"
                )

            number = int(m.group(1))
            payload = m.group(2)

            if cur is None:
                cur = new_dialogue()

            elif (
                number == 1
                and previous_number is not None
                and previous_number != 1
            ):
                finish()
                cur = new_dialogue()

            previous_number = number

            low = payload.lower()

            if low.startswith("your persona:"):
                cur["your_persona"].append(
                    payload.split(":", 1)[1].strip()
                )
                continue

            if low.startswith("partner's persona:"):
                cur["partner_persona"].append(
                    payload.split(":", 1)[1].strip()
                )
                continue

            if "\t" in payload:
                fields = payload.split("\t")

                if len(fields) < 2:
                    raise RuntimeError(
                        "Dialogue line has fewer than two fields."
                    )

                cur["turns"].append(
                    {
                        "turn_index": len(cur["turns"]),
                        "A": fields[0].strip(),
                        "B": fields[1].strip(),
                        "n_fields": len(fields),
                    }
                )
                continue

            raise RuntimeError(
                f"Unexpected payload: {payload[:200]}"
            )

    finish()

    return dialogues


result = {
    "status": "PASS",

    "mapping_hypothesis": {
        "speaker_A": {
            "tab_field": 0,
            "profile": "partner's persona",
        },
        "speaker_B": {
            "tab_field": 1,
            "profile": "your persona",
        },
        "basis": (
            "verified local original parser + "
            "official ParlAI Facebook-dialog semantics"
        ),
    },

    "rules": {
        "training_performed": False,
        "dataset_modified": False,
        "download_performed": False,
        "persona_bank_constructed": False,
    },

    "splits": {},
    "cross_split": {},
}

all_profiles = {
    "train_A": Counter(),
    "train_B": Counter(),
    "valid_A": Counter(),
    "valid_B": Counter(),
}

dialogue_rows = []

for split, path in FILES.items():

    if not path.exists():
        result["status"] = "FAIL"
        result["splits"][split] = {
            "exists": False,
        }
        continue

    dialogs = parse(path, split)

    profile_counts_A = Counter()
    profile_counts_B = Counter()

    empty_A = 0
    empty_B = 0

    total_A_utts = 0
    total_B_utts = 0

    # For leakage-safe leave-one-out feasibility.
    responses_with_0_other_B_in_dialogue = 0
    responses_with_1_other_B_in_dialogue = 0
    responses_with_ge2_other_B_in_dialogue = 0

    responses_with_0_other_A_in_dialogue = 0
    responses_with_1_other_A_in_dialogue = 0
    responses_with_ge2_other_A_in_dialogue = 0

    for d in dialogs:

        pa = d["partner_persona"]
        pb = d["your_persona"]

        if not pa:
            empty_A += 1

        if not pb:
            empty_B += 1

        ha = profile_hash(pa)
        hb = profile_hash(pb)

        profile_counts_A[ha] += 1
        profile_counts_B[hb] += 1

        all_profiles[f"{split}_A"][ha] += 1
        all_profiles[f"{split}_B"][hb] += 1

        nA = len(d["turns"])
        nB = len(d["turns"])

        total_A_utts += nA
        total_B_utts += nB

        # Every dialogue line contains one A and one B utterance.
        # For target B response at one turn, number of OTHER B utterances
        # inside same dialogue = nB - 1.
        for _ in d["turns"]:

            otherB = nB - 1
            otherA = nA - 1

            if otherB == 0:
                responses_with_0_other_B_in_dialogue += 1
            elif otherB == 1:
                responses_with_1_other_B_in_dialogue += 1
            else:
                responses_with_ge2_other_B_in_dialogue += 1

            if otherA == 0:
                responses_with_0_other_A_in_dialogue += 1
            elif otherA == 1:
                responses_with_1_other_A_in_dialogue += 1
            else:
                responses_with_ge2_other_A_in_dialogue += 1

        dialogue_rows.append(
            {
                "split": split,
                "dialogue_index": d["dialogue_index"],
                "partner_profile_hash_A": ha,
                "your_profile_hash_B": hb,
                "partner_profile_sentences_A": len(pa),
                "your_profile_sentences_B": len(pb),
                "turn_pairs": len(d["turns"]),
            }
        )

    def describe(counter):
        vals = list(counter.values())

        return {
            "unique_profiles": len(counter),
            "dialogues": sum(vals),
            "profiles_seen_once":
                sum(1 for x in vals if x == 1),
            "profiles_seen_multiple":
                sum(1 for x in vals if x > 1),
            "max_dialogues_per_profile":
                max(vals) if vals else 0,
            "mean_dialogues_per_profile":
                sum(vals) / len(vals) if vals else 0.0,
        }

    result["splits"][split] = {
        "exists": True,
        "path": str(path),
        "sha256": sha256(path),

        "dialogues": len(dialogs),

        "speaker_A_partner_profile":
            describe(profile_counts_A),

        "speaker_B_your_profile":
            describe(profile_counts_B),

        "empty_partner_profiles_A": empty_A,
        "empty_your_profiles_B": empty_B,

        "speaker_A_utterances": total_A_utts,
        "speaker_B_utterances": total_B_utts,

        "leave_one_out_within_dialogue": {
            "B_target_0_other_B":
                responses_with_0_other_B_in_dialogue,

            "B_target_1_other_B":
                responses_with_1_other_B_in_dialogue,

            "B_target_ge2_other_B":
                responses_with_ge2_other_B_in_dialogue,

            "A_target_0_other_A":
                responses_with_0_other_A_in_dialogue,

            "A_target_1_other_A":
                responses_with_1_other_A_in_dialogue,

            "A_target_ge2_other_A":
                responses_with_ge2_other_A_in_dialogue,
        },
    }


if result["status"] == "PASS":

    train_A = set(all_profiles["train_A"])
    train_B = set(all_profiles["train_B"])
    valid_A = set(all_profiles["valid_A"])
    valid_B = set(all_profiles["valid_B"])

    result["cross_split"] = {
        "trainA_validA_overlap":
            len(train_A & valid_A),

        "trainB_validB_overlap":
            len(train_B & valid_B),

        "trainA_validB_overlap":
            len(train_A & valid_B),

        "trainB_validA_overlap":
            len(train_B & valid_A),

        "train_any_valid_any_overlap":
            len(
                (train_A | train_B)
                &
                (valid_A | valid_B)
            ),

        "train_A_vs_train_B_overlap":
            len(train_A & train_B),

        "valid_A_vs_valid_B_overlap":
            len(valid_A & valid_B),
    }


# ------------------------------------------------------------
# Profile table
# ------------------------------------------------------------

with PROFILE_TABLE.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "split\tspeaker_side\tprofile_role\t"
        "profile_hash\tdialogue_count\n"
    )

    for key in [
        "train_A",
        "train_B",
        "valid_A",
        "valid_B",
    ]:

        split, side = key.split("_")

        role = (
            "partner_persona"
            if side == "A"
            else "your_persona"
        )

        for h, n in sorted(
            all_profiles[key].items()
        ):
            f.write(
                f"{split}\t{side}\t{role}\t"
                f"{h}\t{n}\n"
            )


# ------------------------------------------------------------
# Dialogue table: hashes/counts only; no raw text.
# ------------------------------------------------------------

with DIALOGUE_TABLE.open(
    "w",
    encoding="utf-8",
) as f:

    cols = [
        "split",
        "dialogue_index",
        "partner_profile_hash_A",
        "your_profile_hash_B",
        "partner_profile_sentences_A",
        "your_profile_sentences_B",
        "turn_pairs",
    ]

    f.write("\t".join(cols) + "\n")

    for row in dialogue_rows:
        f.write(
            "\t".join(
                str(row[c])
                for c in cols
            )
            + "\n"
        )


JSON_OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# ------------------------------------------------------------
# Human readable
# ------------------------------------------------------------

lines = []

lines.append(
    "C1.03B PROFILE ↔ UTTERANCE MAPPING AUDIT"
)
lines.append("=" * 80)

lines.append(
    "LOCKED MAPPING CANDIDATE:"
)
lines.append(
    "Speaker A / tab field 0 -> partner's persona"
)
lines.append(
    "Speaker B / tab field 1 -> your persona"
)
lines.append("")

for split in ["train", "valid"]:

    x = result["splits"].get(split, {})

    lines.append(f"[{split.upper()}]")
    lines.append("-" * 80)

    for k, v in x.items():
        if k not in {"path", "sha256"}:
            lines.append(f"{k}={v}")

    lines.append("")

lines.append("CROSS-SPLIT PROFILE OVERLAP")
lines.append("-" * 80)

for k, v in result.get(
    "cross_split",
    {}
).items():
    lines.append(f"{k}={v}")

lines.append("")
lines.append("SAFETY")
lines.append("-" * 80)
lines.append("training_performed=False")
lines.append("dataset_modified=False")
lines.append("download_performed=False")
lines.append("persona_bank_constructed=False")

REPORT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)


# ------------------------------------------------------------
# Fail-closed decision
# ------------------------------------------------------------

decision = []

decision.append(
    "C1.03B PROFILE-UTTERANCE MAPPING DECISION"
)
decision.append("=" * 80)

if result["status"] != "PASS":

    final = "FAIL"

    decision.append("FINAL=FAIL")
    decision.append(
        "Required PersonaChat files were unavailable."
    )

else:

    train = result["splits"]["train"]
    valid = result["splits"]["valid"]

    profiles_complete = (
        train["empty_partner_profiles_A"] == 0
        and
        train["empty_your_profiles_B"] == 0
        and
        valid["empty_partner_profiles_A"] == 0
        and
        valid["empty_your_profiles_B"] == 0
    )

    loo_safe_B = (
        train[
            "leave_one_out_within_dialogue"
        ]["B_target_0_other_B"] == 0
        and
        valid[
            "leave_one_out_within_dialogue"
        ]["B_target_0_other_B"] == 0
    )

    loo_safe_A = (
        train[
            "leave_one_out_within_dialogue"
        ]["A_target_0_other_A"] == 0
        and
        valid[
            "leave_one_out_within_dialogue"
        ]["A_target_0_other_A"] == 0
    )

    if (
        profiles_complete
        and loo_safe_A
        and loo_safe_B
    ):

        final = "PASS"

        decision.append("FINAL=PASS")

        decision.append(
            "Both dialogue sides have explicit profiles "
            "in both_original."
        )

        decision.append(
            "Each target utterance has at least one other "
            "same-side utterance within its dialogue."
        )

        decision.append(
            "Mapping candidate is structurally suitable "
            "for leakage-controlled persona-vector design."
        )

        decision.append(
            "Persona-bank construction is still deferred "
            "until C1.03C chooses the exact representation rule."
        )

    else:

        final = "FAIL"

        decision.append("FINAL=FAIL")

        decision.append(
            "Profile completeness or leave-one-out feasibility failed."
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

print("\n".join(lines))
print("")
print("\n".join(decision))

if final != "PASS":
    sys.exit(2)
