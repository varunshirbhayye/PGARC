#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import sys

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = ROOT / "tai_experiments/CROSS_DATA_PERSONA_TRANSFER"

DATA = Path(
    "/data/mtech/Varun/Project1/NLP_Project_V6/"
    "Persona-Chat/personachat"
)

OUT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
SUMMARY = CDPT / "07_SUMMARY"

FILES = {
    "train": DATA / "train_both_original.txt",
    "valid": DATA / "valid_both_original.txt",
}

AUDIT_JSON = (
    OUT
    / "C1_03C_PERSONA_REPRESENTATION_RULE_AUDIT_V001.json"
)

AUDIT_TXT = (
    OUT
    / "C1_03C_PERSONA_REPRESENTATION_RULE_AUDIT_V001.txt"
)

LOCK_FILE = (
    PROTOCOL
    / "C1_03C_PERSONA_REPRESENTATION_RULE_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_03C_PERSONA_REPRESENTATION_DECISION_V001.txt"
)


def normalize_text(x):
    return " ".join(x.strip().lower().split())


def profile_hash(profile):
    normalized = sorted(
        normalize_text(x)
        for x in profile
        if x.strip()
    )

    return hashlib.sha256(
        "\n".join(normalized).encode("utf-8")
    ).hexdigest()


def parse(path, split):
    dialogues = []

    current = None
    previous_number = None

    def make_dialogue():
        return {
            "split": split,
            "your_persona": [],
            "partner_persona": [],
            "turns": [],
        }

    def flush():
        nonlocal current

        if current is not None:
            if (
                current["your_persona"]
                or current["partner_persona"]
                or current["turns"]
            ):
                dialogues.append(current)

        current = None

    with path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:

        for raw in f:
            line = raw.rstrip("\n")

            m = re.match(
                r"^(\d+)\s(.*)$",
                line,
            )

            if not m:
                raise RuntimeError(
                    f"Unparseable line: {line[:200]}"
                )

            number = int(m.group(1))
            payload = m.group(2)

            if current is None:
                current = make_dialogue()

            elif (
                number == 1
                and previous_number is not None
                and previous_number != 1
            ):
                flush()
                current = make_dialogue()

            previous_number = number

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

                if len(fields) < 2:
                    raise RuntimeError(
                        "Dialogue line has <2 tab fields."
                    )

                current["turns"].append(
                    {
                        "A": fields[0].strip(),
                        "B": fields[1].strip(),
                    }
                )
                continue

            raise RuntimeError(
                f"Unexpected payload: {payload[:200]}"
            )

    flush()

    return dialogues


result = {
    "status": "PASS",

    "locked_mapping": {
        "speaker_A": "partner's persona",
        "speaker_B": "your persona",
    },

    "candidate_rules": {},

    "selected_rule": {
        "name": "EXPLICIT_PROFILE_FROZEN_ADVV2_PERSONA_SUBSPACE",

        "formula": (
            "z_p(u) = L2Norm(mean_k("
            "W_p(E(profile_sentence_k))))"
        ),

        "sentence_encoding": (
            "Each PersonaChat profile sentence is encoded "
            "independently."
        ),

        "aggregation": "arithmetic mean",

        "post_aggregation": "L2 normalization",

        "encoder": (
            "Frozen canonical Adv-v2 DistilBERT teacher "
            "for the corresponding model seed."
        ),

        "persona_projection": (
            "Frozen canonical Adv-v2 W_p persona subspace "
            "for the corresponding model seed."
        ),

        "target_response_used": False,
        "same_dialogue_history_used": False,
        "future_dialogue_turns_used": False,
        "target_dataset_persona_labels_used": False,

        "kp200_role": (
            "Kp=200 pseudo-persona classes were used to train "
            "the persona subspace; they are NOT treated as "
            "cross-dataset persona identities."
        ),
    },

    "safety": {
        "training_performed": False,
        "embeddings_generated": False,
        "dataset_modified": False,
        "DailyDialog_downloaded": False,
        "test_used_for_selection": False,
    },
}


all_split_profiles = {}

for split, path in FILES.items():

    if not path.exists():
        result["status"] = "FAIL"
        continue

    dialogues = parse(
        path,
        split,
    )

    profiles_A = Counter()
    profiles_B = Counter()
    profile_text = {}

    total_turns = 0

    previous_only_covered_A = 0
    previous_only_covered_B = 0

    same_dialogue_loo_A = 0
    same_dialogue_loo_B = 0

    total_A_targets = 0
    total_B_targets = 0

    for d in dialogues:

        hA = profile_hash(
            d["partner_persona"]
        )

        hB = profile_hash(
            d["your_persona"]
        )

        profiles_A[hA] += 1
        profiles_B[hB] += 1

        profile_text[hA] = tuple(
            sorted(
                normalize_text(x)
                for x in d["partner_persona"]
            )
        )

        profile_text[hB] = tuple(
            sorted(
                normalize_text(x)
                for x in d["your_persona"]
            )
        )

        n = len(d["turns"])

        total_turns += n
        total_A_targets += n
        total_B_targets += n

        # Same-dialogue leave-one-out:
        # every target has n-1 same-side utterances.
        if n > 1:
            same_dialogue_loo_A += n
            same_dialogue_loo_B += n

        # Previous-only:
        # first target has no previous same-side utterance.
        if n > 1:
            previous_only_covered_A += n - 1
            previous_only_covered_B += n - 1

    union_profiles = (
        set(profiles_A)
        |
        set(profiles_B)
    )

    repeated_A = {
        h
        for h, count in profiles_A.items()
        if count > 1
    }

    repeated_B = {
        h
        for h, count in profiles_B.items()
        if count > 1
    }

    # Weighted cross-dialogue coverage.
    cross_A_targets = 0
    cross_B_targets = 0

    for d in dialogues:

        hA = profile_hash(
            d["partner_persona"]
        )

        hB = profile_hash(
            d["your_persona"]
        )

        n = len(d["turns"])

        if hA in repeated_A:
            cross_A_targets += n

        if hB in repeated_B:
            cross_B_targets += n

    explicit_profile_complete = all(
        len(d["partner_persona"]) > 0
        and len(d["your_persona"]) > 0
        for d in dialogues
    )

    split_result = {
        "dialogues": len(dialogues),
        "turn_pairs": total_turns,

        "speaker_A_unique_profiles":
            len(profiles_A),

        "speaker_B_unique_profiles":
            len(profiles_B),

        "union_unique_profiles":
            len(union_profiles),

        "A_B_profile_overlap":
            len(set(profiles_A) & set(profiles_B)),

        "explicit_profile_coverage": {
            "complete":
                explicit_profile_complete,

            "A_targets_covered":
                total_A_targets,

            "A_targets_total":
                total_A_targets,

            "B_targets_covered":
                total_B_targets,

            "B_targets_total":
                total_B_targets,
        },

        "same_dialogue_leave_one_out": {
            "A_covered":
                same_dialogue_loo_A,

            "A_total":
                total_A_targets,

            "B_covered":
                same_dialogue_loo_B,

            "B_total":
                total_B_targets,

            "risk": (
                "Contains dialogue-specific content and can "
                "contain future utterances."
            ),
        },

        "previous_only_same_dialogue": {
            "A_covered":
                previous_only_covered_A,

            "A_total":
                total_A_targets,

            "B_covered":
                previous_only_covered_B,

            "B_total":
                total_B_targets,

            "risk": (
                "No future-turn leakage, but incomplete "
                "coverage and dialogue-content contamination."
            ),
        },

        "cross_dialogue_same_profile": {
            "A_covered":
                cross_A_targets,

            "A_total":
                total_A_targets,

            "B_covered":
                cross_B_targets,

            "B_total":
                total_B_targets,

            "risk": (
                "No target-dialogue leakage, but profiles "
                "seen in only one dialogue have no coverage."
            ),
        },
    }

    result[
        "candidate_rules"
    ][split] = split_result

    all_split_profiles[split] = union_profiles


if result["status"] == "PASS":

    cross_split_overlap = len(
        all_split_profiles["train"]
        &
        all_split_profiles["valid"]
    )

    result[
        "train_valid_union_profile_overlap"
    ] = cross_split_overlap

    result[
        "train_union_unique_profiles"
    ] = len(
        all_split_profiles["train"]
    )

    result[
        "valid_union_unique_profiles"
    ] = len(
        all_split_profiles["valid"]
    )

    if cross_split_overlap != 0:
        result["status"] = "FAIL"


# ------------------------------------------------------------
# Save machine-readable audit
# ------------------------------------------------------------

AUDIT_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# ------------------------------------------------------------
# Human-readable audit
# ------------------------------------------------------------

lines = []

lines.append(
    "C1.03C PERSONA REPRESENTATION RULE AUDIT"
)

lines.append("=" * 80)

lines.append(
    f"STATUS={result['status']}"
)

lines.append("")

for split in [
    "train",
    "valid",
]:

    x = result[
        "candidate_rules"
    ][split]

    lines.append(
        f"[{split.upper()}]"
    )

    lines.append("-" * 80)

    for k, v in x.items():
        lines.append(
            f"{k}={v}"
        )

    lines.append("")


lines.append(
    "CROSS-SPLIT"
)

lines.append("-" * 80)

lines.append(
    "train_union_unique_profiles="
    + str(
        result.get(
            "train_union_unique_profiles"
        )
    )
)

lines.append(
    "valid_union_unique_profiles="
    + str(
        result.get(
            "valid_union_unique_profiles"
        )
    )
)

lines.append(
    "train_valid_union_profile_overlap="
    + str(
        result.get(
            "train_valid_union_profile_overlap"
        )
    )
)

lines.append("")

lines.append(
    "SELECTED RULE"
)

lines.append("-" * 80)

for k, v in result[
    "selected_rule"
].items():
    lines.append(
        f"{k}={v}"
    )


AUDIT_TXT.write_text(
    "\n".join(lines)
    + "\n",
    encoding="utf-8",
)


# ------------------------------------------------------------
# Immutable representation-rule protocol
# ------------------------------------------------------------

lock = """
C1.03C PERSONA REPRESENTATION RULE LOCK
Version: V001

PRIMARY SOURCE-PERSONA REPRESENTATION

For a PersonaChat persona profile:

    P_u = {p_1, ..., p_m}

each explicit persona sentence p_k is encoded independently
using the frozen canonical Adv-v2 DistilBERT teacher for the
corresponding model seed.

For sentence p_k:

    h_k = E(p_k)
    z_p,k = W_p h_k

The profile representation is:

    z_p(u) =
        L2Norm(
            (1/m) * sum_k z_p,k
        )

LOCKED PROPERTIES

1. Persona source:
   Explicit PersonaChat persona profile sentences.

2. Speaker/profile mapping:
   Speaker A / tab field 0 -> partner's persona
   Speaker B / tab field 1 -> your persona

3. Profile sentences are encoded separately.

4. z_p vectors are averaged across profile statements.

5. The averaged vector is L2 normalized.

6. Encoder E and persona projection W_p are frozen.

7. For model seed s, persona vectors and content vectors must
   use the matching canonical Adv-v2 seed s.

8. No target response utterance contributes to z_p.

9. No dialogue-history utterance contributes to the PRIMARY z_p.

10. No future dialogue utterance contributes to z_p.

11. DailyDialog supplies no persona labels.

12. Kp=200 pseudo-persona classes are training supervision for
    the learned persona subspace. They are not treated as true
    PersonaChat persona identities.

13. Same-dialogue history representations may be evaluated later
    only as a separately labelled secondary baseline/ablation.

14. This rule is frozen before downstream generation results are
    observed.

RATIONALE

The explicit-profile rule provides full source-persona coverage,
avoids target-response leakage, avoids future-turn leakage, and
minimizes transfer of source-dialogue-specific semantic content.

No embeddings are created by this protocol lock itself.
""".strip() + "\n"

LOCK_FILE.write_text(
    lock,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Decision
# ------------------------------------------------------------

decision = []

decision.append(
    "C1.03C PERSONA REPRESENTATION DECISION"
)

decision.append("=" * 80)


if result["status"] == "PASS":

    train = result[
        "candidate_rules"
    ]["train"]

    valid = result[
        "candidate_rules"
    ]["valid"]

    coverage_ok = (
        train[
            "explicit_profile_coverage"
        ]["complete"]
        and
        valid[
            "explicit_profile_coverage"
        ]["complete"]
    )

    overlap_ok = (
        result[
            "train_valid_union_profile_overlap"
        ] == 0
    )

    if coverage_ok and overlap_ok:

        final = "PASS"

        decision.append(
            "FINAL=PASS"
        )

        decision.append(
            "Primary persona representation rule is now FROZEN."
        )

        decision.append(
            "Primary z_p source = explicit PersonaChat profile text."
        )

        decision.append(
            "Frozen Adv-v2 persona subspace will encode each "
            "profile sentence independently."
        )

        decision.append(
            "Profile vectors will be mean pooled and L2 normalized."
        )

        decision.append(
            "Train and validation persona-profile unions are disjoint."
        )

        decision.append(
            "Persona-bank construction is authorized only after "
            "checkpoint provenance is locked in the next stage."
        )

    else:

        final = "FAIL"

        decision.append(
            "FINAL=FAIL"
        )

        decision.append(
            "Coverage or train/validation isolation failed."
        )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "Representation-rule audit failed."
    )


decision.append("")
decision.append("training_performed=False")
decision.append("embeddings_generated=False")
decision.append("DailyDialog_downloaded=False")
decision.append("test_used_for_selection=False")

DECISION.write_text(
    "\n".join(decision)
    + "\n",
    encoding="utf-8",
)

print(
    "\n".join(lines)
)

print("")

print(
    "\n".join(decision)
)

if final != "PASS":
    sys.exit(2)
