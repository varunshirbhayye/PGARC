#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# ============================================================
# PRIMARY protected attributes for TCSS actual-profile study
# ============================================================

PRIMARY_CATEGORIES = [
    "family_self",
    "occupation_self",
    "food_lifestyle",
    "relationship_info_self",
    "residence_origin_self",
    "music_interest",
    "pet_owner",
]


# ------------------------------------------------------------
# We deliberately keep the occupation vocabulary conservative.
#
# Removed ambiguous "model", which caused:
# "i am a model building enthusiast"
# to become an occupation false positive in V002.
# ------------------------------------------------------------

JOB_TERMS = [
    "teacher",
    "nurse",
    "doctor",
    "engineer",
    "lawyer",
    "accountant",
    "plumber",
    "cashier",
    "researcher",
    "designer",
    "comedian",
    "farmer",
    "photographer",
    "banker",
    "mechanic",
    "chef",
    "manager",
    "programmer",
    "developer",
    "writer",
    "dentist",
    "soldier",
    "police officer",
    "firefighter",
    "bartender",
    "waiter",
    "waitress",
    "musician",
    "singer",
    "driver",
    "pilot",
    "scientist",
    "professor",
    "receptionist",
    "therapist",
    "psychologist",
    "pharmacist",
    "veterinarian",
    "journalist",
    "realtor",
    "electrician",
    "carpenter",
    "actress",
    "actor",
    "janitor",
    "cashier",
]


PET_TERMS = [
    "dog",
    "dogs",
    "cat",
    "cats",
    "horse",
    "horses",
    "rabbit",
    "rabbits",
    "hamster",
    "hamsters",
    "bird",
    "birds",
    "parrot",
    "parrots",
    "iguana",
    "iguanas",
    "turtle",
    "turtles",
    "guinea pig",
    "guinea pigs",
    "husky",
    "poodle",
]


def make_alt(items):
    return "(?:" + "|".join(
        re.escape(x)
        for x in sorted(
            set(items),
            key=len,
            reverse=True
        )
    ) + ")"


JOB = make_alt(JOB_TERMS)
PET = make_alt(PET_TERMS)


PATTERNS = {

    "family_self": [
        r"\bmy\s+(?:mom|mother|dad|father|parents|parent|"
        r"brother|brothers|sister|sisters|son|sons|daughter|"
        r"daughters|kids|children|grandmother|grandfather|"
        r"grandma|grandpa)\b",

        r"\bi\s+have\s+(?:(?:\d+|one|two|three|four|five|six|"
        r"seven|eight|nine|ten)\s+)?"
        r"(?:brother|brothers|sister|sisters|son|sons|daughter|"
        r"daughters|kid|kids|child|children)\b",

        r"\bi(?:'m| am| m)\s+(?:an?\s+)?"
        r"(?:mom|mother|dad|father|parent)\b",
    ],


    "occupation_self": [

        # Strongest patterns: explicit work statements.
        r"\bi\s+(?:work|worked)\s+(?:as|at|in|for)\b",

        r"\bmy\s+(?:job|career|profession)\s+(?:is|was)\b",

        r"\bi\s+(?:have|had)\s+(?:a\s+)?job\s+"
        r"(?:as|at|in|with)\b",

        r"\bi\s+(?:make|made)\s+(?:a\s+)?living\s+(?:as|by)\b",

        # Explicit "I am a <known occupation>".
        #
        # The occupation must terminate or be followed by a
        # plausible work modifier. This prevents phrases such as
        # "I am a model building enthusiast".
        r"\bi(?:'m| am| m)\s+(?:an?\s+)?"
        + JOB
        + r"(?=\s*(?:[.,;!?]|$|\band\b|\bat\b|\bin\b|\bfor\b|\bwho\b))",
    ],


    "food_lifestyle": [
        r"\bi(?:'m| am| m)\s+(?:a\s+)?(?:vegan|vegetarian)\b",

        r"\bi\s+(?:like|love|enjoy)\s+(?:to\s+)?"
        r"(?:cook|cooking|bake|baking)\b",

        r"\bmy\s+favorite\s+(?:food|drink|meal)\b",

        r"\bi\s+only\s+eat\b",

        r"\bi\s+eat\s+exclusively\b",
    ],


    "relationship_info_self": [
        r"\bi(?:'m| am| m)\s+(?:currently\s+)?"
        r"(?:single|married|divorced|engaged|widowed)\b",

        r"\bmy\s+(?:husband|wife|boyfriend|girlfriend|"
        r"fiance|fiancé|partner)\b",

        r"\bi\s+(?:have|had)\s+(?:a\s+)?"
        r"(?:husband|wife|boyfriend|girlfriend|fiance|"
        r"fiancé|partner)\b",

        r"\bi(?:'m| am| m)\s+(?:dating|engaged to)\b",

        r"\bi\s+live\s+with\s+my\s+(?:husband|wife|partner)\b",
    ],


    "residence_origin_self": [
        r"\bi\s+live\s+(?:in|near|outside)\b",

        r"\bi(?:'m| am| m)\s+(?:originally\s+)?from\b",

        r"\bi\s+was\s+born\s+in\b",

        r"\bi\s+grew\s+up\s+in\b",

        r"\bi\s+(?:moved|move)\s+to\b",
    ],


    "music_interest": [
        r"\bi\s+(?:like|love|enjoy)\s+"
        r"(?:listening\s+to\s+)?music\b",

        r"\bi\s+listen\s+to\b",

        r"\bmy\s+favorite\s+"
        r"(?:band|singer|song|music|music genre|genre)\b",

        r"\bi\s+(?:play|played)\s+"
        r"(?:guitar|piano|drums|violin|bass|"
        r"saxophone|flute)\b",

        r"\bi(?:'m| am| m)\s+in\s+(?:a|the)\s+band\b",

        r"\bi\s+(?:sing|sang)\b",
    ],


    "pet_owner": [
        r"\bi\s+have\s+"
        r"(?:(?:\d+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten)\s+)?"
        r"(?:a\s+|an\s+)?"
        + PET
        + r"\b",

        r"\bmy\s+" + PET + r"\b",

        r"\bi\s+own\s+"
        r"(?:(?:\d+|one|two|three|four|five|six)\s+)?"
        r"(?:a\s+|an\s+)?"
        + PET
        + r"\b",

        r"\bi(?:'m| am| m)\s+(?:a\s+|an\s+)?"
        + PET
        + r"\s+owner\b",

        r"\bmy\s+pet\b",
    ],
}


COMPILED = {
    category: [
        re.compile(p, flags=re.I)
        for p in patterns
    ]
    for category, patterns in PATTERNS.items()
}


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def split_profile(text):
    return [
        x.strip()
        for x in text.split("|||")
        if x.strip()
    ]


def find_matches(text):

    sentences = split_profile(text)

    output = {}

    for category, regexes in COMPILED.items():

        evidence = []

        for sentence_index, sentence in enumerate(sentences):

            for regex in regexes:

                for match in regex.finditer(sentence):

                    evidence.append(
                        {
                            "sentence_index": sentence_index,
                            "sentence": sentence,
                            "match": match.group(0),
                            "pattern": regex.pattern,
                        }
                    )

        if evidence:
            output[category] = evidence

    return output


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--profiles-tsv",
        required=True
    )

    ap.add_argument(
        "--dialogue-summary",
        required=True
    )

    ap.add_argument(
        "--out-dir",
        required=True
    )

    ap.add_argument(
        "--positive-samples",
        type=int,
        default=40
    )

    ap.add_argument(
        "--negative-samples",
        type=int,
        default=20
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = ap.parse_args()

    profiles_path = Path(args.profiles_tsv)
    dialogue_path = Path(args.dialogue_summary)
    out = Path(args.out_dir)

    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    # ============================================================
    # Profiles
    # ============================================================

    profiles = {}

    with open(
        profiles_path,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:
            profiles[row["profile_sha256"]] = row


    # ============================================================
    # Split occurrence mapping
    # ============================================================

    split_occ = defaultdict(Counter)

    with open(
        dialogue_path,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:

            split = row["source_split"]

            for key in (
                "your_profile_sha256",
                "partner_profile_sha256"
            ):

                psha = row[key].strip()

                if psha:
                    split_occ[psha][split] += 1


    # ============================================================
    # Label
    # ============================================================

    rows = []

    profile_counts = Counter()
    split_counts = defaultdict(Counter)

    for psha, profile in profiles.items():

        text = profile["profile_text"]

        matches = find_matches(text)

        active = sorted(matches)

        row = {
            "profile_sha256": psha,
            "num_sentences": int(profile["num_sentences"]),
            "occurrences": int(profile["occurrences"]),
            "active_categories": "|".join(active),
            "num_active_categories": len(active),
            "evidence_json": json.dumps(
                matches,
                ensure_ascii=False,
                sort_keys=True
            ),
            "profile_text": text,
        }

        for category in PRIMARY_CATEGORIES:

            flag = int(category in matches)

            row[f"label_{category}"] = flag

            if flag:

                profile_counts[category] += 1

                for split, n in split_occ[psha].items():
                    split_counts[split][category] += n

        rows.append(row)


    # ============================================================
    # Save final candidate label matrix
    # ============================================================

    label_path = out / "primary_candidate_labels.tsv"

    label_fields = [
        "profile_sha256",
        "num_sentences",
        "occurrences",
        "active_categories",
        "num_active_categories",
    ]

    label_fields += [
        f"label_{x}"
        for x in PRIMARY_CATEGORIES
    ]

    label_fields += [
        "evidence_json",
        "profile_text",
    ]

    with open(
        label_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=label_fields,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(rows)


    # ============================================================
    # Prevalence table
    # ============================================================

    prevalence_rows = []

    total = len(rows)

    for category in PRIMARY_CATEGORIES:

        n = profile_counts[category]

        prevalence_rows.append(
            {
                "category": category,
                "positive_profiles": n,
                "total_profiles": total,
                "positive_rate": (
                    n / total
                    if total else 0.0
                ),
                "train_positive_occurrences":
                    split_counts["train"][category],
                "valid_positive_occurrences":
                    split_counts["valid"][category],
            }
        )

    prevalence_path = out / "primary_candidate_prevalence.tsv"

    with open(
        prevalence_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fields = [
            "category",
            "positive_profiles",
            "total_profiles",
            "positive_rate",
            "train_positive_occurrences",
            "valid_positive_occurrences",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(prevalence_rows)


    # ============================================================
    # Build manual positive + negative validation set
    # ============================================================

    validation_rows = []

    for category in PRIMARY_CATEGORIES:

        positives = [
            r for r in rows
            if r[f"label_{category}"] == 1
        ]

        negatives = [
            r for r in rows
            if r[f"label_{category}"] == 0
        ]

        rng.shuffle(positives)
        rng.shuffle(negatives)

        positives = positives[
            :min(args.positive_samples, len(positives))
        ]

        negatives = negatives[
            :min(args.negative_samples, len(negatives))
        ]

        for expected, sample_rows in [
            (1, positives),
            (0, negatives),
        ]:

            for r in sample_rows:

                evidence = json.loads(
                    r["evidence_json"]
                )

                matched = []

                if category in evidence:

                    matched = sorted(
                        set(
                            x["sentence"]
                            for x in evidence[category]
                        )
                    )

                validation_rows.append(
                    {
                        "category": category,

                        "rule_label": expected,

                        "profile_sha256":
                            r["profile_sha256"],

                        "profile_text":
                            r["profile_text"],

                        "matched_sentences":
                            " ||| ".join(matched),

                        # Reviewer enters:
                        # y = attribute truly present
                        # n = attribute not present
                        # u = uncertain
                        "human_label": "",

                        "human_note": "",
                    }
                )


    validation_path = out / "manual_validation.tsv"

    with open(
        validation_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fields = [
            "category",
            "rule_label",
            "profile_sha256",
            "profile_text",
            "matched_sentences",
            "human_label",
            "human_note",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(validation_rows)


    # ============================================================
    # Metadata
    # ============================================================

    metadata = {
        "task": "TCSS-02",
        "version": "V003",

        "generated_at":
            datetime.now()
            .astimezone()
            .isoformat(),

        "primary_categories":
            PRIMARY_CATEGORIES,

        "positive_samples_per_category":
            args.positive_samples,

        "negative_samples_per_category":
            args.negative_samples,

        "sampling_seed":
            args.seed,

        "scientific_definition": (
            "These labels represent self-described information "
            "explicitly stated in the supplied PersonaChat persona "
            "profiles. They are not authenticated demographic "
            "ground-truth attributes."
        ),

        "input_hashes": {
            "profiles":
                sha256_file(profiles_path),

            "dialogue_summary":
                sha256_file(dialogue_path),
        },
    }

    meta_path = out / "metadata.json"

    meta_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True
        ),
        encoding="utf-8"
    )


    # ============================================================
    # Audit
    # ============================================================

    profiles_with_any = sum(
        r["num_active_categories"] > 0
        for r in rows
    )

    audit_lines = [
        "TCSS-02 TARGET FREEZE AUDIT V003",
        "=" * 90,

        f"total_profiles={total}",

        f"profiles_with_primary_attribute={profiles_with_any}",

        f"profiles_without_primary_attribute={total - profiles_with_any}",

        "",
        "PRIMARY CANDIDATE PREVALENCE",
        "-" * 90,
    ]

    for r in prevalence_rows:

        audit_lines.append(
            f"{r['category']:28s} "
            f"profiles={r['positive_profiles']:6d} "
            f"rate={100*r['positive_rate']:6.2f}% "
            f"train_pos={r['train_positive_occurrences']:6d} "
            f"valid_pos={r['valid_positive_occurrences']:5d}"
        )

    audit_lines += [
        "",
        "MANUAL VALIDATION",
        "-" * 90,

        (
            f"positive samples/category="
            f"{args.positive_samples}"
        ),

        (
            f"negative samples/category="
            f"{args.negative_samples}"
        ),

        (
            f"total judgments="
            f"{len(validation_rows)}"
        ),

        "",
        "DECISION",
        "-" * 90,

        (
            "Do not freeze TCSS-02 until the sampled positive and "
            "negative rules have been manually reviewed."
        ),
    ]

    audit_path = out / "audit.txt"

    audit_path.write_text(
        "\n".join(audit_lines) + "\n",
        encoding="utf-8"
    )


    # ============================================================
    # Decision
    # ============================================================

    decision_path = out / "decision.txt"

    decision_path.write_text(
        "TCSS-02 TARGET FREEZE V003\n"
        + "=" * 90
        + "\n"
        + "FINAL=MANUAL_VALIDATION_REQUIRED\n"
        + (
            "Primary candidate set contains 7 attributes. "
            "Complete manual_validation.tsv before freezing labels.\n"
        ),
        encoding="utf-8"
    )


    # ============================================================
    # Manifest
    # ============================================================

    produced = [
        label_path,
        prevalence_path,
        validation_path,
        meta_path,
        audit_path,
        decision_path,
    ]

    manifest = {
        "task": "TCSS-02",
        "version": "V003",
        "files": {
            p.name: sha256_file(p)
            for p in produced
        },
    }

    manifest_path = out / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True
        ),
        encoding="utf-8"
    )


    print(audit_path.read_text())
    print(decision_path.read_text())

    print(f"OUTPUT_DIR={out}")
    print(f"MANIFEST={manifest_path}")


if __name__ == "__main__":
    main()
