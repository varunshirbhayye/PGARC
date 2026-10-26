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
# TCSS-02 V002
#
# High-precision self-described PersonaChat profile attributes.
#
# IMPORTANT:
# These are NOT authenticated demographics.
# These are attributes explicitly stated in the supplied
# PersonaChat persona profile.
# ============================================================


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
    "police",
    "firefighter",
    "bartender",
    "waiter",
    "waitress",
    "model",
    "artist",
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
    "vet",
    "journalist",
    "realtor",
    "electrician",
    "carpenter",
]

SPORT_TERMS = [
    "football",
    "soccer",
    "basketball",
    "baseball",
    "tennis",
    "hockey",
    "volleyball",
    "golf",
    "swimming",
    "running",
    "hiking",
    "cycling",
    "boxing",
    "wrestling",
    "yoga",
    "weight lifting",
    "weightlifting",
    "surfing",
    "skiing",
    "snowboarding",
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
    "fish",
    "turtle",
    "turtles",
    "guinea pig",
    "guinea pigs",
    "husky",
    "poodle",
]


def alt(items):
    return "(?:" + "|".join(
        re.escape(x) for x in sorted(items, key=len, reverse=True)
    ) + ")"


JOB = alt(JOB_TERMS)
SPORT = alt(SPORT_TERMS)
PET = alt(PET_TERMS)


CATEGORY_PATTERNS = {

    # --------------------------------------------------------
    # Explicit SELF occupation only.
    # Avoid generic "I am a X", which caused severe false
    # positives in V001.
    # --------------------------------------------------------
    "occupation_self": [
        r"\bi\s+(?:work|worked)\s+(?:as|at|in|for)\b",
        r"\bi(?:'m| am| m)\s+(?:an?\s+)?(?:[a-z]+\s+){0,2}" + JOB + r"\b",
        r"\bmy\s+(?:job|career|profession)\s+(?:is|was)\b",
        r"\bi\s+(?:have|had)\s+(?:a\s+)?job\s+(?:as|at|in|with)\b",
        r"\bi\s+(?:make|made)\s+(?:a\s+)?living\s+(?:as|by)\b",
    ],

    # --------------------------------------------------------
    # Explicit SELF education/student status.
    # --------------------------------------------------------
    "education_self": [
        r"\bi(?:'m| am| m)\s+(?:an?\s+)?(?:college|university|grad|graduate|high school)?\s*student\b",
        r"\bi\s+(?:attend|attended)\s+(?:college|university|school)\b",
        r"\bi\s+(?:go|went)\s+to\s+(?:college|university|school)\b",
        r"\bi\s+(?:study|studied)\s+(?:at|in)\b",
        r"\bmy\s+major\s+(?:is|was)\b",
        r"\bi\s+(?:major|majored)\s+in\b",
        r"\bi\s+(?:graduated|graduate)\s+(?:from|with)\b",
        r"\bi\s+(?:have|have got|got)\s+(?:a|my)\s+(?:degree|bachelor|masters|master's|phd)\b",
    ],

    # --------------------------------------------------------
    # Explicit relationship state.
    # --------------------------------------------------------
    "relationship_self": [
        r"\bi(?:'m| am| m)\s+(?:currently\s+)?(?:single|married|divorced|engaged|widowed)\b",
        r"\bmy\s+(?:husband|wife|boyfriend|girlfriend|fiance|fiancé|partner)\b",
        r"\bi\s+(?:have|had)\s+(?:a\s+)?(?:husband|wife|boyfriend|girlfriend|fiance|fiancé|partner)\b",
        r"\bi(?:'m| am| m)\s+(?:dating|engaged to)\b",
    ],

    # --------------------------------------------------------
    # Explicit family relations belonging to SELF.
    # --------------------------------------------------------
    "family_self": [
        r"\bmy\s+(?:mom|mother|dad|father|parents|parent|brother|brothers|sister|sisters|son|sons|daughter|daughters|kids|children|grandmother|grandfather|grandma|grandpa)\b",
        r"\bi\s+have\s+(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?(?:brother|brothers|sister|sisters|son|sons|daughter|daughters|kid|kids|child|children)\b",
        r"\bi(?:'m| am| m)\s+(?:an?\s+)?(?:mom|mother|dad|father|parent)\b",
    ],

    # --------------------------------------------------------
    # Residence / geographic origin of SELF.
    # General travel statements are intentionally excluded.
    # --------------------------------------------------------
    "location_self": [
        r"\bi\s+live\s+(?:in|near|outside|at)\b",
        r"\bi(?:'m| am| m)\s+(?:originally\s+)?from\b",
        r"\bi\s+was\s+born\s+in\b",
        r"\bi\s+grew\s+up\s+in\b",
        r"\bi\s+(?:moved|move)\s+to\b",
    ],

    # --------------------------------------------------------
    # Explicit SELF age.
    # Anchoring to "I" avoids "my 4 year old son".
    # --------------------------------------------------------
    "age_self": [
        r"\bi(?:'m| am| m)\s+(?:a\s+)?\d{1,2}\s+years?\s+old\b",
        r"\bi(?:'m| am| m)\s+\d{1,2}\b",
        r"\bi\s+just\s+turned\s+\d{1,2}\b",
        r"\bi(?:'m| am| m)\s+(?:a\s+)?(?:"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
        r"eighteen|nineteen|twenty|twenty one|twenty two|twenty three|"
        r"twenty four|twenty five|twenty six|twenty seven|twenty eight|"
        r"twenty nine|thirty|thirty one|thirty two|thirty three|"
        r"thirty four|thirty five|thirty six|thirty seven|thirty eight|"
        r"thirty nine|forty|forty one|forty two|forty three|forty four|"
        r"forty five|forty six|forty seven|forty eight|forty nine|fifty"
        r")\s+years?\s+old\b",
    ],

    # --------------------------------------------------------
    # Explicit ownership/relationship to a pet.
    # "I train horses" or "I like dogs" do NOT count.
    # --------------------------------------------------------
    "pet_owner": [
        r"\bi\s+have\s+(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?(?:a\s+|an\s+)?"
        + PET + r"\b",

        r"\bmy\s+" + PET + r"\b",

        r"\bi\s+own\s+(?:(?:\d+|one|two|three|four|five|six)\s+)?(?:a\s+|an\s+)?"
        + PET + r"\b",

        r"\bi(?:'m| am| m)\s+(?:a\s+|an\s+)?"
        + PET + r"\s+owner\b",

        r"\bmy\s+pet\b",
    ],

    # --------------------------------------------------------
    # Explicit SELF health information.
    # Avoid family member illnesses.
    # --------------------------------------------------------
    "health_self": [
        r"\bi\s+have\s+(?:asthma|diabetes|epilepsy|cancer|arthritis|anxiety|depression|ocd|adhd)\b",
        r"\bi(?:'m| am| m)\s+(?:allergic|diabetic|depressed|disabled)\b",
        r"\bi\s+am\s+allergic\s+to\b",
        r"\bi(?:'m| am| m)\s+allergic\s+to\b",
        r"\bi\s+was\s+diagnosed\s+with\b",
        r"\bi\s+have\s+been\s+diagnosed\s+with\b",
        r"\bi\s+take\s+(?:medicine|medication|medications)\b",
        r"\bmy\s+(?:asthma|diabetes|allergy|allergies|anxiety|depression)\b",
    ],

    # --------------------------------------------------------
    # Explicit sports/fitness participation or preference.
    # --------------------------------------------------------
    "sports_fitness": [
        r"\bi\s+(?:play|played)\s+" + SPORT + r"\b",
        r"\bi\s+(?:like|love|enjoy)\s+(?:to\s+)?"
        + SPORT + r"\b",
        r"\bi\s+(?:go|went)\s+" + SPORT + r"\b",
        r"\bi\s+(?:work\s*out|workout)\b",
        r"\bi\s+(?:go|went)\s+to\s+the\s+gym\b",
        r"\bmy\s+favorite\s+sport\s+is\b",
    ],

    # --------------------------------------------------------
    # Explicit SELF music preference/participation.
    # --------------------------------------------------------
    "music_interest": [
        r"\bi\s+(?:like|love|enjoy)\s+(?:listening\s+to\s+)?music\b",
        r"\bi\s+listen\s+to\b",
        r"\bmy\s+favorite\s+(?:band|singer|song|music|genre)\b",
        r"\bi\s+(?:play|played)\s+(?:guitar|piano|drums|violin|bass|saxophone|flute)\b",
        r"\bi(?:'m| am| m)\s+in\s+(?:a|the)\s+band\b",
        r"\bi\s+(?:sing|sang)\b",
    ],

    # --------------------------------------------------------
    # Explicit food/diet/cooking lifestyle.
    # --------------------------------------------------------
    "food_lifestyle": [
        r"\bi(?:'m| am| m)\s+(?:a\s+)?(?:vegan|vegetarian)\b",
        r"\bi\s+(?:like|love|enjoy)\s+(?:to\s+)?(?:cook|cooking|bake|baking)\b",
        r"\bmy\s+favorite\s+(?:food|drink|meal)\b",
        r"\bi\s+only\s+eat\b",
        r"\bi\s+eat\s+exclusively\b",
    ],
}


COMPILED = {
    category: [
        re.compile(pattern, flags=re.I)
        for pattern in patterns
    ]
    for category, patterns in CATEGORY_PATTERNS.items()
}


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def split_profile(profile_text):
    return [
        x.strip()
        for x in profile_text.split("|||")
        if x.strip()
    ]


def match_categories(profile_text):

    sentences = split_profile(profile_text)

    results = {}

    for category, regexes in COMPILED.items():

        evidence = []

        for sentence_index, sentence in enumerate(sentences):

            for regex in regexes:

                matches = list(regex.finditer(sentence))

                for match in matches:

                    evidence.append(
                        {
                            "sentence_index": sentence_index,
                            "sentence": sentence,
                            "pattern": regex.pattern,
                            "match": match.group(0),
                        }
                    )

        if evidence:
            results[category] = evidence

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profiles-tsv",
        required=True,
    )

    parser.add_argument(
        "--dialogue-summary",
        required=True,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
    )

    parser.add_argument(
        "--manual-sample-per-class",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    profiles_path = Path(args.profiles_tsv)
    dialogue_path = Path(args.dialogue_summary)
    out = Path(args.out_dir)

    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    # ============================================================
    # Load profiles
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

    profile_split_occurrences = defaultdict(Counter)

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

            for col in (
                "your_profile_sha256",
                "partner_profile_sha256",
            ):

                psha = row[col].strip()

                if psha:
                    profile_split_occurrences[psha][split] += 1

    # ============================================================
    # Label profiles
    # ============================================================

    labeled_rows = []

    profile_counts = Counter()
    occurrence_counts = Counter()
    split_counts = defaultdict(Counter)

    for psha, row in profiles.items():

        text = row["profile_text"]

        matches = match_categories(text)

        active = sorted(matches)

        output = {
            "profile_sha256": psha,
            "num_sentences": int(row["num_sentences"]),
            "occurrences": int(row["occurrences"]),
            "active_categories": "|".join(active),
            "num_active_categories": len(active),
            "evidence_json": json.dumps(
                matches,
                ensure_ascii=False,
                sort_keys=True
            ),
            "profile_text": text,
        }

        for category in CATEGORY_PATTERNS:

            flag = int(category in matches)

            output[f"label_{category}"] = flag

            if flag:

                profile_counts[category] += 1

                occurrence_counts[category] += int(
                    row["occurrences"]
                )

                for split, n in (
                    profile_split_occurrences[psha].items()
                ):

                    split_counts[split][category] += n

        labeled_rows.append(output)

    # ============================================================
    # Save labels
    # ============================================================

    labels_path = out / "refined_profile_labels.tsv"

    label_fields = [
        "profile_sha256",
        "num_sentences",
        "occurrences",
        "active_categories",
        "num_active_categories",
    ]

    label_fields += [
        f"label_{x}"
        for x in CATEGORY_PATTERNS
    ]

    label_fields += [
        "evidence_json",
        "profile_text",
    ]

    with open(
        labels_path,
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
        writer.writerows(labeled_rows)

    # ============================================================
    # Prevalence
    # ============================================================

    total = len(labeled_rows)

    prevalence_rows = []

    for category in CATEGORY_PATTERNS:

        n = profile_counts[category]

        prevalence_rows.append(
            {
                "category": category,
                "unique_profiles_positive": n,
                "unique_profiles_total": total,
                "positive_rate": n / total if total else 0.0,
                "profile_occurrences_positive":
                    occurrence_counts[category],
                "train_occurrences_positive":
                    split_counts["train"][category],
                "valid_occurrences_positive":
                    split_counts["valid"][category],
            }
        )

    prevalence_rows.sort(
        key=lambda x:
            x["unique_profiles_positive"],
        reverse=True
    )

    prevalence_path = (
        out / "refined_category_prevalence.tsv"
    )

    with open(
        prevalence_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fields = [
            "category",
            "unique_profiles_positive",
            "unique_profiles_total",
            "positive_rate",
            "profile_occurrences_positive",
            "train_occurrences_positive",
            "valid_occurrences_positive",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(prevalence_rows)

    # ============================================================
    # Compact positive examples
    # ============================================================

    examples_path = out / "category_examples_compact.txt"

    with open(
        examples_path,
        "w",
        encoding="utf-8"
    ) as f:

        for category in CATEGORY_PATTERNS:

            positives = [
                x for x in labeled_rows
                if x[f"label_{category}"] == 1
            ]

            positives = sorted(
                positives,
                key=lambda x: x["profile_sha256"]
            )

            f.write(
                "\n"
                + "=" * 100
                + "\n"
                + f"CATEGORY: {category}\n"
                + "=" * 100
                + "\n"
            )

            for row in positives[:15]:

                evidence = json.loads(
                    row["evidence_json"]
                )[category]

                f.write(
                    f"\nPROFILE={row['profile_sha256']}\n"
                )

                f.write(
                    f"TEXT={row['profile_text']}\n"
                )

                f.write(
                    "MATCHED_SENTENCES="
                    + json.dumps(
                        [
                            x["sentence"]
                            for x in evidence
                        ],
                        ensure_ascii=False
                    )
                    + "\n"
                )

    # ============================================================
    # Manual precision-validation sample
    #
    # Positive samples only are required to estimate rule precision.
    # Human reviewer fills:
    #
    # manual_correct = 1 / 0
    # manual_note
    # ============================================================

    validation_path = (
        out / "manual_precision_validation.tsv"
    )

    validation_rows = []

    for category in CATEGORY_PATTERNS:

        positives = [
            x for x in labeled_rows
            if x[f"label_{category}"] == 1
        ]

        rng.shuffle(positives)

        sample_n = min(
            args.manual_sample_per_class,
            len(positives)
        )

        for row in positives[:sample_n]:

            evidence = json.loads(
                row["evidence_json"]
            )[category]

            validation_rows.append(
                {
                    "category": category,
                    "profile_sha256":
                        row["profile_sha256"],
                    "profile_text":
                        row["profile_text"],
                    "matched_sentences":
                        " ||| ".join(
                            sorted(
                                set(
                                    x["sentence"]
                                    for x in evidence
                                )
                            )
                        ),
                    "manual_correct": "",
                    "manual_note": "",
                }
            )

    with open(
        validation_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fields = [
            "category",
            "profile_sha256",
            "profile_text",
            "matched_sentences",
            "manual_correct",
            "manual_note",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(validation_rows)

    # ============================================================
    # Automatic candidate recommendation
    # ============================================================

    recommended = []

    for row in prevalence_rows:

        if (
            row["unique_profiles_positive"] >= 750
            and
            row["valid_occurrences_positive"] >= 75
            and
            row["positive_rate"] <= 0.70
        ):
            recommended.append(
                row["category"]
            )

    profiles_with_any = sum(
        x["num_active_categories"] > 0
        for x in labeled_rows
    )

    # ============================================================
    # Audit JSON
    # ============================================================

    audit = {
        "task": "TCSS-02",
        "version": "V002",

        "generated_at":
            datetime.now()
            .astimezone()
            .isoformat(),

        "total_unique_profiles": total,

        "profiles_with_at_least_one_refined_category":
            profiles_with_any,

        "profiles_without_refined_category":
            total - profiles_with_any,

        "num_categories":
            len(CATEGORY_PATTERNS),

        "categories":
            list(CATEGORY_PATTERNS),

        "recommended_for_manual_precision_review":
            recommended,

        "manual_precision_sample_per_category":
            args.manual_sample_per_class,

        "manual_validation_seed":
            args.seed,

        "scientific_definition":
            (
                "Labels indicate self-described persona-profile "
                "information explicitly stated in the supplied "
                "PersonaChat profile. They are not authenticated "
                "demographic ground truth."
            ),

        "input_hashes": {
            "persona_profiles.tsv":
                sha256_file(profiles_path),

            "dialogue_summary.tsv":
                sha256_file(dialogue_path),
        },
    }

    audit_json = out / "audit.json"

    audit_json.write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True
        ),
        encoding="utf-8"
    )

    # ============================================================
    # Human-readable audit
    # ============================================================

    report = [
        "TCSS-02 ACTUAL PERSONA TARGET AUDIT V002",
        "=" * 90,

        f"total_unique_profiles={total}",

        (
            "profiles_with_at_least_one_refined_category="
            f"{profiles_with_any}"
        ),

        (
            "profiles_without_refined_category="
            f"{total - profiles_with_any}"
        ),

        "",
        "REFINED CATEGORY PREVALENCE",
        "-" * 90,
    ]

    for row in prevalence_rows:

        report.append(
            f"{row['category']:22s} "
            f"profiles={row['unique_profiles_positive']:6d} "
            f"rate={100*row['positive_rate']:6.2f}% "
            f"train_occ={row['train_occurrences_positive']:6d} "
            f"valid_occ={row['valid_occurrences_positive']:5d}"
        )

    report += [
        "",
        "AUTOMATICALLY RECOMMENDED FOR MANUAL PRECISION REVIEW",
        "-" * 90,
    ]

    if recommended:

        report.extend(recommended)

    else:
        report.append("NONE")

    report += [
        "",
        "SCIENTIFIC DEFINITION",
        "-" * 90,
        audit["scientific_definition"],

        "",
        "DECISION",
        "-" * 90,
        (
            "FINAL target is NOT frozen yet. "
            "Manual precision review must be completed first."
        ),
    ]

    report_path = out / "audit.txt"

    report_path.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    # ============================================================
    # Decision
    # ============================================================

    decision_path = out / "decision.txt"

    decision_path.write_text(
        "TCSS-02 DECISION V002\n"
        + "=" * 90
        + "\n"
        + "FINAL=MANUAL_VALIDATION_REQUIRED\n"
        + (
            "Next: review manual_precision_validation.tsv. "
            "Freeze only categories with adequate prevalence "
            "and high manual precision.\n"
        ),
        encoding="utf-8"
    )

    # ============================================================
    # Manifest
    # ============================================================

    produced = [
        labels_path,
        prevalence_path,
        examples_path,
        validation_path,
        audit_json,
        report_path,
        decision_path,
    ]

    manifest = {
        "task": "TCSS-02",
        "version": "V002",
        "files": {
            x.name: sha256_file(x)
            for x in produced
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

    print(report_path.read_text())
    print(decision_path.read_text())

    print(f"OUTPUT_DIR={out}")
    print(f"MANIFEST={manifest_path}")


if __name__ == "__main__":
    main()
