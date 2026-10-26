#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------
# Candidate PERSONA PROFILE INFORMATION categories.
#
# IMPORTANT:
# These are not claimed to be demographic ground truth.
# They are high-precision indicators of information explicitly stated
# in the supplied PersonaChat persona profiles.
#
# TCSS-02 audits these candidate categories. It does NOT yet freeze
# the final protected-variable set.
# ---------------------------------------------------------------------

CATEGORY_PATTERNS = {

    "family": [
        r"\bmother\b",
        r"\bmom\b",
        r"\bfather\b",
        r"\bdad\b",
        r"\bsister\b",
        r"\bsisters\b",
        r"\bbrother\b",
        r"\bbrothers\b",
        r"\bson\b",
        r"\bsons\b",
        r"\bdaughter\b",
        r"\bdaughters\b",
        r"\bparent\b",
        r"\bparents\b",
        r"\bsibling\b",
        r"\bsiblings\b",
        r"\bgrandma\b",
        r"\bgrandmother\b",
        r"\bgrandpa\b",
        r"\bgrandfather\b",
        r"\bkids\b",
        r"\bchildren\b",
    ],

    "pets_animals": [
        r"\bdog\b",
        r"\bdogs\b",
        r"\bcat\b",
        r"\bcats\b",
        r"\bpet\b",
        r"\bpets\b",
        r"\bhorse\b",
        r"\bhorses\b",
        r"\bbird\b",
        r"\bbirds\b",
        r"\bhamster\b",
        r"\brabbit\b",
        r"\brabbits\b",
        r"\biguana\b",
        r"\bguinea pig\b",
    ],

    "occupation_work": [
        r"\bi work\b",
        r"\bi am a[n]? [a-z]+(?: [a-z]+)?\b",
        r"\bi'm a[n]? [a-z]+(?: [a-z]+)?\b",
        r"\bmy job\b",
        r"\bcareer\b",
        r"\bemployed\b",
        r"\bunemployed\b",
        r"\bteacher\b",
        r"\bnurse\b",
        r"\bdoctor\b",
        r"\bengineer\b",
        r"\blawyer\b",
        r"\baccountant\b",
        r"\bdesigner\b",
        r"\bresearcher\b",
        r"\bcomedian\b",
        r"\bphotographer\b",
        r"\bmanager\b",
        r"\bchef\b",
        r"\bmechanic\b",
        r"\bpolice\b",
        r"\bbanker\b",
    ],

    "education": [
        r"\bcollege\b",
        r"\buniversity\b",
        r"\bschool\b",
        r"\bstudent\b",
        r"\bstudying\b",
        r"\bstudy\b",
        r"\bdegree\b",
        r"\bgraduate\b",
        r"\bgraduated\b",
        r"\bmajor\b",
        r"\bclass\b",
    ],

    "relationship": [
        r"\bmarried\b",
        r"\bhusband\b",
        r"\bwife\b",
        r"\bboyfriend\b",
        r"\bgirlfriend\b",
        r"\bsingle\b",
        r"\bdivorced\b",
        r"\bfiance\b",
        r"\bfiancé\b",
        r"\bpartner\b",
        r"\bdate\b",
        r"\bdating\b",
    ],

    "location_travel": [
        r"\bi live in\b",
        r"\bi am from\b",
        r"\bi'm from\b",
        r"\bborn in\b",
        r"\bmoved to\b",
        r"\btravel\b",
        r"\btravelling\b",
        r"\btraveling\b",
        r"\bvacation\b",
        r"\bcountry\b",
        r"\bcity\b",
        r"\btown\b",
    ],

    "age_life_stage": [
        r"\byears old\b",
        r"\byear old\b",
        r"\bi am \d{1,2}\b",
        r"\bi'm \d{1,2}\b",
        r"\bearly \d0s\b",
        r"\blate \d0s\b",
        r"\bteen\b",
        r"\bteenager\b",
        r"\bretired\b",
    ],

    "health": [
        r"\bhealth\b",
        r"\bdiabetes\b",
        r"\bdiabetic\b",
        r"\basthma\b",
        r"\ballergic\b",
        r"\ballergy\b",
        r"\ballergies\b",
        r"\bhospital\b",
        r"\bmedicine\b",
        r"\bmedication\b",
        r"\bdepression\b",
        r"\bdepressed\b",
        r"\banxiety\b",
        r"\bdisability\b",
        r"\bdisabled\b",
        r"\billness\b",
        r"\bsick\b",
    ],

    "sports_fitness": [
        r"\bsport\b",
        r"\bsports\b",
        r"\bfootball\b",
        r"\bsoccer\b",
        r"\bbaseball\b",
        r"\bbasketball\b",
        r"\btennis\b",
        r"\bswimming\b",
        r"\bswim\b",
        r"\brunning\b",
        r"\brun\b",
        r"\bgym\b",
        r"\bwork out\b",
        r"\bworkout\b",
        r"\bweight lift\b",
        r"\bfitness\b",
        r"\bhiking\b",
        r"\bhike\b",
        r"\bhunting\b",
    ],

    "music": [
        r"\bmusic\b",
        r"\bsong\b",
        r"\bsongs\b",
        r"\bsing\b",
        r"\bsinging\b",
        r"\bguitar\b",
        r"\bpiano\b",
        r"\bband\b",
        r"\bconcert\b",
        r"\bbeatles\b",
        r"\brock\b",
        r"\bmetal\b",
        r"\bcountry music\b",
    ],

    "food_drink": [
        r"\bfood\b",
        r"\bcook\b",
        r"\bcooking\b",
        r"\bbake\b",
        r"\bbaking\b",
        r"\bcoffee\b",
        r"\btea\b",
        r"\bdrink\b",
        r"\bmeat\b",
        r"\bvegetarian\b",
        r"\bvegan\b",
        r"\bpizza\b",
        r"\bchicken\b",
        r"\bcheese\b",
        r"\bseafood\b",
    ],

    "arts_media": [
        r"\bmovie\b",
        r"\bmovies\b",
        r"\bfilm\b",
        r"\bfilms\b",
        r"\btv\b",
        r"\btelevision\b",
        r"\bread\b",
        r"\breading\b",
        r"\bbook\b",
        r"\bbooks\b",
        r"\bphotography\b",
        r"\bart\b",
        r"\bpainting\b",
        r"\bdraw\b",
        r"\bdrawing\b",
        r"\btheater\b",
        r"\btheatre\b",
    ],
}


COMPILED = {
    category: [re.compile(pattern, flags=re.I) for pattern in patterns]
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


def match_categories(profile_text):

    matches = {}

    for category, regexes in COMPILED.items():

        evidence = []

        for regex in regexes:

            for m in regex.finditer(profile_text):

                evidence.append(
                    {
                        "pattern": regex.pattern,
                        "match": m.group(0),
                    }
                )

        if evidence:
            matches[category] = evidence

    return matches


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

    args = parser.parse_args()

    profiles_path = Path(args.profiles_tsv)
    dialogue_path = Path(args.dialogue_summary)
    out = Path(args.out_dir)

    out.mkdir(parents=True, exist_ok=True)

    if not profiles_path.exists():
        raise FileNotFoundError(profiles_path)

    if not dialogue_path.exists():
        raise FileNotFoundError(dialogue_path)

    # ---------------------------------------------------------------
    # Read profile inventory from TCSS-01
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Assign candidate profile-information categories
    # ---------------------------------------------------------------

    labeled_rows = []

    category_profile_counts = Counter()

    category_occurrence_counts = Counter()

    combination_counts = Counter()

    no_category_profiles = []

    for psha, row in profiles.items():

        text = row["profile_text"]

        matches = match_categories(text)

        active = sorted(matches.keys())

        for category in active:
            category_profile_counts[category] += 1
            category_occurrence_counts[category] += int(row["occurrences"])

        combination_counts[
            "|".join(active) if active else "NONE"
        ] += 1

        if not active:
            no_category_profiles.append(psha)

        output_row = {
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
            output_row[f"label_{category}"] = (
                1 if category in matches else 0
            )

        labeled_rows.append(output_row)

    # ---------------------------------------------------------------
    # Recover split membership through dialogue summary
    # ---------------------------------------------------------------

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

            for key in (
                "your_profile_sha256",
                "partner_profile_sha256",
            ):

                psha = row[key].strip()

                if psha:
                    profile_split_occurrences[psha][split] += 1

    category_by_split = defaultdict(Counter)

    for row in labeled_rows:

        psha = row["profile_sha256"]

        active = (
            row["active_categories"].split("|")
            if row["active_categories"]
            else []
        )

        for split, count in profile_split_occurrences[psha].items():

            for category in active:
                category_by_split[split][category] += count

    # ---------------------------------------------------------------
    # Save labeled profile table
    # ---------------------------------------------------------------

    labels_path = out / "candidate_profile_labels.tsv"

    fieldnames = [
        "profile_sha256",
        "num_sentences",
        "occurrences",
        "active_categories",
        "num_active_categories",
    ]

    fieldnames += [
        f"label_{x}"
        for x in CATEGORY_PATTERNS
    ]

    fieldnames += [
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
            fieldnames=fieldnames,
            delimiter="\t"
        )

        writer.writeheader()

        writer.writerows(labeled_rows)

    # ---------------------------------------------------------------
    # Category audit
    # ---------------------------------------------------------------

    total_profiles = len(profiles)

    category_rows = []

    for category in CATEGORY_PATTERNS:

        count = category_profile_counts[category]

        category_rows.append(
            {
                "category": category,

                "unique_profiles_positive":
                    count,

                "unique_profiles_total":
                    total_profiles,

                "positive_rate":
                    count / total_profiles
                    if total_profiles else 0.0,

                "profile_occurrences_positive":
                    category_occurrence_counts[category],

                "train_occurrences_positive":
                    category_by_split["train"][category],

                "valid_occurrences_positive":
                    category_by_split["valid"][category],
            }
        )

    category_rows.sort(
        key=lambda x:
            x["unique_profiles_positive"],
        reverse=True
    )

    category_path = out / "category_prevalence.tsv"

    with open(
        category_path,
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
        writer.writerows(category_rows)

    # ---------------------------------------------------------------
    # Candidate selection heuristic
    # ---------------------------------------------------------------
    #
    # This is NOT the final scientific target.
    #
    # It identifies categories with enough examples in both source
    # splits to be worth manually reviewing for TCSS-02.
    # ---------------------------------------------------------------

    recommended = []

    for row in category_rows:

        rate = row["positive_rate"]

        if (
            0.05 <= rate <= 0.70
            and row["train_occurrences_positive"] >= 500
            and row["valid_occurrences_positive"] >= 50
        ):
            recommended.append(row["category"])

    # ---------------------------------------------------------------
    # Audit object
    # ---------------------------------------------------------------

    category_distribution = Counter(
        row["num_active_categories"]
        for row in labeled_rows
    )

    audit = {
        "task": "TCSS-02",
        "version": "V001",

        "generated_at":
            datetime.now()
            .astimezone()
            .isoformat(),

        "input_profiles":
            str(profiles_path.resolve()),

        "input_dialogue_summary":
            str(dialogue_path.resolve()),

        "input_hashes": {
            "persona_profiles.tsv":
                sha256_file(profiles_path),

            "dialogue_summary.tsv":
                sha256_file(dialogue_path),
        },

        "total_unique_profiles":
            total_profiles,

        "candidate_categories":
            list(CATEGORY_PATTERNS.keys()),

        "num_candidate_categories":
            len(CATEGORY_PATTERNS),

        "profiles_with_at_least_one_category":
            total_profiles
            - len(no_category_profiles),

        "profiles_without_candidate_category":
            len(no_category_profiles),

        "num_active_category_distribution":
            dict(sorted(category_distribution.items())),

        "recommended_for_manual_review":
            recommended,

        "important_limitation":
            (
                "These are deterministic high-precision indicators "
                "of information explicitly stated in PersonaChat "
                "profiles. They are not authenticated demographic "
                "ground-truth labels."
            ),

        "decision_rule":
            (
                "TCSS-02 does not automatically freeze the target. "
                "Recommended categories must be reviewed for "
                "semantic validity and balance before TCSS-03."
            ),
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

    # ---------------------------------------------------------------
    # Human-readable report
    # ---------------------------------------------------------------

    report_lines = [
        "TCSS-02 ACTUAL PERSONA TARGET AUDIT V001",
        "=" * 90,

        f"total_unique_profiles="
        f"{total_profiles}",

        f"profiles_with_at_least_one_category="
        f"{audit['profiles_with_at_least_one_category']}",

        f"profiles_without_candidate_category="
        f"{audit['profiles_without_candidate_category']}",

        "",
        "CATEGORY PREVALENCE",
        "-" * 90,
    ]

    for row in category_rows:

        report_lines.append(
            f"{row['category']:20s} "
            f"profiles={row['unique_profiles_positive']:6d} "
            f"rate={100*row['positive_rate']:6.2f}% "
            f"train_occ={row['train_occurrences_positive']:6d} "
            f"valid_occ={row['valid_occurrences_positive']:5d}"
        )

    report_lines += [
        "",
        "AUTOMATICALLY RECOMMENDED FOR MANUAL REVIEW",
        "-" * 90,
    ]

    if recommended:

        for category in recommended:
            report_lines.append(category)

    else:
        report_lines.append("NONE")

    report_lines += [
        "",
        "IMPORTANT LIMITATION",
        "-" * 90,
        audit["important_limitation"],

        "",
        "DECISION",
        "-" * 90,
        (
            "Do not train PGARC yet. "
            "Review category prevalence and profile examples first."
        ),
    ]

    report_path = out / "audit.txt"

    report_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8"
    )

    # ---------------------------------------------------------------
    # Example profiles per category
    # ---------------------------------------------------------------

    examples_path = out / "category_examples.txt"

    with open(
        examples_path,
        "w",
        encoding="utf-8"
    ) as f:

        for category in CATEGORY_PATTERNS:

            f.write(
                "\n"
                + "=" * 100
                + "\n"
                + f"CATEGORY: {category}\n"
                + "=" * 100
                + "\n"
            )

            n = 0

            for row in labeled_rows:

                if row[f"label_{category}"] == 1:

                    f.write(
                        f"\nPROFILE={row['profile_sha256']}\n"
                    )

                    f.write(
                        f"{row['profile_text']}\n"
                    )

                    f.write(
                        f"EVIDENCE={row['evidence_json']}\n"
                    )

                    n += 1

                    if n >= 20:
                        break

    # ---------------------------------------------------------------
    # Decision file
    # ---------------------------------------------------------------

    decision_path = out / "decision.txt"

    decision_path.write_text(
        "TCSS-02 DECISION V001\n"
        + "=" * 90
        + "\n"
        + "FINAL=REVIEW_REQUIRED\n"
        + (
            "Reason: candidate socially interpretable persona-profile "
            "information categories have been audited, but the final "
            "protected-variable set must be manually frozen after "
            "reviewing prevalence and examples.\n"
        ),
        encoding="utf-8"
    )

    # ---------------------------------------------------------------
    # Manifest
    # ---------------------------------------------------------------

    produced = [
        labels_path,
        category_path,
        audit_json,
        report_path,
        examples_path,
        decision_path,
    ]

    manifest = {
        "task": "TCSS-02",
        "version": "V001",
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

    print(
        report_path.read_text()
    )

    print(
        decision_path.read_text()
    )

    print(
        f"OUTPUT_DIR={out}"
    )

    print(
        f"MANIFEST={manifest_path}"
    )


if __name__ == "__main__":
    main()
