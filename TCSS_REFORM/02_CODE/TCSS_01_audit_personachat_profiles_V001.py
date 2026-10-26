#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def profile_sha(sentences):
    """
    Stable identifier for an exact persona profile.
    We normalize whitespace and lowercase only for hashing.
    Raw sentence text is preserved in outputs.
    """
    normalized = [" ".join(x.lower().split()) for x in sentences]
    payload = "\n".join(normalized).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_personachat_file(path, split_name):
    """
    Parse PersonaChat *_both_original.txt format.

    We preserve:
      - your persona sentences
      - partner's persona sentences
      - both utterance columns
      - extra tab-separated fields

    We deliberately DO NOT yet assume which dialogue column maps
    to which persona block. That decision belongs to TCSS-02.
    """

    dialogues = []
    current = None
    dialogue_idx = 0

    def make_dialogue(idx):
        return {
            "source_split": split_name,
            "dialogue_index": idx,
            "dialogue_id": f"{split_name}_{idx:06d}",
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

    with open(path, "r", encoding="utf-8") as f:
        for raw_line_no, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\n")

            if not line.strip():
                continue

            m = re.match(r"^(\d+)\s+(.*)$", line)

            if not m:
                raise ValueError(
                    f"{path}:{raw_line_no}: "
                    f"cannot parse PersonaChat turn prefix: {line[:150]!r}"
                )

            turn_no = int(m.group(1))
            rest = m.group(2)

            # PersonaChat dialogue blocks restart at turn 1.
            # A new turn-1 appearing after dialogue turns means
            # the previous dialogue has finished.
            if turn_no == 1:
                if current is None:
                    current = make_dialogue(dialogue_idx)
                elif current["turns"]:
                    flush()
                    dialogue_idx += 1
                    current = make_dialogue(dialogue_idx)

            if current is None:
                current = make_dialogue(dialogue_idx)

            if rest.startswith("your persona:"):
                text = rest[len("your persona:"):].strip()
                if text:
                    current["your_persona"].append(text)
                continue

            if rest.startswith("partner's persona:"):
                text = rest[len("partner's persona:"):].strip()
                if text:
                    current["partner_persona"].append(text)
                continue

            fields = rest.split("\t")

            if len(fields) < 2:
                current["turns"].append(
                    {
                        "turn_no": turn_no,
                        "utterance_1": fields[0].strip() if fields else "",
                        "utterance_2": "",
                        "extra_fields": [],
                        "raw_line_no": raw_line_no,
                        "parse_warning": "fewer_than_2_tab_fields",
                    }
                )
                continue

            current["turns"].append(
                {
                    "turn_no": turn_no,
                    "utterance_1": fields[0].strip(),
                    "utterance_2": fields[1].strip(),
                    "extra_fields": fields[2:],
                    "raw_line_no": raw_line_no,
                }
            )

    flush()
    return dialogues


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--personachat-dir",
        default="/data/mtech/Varun/Project1/backup/Persona-Chat/personachat",
    )

    parser.add_argument(
        "--out-dir",
        default=(
            "/data/mtech/Varun/Project3/"
            "adv_v2_persona_subspace_distilbert_k200/"
            "TCSS_REFORM/TCSS_01_PROFILE_AUDIT"
        ),
    )

    args = parser.parse_args()

    src = Path(args.personachat_dir)
    out = Path(args.out_dir)

    out.mkdir(parents=True, exist_ok=True)

    input_files = {
        "train": src / "train_both_original.txt",
        "valid": src / "valid_both_original.txt",
    }

    missing = [str(x) for x in input_files.values() if not x.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required PersonaChat raw files:\n"
            + "\n".join(missing)
        )

    all_dialogues = []
    by_split = {}

    for split_name, path in input_files.items():
        print(f"Parsing: {path}")

        records = parse_personachat_file(path, split_name)

        by_split[split_name] = records
        all_dialogues.extend(records)

        print(
            f"  {split_name}: "
            f"{len(records)} dialogues"
        )

    # --------------------------------------------------
    # Profile inventory
    # --------------------------------------------------

    profiles = {}
    persona_sentence_rows = []
    dialogue_summary_rows = []

    for dialog in all_dialogues:

        for role in ("your_persona", "partner_persona"):

            sentences = dialog[role]

            if not sentences:
                continue

            psha = profile_sha(sentences)

            if psha not in profiles:
                profiles[psha] = {
                    "profile_sha256": psha,
                    "num_sentences": len(sentences),
                    "profile_text": " ||| ".join(sentences),
                    "occurrences": 0,
                    "roles": Counter(),
                    "splits": Counter(),
                }

            profiles[psha]["occurrences"] += 1
            profiles[psha]["roles"][role] += 1
            profiles[psha]["splits"][dialog["source_split"]] += 1

            for sentence_idx, sentence in enumerate(sentences):

                persona_sentence_rows.append(
                    {
                        "dialogue_id": dialog["dialogue_id"],
                        "source_split": dialog["source_split"],
                        "profile_role": role,
                        "profile_sha256": psha,
                        "sentence_index": sentence_idx,
                        "persona_sentence": sentence,
                    }
                )

        dialogue_summary_rows.append(
            {
                "dialogue_id": dialog["dialogue_id"],
                "source_split": dialog["source_split"],

                "your_profile_sha256": (
                    profile_sha(dialog["your_persona"])
                    if dialog["your_persona"]
                    else ""
                ),

                "partner_profile_sha256": (
                    profile_sha(dialog["partner_persona"])
                    if dialog["partner_persona"]
                    else ""
                ),

                "num_your_persona_sentences":
                    len(dialog["your_persona"]),

                "num_partner_persona_sentences":
                    len(dialog["partner_persona"]),

                "num_turns":
                    len(dialog["turns"]),
            }
        )

    # --------------------------------------------------
    # Save full dialogue-profile map
    # --------------------------------------------------

    map_path = out / "dialogue_profile_map.jsonl"

    with open(map_path, "w", encoding="utf-8") as f:
        for dialog in all_dialogues:
            f.write(
                json.dumps(
                    dialog,
                    ensure_ascii=False
                )
                + "\n"
            )

    # --------------------------------------------------
    # Save unique profiles
    # --------------------------------------------------

    profiles_path = out / "persona_profiles.tsv"

    with open(
        profiles_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fieldnames = [
            "profile_sha256",
            "num_sentences",
            "occurrences",
            "roles_json",
            "splits_json",
            "profile_text",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t"
        )

        writer.writeheader()

        for psha in sorted(profiles):

            row = profiles[psha]

            writer.writerow(
                {
                    "profile_sha256":
                        row["profile_sha256"],

                    "num_sentences":
                        row["num_sentences"],

                    "occurrences":
                        row["occurrences"],

                    "roles_json":
                        json.dumps(
                            dict(row["roles"]),
                            sort_keys=True
                        ),

                    "splits_json":
                        json.dumps(
                            dict(row["splits"]),
                            sort_keys=True
                        ),

                    "profile_text":
                        row["profile_text"],
                }
            )

    # --------------------------------------------------
    # Save persona sentences
    # --------------------------------------------------

    sentences_path = out / "persona_sentences.tsv"

    with open(
        sentences_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fieldnames = [
            "dialogue_id",
            "source_split",
            "profile_role",
            "profile_sha256",
            "sentence_index",
            "persona_sentence",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(persona_sentence_rows)

    # --------------------------------------------------
    # Save dialogue summary
    # --------------------------------------------------

    summary_path = out / "dialogue_summary.tsv"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        fieldnames = [
            "dialogue_id",
            "source_split",
            "your_profile_sha256",
            "partner_profile_sha256",
            "num_your_persona_sentences",
            "num_partner_persona_sentences",
            "num_turns",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t"
        )

        writer.writeheader()
        writer.writerows(dialogue_summary_rows)

    # --------------------------------------------------
    # Audit statistics
    # --------------------------------------------------

    your_counts = Counter(
        len(d["your_persona"])
        for d in all_dialogues
    )

    partner_counts = Counter(
        len(d["partner_persona"])
        for d in all_dialogues
    )

    turn_counts = Counter(
        len(d["turns"])
        for d in all_dialogues
    )

    profile_split_sets = {}

    for dialog in all_dialogues:

        for role in (
            "your_persona",
            "partner_persona",
        ):

            sentences = dialog[role]

            if not sentences:
                continue

            psha = profile_sha(sentences)

            profile_split_sets.setdefault(
                psha,
                set()
            ).add(
                dialog["source_split"]
            )

    cross_split_profiles = sorted(
        psha
        for psha, split_set
        in profile_split_sets.items()
        if len(split_set) > 1
    )

    audit = {
        "generated_at":
            datetime.now()
            .astimezone()
            .isoformat(),

        "personachat_dir":
            str(src.resolve()),

        "source_hashes": {
            split:
                sha256_file(path)

            for split, path
            in input_files.items()
        },

        "dialogues_total":
            len(all_dialogues),

        "dialogues_by_split": {
            split:
                len(records)

            for split, records
            in by_split.items()
        },

        "turns_total":
            sum(
                len(x["turns"])
                for x in all_dialogues
            ),

        "unique_profiles_total":
            len(profiles),

        "persona_sentence_occurrences_total":
            len(persona_sentence_rows),

        "your_persona_sentence_count_distribution":
            dict(sorted(your_counts.items())),

        "partner_persona_sentence_count_distribution":
            dict(sorted(partner_counts.items())),

        "turn_count_distribution":
            dict(sorted(turn_counts.items())),

        "dialogues_missing_your_persona":
            sum(
                not x["your_persona"]
                for x in all_dialogues
            ),

        "dialogues_missing_partner_persona":
            sum(
                not x["partner_persona"]
                for x in all_dialogues
            ),

        "cross_source_split_duplicate_profiles":
            len(cross_split_profiles),

        "cross_source_split_duplicate_profile_hashes":
            cross_split_profiles,

        "notes": [
            (
                "No semantic persona attributes "
                "are inferred in TCSS-01."
            ),
            (
                "No assumption is made yet about "
                "which utterance column maps to "
                "which persona block."
            ),
            (
                "TCSS-02 will define the final "
                "protected-variable formulation."
            ),
        ],
    }

    # --------------------------------------------------
    # Save JSON audit
    # --------------------------------------------------

    audit_json = out / "audit.json"

    audit_json.write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # Save human-readable audit
    # --------------------------------------------------

    audit_txt = out / "audit.txt"

    lines = [
        "TCSS-01 PERSONACHAT ACTUAL-PROFILE AUDIT",
        "=" * 80,

        f"personachat_dir="
        f"{audit['personachat_dir']}",

        f"dialogues_total="
        f"{audit['dialogues_total']}",

        f"dialogues_by_split="
        f"{audit['dialogues_by_split']}",

        f"turns_total="
        f"{audit['turns_total']}",

        f"unique_profiles_total="
        f"{audit['unique_profiles_total']}",

        f"persona_sentence_occurrences_total="
        f"{audit['persona_sentence_occurrences_total']}",

        f"dialogues_missing_your_persona="
        f"{audit['dialogues_missing_your_persona']}",

        f"dialogues_missing_partner_persona="
        f"{audit['dialogues_missing_partner_persona']}",

        f"cross_source_split_duplicate_profiles="
        f"{audit['cross_source_split_duplicate_profiles']}",

        (
            "your_persona_sentence_count_distribution="
            f"{audit['your_persona_sentence_count_distribution']}"
        ),

        (
            "partner_persona_sentence_count_distribution="
            f"{audit['partner_persona_sentence_count_distribution']}"
        ),

        "",
        "SOURCE HASHES",
        json.dumps(
            audit["source_hashes"],
            indent=2,
            sort_keys=True
        ),

        "",
        "DECISION",
        (
            "TCSS-01 only audits the raw profile structure. "
            "The final protected target is not chosen here."
        ),
    ]

    audit_txt.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    # --------------------------------------------------
    # Source hashes
    # --------------------------------------------------

    source_hashes_path = out / "source_hashes.txt"

    with open(
        source_hashes_path,
        "w",
        encoding="utf-8"
    ) as f:

        for split, path in input_files.items():

            f.write(
                f"{sha256_file(path)}  "
                f"{path}\n"
            )

    # --------------------------------------------------
    # Task decision
    # --------------------------------------------------

    pass_conditions = (
        len(all_dialogues) > 0
        and audit["dialogues_missing_your_persona"] == 0
        and audit["dialogues_missing_partner_persona"] == 0
    )

    decision_path = out / "decision.txt"

    decision_path.write_text(
        "TCSS-01 DECISION V001\n"
        + "=" * 80
        + "\n"
        + (
            "FINAL=PASS\n"
            if pass_conditions
            else "FINAL=REVIEW_REQUIRED\n"
        )
        + (
            "TCSS-02 may begin only after "
            "audit.txt and dialogue_profile_map.jsonl "
            "are reviewed.\n"
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # Output manifest
    # --------------------------------------------------

    output_files = [
        map_path,
        profiles_path,
        sentences_path,
        summary_path,
        audit_json,
        audit_txt,
        source_hashes_path,
        decision_path,
    ]

    manifest = {
        "task":
            "TCSS-01",

        "version":
            "V001",

        "files": {
            path.name:
                sha256_file(path)

            for path in output_files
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

    print()
    print(audit_txt.read_text())
    print(decision_path.read_text())

    print(
        f"OUTPUT_DIR={out}"
    )

    print(
        f"MANIFEST={manifest_path}"
    )


if __name__ == "__main__":
    main()
