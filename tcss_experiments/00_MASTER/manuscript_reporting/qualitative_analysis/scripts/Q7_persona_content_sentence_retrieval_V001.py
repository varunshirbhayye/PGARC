#!/usr/bin/env python3

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd


# =====================================================================
# PATHS
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

QUAL = (
    TAI
    / "00_MASTER"
    / "manuscript_reporting"
    / "qualitative_analysis"
)

CACHE = (
    TAI
    / "E1_external_leakage"
    / "cache"
    / "seed42"
)

DATA = Path(
    "/data/mtech/Varun/Project2/"
    "phase1_main_grid/"
    "distilbert_K200_seed42_F4/"
    "processed_data"
)

VAL_JSON = DATA / "val.json"

ZP_PATH = (
    CACHE
    / "ZP_STAGE1_val.npy"
)

ZC_PATH = (
    CACHE
    / "ZC_FINAL_ADVV2_val.npy"
)

IDX_PATH = (
    CACHE
    / "val_indices.npy"
)

P_PATH = (
    CACHE
    / "val_persona_labels.npy"
)

C_PATH = (
    CACHE
    / "val_content_labels.npy"
)

TABLES = QUAL / "tables"
SUMMARY = QUAL / "summary"

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


# =====================================================================
# CONFIGURATION
# =====================================================================

RANDOM_SEED = 42

# Number of examples to print.
N_EXAMPLES = 15

# Minimum input length for readability.
MIN_WORDS = 5

# Avoid excessively long sentences.
MAX_WORDS = 30


# =====================================================================
# HELPERS
# =====================================================================

def normalize_rows(X):

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    norms = np.linalg.norm(
        X,
        axis=1,
        keepdims=True,
    )

    norms = np.maximum(
        norms,
        1e-12,
    )

    return X / norms


def load_json_records(path):

    text = path.read_text(
        encoding="utf-8"
    ).strip()

    try:

        obj = json.loads(text)

        if isinstance(obj, list):
            return obj

        if isinstance(obj, dict):

            for key in [
                "data",
                "records",
                "examples",
                "items",
            ]:

                if (
                    key in obj
                    and isinstance(
                        obj[key],
                        list
                    )
                ):
                    return obj[key]

    except json.JSONDecodeError:

        records = []

        for line in text.splitlines():

            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

        return records

    raise RuntimeError(
        "Unsupported val.json structure."
    )


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def best_constrained_neighbor(
    X_norm,
    query_pos,
    candidate_positions,
):

    if len(candidate_positions) == 0:
        return None, None

    query = X_norm[
        query_pos
    ]

    candidate_matrix = (
        X_norm[
            candidate_positions
        ]
    )

    sims = (
        candidate_matrix
        @ query
    )

    best_local = int(
        np.argmax(
            sims
        )
    )

    best_position = int(
        candidate_positions[
            best_local
        ]
    )

    best_similarity = float(
        sims[
            best_local
        ]
    )

    return (
        best_position,
        best_similarity,
    )


# =====================================================================
# SOURCE CHECK
# =====================================================================

required = [
    VAL_JSON,
    ZP_PATH,
    ZC_PATH,
    IDX_PATH,
    P_PATH,
    C_PATH,
]

for path in required:

    if not path.exists():

        raise FileNotFoundError(
            path
        )


print("=" * 110)
print(
    "Q7 — PERSONA-SIDE VS CONTENT-SIDE "
    "SENTENCE RETRIEVAL"
)
print("=" * 110)

print()
print("REPORTING ONLY")
print("Model retraining      : FALSE")
print("Legacy test used      : FALSE")
print("Hyperparameter tuning : FALSE")


# =====================================================================
# LOAD REPRESENTATIONS
# =====================================================================

ZP = np.load(
    ZP_PATH,
    mmap_mode="r",
)

ZC = np.load(
    ZC_PATH,
    mmap_mode="r",
)

indices = np.load(
    IDX_PATH
)

persona = np.load(
    P_PATH
)

content = np.load(
    C_PATH
)

records = load_json_records(
    VAL_JSON
)


print()
print("Shapes:")
print(
    "  ZP_STAGE1           :",
    ZP.shape
)
print(
    "  ZC_FINAL_ADVV2      :",
    ZC.shape
)
print(
    "  val_indices         :",
    indices.shape
)
print(
    "  persona labels      :",
    persona.shape
)
print(
    "  content labels      :",
    content.shape
)


n = len(
    indices
)

assert ZP.shape[0] == n
assert ZC.shape[0] == n
assert persona.shape[0] == n
assert content.shape[0] == n


# =====================================================================
# TEXT ALIGNMENT
# =====================================================================

if (
    indices.min() < 0
    or indices.max() >= len(records)
):

    raise RuntimeError(
        "val_indices are not valid indices "
        "into val.json."
    )


texts = np.array(
    [
        str(
            records[
                int(i)
            ]["text"]
        )
        for i in indices
    ],
    dtype=object,
)


json_persona = np.array(
    [
        int(
            records[
                int(i)
            ]["label"]
        )
        for i in indices
    ],
    dtype=np.int64,
)


alignment = float(
    np.mean(
        json_persona
        ==
        persona
    )
)


print()
print(
    "Text/persona alignment:",
    f"{alignment * 100:.4f}%",
)


if alignment != 1.0:

    raise RuntimeError(
        "ABORT: cache/text alignment "
        "is not 100%."
    )


# =====================================================================
# NORMALIZE FOR COSINE RETRIEVAL
# =====================================================================

print()
print(
    "Normalizing ZP and ZC for "
    "cosine retrieval..."
)

ZP_norm = normalize_rows(
    ZP
)

ZC_norm = normalize_rows(
    ZC
)


# =====================================================================
# IDENTIFY VALID QUERY EXAMPLES
# =====================================================================

valid_queries = []


for q in range(
    n
):

    words = str(
        texts[q]
    ).split()

    if len(words) < MIN_WORDS:
        continue

    if len(words) > MAX_WORDS:
        continue


    # ---------------------------------------------------------------
    # Persona-side candidate:
    # SAME PERSONA
    # DIFFERENT CONTENT
    # ---------------------------------------------------------------

    persona_candidates = np.where(
        (persona == persona[q])
        &
        (content != content[q])
    )[0]


    persona_candidates = (
        persona_candidates[
            persona_candidates
            != q
        ]
    )


    # ---------------------------------------------------------------
    # Content-side candidate:
    # SAME CONTENT
    # DIFFERENT PERSONA
    # ---------------------------------------------------------------

    content_candidates = np.where(
        (content == content[q])
        &
        (persona != persona[q])
    )[0]


    content_candidates = (
        content_candidates[
            content_candidates
            != q
        ]
    )


    if (
        len(persona_candidates) == 0
        or
        len(content_candidates) == 0
    ):
        continue


    valid_queries.append(
        q
    )


print(
    "Queries satisfying both retrieval "
    "constraints:",
    len(valid_queries),
)


if len(valid_queries) < N_EXAMPLES:

    raise RuntimeError(
        "Not enough valid examples."
    )


# =====================================================================
# DETERMINISTIC QUERY SELECTION
# =====================================================================

rng = np.random.default_rng(
    RANDOM_SEED
)

valid_queries = np.array(
    valid_queries,
    dtype=np.int64,
)

rng.shuffle(
    valid_queries
)

selected_queries = (
    valid_queries[
        :N_EXAMPLES
    ]
)


# =====================================================================
# RETRIEVAL
# =====================================================================

rows = []


for example_id, q in enumerate(
    selected_queries,
    start=1,
):

    q = int(q)

    q_persona = int(
        persona[q]
    )

    q_content = int(
        content[q]
    )


    # ---------------------------------------------------------------
    # Persona-side retrieval
    # Same persona, different content
    # Similarity measured in ZP
    # ---------------------------------------------------------------

    persona_candidates = np.where(
        (persona == q_persona)
        &
        (content != q_content)
    )[0]


    persona_candidates = (
        persona_candidates[
            persona_candidates
            != q
        ]
    )


    p_neighbor, p_sim = (
        best_constrained_neighbor(
            ZP_norm,
            q,
            persona_candidates,
        )
    )


    # ---------------------------------------------------------------
    # Content-side retrieval
    # Same content, different persona
    # Similarity measured in final ZC
    # ---------------------------------------------------------------

    content_candidates = np.where(
        (content == q_content)
        &
        (persona != q_persona)
    )[0]


    content_candidates = (
        content_candidates[
            content_candidates
            != q
        ]
    )


    c_neighbor, c_sim = (
        best_constrained_neighbor(
            ZC_norm,
            q,
            content_candidates,
        )
    )


    if (
        p_neighbor is None
        or
        c_neighbor is None
    ):
        continue


    rows.append(
        {
            "example_id":
                example_id,

            "input_dataset_val_index":
                int(
                    indices[q]
                ),

            "input_persona":
                q_persona,

            "input_content":
                q_content,

            "input_text":
                str(
                    texts[q]
                ),

            # Persona retrieval
            "persona_text_dataset_val_index":
                int(
                    indices[
                        p_neighbor
                    ]
                ),

            "persona_text_persona":
                int(
                    persona[
                        p_neighbor
                    ]
                ),

            "persona_text_content":
                int(
                    content[
                        p_neighbor
                    ]
                ),

            "persona_zp_cosine":
                p_sim,

            "persona_side_text":
                str(
                    texts[
                        p_neighbor
                    ]
                ),

            # Content retrieval
            "content_text_dataset_val_index":
                int(
                    indices[
                        c_neighbor
                    ]
                ),

            "content_text_persona":
                int(
                    persona[
                        c_neighbor
                    ]
                ),

            "content_text_content":
                int(
                    content[
                        c_neighbor
                    ]
                ),

            "content_zc_cosine":
                c_sim,

            "content_side_text":
                str(
                    texts[
                        c_neighbor
                    ]
                ),
        }
    )


df = pd.DataFrame(
    rows
)


# =====================================================================
# HARD RETRIEVAL-CONSTRAINT AUDIT
# =====================================================================

persona_constraint = (
    (
        df[
            "input_persona"
        ]
        ==
        df[
            "persona_text_persona"
        ]
    )
    &
    (
        df[
            "input_content"
        ]
        !=
        df[
            "persona_text_content"
        ]
    )
)


content_constraint = (
    (
        df[
            "input_content"
        ]
        ==
        df[
            "content_text_content"
        ]
    )
    &
    (
        df[
            "input_persona"
        ]
        !=
        df[
            "content_text_persona"
        ]
    )
)


if not persona_constraint.all():

    raise RuntimeError(
        "Persona retrieval constraint failed."
    )


if not content_constraint.all():

    raise RuntimeError(
        "Content retrieval constraint failed."
    )


print()
print(
    "PERSONA RETRIEVAL CONSTRAINT: PASS"
)

print(
    "CONTENT RETRIEVAL CONSTRAINT: PASS"
)


# =====================================================================
# SAVE CSV
# =====================================================================

csv_path = (
    TABLES
    / "Q7_PERSONA_CONTENT_SENTENCE_RETRIEVAL_V001.csv"
)

df.to_csv(
    csv_path,
    index=False,
)


# =====================================================================
# HUMAN-READABLE OUTPUT
# =====================================================================

txt_path = (
    SUMMARY
    / "Q7_PERSONA_CONTENT_SENTENCE_RETRIEVAL_V001.txt"
)


with txt_path.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "=" * 110
        + "\n"
    )

    f.write(
        "Q7 — PERSONA-SIDE VS CONTENT-SIDE "
        "SENTENCE RETRIEVAL\n"
    )

    f.write(
        "=" * 110
        + "\n\n"
    )

    f.write(
        "REPORTING ONLY — FROZEN VALIDATION "
        "REPRESENTATIONS\n"
    )

    f.write(
        "Persona-side sentence: nearest in ZP "
        "with SAME persona and DIFFERENT content.\n"
    )

    f.write(
        "Content-side sentence: nearest in final ZC "
        "with SAME content and DIFFERENT persona.\n"
    )

    f.write(
        "These are retrieved dataset sentences, "
        "not generated text.\n\n"
    )


    for _, row in df.iterrows():

        f.write(
            "\n"
            + "=" * 110
            + "\n"
        )

        f.write(
            f"EXAMPLE "
            f"{int(row['example_id'])}\n"
        )

        f.write(
            "=" * 110
            + "\n"
        )


        f.write(
            "\nINPUT SENTENCE\n"
        )

        f.write(
            "--------------\n"
        )

        f.write(
            f"Persona P"
            f"{int(row['input_persona'])} | "
            f"Content C"
            f"{int(row['input_content'])}\n"
        )

        f.write(
            f"{row['input_text']}\n"
        )


        f.write(
            "\nPERSONA-SIDE RETRIEVAL "
            "(ZP_STAGE1)\n"
        )

        f.write(
            "-----------------------------\n"
        )

        f.write(
            f"Persona P"
            f"{int(row['persona_text_persona'])} | "
            f"Content C"
            f"{int(row['persona_text_content'])} | "
            f"cos={row['persona_zp_cosine']:.4f}\n"
        )

        f.write(
            f"{row['persona_side_text']}\n"
        )


        f.write(
            "\nCONTENT-SIDE RETRIEVAL "
            "(FINAL ADV-V2 ZC)\n"
        )

        f.write(
            "------------------------------------\n"
        )

        f.write(
            f"Persona P"
            f"{int(row['content_text_persona'])} | "
            f"Content C"
            f"{int(row['content_text_content'])} | "
            f"cos={row['content_zc_cosine']:.4f}\n"
        )

        f.write(
            f"{row['content_side_text']}\n"
        )


# =====================================================================
# PROVENANCE
# =====================================================================

provenance = {
    "analysis":
        "Q7_persona_content_sentence_retrieval",

    "version":
        "V001",

    "status":
        "REPORTING_ONLY",

    "model_seed":
        42,

    "split":
        "validation",

    "number_of_examples":
        len(df),

    "query_selection":
        (
            "Deterministic random selection "
            "from validation queries satisfying "
            "both retrieval constraints; RNG=42."
        ),

    "persona_retrieval":
        (
            "Nearest cosine neighbor in "
            "ZP_STAGE1 among examples with "
            "same persona pseudo-label and "
            "different content pseudo-label."
        ),

    "content_retrieval":
        (
            "Nearest cosine neighbor in final "
            "Adv-v2 ZC among examples with "
            "same content pseudo-label and "
            "different persona pseudo-label."
        ),

    "model_retrained":
        False,

    "legacy_test_used":
        False,

    "hyperparameter_retuning":
        False,

    "text_alignment_accuracy":
        alignment,

    "persona_constraint_pass":
        bool(
            persona_constraint.all()
        ),

    "content_constraint_pass":
        bool(
            content_constraint.all()
        ),

    "source_sha256": {
        str(ZP_PATH):
            sha256(
                ZP_PATH
            ),

        str(ZC_PATH):
            sha256(
                ZC_PATH
            ),

        str(IDX_PATH):
            sha256(
                IDX_PATH
            ),

        str(P_PATH):
            sha256(
                P_PATH
            ),

        str(C_PATH):
            sha256(
                C_PATH
            ),

        str(VAL_JSON):
            sha256(
                VAL_JSON
            ),
    },

    "interpretation_constraint":
        (
            "Retrieved sentences are qualitative "
            "proxies for neighborhoods in the "
            "persona-enriched and final content "
            "representation spaces. They are not "
            "generated decompositions of the input "
            "sentence."
        ),
}


json_path = (
    SUMMARY
    / "Q7_PERSONA_CONTENT_SENTENCE_RETRIEVAL_PROVENANCE_V001.json"
)

json_path.write_text(
    json.dumps(
        provenance,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


# =====================================================================
# TERMINAL OUTPUT
# =====================================================================

print()
print("=" * 110)
print(
    "Q7 COMPLETE"
)
print("=" * 110)

for _, row in df.iterrows():

    print()
    print(
        f"EXAMPLE "
        f"{int(row['example_id'])}"
    )

    print(
        f"INPUT   [P{int(row['input_persona'])}, "
        f"C{int(row['input_content'])}]"
    )

    print(
        " ",
        row[
            "input_text"
        ]
    )

    print(
        f"PERSONA [P{int(row['persona_text_persona'])}, "
        f"C{int(row['persona_text_content'])}] "
        f"cos={row['persona_zp_cosine']:.4f}"
    )

    print(
        " ",
        row[
            "persona_side_text"
        ]
    )

    print(
        f"CONTENT [P{int(row['content_text_persona'])}, "
        f"C{int(row['content_text_content'])}] "
        f"cos={row['content_zc_cosine']:.4f}"
    )

    print(
        " ",
        row[
            "content_side_text"
        ]
    )


print()
print("Saved:")
print(csv_path)
print(txt_path)
print(json_path)

print()
print("MODEL RETRAINING      : FALSE")
print("LEGACY TEST USED      : FALSE")
print("HYPERPARAMETER TUNING : FALSE")

print("=" * 110)
