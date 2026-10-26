#!/usr/bin/env python3

from pathlib import Path
import hashlib
import inspect
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# =====================================================================
# PATHS
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"

QUAL = (
    MASTER
    / "manuscript_reporting"
    / "qualitative_analysis"
)

FIGURES = QUAL / "figures"
TABLES = QUAL / "tables"
SUMMARY = QUAL / "summary"

for p in [FIGURES, TABLES, SUMMARY]:
    p.mkdir(parents=True, exist_ok=True)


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

H_PATH = CACHE / "H_RAW_val.npy"
Z_PATH = CACHE / "ZC_FINAL_ADVV2_val.npy"

IDX_PATH = CACHE / "val_indices.npy"
P_PATH = CACHE / "val_persona_labels.npy"
C_PATH = CACHE / "val_content_labels.npy"


# =====================================================================
# FIXED REPORTING CONFIGURATION
# =====================================================================

RANDOM_SEED = 42

N_VIZ = 5000

TOP_PERSONA_CLASSES = 10
TOP_CONTENT_CLASSES = 10

N_TEXT_QUERIES = 5
N_NEIGHBORS = 5

PCA_DIM = 50
TSNE_PERPLEXITY = 30
TSNE_ITERATIONS = 1500


# =====================================================================
# HELPERS
# =====================================================================

def sha256(path: Path):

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


def load_json_records(path: Path):
    """
    Supports either:
      1. one JSON list
      2. JSONL
      3. a dict containing a common records key
    """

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

            raise RuntimeError(
                "JSON is a dictionary but no "
                "recognized record-list key exists. "
                f"Keys={list(obj.keys())}"
            )

    except json.JSONDecodeError:

        records = []

        for line_no, line in enumerate(
            text.splitlines(),
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                records.append(
                    json.loads(line)
                )

            except Exception as exc:

                raise RuntimeError(
                    f"Could not parse JSONL "
                    f"line {line_no}"
                ) from exc

        return records

    raise RuntimeError(
        "Unsupported JSON structure."
    )


def normalize_rows(X):

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    norm = np.linalg.norm(
        X,
        axis=1,
        keepdims=True,
    )

    norm = np.maximum(
        norm,
        1e-12,
    )

    return X / norm


def top_classes(labels, n):

    values, counts = np.unique(
        labels,
        return_counts=True,
    )

    order = np.argsort(
        -counts
    )

    return values[
        order[:n]
    ]


def run_tsne(
    X,
    representation_name,
):
    """
    PCA -> t-SNE.

    t-SNE is used only as a descriptive visualization.
    """

    print()
    print(
        f"[t-SNE] {representation_name}"
    )

    n_components = min(
        PCA_DIM,
        X.shape[1],
        X.shape[0] - 1,
    )

    print(
        f"  PCA: {X.shape[1]} -> "
        f"{n_components}"
    )

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
    )

    X_pca = pca.fit_transform(
        X
    )

    print(
        "  PCA explained variance:",
        f"{pca.explained_variance_ratio_.sum():.4f}",
    )

    kwargs = dict(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        init="pca",
        learning_rate="auto",
        random_state=RANDOM_SEED,
        verbose=1,
    )

    signature = inspect.signature(
        TSNE
    )

    if "max_iter" in signature.parameters:

        kwargs["max_iter"] = (
            TSNE_ITERATIONS
        )

    else:

        kwargs["n_iter"] = (
            TSNE_ITERATIONS
        )

    tsne = TSNE(
        **kwargs
    )

    coords = tsne.fit_transform(
        X_pca
    )

    return coords


def plot_labels(
    ax,
    coords,
    labels,
    selected_classes,
    title,
):

    # Background population
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=5,
        alpha=0.10,
        c="lightgray",
        linewidths=0,
    )

    cmap = plt.get_cmap(
        "tab10"
    )

    for j, cls in enumerate(
        selected_classes
    ):

        mask = labels == cls

        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=11,
            alpha=0.72,
            color=cmap(
                j % 10
            ),
            linewidths=0,
            label=str(
                int(cls)
            ),
        )

    ax.set_title(
        title,
        fontsize=12,
    )

    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")


def cosine_neighbors(
    X,
    query_pos,
    k,
):

    Xn = normalize_rows(
        X
    )

    q = Xn[
        query_pos
    ]

    similarity = (
        Xn
        @ q
    )

    similarity[
        query_pos
    ] = -np.inf

    order = np.argsort(
        -similarity
    )[:k]

    return (
        order,
        similarity[order],
    )


# =====================================================================
# LOAD FROZEN CACHE
# =====================================================================

required = [
    VAL_JSON,
    H_PATH,
    Z_PATH,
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
    "Q4 — FROZEN QUALITATIVE "
    "REPRESENTATION ANALYSIS"
)
print("=" * 110)

print()
print("Loading validation text...")

records = load_json_records(
    VAL_JSON
)

print(
    "Full val.json records:",
    len(records)
)


H = np.load(
    H_PATH,
    mmap_mode="r",
)

Z = np.load(
    Z_PATH,
    mmap_mode="r",
)

val_indices = np.load(
    IDX_PATH
)

persona = np.load(
    P_PATH
)

content = np.load(
    C_PATH
)


print()
print("Frozen E1 seed42 cache:")
print(
    "  H_RAW                ",
    H.shape
)
print(
    "  ZC_FINAL_ADVV2       ",
    Z.shape
)
print(
    "  val_indices          ",
    val_indices.shape
)
print(
    "  persona labels       ",
    persona.shape
)
print(
    "  content labels       ",
    content.shape
)


# =====================================================================
# HARD ALIGNMENT AUDIT
# =====================================================================

n = len(
    val_indices
)

assert H.shape[0] == n
assert Z.shape[0] == n
assert persona.shape[0] == n
assert content.shape[0] == n

if (
    val_indices.min() < 0
    or val_indices.max() >= len(records)
):

    raise RuntimeError(
        "val_indices are not valid row "
        "positions into val.json. "
        f"min={val_indices.min()}, "
        f"max={val_indices.max()}, "
        f"len(val.json)={len(records)}"
    )


sample_record = records[
    int(val_indices[0])
]

print()
print(
    "Example val.json keys:",
    sorted(
        sample_record.keys()
    )
)


if "text" not in sample_record:

    raise RuntimeError(
        "'text' field is absent from val.json."
    )


texts = np.array(
    [
        str(
            records[int(i)][
                "text"
            ]
        )
        for i in val_indices
    ],
    dtype=object,
)


if "label" not in sample_record:

    raise RuntimeError(
        "'label' field is absent; cannot "
        "verify val_indices/persona-label "
        "alignment safely."
    )


try:

    json_persona = np.array(
        [
            int(
                records[int(i)][
                    "label"
                ]
            )
            for i in val_indices
        ],
        dtype=np.int64,
    )

except Exception as exc:

    raise RuntimeError(
        "Could not convert val.json label "
        "field to integer persona labels."
    ) from exc


alignment_matches = (
    json_persona
    ==
    persona
)

alignment_accuracy = float(
    alignment_matches.mean()
)


print()
print(
    "val.json ↔ E1 persona-label "
    "alignment:",
    f"{alignment_accuracy * 100:.4f}%",
)


if alignment_accuracy != 1.0:

    mismatch = np.where(
        ~alignment_matches
    )[0][:20]

    print(
        "First mismatching cache positions:",
        mismatch.tolist(),
    )

    raise RuntimeError(
        "ABORT: text/cache alignment is not "
        "100%. No visualization generated."
    )


nonempty_text = np.array(
    [
        bool(
            str(t).strip()
        )
        for t in texts
    ]
)

if not nonempty_text.all():

    raise RuntimeError(
        "Some aligned validation texts "
        "are empty."
    )


print(
    "ALIGNMENT AUDIT: PASS"
)


# =====================================================================
# FIXED VISUALIZATION SUBSET
# =====================================================================

if N_VIZ > n:

    raise RuntimeError(
        f"N_VIZ={N_VIZ} > cache n={n}"
    )


rng = np.random.default_rng(
    RANDOM_SEED
)

viz_pos = np.sort(
    rng.choice(
        n,
        size=N_VIZ,
        replace=False,
    )
)


H_viz = np.asarray(
    H[viz_pos],
    dtype=np.float32,
)

Z_viz = np.asarray(
    Z[viz_pos],
    dtype=np.float32,
)

P_viz = persona[
    viz_pos
]

C_viz = content[
    viz_pos
]

T_viz = texts[
    viz_pos
]

DATASET_IDX_viz = val_indices[
    viz_pos
]


viz_table = pd.DataFrame(
    {
        "cache_position":
            viz_pos,
        "dataset_val_index":
            DATASET_IDX_viz,
        "persona_label":
            P_viz,
        "content_label":
            C_viz,
        "text":
            T_viz,
    }
)

viz_table.to_csv(
    TABLES
    / "Q4_FIXED_VISUALIZATION_SUBSET_V001.csv",
    index=False,
)


print()
print(
    "Fixed visualization subset:",
    N_VIZ
)


# =====================================================================
# t-SNE
# =====================================================================

raw_xy = run_tsne(
    H_viz,
    "Raw h",
)

final_xy = run_tsne(
    Z_viz,
    "Final Adv-v2 z_c",
)


np.save(
    TABLES
    / "Q4_RAW_TSNE_COORDINATES_V001.npy",
    raw_xy,
)

np.save(
    TABLES
    / "Q4_FINAL_TSNE_COORDINATES_V001.npy",
    final_xy,
)


top_persona = top_classes(
    P_viz,
    TOP_PERSONA_CLASSES,
)

top_content = top_classes(
    C_viz,
    TOP_CONTENT_CLASSES,
)


print()
print(
    "Top persona classes:",
    top_persona.tolist(),
)

print(
    "Top content classes:",
    top_content.tolist(),
)


# =====================================================================
# FOUR-PANEL FIGURE
# =====================================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 11),
)


plot_labels(
    axes[0, 0],
    raw_xy,
    P_viz,
    top_persona,
    "(a) Raw h — Persona",
)

plot_labels(
    axes[0, 1],
    final_xy,
    P_viz,
    top_persona,
    "(b) Adv-v2 z_c — Persona",
)

plot_labels(
    axes[1, 0],
    raw_xy,
    C_viz,
    top_content,
    "(c) Raw h — Content",
)

plot_labels(
    axes[1, 1],
    final_xy,
    C_viz,
    top_content,
    "(d) Adv-v2 z_c — Content",
)


axes[0, 0].legend(
    title="Persona",
    fontsize=7,
    title_fontsize=8,
    loc="best",
)

axes[0, 1].legend(
    title="Persona",
    fontsize=7,
    title_fontsize=8,
    loc="best",
)

axes[1, 0].legend(
    title="Content",
    fontsize=7,
    title_fontsize=8,
    loc="best",
)

axes[1, 1].legend(
    title="Content",
    fontsize=7,
    title_fontsize=8,
    loc="best",
)


fig.suptitle(
    "Qualitative Representation Analysis "
    "(Frozen Validation Subset)",
    fontsize=15,
)

fig.tight_layout(
    rect=[0, 0, 1, 0.97]
)


figure_png = (
    FIGURES
    / "Q4_TSNE_PERSONA_CONTENT_V001.png"
)

figure_pdf = (
    FIGURES
    / "Q4_TSNE_PERSONA_CONTENT_V001.pdf"
)

fig.savefig(
    figure_png,
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    figure_pdf,
    bbox_inches="tight",
)

plt.close(fig)


# =====================================================================
# DETERMINISTIC ACTUAL-TEXT QUERIES
# =====================================================================

# Use the five most frequent content classes
# and select one deterministic query from each.
query_content_classes = top_classes(
    C_viz,
    N_TEXT_QUERIES,
)


query_rng = np.random.default_rng(
    RANDOM_SEED
)

query_rows = []


for content_cls in query_content_classes:

    candidates = np.where(
        C_viz == content_cls
    )[0]

    # Avoid extremely short text if possible.
    long_candidates = np.array(
        [
            p
            for p in candidates
            if len(
                str(
                    T_viz[p]
                ).split()
            ) >= 5
        ],
        dtype=int,
    )

    if len(long_candidates) > 0:
        candidates = long_candidates

    candidates = candidates.copy()

    query_rng.shuffle(
        candidates
    )

    qpos = int(
        candidates[0]
    )

    query_rows.append(
        qpos
    )


# =====================================================================
# NEAREST NEIGHBOR TABLES
# =====================================================================

all_rows = []
query_summary = []


for query_id, qpos in enumerate(
    query_rows,
    start=1,
):

    q_persona = int(
        P_viz[qpos]
    )

    q_content = int(
        C_viz[qpos]
    )

    q_text = str(
        T_viz[qpos]
    )

    q_dataset_idx = int(
        DATASET_IDX_viz[qpos]
    )


    raw_neighbors, raw_sim = (
        cosine_neighbors(
            H_viz,
            qpos,
            N_NEIGHBORS,
        )
    )

    final_neighbors, final_sim = (
        cosine_neighbors(
            Z_viz,
            qpos,
            N_NEIGHBORS,
        )
    )


    for representation, neigh, sims in [
        (
            "RAW_H",
            raw_neighbors,
            raw_sim,
        ),
        (
            "FINAL_ADVV2_ZC",
            final_neighbors,
            final_sim,
        ),
    ]:

        same_p = []
        same_c = []

        for rank, (
            npos,
            sim,
        ) in enumerate(
            zip(
                neigh,
                sims,
            ),
            start=1,
        ):

            n_persona = int(
                P_viz[npos]
            )

            n_content = int(
                C_viz[npos]
            )

            p_match = int(
                n_persona
                ==
                q_persona
            )

            c_match = int(
                n_content
                ==
                q_content
            )

            same_p.append(
                p_match
            )

            same_c.append(
                c_match
            )

            all_rows.append(
                {
                    "query_id":
                        query_id,

                    "representation":
                        representation,

                    "rank":
                        rank,

                    "query_dataset_val_index":
                        q_dataset_idx,

                    "query_persona":
                        q_persona,

                    "query_content":
                        q_content,

                    "query_text":
                        q_text,

                    "neighbor_dataset_val_index":
                        int(
                            DATASET_IDX_viz[
                                npos
                            ]
                        ),

                    "neighbor_persona":
                        n_persona,

                    "neighbor_content":
                        n_content,

                    "same_persona":
                        p_match,

                    "same_content":
                        c_match,

                    "cosine_similarity":
                        float(sim),

                    "neighbor_text":
                        str(
                            T_viz[npos]
                        ),
                }
            )


        query_summary.append(
            {
                "query_id":
                    query_id,

                "representation":
                    representation,

                "query_dataset_val_index":
                    q_dataset_idx,

                "query_persona":
                    q_persona,

                "query_content":
                    q_content,

                "same_persona_at_5":
                    float(
                        np.mean(
                            same_p
                        )
                    ),

                "same_content_at_5":
                    float(
                        np.mean(
                            same_c
                        )
                    ),

                "query_text":
                    q_text,
            }
        )


neighbor_df = pd.DataFrame(
    all_rows
)

neighbor_summary_df = pd.DataFrame(
    query_summary
)


neighbor_df.to_csv(
    TABLES
    / "Q4_ACTUAL_TEXT_NEAREST_NEIGHBORS_V001.csv",
    index=False,
)

neighbor_summary_df.to_csv(
    TABLES
    / "Q4_NEIGHBOR_QUERY_SUMMARY_V001.csv",
    index=False,
)


# =====================================================================
# HUMAN-READABLE TEXT REPORT
# =====================================================================

report_path = (
    SUMMARY
    / "Q4_ACTUAL_TEXT_NEAREST_NEIGHBORS_V001.txt"
)


with report_path.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "=" * 110
        + "\n"
    )

    f.write(
        "Q4 ACTUAL-TEXT QUALITATIVE "
        "NEAREST-NEIGHBOR ANALYSIS\n"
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
        "No model retraining. "
        "No hyperparameter tuning. "
        "No test examples.\n\n"
    )


    for query_id, qpos in enumerate(
        query_rows,
        start=1,
    ):

        q_rows = neighbor_df[
            neighbor_df[
                "query_id"
            ]
            ==
            query_id
        ]

        f.write(
            "\n"
            + "=" * 110
            + "\n"
        )

        f.write(
            f"QUERY {query_id}\n"
        )

        f.write(
            "=" * 110
            + "\n"
        )

        f.write(
            f"Dataset val index : "
            f"{int(DATASET_IDX_viz[qpos])}\n"
        )

        f.write(
            f"Persona label     : "
            f"{int(P_viz[qpos])}\n"
        )

        f.write(
            f"Content label     : "
            f"{int(C_viz[qpos])}\n"
        )

        f.write(
            f"Text              : "
            f"{T_viz[qpos]}\n"
        )


        for representation in [
            "RAW_H",
            "FINAL_ADVV2_ZC",
        ]:

            f.write(
                "\n"
                + "-" * 90
                + "\n"
            )

            f.write(
                representation
                + "\n"
            )

            f.write(
                "-" * 90
                + "\n"
            )

            rows = q_rows[
                q_rows[
                    "representation"
                ]
                ==
                representation
            ].sort_values(
                "rank"
            )

            for _, row in rows.iterrows():

                f.write(
                    f"[{int(row['rank'])}] "
                    f"P={int(row['neighbor_persona'])} "
                    f"C={int(row['neighbor_content'])} "
                    f"sameP={int(row['same_persona'])} "
                    f"sameC={int(row['same_content'])} "
                    f"sim={row['cosine_similarity']:.4f}\n"
                )

                f.write(
                    f"    {row['neighbor_text']}\n"
                )


# =====================================================================
# PROVENANCE SUMMARY
# =====================================================================

provenance = {
    "analysis":
        "Q4_frozen_qualitative_analysis",

    "version":
        "V001",

    "status":
        "REPORTING_ONLY",

    "model_seed":
        42,

    "data_split":
        "validation",

    "legacy_test_used":
        False,

    "model_retrained":
        False,

    "hyperparameter_retuning":
        False,

    "cache_size":
        int(n),

    "visualization_size":
        int(N_VIZ),

    "visualization_sampling_seed":
        RANDOM_SEED,

    "tsne": {
        "pca_dim":
            PCA_DIM,

        "perplexity":
            TSNE_PERPLEXITY,

        "iterations":
            TSNE_ITERATIONS,

        "random_seed":
            RANDOM_SEED,
    },

    "alignment": {
        "val_json_records":
            len(records),

        "cache_rows":
            int(n),

        "persona_alignment_accuracy":
            alignment_accuracy,

        "status":
            "PASS",
    },

    "source_sha256": {
        str(VAL_JSON):
            sha256(
                VAL_JSON
            ),

        str(H_PATH):
            sha256(
                H_PATH
            ),

        str(Z_PATH):
            sha256(
                Z_PATH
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
    },

    "interpretation_constraint":
        (
            "t-SNE and nearest-neighbor examples "
            "are descriptive qualitative analyses. "
            "They are not evidence of statistical "
            "independence or formal privacy."
        ),
}


provenance_path = (
    SUMMARY
    / "Q4_QUALITATIVE_PROVENANCE_V001.json"
)


provenance_path.write_text(
    json.dumps(
        provenance,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


# =====================================================================
# FINAL OUTPUT
# =====================================================================

print()
print("=" * 110)
print("Q4 QUALITATIVE ANALYSIS COMPLETE")
print("=" * 110)

print(
    "Alignment:",
    f"{alignment_accuracy * 100:.4f}%"
)

print()
print("FIGURES")
print(
    " ",
    figure_png
)
print(
    " ",
    figure_pdf
)

print()
print("TABLES")
print(
    " ",
    TABLES
    / "Q4_FIXED_VISUALIZATION_SUBSET_V001.csv"
)
print(
    " ",
    TABLES
    / "Q4_ACTUAL_TEXT_NEAREST_NEIGHBORS_V001.csv"
)
print(
    " ",
    TABLES
    / "Q4_NEIGHBOR_QUERY_SUMMARY_V001.csv"
)

print()
print("TEXT REPORT")
print(
    " ",
    report_path
)

print()
print("PROVENANCE")
print(
    " ",
    provenance_path
)

print()
print("MODEL RETRAINING      : FALSE")
print("TEST DATA USED         : FALSE")
print("HYPERPARAMETER TUNING : FALSE")

print("=" * 110)
