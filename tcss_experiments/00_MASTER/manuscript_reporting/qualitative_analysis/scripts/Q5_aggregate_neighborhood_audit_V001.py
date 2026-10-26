#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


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


# ---------------------------------------------------------------------
# Frozen 5k visualization subset created by Q4
# ---------------------------------------------------------------------

subset = pd.read_csv(
    TABLES
    / "Q4_FIXED_VISUALIZATION_SUBSET_V001.csv"
)

positions = subset[
    "cache_position"
].to_numpy(
    dtype=np.int64
)

persona = subset[
    "persona_label"
].to_numpy(
    dtype=np.int64
)

content = subset[
    "content_label"
].to_numpy(
    dtype=np.int64
)

texts = subset[
    "text"
].astype(
    str
).to_numpy()


# ---------------------------------------------------------------------
# Frozen representations
# ---------------------------------------------------------------------

H_all = np.load(
    CACHE / "H_RAW_val.npy",
    mmap_mode="r",
)

Z_all = np.load(
    CACHE / "ZC_FINAL_ADVV2_val.npy",
    mmap_mode="r",
)

H = np.asarray(
    H_all[positions],
    dtype=np.float32,
)

Z = np.asarray(
    Z_all[positions],
    dtype=np.float32,
)


assert H.shape[0] == 5000
assert Z.shape[0] == 5000
assert len(persona) == 5000
assert len(content) == 5000


print("=" * 100)
print("Q5 — AGGREGATE NEIGHBORHOOD AUDIT")
print("=" * 100)

print("Subset:", H.shape[0])
print("Raw:", H.shape)
print("Final:", Z.shape)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

KS = [
    5,
    10,
    20,
]

MAX_K = max(KS)


def compute_neighbors(
    X,
    name,
):

    print()
    print(
        f"Computing cosine neighbors: {name}"
    )

    model = NearestNeighbors(
        n_neighbors=MAX_K + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )

    model.fit(
        X
    )

    distances, indices = (
        model.kneighbors(
            X,
            return_distance=True,
        )
    )

    # Remove each point itself robustly.
    clean_indices = []
    clean_distances = []

    for i in range(
        len(X)
    ):

        idx_row = indices[i]
        dist_row = distances[i]

        mask = (
            idx_row != i
        )

        idx_row = idx_row[
            mask
        ][:MAX_K]

        dist_row = dist_row[
            mask
        ][:MAX_K]

        if len(idx_row) != MAX_K:

            raise RuntimeError(
                f"Could not obtain {MAX_K} "
                f"non-self neighbors for row {i}"
            )

        clean_indices.append(
            idx_row
        )

        clean_distances.append(
            dist_row
        )

    return (
        np.asarray(
            clean_indices,
            dtype=np.int64,
        ),
        np.asarray(
            clean_distances,
            dtype=np.float32,
        ),
    )


raw_nn, raw_dist = (
    compute_neighbors(
        H,
        "RAW_H",
    )
)

final_nn, final_dist = (
    compute_neighbors(
        Z,
        "FINAL_ADVV2_ZC",
    )
)


# ---------------------------------------------------------------------
# Aggregate statistics
# ---------------------------------------------------------------------

summary_rows = []
per_query_rows = []


for rep_name, nn in [
    (
        "RAW_H",
        raw_nn,
    ),
    (
        "FINAL_ADVV2_ZC",
        final_nn,
    ),
]:

    for k in KS:

        nbr = nn[
            :,
            :k,
        ]

        persona_match = (
            persona[nbr]
            ==
            persona[:, None]
        )

        content_match = (
            content[nbr]
            ==
            content[:, None]
        )

        persona_purity_query = (
            persona_match.mean(
                axis=1
            )
        )

        content_purity_query = (
            content_match.mean(
                axis=1
            )
        )

        persona_unique_query = np.array(
            [
                len(
                    np.unique(
                        persona[row]
                    )
                )
                for row in nbr
            ],
            dtype=np.float64,
        )

        content_unique_query = np.array(
            [
                len(
                    np.unique(
                        content[row]
                    )
                )
                for row in nbr
            ],
            dtype=np.float64,
        )

        summary_rows.append(
            {
                "representation":
                    rep_name,

                "k":
                    k,

                "persona_same_label_rate":
                    float(
                        persona_match.mean()
                    ),

                "content_same_label_rate":
                    float(
                        content_match.mean()
                    ),

                "mean_unique_persona_labels":
                    float(
                        persona_unique_query.mean()
                    ),

                "mean_unique_content_labels":
                    float(
                        content_unique_query.mean()
                    ),

                "queries_with_same_persona_neighbor":
                    float(
                        (
                            persona_match.sum(
                                axis=1
                            )
                            > 0
                        ).mean()
                    ),

                "queries_with_same_content_neighbor":
                    float(
                        (
                            content_match.sum(
                                axis=1
                            )
                            > 0
                        ).mean()
                    ),
            }
        )


        if k == 5:

            for i in range(
                len(persona)
            ):

                per_query_rows.append(
                    {
                        "representation":
                            rep_name,

                        "query_subset_position":
                            i,

                        "dataset_val_index":
                            int(
                                subset.iloc[i][
                                    "dataset_val_index"
                                ]
                            ),

                        "persona_label":
                            int(
                                persona[i]
                            ),

                        "content_label":
                            int(
                                content[i]
                            ),

                        "same_persona_at_5":
                            float(
                                persona_purity_query[
                                    i
                                ]
                            ),

                        "same_content_at_5":
                            float(
                                content_purity_query[
                                    i
                                ]
                            ),

                        "unique_persona_at_5":
                            int(
                                persona_unique_query[
                                    i
                                ]
                            ),

                        "unique_content_at_5":
                            int(
                                content_unique_query[
                                    i
                                ]
                            ),

                        "text":
                            texts[i],
                    }
                )


summary_df = pd.DataFrame(
    summary_rows
)

summary_path = (
    TABLES
    / "Q5_AGGREGATE_NEIGHBORHOOD_SUMMARY_V001.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)


per_query_df = pd.DataFrame(
    per_query_rows
)

per_query_path = (
    TABLES
    / "Q5_PER_QUERY_NEIGHBORHOOD_METRICS_V001.csv"
)

per_query_df.to_csv(
    per_query_path,
    index=False,
)


# ---------------------------------------------------------------------
# Raw -> final paired descriptive change
# ---------------------------------------------------------------------

changes = []

for k in KS:

    raw = summary_df[
        (
            summary_df[
                "representation"
            ]
            ==
            "RAW_H"
        )
        &
        (
            summary_df[
                "k"
            ]
            ==
            k
        )
    ].iloc[0]

    final = summary_df[
        (
            summary_df[
                "representation"
            ]
            ==
            "FINAL_ADVV2_ZC"
        )
        &
        (
            summary_df[
                "k"
            ]
            ==
            k
        )
    ].iloc[0]

    changes.append(
        {
            "k":
                k,

            "persona_raw":
                float(
                    raw[
                        "persona_same_label_rate"
                    ]
                ),

            "persona_final":
                float(
                    final[
                        "persona_same_label_rate"
                    ]
                ),

            "persona_change":
                float(
                    final[
                        "persona_same_label_rate"
                    ]
                    -
                    raw[
                        "persona_same_label_rate"
                    ]
                ),

            "content_raw":
                float(
                    raw[
                        "content_same_label_rate"
                    ]
                ),

            "content_final":
                float(
                    final[
                        "content_same_label_rate"
                    ]
                ),

            "content_change":
                float(
                    final[
                        "content_same_label_rate"
                    ]
                    -
                    raw[
                        "content_same_label_rate"
                    ]
                ),
        }
    )


change_df = pd.DataFrame(
    changes
)

change_path = (
    TABLES
    / "Q5_RAW_TO_FINAL_NEIGHBORHOOD_CHANGE_V001.csv"
)

change_df.to_csv(
    change_path,
    index=False,
)


# ---------------------------------------------------------------------
# JSON summary
# ---------------------------------------------------------------------

result = {
    "analysis":
        "Q5_aggregate_neighborhood_audit",

    "version":
        "V001",

    "status":
        "REPORTING_ONLY",

    "split":
        "validation",

    "model_seed":
        42,

    "n_examples":
        5000,

    "metric":
        "cosine nearest neighbors",

    "k_values":
        KS,

    "model_retrained":
        False,

    "test_data_used":
        False,

    "hyperparameter_retuning":
        False,

    "summary":
        summary_df.to_dict(
            orient="records"
        ),

    "raw_to_final_changes":
        change_df.to_dict(
            orient="records"
        ),

    "interpretation":
        (
            "Neighborhood statistics are "
            "descriptive structural analyses "
            "of already-frozen validation "
            "representations. They are not "
            "formal evidence of privacy or "
            "statistical independence."
        ),
}


json_path = (
    SUMMARY
    / "Q5_AGGREGATE_NEIGHBORHOOD_AUDIT_V001.json"
)

json_path.write_text(
    json.dumps(
        result,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


print()
print("=" * 100)
print("AGGREGATE RESULTS")
print("=" * 100)

print(
    summary_df.to_string(
        index=False
    )
)

print()
print("=" * 100)
print("RAW -> FINAL CHANGE")
print("=" * 100)

print(
    change_df.to_string(
        index=False
    )
)

print()
print("Saved:")
print(summary_path)
print(change_path)
print(per_query_path)
print(json_path)

print()
print("MODEL RETRAINING      : FALSE")
print("TEST DATA USED         : FALSE")
print("HYPERPARAMETER TUNING : FALSE")

print("=" * 100)
