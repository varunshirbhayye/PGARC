#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = (
    ROOT / "tai_experiments"
    / "E1_external_leakage"
)

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

CACHE_ROOT = (
    E6 / "cache"
    / "E6_02_V003"
)

SUMMARY = E6 / "summary"

CACHE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDS = [42,43,44]

SIZES = [
    5000,
    10000,
    20000,
]


def coverage_preserving_order(
    persona,
    content,
):
    """
    Preserve every persona/content class that is actually
    present in the validated E1 30k parent cache.

    The parent cache itself is never modified.

    Resulting subsets satisfy:
       N5k subset N10k subset N20k subset E1-N30k.
    """

    persona = np.asarray(persona)
    content = np.asarray(content)

    target_persona = set(
        np.unique(persona).tolist()
    )

    target_content = set(
        np.unique(content).tolist()
    )

    seen_persona = set()
    seen_content = set()

    core = []

    for i in range(len(persona)):

        p = int(persona[i])
        c = int(content[i])

        if (
            p not in seen_persona
            or c not in seen_content
        ):
            core.append(i)

            seen_persona.add(p)
            seen_content.add(c)

        if (
            seen_persona == target_persona
            and seen_content == target_content
        ):
            break

    assert (
        seen_persona
        == target_persona
    )

    assert (
        seen_content
        == target_content
    )

    core_set = set(core)

    remaining = [
        i
        for i in range(len(persona))
        if i not in core_set
    ]

    order = np.asarray(
        core + remaining,
        dtype=np.int64,
    )

    assert len(order) == len(persona)
    assert len(np.unique(order)) == len(order)

    return (
        order,
        len(core),
        target_persona,
        target_content,
    )


records = []

print("=" * 92)
print("E6_02 V003 — PARENT-SUPPORT-PRESERVING NESTED CACHES")
print("=" * 92)

for seed in SEEDS:

    parent = (
        E1 / "cache"
        / f"seed{seed}"
    )

    assert parent.exists(), parent

    z_train = np.load(
        parent / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    z_val = np.load(
        parent / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )

    yp_train = np.load(
        parent / "train_persona_labels.npy",
        mmap_mode="r",
    )

    yp_val = np.load(
        parent / "val_persona_labels.npy",
        mmap_mode="r",
    )

    yc_train = np.load(
        parent / "train_content_labels.npy",
        mmap_mode="r",
    )

    yc_val = np.load(
        parent / "val_content_labels.npy",
        mmap_mode="r",
    )

    train_indices = np.load(
        parent / "train_indices.npy",
        mmap_mode="r",
    )

    val_indices = np.load(
        parent / "val_indices.npy",
        mmap_mode="r",
    )

    assert z_train.shape == (30000,128)
    assert z_val.shape == (10000,128)

    (
        order,
        core_size,
        parent_persona,
        parent_content,
    ) = coverage_preserving_order(
        yp_train,
        yc_train,
    )

    parent_p_count = len(
        parent_persona
    )

    parent_c_count = len(
        parent_content
    )

    missing_persona = sorted(
        set(range(200))
        - parent_persona
    )

    missing_content = sorted(
        set(range(50))
        - parent_content
    )

    print()
    print(f"SEED {seed}")
    print(
        f"  Parent persona support : "
        f"{parent_p_count}/200"
    )
    print(
        f"  Parent content support : "
        f"{parent_c_count}/50"
    )
    print(
        f"  Missing content IDs    : "
        f"{missing_content}"
    )
    print(
        f"  Coverage core size     : "
        f"{core_size}"
    )

    previous_rows = None

    for n in SIZES:

        rows = order[:n]

        if previous_rows is not None:

            assert np.array_equal(
                previous_rows,
                rows[:len(previous_rows)],
            )

        previous_rows = rows.copy()

        dst = (
            CACHE_ROOT
            / f"N{n}"
            / f"seed{seed}"
        )

        dst.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        np.save(
            dst
            / "ZC_FINAL_ADVV2_train.npy",
            np.asarray(
                z_train[rows],
                dtype=np.float32,
            ),
        )

        np.save(
            dst
            / "train_persona_labels.npy",
            np.asarray(
                yp_train[rows]
            ),
        )

        np.save(
            dst
            / "train_content_labels.npy",
            np.asarray(
                yc_train[rows]
            ),
        )

        np.save(
            dst
            / "train_indices.npy",
            np.asarray(
                train_indices[rows]
            ),
        )

        np.save(
            dst
            / "parent_cache_rows.npy",
            rows,
        )

        # ----------------------------------------------------
        # VALIDATION — exact original E1
        # ----------------------------------------------------

        np.save(
            dst
            / "ZC_FINAL_ADVV2_val.npy",
            np.asarray(
                z_val,
                dtype=np.float32,
            ),
        )

        np.save(
            dst
            / "val_persona_labels.npy",
            np.asarray(
                yp_val
            ),
        )

        np.save(
            dst
            / "val_content_labels.npy",
            np.asarray(
                yc_val
            ),
        )

        np.save(
            dst
            / "val_indices.npy",
            np.asarray(
                val_indices
            ),
        )

        # ----------------------------------------------------
        # Verification
        # ----------------------------------------------------

        zt = np.load(
            dst
            / "ZC_FINAL_ADVV2_train.npy",
            mmap_mode="r",
        )

        zv = np.load(
            dst
            / "ZC_FINAL_ADVV2_val.npy",
            mmap_mode="r",
        )

        ypt = np.load(
            dst
            / "train_persona_labels.npy"
        )

        yct = np.load(
            dst
            / "train_content_labels.npy"
        )

        assert zt.shape == (n,128)
        assert zv.shape == (10000,128)

        reduced_persona = set(
            np.unique(ypt).tolist()
        )

        reduced_content = set(
            np.unique(yct).tolist()
        )

        # Critical rule:
        # preserve EXACT support of parent E1 cache.
        assert (
            reduced_persona
            == parent_persona
        ), (
            seed,
            n,
            len(reduced_persona),
            len(parent_persona),
        )

        assert (
            reduced_content
            == parent_content
        ), (
            seed,
            n,
            len(reduced_content),
            len(parent_content),
        )

        # Exact E1 validation identity.
        assert np.array_equal(
            np.asarray(zv),
            np.asarray(z_val),
        )

        assert np.array_equal(
            np.load(
                dst
                / "val_persona_labels.npy"
            ),
            yp_val,
        )

        assert np.array_equal(
            np.load(
                dst
                / "val_content_labels.npy"
            ),
            yc_val,
        )

        assert np.array_equal(
            np.load(
                dst
                / "val_indices.npy"
            ),
            val_indices,
        )

        # Normalization.
        train_norms = np.linalg.norm(
            np.asarray(zt),
            axis=1,
        )

        val_norms = np.linalg.norm(
            np.asarray(zv),
            axis=1,
        )

        train_dev = float(
            np.max(
                np.abs(
                    train_norms - 1.0
                )
            )
        )

        val_dev = float(
            np.max(
                np.abs(
                    val_norms - 1.0
                )
            )
        )

        assert train_dev < 1e-4
        assert val_dev < 1e-4

        manifest = {
            "experiment":
                "E6",

            "subexperiment":
                "E6_02",

            "version":
                "V003",

            "seed":
                seed,

            "attacker_train_samples":
                n,

            "validation_samples":
                10000,

            "representation":
                "ZC_FINAL_ADVV2",

            "parent_cache":
                str(parent),

            "parent_train_samples":
                30000,

            "subset_policy":
                "Deterministic nested subset preserving "
                "the exact persona/content class support "
                "of that seed's validated E1 30k cache.",

            "coverage_core_size":
                core_size,

            "parent_persona_classes":
                parent_p_count,

            "parent_content_classes":
                parent_c_count,

            "missing_persona_classes":
                missing_persona,

            "missing_content_classes":
                missing_content,

            "reduced_persona_classes":
                len(reduced_persona),

            "reduced_content_classes":
                len(reduced_content),

            "parent_support_preserved":
                True,

            "validation_identical_to_E1":
                True,

            "nested":
                True,

            "train_max_norm_deviation":
                train_dev,

            "val_max_norm_deviation":
                val_dev,

            "model_retrained":
                False,

            "model_retuned":
                False,

            "test_split_used":
                False,
        }

        (
            dst
            / "cache_manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            )
            + "\n"
        )

        records.append(
            manifest
        )

        print(
            f"  N={n:5d} | "
            f"persona={len(reduced_persona):3d}"
            f"/{parent_p_count:3d} | "
            f"content={len(reduced_content):2d}"
            f"/{parent_c_count:2d} | PASS"
        )


# ============================================================
# Global nesting verification
# ============================================================

for seed in SEEDS:

    r5 = np.load(
        CACHE_ROOT
        / "N5000"
        / f"seed{seed}"
        / "parent_cache_rows.npy"
    )

    r10 = np.load(
        CACHE_ROOT
        / "N10000"
        / f"seed{seed}"
        / "parent_cache_rows.npy"
    )

    r20 = np.load(
        CACHE_ROOT
        / "N20000"
        / f"seed{seed}"
        / "parent_cache_rows.npy"
    )

    assert np.array_equal(
        r5,
        r10[:5000],
    )

    assert np.array_equal(
        r10,
        r20[:10000],
    )


summary = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_02",

    "version":
        "V003",

    "status":
        "DONE",

    "correction_history": [
        {
            "version":
                "V001",
            "issue":
                "Literal first-5k prefix failed "
                "content coverage for seed42."
        },
        {
            "version":
                "V002",
            "issue":
                "Incorrectly required all nominal "
                "50 content classes even when the "
                "validated E1 30k parent for a seed "
                "did not contain all 50."
        },
        {
            "version":
                "V003",
            "correction":
                "Each reduced subset preserves exactly "
                "the class support available in its "
                "corresponding E1 30k parent cache."
        }
    ],

    "cache_conditions":
        9,

    "sizes":
        SIZES,

    "seeds":
        SEEDS,

    "nested":
        True,

    "parent_support_preserved":
        True,

    "validation_identical_to_E1":
        True,

    "model_retrained":
        False,

    "model_retuned":
        False,

    "test_split_used":
        False,

    "conditions":
        records,
}

out = (
    SUMMARY
    / "E6_02_CACHE_PREPARATION_STATUS_V003.json"
)

out.write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

print()
print("=" * 92)
print("E6_02 V003 CACHE PREPARATION COMPLETE")
print("=" * 92)
print("CACHE CONDITIONS       : 9 / 9")
print("NESTED                 : VERIFIED")
print("PARENT SUPPORT         : PRESERVED")
print("VALIDATION             : EXACT E1 10k")
print("V001/V002              : PRESERVED")
print("MODEL RETRAINED        : FALSE")
print("TEST USED              : FALSE")
print("=" * 92)
