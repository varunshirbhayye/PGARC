#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = ROOT / "tai_experiments" / "E1_external_leakage"

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

CACHE_ROOT = (
    E6 / "cache"
    / "E6_02_V002"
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

SEEDS = [42, 43, 44]

SIZES = [
    5000,
    10000,
    20000,
]


def build_coverage_preserving_order(
    persona,
    content,
):
    """
    Parent E1 cache is already deterministically randomized.

    Construct a small coverage core using the first occurrence
    needed for each previously unseen persona/content class,
    then append all remaining parent-cache rows in their
    existing order.

    Therefore:
        5k subset  ⊂ 10k subset
        10k subset ⊂ 20k subset
        20k subset ⊂ original 30k
    """

    persona = np.asarray(persona)
    content = np.asarray(content)

    all_persona = set(
        np.unique(persona).tolist()
    )

    all_content = set(
        np.unique(content).tolist()
    )

    if len(all_persona) != 200:
        raise RuntimeError(
            f"Parent cache has only "
            f"{len(all_persona)} persona classes."
        )

    if len(all_content) != 50:
        raise RuntimeError(
            f"Parent cache has only "
            f"{len(all_content)} content classes."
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
            len(seen_persona) == 200
            and len(seen_content) == 50
        ):
            break

    if len(seen_persona) != 200:
        raise RuntimeError(
            "Coverage core failed to include "
            "all 200 persona classes."
        )

    if len(seen_content) != 50:
        raise RuntimeError(
            "Coverage core failed to include "
            "all 50 content classes."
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

    if len(order) != len(persona):
        raise RuntimeError(
            "Coverage ordering has incorrect size."
        )

    if len(np.unique(order)) != len(order):
        raise RuntimeError(
            "Coverage ordering contains duplicate rows."
        )

    return order, len(core)


all_records = []

print("=" * 90)
print("E6_02 V002 — COVERAGE-PRESERVING REDUCED CACHES")
print("=" * 90)

for seed in SEEDS:

    src = (
        E1 / "cache"
        / f"seed{seed}"
    )

    if not src.exists():
        raise FileNotFoundError(src)

    # --------------------------------------------------------
    # Parent representations / labels
    # --------------------------------------------------------

    z_train = np.load(
        src / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    z_val = np.load(
        src / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )

    yp_train = np.load(
        src / "train_persona_labels.npy",
        mmap_mode="r",
    )

    yp_val = np.load(
        src / "val_persona_labels.npy",
        mmap_mode="r",
    )

    yc_train = np.load(
        src / "train_content_labels.npy",
        mmap_mode="r",
    )

    yc_val = np.load(
        src / "val_content_labels.npy",
        mmap_mode="r",
    )

    train_indices = np.load(
        src / "train_indices.npy",
        mmap_mode="r",
    )

    val_indices = np.load(
        src / "val_indices.npy",
        mmap_mode="r",
    )

    # --------------------------------------------------------
    # Parent validation
    # --------------------------------------------------------

    assert z_train.shape == (30000, 128)
    assert z_val.shape == (10000, 128)

    assert len(yp_train) == 30000
    assert len(yc_train) == 30000

    assert len(yp_val) == 10000
    assert len(yc_val) == 10000

    parent_persona_classes = int(
        np.unique(yp_train).size
    )

    parent_content_classes = int(
        np.unique(yc_train).size
    )

    assert parent_persona_classes == 200
    assert parent_content_classes == 50

    # --------------------------------------------------------
    # Deterministic coverage-preserving order
    # --------------------------------------------------------

    order, core_size = (
        build_coverage_preserving_order(
            yp_train,
            yc_train,
        )
    )

    print()
    print(
        f"SEED {seed}: "
        f"coverage core size = {core_size}"
    )

    previous_rows = None

    for n in SIZES:

        rows = order[:n]

        # Nestedness within seed.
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
        # Save TRAIN subset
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

        # Positions in parent E1 30k cache.
        np.save(
            dst
            / "parent_cache_rows.npy",
            rows,
        )

        # ----------------------------------------------------
        # Validation remains EXACTLY E1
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
        # Reload + strict verification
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

        assert zt.shape == (n, 128)
        assert zv.shape == (10000, 128)

        assert zt.dtype == np.float32
        assert zv.dtype == np.float32

        persona_classes = int(
            np.unique(ypt).size
        )

        content_classes = int(
            np.unique(yct).size
        )

        assert persona_classes == 200, (
            seed,
            n,
            "persona",
            persona_classes,
        )

        assert content_classes == 50, (
            seed,
            n,
            "content",
            content_classes,
        )

        # Exact validation identity.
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

        # L2 norm audit.
        train_norm = np.linalg.norm(
            np.asarray(zt),
            axis=1,
        )

        val_norm = np.linalg.norm(
            np.asarray(zv),
            axis=1,
        )

        train_max_dev = float(
            np.max(
                np.abs(
                    train_norm - 1.0
                )
            )
        )

        val_max_dev = float(
            np.max(
                np.abs(
                    val_norm - 1.0
                )
            )
        )

        assert train_max_dev < 1e-4
        assert val_max_dev < 1e-4

        manifest = {
            "experiment":
                "E6",

            "subexperiment":
                "E6_02",

            "version":
                "V002",

            "seed":
                seed,

            "attacker_train_samples":
                n,

            "validation_samples":
                10000,

            "backbone":
                "distilbert-base-uncased",

            "representation":
                "ZC_FINAL_ADVV2",

            "zc_definition":
                "L2-normalized z_c",

            "parent_cache":
                str(src),

            "parent_train_samples":
                30000,

            "subset_policy":
                "Deterministic coverage-preserving "
                "nested ordering constructed from the "
                "already randomized E1 30k cache.",

            "coverage_core_size":
                core_size,

            "nested":
                True,

            "persona_classes_present":
                persona_classes,

            "content_classes_present":
                content_classes,

            "validation_identical_to_E1":
                True,

            "train_max_norm_deviation":
                train_max_dev,

            "val_max_norm_deviation":
                val_max_dev,

            "model_retrained":
                False,

            "model_retuned":
                False,

            "test_split_used":
                False,
        }

        (
            dst / "cache_manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            )
            + "\n"
        )

        all_records.append(
            manifest
        )

        print(
            f"  N={n:5d} | "
            f"persona={persona_classes:3d}/200 | "
            f"content={content_classes:2d}/50 | "
            f"PASS"
        )


# ============================================================
# Explicit cross-size nesting audit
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


# ============================================================
# Correction provenance
# ============================================================

correction = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_02",

    "version":
        "V002",

    "status":
        "DONE",

    "reason_for_V002":
        "V001 used literal first-N prefixes of "
        "the E1 30k cache. Seed 42 at N=5000 "
        "contained only 49/50 content classes.",

    "V001_preserved":
        True,

    "scientific_correction":
        "Use deterministic coverage-preserving "
        "nested subsets while keeping the same "
        "parent 30k cache and exact E1 validation set.",

    "sizes":
        [5000,10000,20000],

    "seeds":
        [42,43,44],

    "all_200_persona_classes":
        True,

    "all_50_content_classes":
        True,

    "nested_subsets_verified":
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
        all_records,
}

out = (
    SUMMARY
    / "E6_02_CACHE_PREPARATION_STATUS_V002.json"
)

out.write_text(
    json.dumps(
        correction,
        indent=2,
    )
    + "\n"
)

print()
print("=" * 90)
print("E6_02 V002 CACHE PREPARATION COMPLETE")
print("=" * 90)
print("SEEDS             : 42 / 43 / 44")
print("TRAIN SIZES       : 5k / 10k / 20k")
print("CACHE CONDITIONS  : 9 / 9")
print("PERSONA COVERAGE  : 200 / 200")
print("CONTENT COVERAGE  : 50 / 50")
print("NESTING           : VERIFIED")
print("VALIDATION        : EXACT E1 10k")
print("V001              : PRESERVED")
print("MODEL RETRAINED   : FALSE")
print("TEST USED         : FALSE")
print("=" * 90)
