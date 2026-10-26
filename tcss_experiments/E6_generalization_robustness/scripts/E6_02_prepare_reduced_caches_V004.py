#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E1 = ROOT / "tai_experiments" / "E1_external_leakage"
E6 = ROOT / "tai_experiments" / "E6_generalization_robustness"

OUT = E6 / "cache" / "E6_02_V004"
SUMMARY = E6 / "summary"

OUT.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)

SEEDS = [42,43,44]
SIZES = [5000,10000,20000]
MIN_COUNT = 2


def build_min_count_order(persona, content):

    persona = np.asarray(persona)
    content = np.asarray(content)

    target_p = set(np.unique(persona).tolist())
    target_c = set(np.unique(content).tolist())

    # Parent feasibility.
    pu, pc = np.unique(persona, return_counts=True)
    cu, cc = np.unique(content, return_counts=True)

    bad_p = pu[pc < MIN_COUNT].tolist()
    bad_c = cu[cc < MIN_COUNT].tolist()

    if bad_p:
        raise RuntimeError(
            f"Parent persona classes with <2 samples: {bad_p}"
        )

    if bad_c:
        raise RuntimeError(
            f"Parent content classes with <2 samples: {bad_c}"
        )

    count_p = {int(x): 0 for x in target_p}
    count_c = {int(x): 0 for x in target_c}

    core = []

    # Deterministic greedy pass through already-randomized E1 cache.
    for i in range(len(persona)):

        p = int(persona[i])
        c = int(content[i])

        need_p = count_p[p] < MIN_COUNT
        need_c = count_c[c] < MIN_COUNT

        if need_p or need_c:

            core.append(i)

            count_p[p] += 1
            count_c[c] += 1

        if (
            all(v >= MIN_COUNT for v in count_p.values())
            and
            all(v >= MIN_COUNT for v in count_c.values())
        ):
            break

    assert all(v >= MIN_COUNT for v in count_p.values())
    assert all(v >= MIN_COUNT for v in count_c.values())

    core_set = set(core)

    remaining = [
        i for i in range(len(persona))
        if i not in core_set
    ]

    order = np.asarray(
        core + remaining,
        dtype=np.int64,
    )

    assert len(order) == len(persona)
    assert len(np.unique(order)) == len(order)

    return order, len(core), target_p, target_c


records = []

print("=" * 94)
print("E6_02 V004 — MIN-2 SUPPORT-PRESERVING NESTED CACHES")
print("=" * 94)

for seed in SEEDS:

    parent = E1 / "cache" / f"seed{seed}"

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
    ) = build_min_count_order(
        yp_train,
        yc_train,
    )

    print()
    print(f"SEED {seed}")
    print(f"  min-2 coverage core : {core_size}")
    print(
        f"  parent persona      : {len(parent_persona)}/200"
    )
    print(
        f"  parent content      : {len(parent_content)}/50"
    )

    previous = None

    for n in SIZES:

        rows = order[:n]

        if previous is not None:
            assert np.array_equal(
                previous,
                rows[:len(previous)],
            )

        previous = rows.copy()

        dst = OUT / f"N{n}" / f"seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)

        # ---------------- TRAIN ----------------

        np.save(
            dst / "ZC_FINAL_ADVV2_train.npy",
            np.asarray(
                z_train[rows],
                dtype=np.float32,
            ),
        )

        np.save(
            dst / "train_persona_labels.npy",
            np.asarray(yp_train[rows]),
        )

        np.save(
            dst / "train_content_labels.npy",
            np.asarray(yc_train[rows]),
        )

        np.save(
            dst / "train_indices.npy",
            np.asarray(train_indices[rows]),
        )

        np.save(
            dst / "parent_cache_rows.npy",
            rows,
        )

        # ---------------- VAL: EXACT E1 ----------------

        np.save(
            dst / "ZC_FINAL_ADVV2_val.npy",
            np.asarray(
                z_val,
                dtype=np.float32,
            ),
        )

        np.save(
            dst / "val_persona_labels.npy",
            np.asarray(yp_val),
        )

        np.save(
            dst / "val_content_labels.npy",
            np.asarray(yc_val),
        )

        np.save(
            dst / "val_indices.npy",
            np.asarray(val_indices),
        )

        # ---------------- VERIFY ----------------

        ypt = np.load(
            dst / "train_persona_labels.npy"
        )

        yct = np.load(
            dst / "train_content_labels.npy"
        )

        pu, pc = np.unique(
            ypt,
            return_counts=True,
        )

        cu, cc = np.unique(
            yct,
            return_counts=True,
        )

        assert set(pu.tolist()) == parent_persona
        assert set(cu.tolist()) == parent_content

        assert int(pc.min()) >= MIN_COUNT, (
            seed, n, "persona", int(pc.min())
        )

        assert int(cc.min()) >= MIN_COUNT, (
            seed, n, "content", int(cc.min())
        )

        zt = np.load(
            dst / "ZC_FINAL_ADVV2_train.npy",
            mmap_mode="r",
        )

        zv = np.load(
            dst / "ZC_FINAL_ADVV2_val.npy",
            mmap_mode="r",
        )

        assert zt.shape == (n,128)
        assert zv.shape == (10000,128)

        # Exact validation identity.
        assert np.array_equal(
            np.asarray(zv),
            np.asarray(z_val),
        )

        assert np.array_equal(
            np.load(dst / "val_persona_labels.npy"),
            yp_val,
        )

        assert np.array_equal(
            np.load(dst / "val_content_labels.npy"),
            yc_val,
        )

        assert np.array_equal(
            np.load(dst / "val_indices.npy"),
            val_indices,
        )

        # Norm check.
        train_dev = float(
            np.max(
                np.abs(
                    np.linalg.norm(
                        np.asarray(zt),
                        axis=1,
                    ) - 1.0
                )
            )
        )

        val_dev = float(
            np.max(
                np.abs(
                    np.linalg.norm(
                        np.asarray(zv),
                        axis=1,
                    ) - 1.0
                )
            )
        )

        assert train_dev < 1e-4
        assert val_dev < 1e-4

        manifest = {
            "experiment": "E6",
            "subexperiment": "E6_02",
            "version": "V004",

            "seed": seed,
            "attacker_train_samples": n,
            "validation_samples": 10000,

            "representation":
                "ZC_FINAL_ADVV2",

            "parent_cache":
                str(parent),

            "subset_policy":
                "Deterministic nested subset with a "
                "minimum-two support core for every "
                "persona/content class present in the "
                "corresponding E1 30k parent cache.",

            "minimum_train_count_per_present_class":
                2,

            "coverage_core_size":
                core_size,

            "parent_persona_classes":
                len(parent_persona),

            "parent_content_classes":
                len(parent_content),

            "persona_min_count":
                int(pc.min()),

            "content_min_count":
                int(cc.min()),

            "nested":
                True,

            "validation_identical_to_E1":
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
            dst / "cache_manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            )
            + "\n"
        )

        records.append(manifest)

        print(
            f"  N={n:5d} | "
            f"persona min={int(pc.min()):2d} | "
            f"content min={int(cc.min()):2d} | "
            f"PASS"
        )


# Global nesting check.
for seed in SEEDS:

    r5 = np.load(
        OUT / "N5000" / f"seed{seed}"
        / "parent_cache_rows.npy"
    )

    r10 = np.load(
        OUT / "N10000" / f"seed{seed}"
        / "parent_cache_rows.npy"
    )

    r20 = np.load(
        OUT / "N20000" / f"seed{seed}"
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
    "experiment": "E6",
    "subexperiment": "E6_02",
    "version": "V004",
    "status": "DONE",

    "reason_for_V004":
        "V003 guaranteed class presence but some 5k "
        "content classes had only one observation, "
        "which is incompatible with the unchanged "
        "stratified internal train/dev split used by "
        "the validated E1 MLP attackers.",

    "scientific_correction":
        "Preserve the E1 attacker implementation and "
        "construct deterministic nested reduced caches "
        "with >=2 training observations for every class "
        "present in each E1 30k parent cache.",

    "V001_V002_V003_preserved":
        True,

    "sizes": SIZES,
    "seeds": SEEDS,

    "cache_conditions": 9,

    "minimum_class_count":
        2,

    "nested":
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

(
    SUMMARY
    / "E6_02_CACHE_PREPARATION_STATUS_V004.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
    + "\n"
)

print()
print("=" * 94)
print("E6_02 V004 CACHE PREPARATION COMPLETE")
print("=" * 94)
print("CACHE CONDITIONS        : 9 / 9")
print("MIN COUNT / CLASS       : >= 2")
print("NESTING                 : VERIFIED")
print("VALIDATION              : EXACT E1 10k")
print("MLP STRATIFY SUPPORT    : VERIFIED")
print("PREVIOUS VERSIONS       : PRESERVED")
print("MODEL RETRAINED         : FALSE")
print("TEST USED               : FALSE")
print("=" * 94)
