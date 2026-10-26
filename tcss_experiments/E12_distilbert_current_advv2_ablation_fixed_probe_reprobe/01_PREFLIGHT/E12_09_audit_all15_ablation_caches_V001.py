#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E3 = TAI / "E3_component_ablations"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

CACHE_ROOT = (
    E12
    / "05_CACHE"
    / "E12_08_E3_FIXED_PROBE_ABLATIONS_V001"
)

REF = E1 / "cache" / "seed42"

EXPORTER = (
    E12
    / "03_CODE"
    / "E12_08_export_e3_fixed_probe_ablation_V001.py"
)

LOCK_07B = (
    E12
    / "00_PROTOCOL"
    / "E12_07B_EXPORTER_NUMERICAL_EQUIVALENCE_LOCK_V001.json"
)

OUT = (
    E12
    / "00_PROTOCOL"
    / "E12_09_ALL15_ABLATION_CACHE_INTEGRITY_LOCK_V001.json"
)


EXPECTED_EXPORTER_SHA = (
    "97dfa183e6ba4f2cfd82f598da8156c6694b3e763eeb7b3986e058d5cbee7967"
)

EXPECTED_07B_SHA = (
    "2566d6bd68280eb35a1b3242fb81abd223ec98336180d4340147823df1267e0e"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


EXPECTED = {

    "NOADV": {
        "e3_name": "no_adv",
        "adaptive_critic": False,
        "adversarial_objective_active": False,
        "gate_trainable": True,
        "effective_lambda_adv": 0.0,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "FIXEDCRITIC": {
        "e3_name": "fixed_critic",
        "adaptive_critic": False,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "NOREF": {
        "e3_name": "no_ref",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.0,
        "effective_lambda_norm": 0.1,
    },

    "FROZENGATE": {
        "e3_name": "frozen_gate",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": False,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "NONORM": {
        "e3_name": "no_norm",
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.0,
    },
}

SEEDS = [42, 43, 44]

FIXED_FILES = [
    "train_indices.npy",
    "val_indices.npy",
    "train_persona_labels.npy",
    "val_persona_labels.npy",
    "train_content_labels.npy",
    "val_content_labels.npy",
]


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)
    return h.hexdigest()


def feq(a, b):
    return abs(float(a) - float(b)) <= 1e-12


print("=" * 120)
print("E12_09 — ALL 15 E3 ABLATION CACHE INTEGRITY AUDIT")
print("=" * 120)


# ---------------------------------------------------------------------
# Global locks
# ---------------------------------------------------------------------

require(
    EXPORTER.exists(),
    "Exporter missing.",
)

require(
    sha(EXPORTER) == EXPECTED_EXPORTER_SHA,
    "Exporter SHA mismatch.",
)

require(
    LOCK_07B.exists(),
    "E12_07B lock missing.",
)

require(
    sha(LOCK_07B) == EXPECTED_07B_SHA,
    "E12_07B lock SHA mismatch.",
)

require(
    sha(REF / "train_indices.npy")
    == TRAIN_INDEX_SHA,
    "Reference train index SHA mismatch.",
)

require(
    sha(REF / "val_indices.npy")
    == VAL_INDEX_SHA,
    "Reference val index SHA mismatch.",
)


print("EXPORTER SHA                 : PASS")
print("E12_07B LOCK                 : PASS")
print("FIXED INDEX REFERENCE        : PASS")


# ---------------------------------------------------------------------
# Exact cache matrix
# ---------------------------------------------------------------------

manifest_paths = sorted(
    CACHE_ROOT.rglob(
        "cache_manifest.json"
    )
)

require(
    len(manifest_paths) == 15,
    (
        "Expected exactly 15 cache manifests, "
        f"found {len(manifest_paths)}"
    ),
)


actual_cells = set()

for p in manifest_paths:
    rel = p.relative_to(CACHE_ROOT)
    require(
        len(rel.parts) == 3,
        f"Unexpected manifest path: {rel}",
    )

    variant = rel.parts[0]
    seed_dir = rel.parts[1]

    require(
        seed_dir.startswith("S"),
        f"Invalid seed directory: {seed_dir}",
    )

    actual_cells.add(
        (
            variant,
            int(seed_dir[1:]),
        )
    )


expected_cells = {
    (variant, seed)
    for variant in EXPECTED
    for seed in SEEDS
}

require(
    actual_cells == expected_cells,
    (
        "Cache matrix differs.\n"
        f"Missing: {sorted(expected_cells - actual_cells)}\n"
        f"Extra: {sorted(actual_cells - expected_cells)}"
    ),
)

print("CACHE MATRIX                 : 15/15 PASS")


# ---------------------------------------------------------------------
# Cell-by-cell audit
# ---------------------------------------------------------------------

rows = []

eps = float(
    np.finfo(np.float32).eps
)

norm_tol = 2.0 * eps


for variant in EXPECTED:

    cfg = EXPECTED[variant]

    for seed in SEEDS:

        cache = (
            CACHE_ROOT
            / variant
            / f"S{seed}"
        )

        manifest_path = (
            cache
            / "cache_manifest.json"
        )

        sidecar = (
            cache
            / "cache_manifest.sha256"
        )

        require(
            manifest_path.exists(),
            f"{variant} S{seed}: manifest missing.",
        )

        require(
            sidecar.exists(),
            f"{variant} S{seed}: SHA sidecar missing.",
        )


        m = json.loads(
            manifest_path.read_text()
        )


        # Basic identity
        require(
            m["status"] == "SUCCESS",
            f"{variant} S{seed}: status != SUCCESS",
        )

        require(
            m["variant"] == variant,
            f"{variant} S{seed}: variant mismatch.",
        )

        require(
            m["e3_ablation_mode"]
            == cfg["e3_name"],
            f"{variant} S{seed}: E3 mode mismatch.",
        )

        require(
            int(m["model_seed"]) == seed,
            f"{variant} S{seed}: seed mismatch.",
        )

        require(
            int(m["selected_epoch"]) == 3,
            f"{variant} S{seed}: selected epoch != 3.",
        )


        # Selected checkpoint exists and SHA is real.
        ckpt = Path(
            m["selected_checkpoint"]
        )

        require(
            ckpt.exists(),
            f"{variant} S{seed}: selected checkpoint missing.",
        )

        require(
            sha(ckpt)
            == m["selected_checkpoint_sha256"],
            f"{variant} S{seed}: checkpoint SHA mismatch.",
        )


        # Semantics
        s = m["semantics"]

        for key in [
            "adaptive_critic",
            "adversarial_objective_active",
            "gate_trainable",
        ]:
            require(
                s[key] is cfg[key],
                (
                    f"{variant} S{seed}: "
                    f"{key} mismatch."
                ),
            )

        for key in [
            "effective_lambda_adv",
            "effective_lambda_ref",
            "effective_lambda_norm",
        ]:
            require(
                feq(
                    s[key],
                    cfg[key],
                ),
                (
                    f"{variant} S{seed}: "
                    f"{key} mismatch."
                ),
            )


        # Provenance locks
        prov = m[
            "source_provenance"
        ]

        require(
            prov["exporter_sha256"]
            == EXPECTED_EXPORTER_SHA,
            (
                f"{variant} S{seed}: "
                "exporter SHA provenance mismatch."
            ),
        )

        require(
            prov["e12_07b_lock_sha256"]
            == EXPECTED_07B_SHA,
            (
                f"{variant} S{seed}: "
                "E12_07B provenance mismatch."
            ),
        )


        # No forbidden activity
        for key in [
            "model_training",
            "model_selection",
            "hyperparameter_retuning",
            "legacy_test_used",
            "project2_used",
            "e10_used",
        ]:
            require(
                m[key] is False,
                (
                    f"{variant} S{seed}: "
                    f"{key} unexpectedly TRUE."
                ),
            )


        # Fixed population files must be byte-identical.
        for filename in FIXED_FILES:

            p = cache / filename
            r = REF / filename

            require(
                p.exists(),
                (
                    f"{variant} S{seed}: "
                    f"missing {filename}"
                ),
            )

            require(
                sha(p) == sha(r),
                (
                    f"{variant} S{seed}: "
                    f"fixed file differs: {filename}"
                ),
            )

            require(
                m["fixed_file_sha256"][filename]
                == sha(p),
                (
                    f"{variant} S{seed}: "
                    f"manifest SHA differs: {filename}"
                ),
            )


        # Representations
        ztrain_path = (
            cache
            / "ZC_FINAL_ADVV2_train.npy"
        )

        zval_path = (
            cache
            / "ZC_FINAL_ADVV2_val.npy"
        )

        require(
            ztrain_path.exists()
            and zval_path.exists(),
            (
                f"{variant} S{seed}: "
                "representation arrays missing."
            ),
        )


        ztrain = np.load(
            ztrain_path,
            mmap_mode="r",
        )

        zval = np.load(
            zval_path,
            mmap_mode="r",
        )


        require(
            ztrain.shape == (30000, 128),
            (
                f"{variant} S{seed}: "
                f"train shape {ztrain.shape}"
            ),
        )

        require(
            zval.shape == (10000, 128),
            (
                f"{variant} S{seed}: "
                f"val shape {zval.shape}"
            ),
        )

        require(
            ztrain.dtype == np.float32,
            (
                f"{variant} S{seed}: "
                f"train dtype {ztrain.dtype}"
            ),
        )

        require(
            zval.dtype == np.float32,
            (
                f"{variant} S{seed}: "
                f"val dtype {zval.dtype}"
            ),
        )

        require(
            np.isfinite(ztrain).all(),
            f"{variant} S{seed}: nonfinite train.",
        )

        require(
            np.isfinite(zval).all(),
            f"{variant} S{seed}: nonfinite val.",
        )


        train_err = float(
            np.max(
                np.abs(
                    np.linalg.norm(
                        ztrain,
                        axis=1,
                    )
                    - 1.0
                )
            )
        )

        val_err = float(
            np.max(
                np.abs(
                    np.linalg.norm(
                        zval,
                        axis=1,
                    )
                    - 1.0
                )
            )
        )


        require(
            train_err <= norm_tol,
            (
                f"{variant} S{seed}: "
                f"train norm error {train_err}"
            ),
        )

        require(
            val_err <= norm_tol,
            (
                f"{variant} S{seed}: "
                f"val norm error {val_err}"
            ),
        )


        require(
            m["representation_sha256"]["train"]
            == sha(ztrain_path),
            (
                f"{variant} S{seed}: "
                "train representation SHA mismatch."
            ),
        )

        require(
            m["representation_sha256"]["val"]
            == sha(zval_path),
            (
                f"{variant} S{seed}: "
                "val representation SHA mismatch."
            ),
        )


        # Manifest sidecar
        manifest_sha = sha(
            manifest_path
        )

        sidecar_tokens = (
            sidecar
            .read_text()
            .strip()
            .split()
        )

        require(
            len(sidecar_tokens) >= 1,
            (
                f"{variant} S{seed}: "
                "invalid SHA sidecar."
            ),
        )

        require(
            sidecar_tokens[0]
            == manifest_sha,
            (
                f"{variant} S{seed}: "
                "manifest sidecar SHA mismatch."
            ),
        )


        rows.append({
            "variant":
                variant,

            "seed":
                seed,

            "cache":
                str(cache),

            "checkpoint":
                str(ckpt),

            "checkpoint_sha256":
                m[
                    "selected_checkpoint_sha256"
                ],

            "zc_train_sha256":
                sha(ztrain_path),

            "zc_val_sha256":
                sha(zval_path),

            "manifest_sha256":
                manifest_sha,

            "train_norm_max_abs_error":
                train_err,

            "val_norm_max_abs_error":
                val_err,

            "status":
                "PASS",
        })

        print(
            f"{variant:12s} S{seed} : PASS "
            f"| train_norm={train_err:.3e} "
            f"| val_norm={val_err:.3e}"
        )


require(
    len(rows) == 15,
    "Expected 15 audited rows.",
)


lock = {

    "experiment":
        "E12",

    "stage":
        "E12_09",

    "status":
        "PASS",

    "decision":
        "ALL_15_E3_ABLATION_FIXED_PROBE_CACHES_LOCKED",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "variants":
        list(EXPECTED.keys()),

    "seeds":
        SEEDS,

    "cache_cells":
        15,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "representation":
        "ZC_FINAL_ADVV2",

    "representation_definition":
        "L2-normalized z_c",

    "exporter":
        str(EXPORTER),

    "exporter_sha256":
        EXPECTED_EXPORTER_SHA,

    "e12_07b_lock":
        str(LOCK_07B),

    "e12_07b_lock_sha256":
        EXPECTED_07B_SHA,

    "train_indices_sha256":
        TRAIN_INDEX_SHA,

    "val_indices_sha256":
        VAL_INDEX_SHA,

    "model_training":
        False,

    "hyperparameter_retuning":
        False,

    "validation_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "e10_used":
        False,

    "rows":
        rows,
}


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        lock,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


lock_sha = sha(
    OUT
)

OUT.with_suffix(
    ".sha256"
).write_text(
    f"{lock_sha}  {OUT.name}\n"
)


print()
print("=" * 120)
print("E12_09 FINAL")
print("=" * 120)

print("CACHE MATRIX                 : 15/15 PASS")
print("CHECKPOINT IDENTITY          : 15/15 PASS")
print("COMPONENT SEMANTICS          : 15/15 PASS")
print("FIXED POPULATION             : 15/15 PASS")
print("REPRESENTATION SHAPES        : 15/15 PASS")
print("REPRESENTATION DTYPE         : 15/15 PASS")
print("L2 NORMALIZATION             : 15/15 PASS")
print("REPRESENTATION SHA           : 15/15 PASS")
print("MANIFEST SHA SIDECARS        : 15/15 PASS")
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("VALIDATION SELECTION         : FALSE")
print("LEGACY TEST                  : FALSE")
print("PROJECT2 / E10               : FALSE")

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 120)
print(
    "FINAL: E12_09 ALL15 ABLATION "
    "CACHE INTEGRITY LOCK PASS"
)
print("=" * 120)
