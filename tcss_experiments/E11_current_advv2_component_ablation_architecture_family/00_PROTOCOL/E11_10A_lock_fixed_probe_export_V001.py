#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E8 = TAI / "E8_efficiency_reproducibility"

E9 = TAI / "E9_architecture_family_generalization"

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)


E11_FINAL_MANIFEST = (
    E11
    / "04_RUNS"
    / "E11_09_FINAL_ENDPOINT_MANIFEST_V001.json"
)

E11_SEMANTIC_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V002.json"
)

E9_EXPORTER = (
    E9
    / "03_CODE"
    / "E9_19_build_fixed_probe_final_zc_V001.py"
)

E9_TRAINER = (
    E9
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

E9_ATTACKER = (
    E9
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

E9_WRAPPER = (
    E9
    / "03_CODE"
    / "E9_20A_final_zc_only_attacker_wrapper_V002.py"
)

E8_RUNNER = (
    E8
    / "scripts"
    / "E8_05_run_fixed_probe_attackers_V002.py"
)

FULL_CACHE_ROOT = (
    E9
    / "05_CACHE"
    / "E9_19_FIXED_PROBE_FINAL_ZC_V001"
)

REFERENCE = (
    E8
    / "cache"
    / "E8_05_FIXED_S42"
    / "seed43"
)

OUT = (
    E11
    / "00_PROTOCOL"
    / "E11_10A_FIXED_PROBE_EXPORT_LOCK_V001.json"
)


EXPECTED = {

    "e11_final_manifest":
        (
            "64cfda386366a3cd40ac94c2ad1ab01c"
            "077495b7112de0524921b7d1542a4329"
        ),

    "e11_semantic_lock":
        (
            "bb8b355b84b93cc0271d17e10044c7e6"
            "1fbc88f9c2e700edf3d3c87a0dff8b42"
        ),

    "e9_trainer":
        (
            "8d3ff3d1b4ba2dff08bae84cec89e95e"
            "6ebf48a327832f4f887d1cde6e243fe3"
        ),

    "e9_attacker":
        (
            "79ea0a5fd714d9cc49cad9b09ad521cd"
            "f5fe35b52381dd78c81ee5e9d94b5e69"
        ),

    "e8_runner":
        (
            "b6f49a22a909e1fcb2e483dc8c62f59"
            "b37be549a624e7136713f70708d4cba48"
        ),
}


TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]


def require(x, msg):

    if not x:
        raise RuntimeError(msg)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def torch_load(path):

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def verify_sha(
    path,
    expected,
    name,
):

    require(
        path.exists(),
        f"{name} missing: {path}",
    )

    actual = sha256_file(
        path
    )

    require(
        actual == expected,
        (
            f"{name} SHA mismatch\n"
            f"actual   = {actual}\n"
            f"expected = {expected}"
        ),
    )


def verify_array(
    path,
    shape,
):

    require(
        path.exists(),
        f"Missing array: {path}",
    )

    arr = np.load(
        path,
        mmap_mode="r",
    )

    require(
        tuple(arr.shape)
        == tuple(shape),
        (
            f"{path}: shape "
            f"{arr.shape} != {shape}"
        ),
    )

    return arr


print("=" * 145)
print(
    "E11_10A — FIXED-PROBE "
    "REPRESENTATION EXPORT LOCK"
)
print("=" * 145)


# =====================================================================
# 1. Frozen known sources
# =====================================================================

verify_sha(
    E11_FINAL_MANIFEST,
    EXPECTED[
        "e11_final_manifest"
    ],
    "E11 final endpoint manifest",
)

verify_sha(
    E11_SEMANTIC_LOCK,
    EXPECTED[
        "e11_semantic_lock"
    ],
    "E11 semantic lock",
)

verify_sha(
    E9_TRAINER,
    EXPECTED[
        "e9_trainer"
    ],
    "E9 final trainer",
)

verify_sha(
    E9_ATTACKER,
    EXPECTED[
        "e9_attacker"
    ],
    "E9 external attacker launcher",
)

verify_sha(
    E8_RUNNER,
    EXPECTED[
        "e8_runner"
    ],
    "corrected E8 attacker runner",
)

require(
    E9_EXPORTER.exists(),
    f"E9 exporter missing: {E9_EXPORTER}",
)

require(
    E9_WRAPPER.exists(),
    f"E9 wrapper missing: {E9_WRAPPER}",
)


e9_exporter_sha = sha256_file(
    E9_EXPORTER
)

e9_wrapper_sha = sha256_file(
    E9_WRAPPER
)


print("E11 FINAL MANIFEST          : PASS")
print("E11 SEMANTIC LOCK           : PASS")
print("E9 TRAINER SHA              : PASS")
print("E9 ATTACKER SHA             : PASS")
print("E8 CORRECTED RUNNER SHA     : PASS")
print("E9 EXPORTER                 : FOUND")
print("E9 FINAL-ZC WRAPPER         : FOUND")


# =====================================================================
# 2. Static exporter semantics
# =====================================================================

src = E9_EXPORTER.read_text()

required_fragments = [

    "def extract_zc(",

    "z_c = F.normalize(",

    "p=2",

    "dim=1",

    "ZC_FINAL_ADVV2_train.npy",

    "ZC_FINAL_ADVV2_val.npy",

    TRAIN_INDEX_SHA[:32],

    VAL_INDEX_SHA[:32],

    "legacy_test_used",

    "post_test_retuning",
]

for fragment in required_fragments:

    require(
        fragment in src,
        (
            "E9 exporter semantic fragment "
            f"missing: {fragment}"
        ),
    )


print("E9 NORMALIZED-ZC FLOW       : PASS")
print("E8 CACHE OUTPUT CONTRACT    : PASS")


# =====================================================================
# 3. Frozen index identity
# =====================================================================

train_idx_path = (
    REFERENCE
    / "train_indices.npy"
)

val_idx_path = (
    REFERENCE
    / "val_indices.npy"
)


require(
    sha256_file(
        train_idx_path
    )
    == TRAIN_INDEX_SHA,
    "Frozen train-index SHA mismatch.",
)

require(
    sha256_file(
        val_idx_path
    )
    == VAL_INDEX_SHA,
    "Frozen val-index SHA mismatch.",
)


train_idx = np.load(
    train_idx_path
)

val_idx = np.load(
    val_idx_path
)


require(
    train_idx.shape == (30000,),
    "Train indices != 30000.",
)

require(
    val_idx.shape == (10000,),
    "Val indices != 10000.",
)


for filename, shape in [

    (
        "train_persona_labels.npy",
        (30000,),
    ),

    (
        "val_persona_labels.npy",
        (10000,),
    ),

    (
        "train_content_labels.npy",
        (30000,),
    ),

    (
        "val_content_labels.npy",
        (10000,),
    ),
]:

    verify_array(
        REFERENCE / filename,
        shape,
    )


print("FIXED TRAIN INDICES         : 30000 PASS")
print("FIXED VAL INDICES           : 10000 PASS")
print("FIXED TRAIN INDEX SHA       : PASS")
print("FIXED VAL INDEX SHA         : PASS")
print("FIXED LABEL ARRAYS          : PASS")


# =====================================================================
# 4. Audit final 30 E11 ablation checkpoints
# =====================================================================

final_manifest = json.loads(
    E11_FINAL_MANIFEST.read_text()
)

rows = final_manifest.get(
    "endpoints"
)

require(
    isinstance(rows, list),
    "E11 endpoint list missing.",
)

require(
    len(rows) == 30,
    (
        "Expected 30 E11 ablation "
        f"endpoints; got {len(rows)}"
    ),
)


variant_counts = Counter()

ablation_rows = []


for row in rows:

    architecture = row[
        "architecture"
    ]

    seed = int(
        row[
            "seed"
        ]
    )

    variant = row[
        "variant"
    ]

    checkpoint = Path(
        row[
            "checkpoint"
        ]
    )


    require(
        architecture
        in ARCHITECTURES,
        (
            "Unexpected architecture: "
            f"{architecture}"
        ),
    )

    require(
        seed in SEEDS,
        f"Unexpected seed: {seed}",
    )

    require(
        variant in VARIANTS,
        (
            "Unexpected variant: "
            f"{variant}"
        ),
    )


    require(
        checkpoint.exists(),
        (
            "Missing final checkpoint: "
            f"{checkpoint}"
        ),
    )


    expected_checkpoint_sha = row.get(
        "checkpoint_sha256"
    )

    require(
        isinstance(
            expected_checkpoint_sha,
            str,
        )
        and
        len(
            expected_checkpoint_sha
        )
        == 64,
        (
            "Checkpoint SHA missing from "
            f"manifest: {architecture} "
            f"S{seed} {variant}"
        ),
    )


    require(
        sha256_file(
            checkpoint
        )
        == expected_checkpoint_sha,
        (
            "Checkpoint SHA mismatch: "
            f"{architecture} "
            f"S{seed} {variant}"
        ),
    )


    ckpt = torch_load(
        checkpoint
    )


    require(
        ckpt[
            "condition"
        ]
        == architecture,
        "Checkpoint architecture mismatch.",
    )

    require(
        int(
            ckpt[
                "seed"
            ]
        )
        == seed,
        "Checkpoint seed mismatch.",
    )

    require(
        int(
            ckpt[
                "epoch"
            ]
        )
        == 3,
        "Checkpoint epoch != 3.",
    )

    require(
        ckpt[
            "e11_ablation"
        ]
        == variant,
        "Checkpoint variant mismatch.",
    )

    require(
        ckpt.get(
            "legacy_test_used"
        )
        is False,
        "Legacy-test violation.",
    )

    require(
        ckpt.get(
            "validation_used_for_selection"
        )
        is False,
        "Validation-selection violation.",
    )

    require(
        ckpt.get(
            "post_test_retuning"
        )
        is False,
        "Post-test retuning violation.",
    )

    require(
        ckpt.get(
            "e11_semantic_lock_sha256"
        )
        == EXPECTED[
            "e11_semantic_lock"
        ],
        "E11 semantic provenance mismatch.",
    )


    required_keys = [
        "wp_state_dict",
        "content_extractor_state_dict",
        "gate_logits",
        "input_transform",
        "input_scale",
    ]

    for key in required_keys:

        require(
            key in ckpt,
            (
                f"{architecture} S{seed} "
                f"{variant}: missing {key}"
            ),
        )


    variant_counts[
        variant
    ] += 1


    ablation_rows.append({

        "architecture":
            architecture,

        "seed":
            seed,

        "variant":
            variant,

        "checkpoint":
            str(
                checkpoint
            ),

        "checkpoint_sha256":
            expected_checkpoint_sha,
    })


require(
    variant_counts
    == Counter({
        "NOADV": 6,
        "FIXEDCRITIC": 6,
        "NOREF": 6,
        "FROZENGATE": 6,
        "NONORM": 6,
    }),
    (
        "Variant endpoint counts invalid: "
        f"{variant_counts}"
    ),
)


print("E11 CHECKPOINTS             : 30/30 PASS")
print("NOADV                       : 6/6")
print("FIXEDCRITIC                 : 6/6")
print("NOREF                       : 6/6")
print("FROZENGATE                  : 6/6")
print("NONORM                      : 6/6")


# =====================================================================
# 5. Audit six existing E9 FULL fixed-probe caches
# =====================================================================

full_rows = []


for architecture in ARCHITECTURES:

    for seed in SEEDS:

        cache = (
            FULL_CACHE_ROOT
            / architecture
            / f"S{seed}"
        )

        require(
            cache.exists(),
            (
                "Missing canonical E9 FULL "
                f"cache: {cache}"
            ),
        )


        train = verify_array(
            cache
            / "ZC_FINAL_ADVV2_train.npy",
            (30000, 128),
        )

        val = verify_array(
            cache
            / "ZC_FINAL_ADVV2_val.npy",
            (10000, 128),
        )


        require(
            sha256_file(
                cache
                / "train_indices.npy"
            )
            == TRAIN_INDEX_SHA,
            (
                "FULL train-index SHA "
                "mismatch."
            ),
        )

        require(
            sha256_file(
                cache
                / "val_indices.npy"
            )
            == VAL_INDEX_SHA,
            (
                "FULL val-index SHA "
                "mismatch."
            ),
        )


        # Unit norm from actual cached representation.
        train_norms = np.linalg.norm(
            np.asarray(train),
            axis=1,
        )

        val_norms = np.linalg.norm(
            np.asarray(val),
            axis=1,
        )


        require(
            np.max(
                np.abs(
                    train_norms - 1.0
                )
            )
            <= 1e-4,
            "FULL train ZC norm failure.",
        )

        require(
            np.max(
                np.abs(
                    val_norms - 1.0
                )
            )
            <= 1e-4,
            "FULL val ZC norm failure.",
        )


        manifest_path = (
            cache
            / "cache_manifest.json"
        )

        require(
            manifest_path.exists(),
            (
                "FULL cache manifest "
                "missing."
            ),
        )

        cm = json.loads(
            manifest_path.read_text()
        )


        require(
            cm[
                "condition"
            ]
            == architecture,
            "FULL cache condition mismatch.",
        )

        require(
            int(
                cm[
                    "model_seed"
                ]
            )
            == seed,
            "FULL cache seed mismatch.",
        )

        require(
            cm.get(
                "legacy_test_used"
            )
            is False,
            "FULL cache legacy-test violation.",
        )

        require(
            cm.get(
                "validation_used_for_selection"
            )
            is False,
            (
                "FULL cache validation "
                "selection violation."
            ),
        )


        full_rows.append({

            "architecture":
                architecture,

            "seed":
                seed,

            "variant":
                "FULL",

            "cache_dir":
                str(
                    cache
                ),

            "cache_manifest":
                str(
                    manifest_path
                ),

            "cache_manifest_sha256":
                sha256_file(
                    manifest_path
                ),

            "checkpoint":
                cm[
                    "adaptive_checkpoint"
                ],

            "checkpoint_sha256":
                cm[
                    "adaptive_checkpoint_sha256"
                ],
        })


require(
    len(
        full_rows
    )
    == 6,
    "Expected six FULL caches.",
)


print("CANONICAL E9 FULL CACHES    : 6/6 PASS")
print("FULL CACHE REGENERATION     : FALSE")


# =====================================================================
# 6. Freeze export protocol
# =====================================================================

lock = {

    "experiment":
        "E11",

    "stage":
        "E11_10_FIXED_PROBE_EXPORT",

    "version":
        "V001",

    "status":
        "LOCKED",

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants":
        [
            "FULL",
            *VARIANTS,
        ],

    "total_representation_endpoints":
        36,

    "full_existing_e9_caches":
        6,

    "new_e11_ablation_caches":
        30,

    "final_representation":
        "L2_NORMALIZED_ZC",

    "zc_dimension":
        128,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        TRAIN_INDEX_SHA,

    "val_indices_sha256":
        VAL_INDEX_SHA,

    "e11_final_manifest":
        str(
            E11_FINAL_MANIFEST
        ),

    "e11_final_manifest_sha256":
        EXPECTED[
            "e11_final_manifest"
        ],

    "e11_semantic_lock_sha256":
        EXPECTED[
            "e11_semantic_lock"
        ],

    "e9_exporter":
        str(
            E9_EXPORTER
        ),

    "e9_exporter_sha256":
        e9_exporter_sha,

    "e9_trainer_sha256":
        EXPECTED[
            "e9_trainer"
        ],

    "e9_attacker_launcher_sha256":
        EXPECTED[
            "e9_attacker"
        ],

    "e9_final_zc_wrapper":
        str(
            E9_WRAPPER
        ),

    "e9_final_zc_wrapper_sha256":
        e9_wrapper_sha,

    "corrected_e8_runner_sha256":
        EXPECTED[
            "e8_runner"
        ],

    "full_cache_regenerated":
        False,

    "validation_used_for_selection":
        False,

    "legacy_test_used":
        False,

    "post_test_retuning":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "full_endpoints":
        full_rows,

    "ablation_endpoints":
        ablation_rows,
}


OUT.write_text(
    json.dumps(
        lock,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


out_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{out_sha}  {OUT.name}\n"
)


print()
print("=" * 145)
print(
    "E11_10A FINAL EXPORT LOCK"
)
print("=" * 145)

print(
    "REPRESENTATION ENDPOINTS   : 36"
)

print(
    "EXISTING FULL CACHES       : 6"
)

print(
    "NEW ABLATION CACHES        : 30"
)

print(
    "REPRESENTATION             : NORMALIZED ZC"
)

print(
    "DIMENSION                  : 128"
)

print(
    "FIXED TRAIN               : 30000"
)

print(
    "FIXED VAL                 : 10000"
)

print(
    "FULL REGENERATED          : FALSE"
)

print(
    "VALIDATION SELECTION      : FALSE"
)

print(
    "LEGACY TEST               : FALSE"
)

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(out_sha)

print()
print("=" * 145)
print(
    "FINAL: E11_10A FIXED-PROBE "
    "EXPORT LOCK PASS"
)
print("=" * 145)
