#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

import numpy as np
import torch


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = (
    ROOT
    / "tai_experiments"
)

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)

EXPORT_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_10A_FIXED_PROBE_EXPORT_LOCK_V001.json"
)

CACHE_ROOT = (
    E11
    / "05_CACHE"
    / "E11_10B_FIXED_PROBE_ABLATION_ZC_V001"
)

FINAL_MANIFEST = (
    E11
    / "05_CACHE"
    / "E11_10B_ALL36_FIXED_PROBE_CACHE_MANIFEST_V001.json"
)


EXPECTED_EXPORT_LOCK_SHA = (
    "96b86d6831e082ea835643c6b0761d91"
    "aa83aba52d6f798bd24104be0d4dd8d1"
)


# ======================================================================
# HELPERS
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(
            message
        )


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(
                block
            )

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


def import_module_from_path(
    module_name,
    path,
):

    spec = (
        importlib.util
        .spec_from_file_location(
            module_name,
            path,
        )
    )

    require(
        spec is not None,
        (
            "Could not create module "
            f"spec: {path}"
        ),
    )

    require(
        spec.loader
        is not None,
        (
            "Module loader missing: "
            f"{path}"
        ),
    )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


def check_unit_norm(
    array,
    name,
):

    norms = (
        np.linalg.norm(
            np.asarray(
                array
            ),
            axis=1,
        )
    )

    max_error = float(
        np.max(
            np.abs(
                norms - 1.0
            )
        )
    )

    require(
        max_error <= 1e-4,
        (
            f"{name}: unit-norm "
            f"failure. "
            f"max_error={max_error}"
        ),
    )

    return (
        float(
            norms.mean()
        ),
        float(
            norms.std()
        ),
        max_error,
    )


# ======================================================================
# FREEZE E11_10A
# ======================================================================

require(
    EXPORT_LOCK.exists(),
    (
        "Missing export lock: "
        f"{EXPORT_LOCK}"
    ),
)

actual_export_lock_sha = (
    sha256_file(
        EXPORT_LOCK
    )
)

require(
    actual_export_lock_sha
    == EXPECTED_EXPORT_LOCK_SHA,
    (
        "E11_10A export-lock SHA "
        "mismatch.\n"
        f"actual={actual_export_lock_sha}\n"
        f"expected={EXPECTED_EXPORT_LOCK_SHA}"
    ),
)


lock = json.loads(
    EXPORT_LOCK.read_text()
)


require(
    lock[
        "status"
    ]
    == "LOCKED",
    "Export lock is not LOCKED.",
)

require(
    int(
        lock[
            "total_representation_endpoints"
        ]
    )
    == 36,
    "Expected 36 total endpoints.",
)

require(
    int(
        lock[
            "new_e11_ablation_caches"
        ]
    )
    == 30,
    "Expected 30 new caches.",
)

require(
    int(
        lock[
            "full_existing_e9_caches"
        ]
    )
    == 6,
    "Expected six FULL caches.",
)


# ======================================================================
# LOAD CANONICAL E9 EXPORTER
# ======================================================================

E9_EXPORTER = Path(
    lock[
        "e9_exporter"
    ]
)

require(
    E9_EXPORTER.exists(),
    (
        "Canonical E9 exporter "
        f"missing: {E9_EXPORTER}"
    ),
)

require(
    sha256_file(
        E9_EXPORTER
    )
    == lock[
        "e9_exporter_sha256"
    ],
    "Canonical E9 exporter SHA changed.",
)


e9_export = (
    import_module_from_path(
        "e11_e9_19_exporter",
        E9_EXPORTER,
    )
)


# Load the exact E9_16 implementation
# used by canonical E9_19.
e9 = (
    e9_export
    .load_e9_16()
)


require(
    sha256_file(
        Path(
            e9_export.TRAINER_PATH
        )
    )
    == lock[
        "e9_trainer_sha256"
    ],
    (
        "E9 trainer loaded by exporter "
        "does not match frozen trainer SHA."
    ),
)


# ======================================================================
# FIXED POPULATION
# ======================================================================

reference = Path(
    e9_export.REFERENCE
)

TRAIN_INDEX_SHA = (
    lock[
        "train_indices_sha256"
    ]
)

VAL_INDEX_SHA = (
    lock[
        "val_indices_sha256"
    ]
)


train_idx_source = (
    reference
    / "train_indices.npy"
)

val_idx_source = (
    reference
    / "val_indices.npy"
)


require(
    sha256_file(
        train_idx_source
    )
    == TRAIN_INDEX_SHA,
    "Source train-index SHA mismatch.",
)

require(
    sha256_file(
        val_idx_source
    )
    == VAL_INDEX_SHA,
    "Source val-index SHA mismatch.",
)


train_indices = (
    np.load(
        train_idx_source
    )
    .astype(
        np.int64,
        copy=False,
    )
)

val_indices = (
    np.load(
        val_idx_source
    )
    .astype(
        np.int64,
        copy=False,
    )
)


require(
    train_indices.shape
    == (30000,),
    "Train index shape != 30000.",
)

require(
    val_indices.shape
    == (10000,),
    "Val index shape != 10000.",
)


label_names = [

    "train_persona_labels.npy",
    "val_persona_labels.npy",

    "train_content_labels.npy",
    "val_content_labels.npy",
]


reference_labels = {}


for name in label_names:

    path = (
        reference / name
    )

    require(
        path.exists(),
        (
            f"Missing fixed label "
            f"array: {path}"
        ),
    )

    reference_labels[
        name
    ] = np.load(
        path
    )


require(
    reference_labels[
        "train_persona_labels.npy"
    ].shape
    == (30000,),
    "Bad train persona labels.",
)

require(
    reference_labels[
        "val_persona_labels.npy"
    ].shape
    == (10000,),
    "Bad val persona labels.",
)

require(
    reference_labels[
        "train_content_labels.npy"
    ].shape
    == (30000,),
    "Bad train content labels.",
)

require(
    reference_labels[
        "val_content_labels.npy"
    ].shape
    == (10000,),
    "Bad val content labels.",
)


# ======================================================================
# DEVICE
# ======================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ======================================================================
# CACHE VERIFICATION
# ======================================================================

def verify_cache(
    out_dir,
    endpoint,
):

    expected_files = {

        "train_indices.npy":
            (30000,),

        "val_indices.npy":
            (10000,),

        "train_persona_labels.npy":
            (30000,),

        "val_persona_labels.npy":
            (10000,),

        "train_content_labels.npy":
            (30000,),

        "val_content_labels.npy":
            (10000,),

        "ZC_FINAL_ADVV2_RAW_train.npy":
            (30000, 128),

        "ZC_FINAL_ADVV2_RAW_val.npy":
            (10000, 128),

        "ZC_FINAL_ADVV2_train.npy":
            (30000, 128),

        "ZC_FINAL_ADVV2_val.npy":
            (10000, 128),
    }


    for name, shape in (
        expected_files.items()
    ):

        path = (
            out_dir
            / name
        )

        require(
            path.exists(),
            (
                "Missing exported file: "
                f"{path}"
            ),
        )

        arr = np.load(
            path,
            mmap_mode="r",
        )

        require(
            tuple(
                arr.shape
            )
            == tuple(
                shape
            ),
            (
                f"{path}: "
                f"{arr.shape} != {shape}"
            ),
        )


    require(
        sha256_file(
            out_dir
            / "train_indices.npy"
        )
        == TRAIN_INDEX_SHA,
        "Exported train-index SHA mismatch.",
    )

    require(
        sha256_file(
            out_dir
            / "val_indices.npy"
        )
        == VAL_INDEX_SHA,
        "Exported val-index SHA mismatch.",
    )


    # Exact label identity.
    for name in label_names:

        a = np.load(
            reference
            / name
        )

        b = np.load(
            out_dir
            / name
        )

        require(
            np.array_equal(
                a,
                b,
            ),
            (
                f"Fixed label mismatch: "
                f"{name}"
            ),
        )


    z_train = np.load(
        out_dir
        / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    z_val = np.load(
        out_dir
        / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )


    train_norm = (
        check_unit_norm(
            z_train,
            "train ZC",
        )
    )

    val_norm = (
        check_unit_norm(
            z_val,
            "val ZC",
        )
    )


    cache_manifest_path = (
        out_dir
        / "cache_manifest.json"
    )

    require(
        cache_manifest_path.exists(),
        (
            "Missing cache manifest: "
            f"{cache_manifest_path}"
        ),
    )


    cm = json.loads(
        cache_manifest_path.read_text()
    )


    require(
        cm[
            "architecture"
        ]
        == endpoint[
            "architecture"
        ],
        "Cache architecture mismatch.",
    )

    require(
        int(
            cm[
                "seed"
            ]
        )
        == int(
            endpoint[
                "seed"
            ]
        ),
        "Cache seed mismatch.",
    )

    require(
        cm[
            "variant"
        ]
        == endpoint[
            "variant"
        ],
        "Cache variant mismatch.",
    )

    require(
        cm[
            "checkpoint_sha256"
        ]
        == endpoint[
            "checkpoint_sha256"
        ],
        "Cache parent checkpoint SHA mismatch.",
    )

    require(
        cm[
            "e11_10a_export_lock_sha256"
        ]
        == EXPECTED_EXPORT_LOCK_SHA,
        "Cache export-lock SHA mismatch.",
    )

    require(
        cm[
            "e9_exporter_sha256"
        ]
        == lock[
            "e9_exporter_sha256"
        ],
        "Cache E9 exporter SHA mismatch.",
    )

    require(
        cm[
            "legacy_test_used"
        ]
        is False,
        "Cache legacy-test flag TRUE.",
    )

    require(
        cm[
            "validation_used_for_selection"
        ]
        is False,
        (
            "Cache validation-selection "
            "flag TRUE."
        ),
    )

    require(
        cm[
            "post_test_retuning"
        ]
        is False,
        "Cache post-test-retuning TRUE.",
    )


    return {

        "cache_dir":
            str(
                out_dir
            ),

        "cache_manifest":
            str(
                cache_manifest_path
            ),

        "cache_manifest_sha256":
            sha256_file(
                cache_manifest_path
            ),

        "zc_train_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_train.npy"
            ),

        "zc_val_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_val.npy"
            ),

        "train_norm_mean":
            train_norm[0],

        "train_norm_max_error":
            train_norm[2],

        "val_norm_mean":
            val_norm[0],

        "val_norm_max_error":
            val_norm[2],
    }


# ======================================================================
# EXPORT ONE ABLATION ENDPOINT
# ======================================================================

def export_endpoint(
    endpoint,
):

    architecture = (
        endpoint[
            "architecture"
        ]
    )

    seed = int(
        endpoint[
            "seed"
        ]
    )

    variant = (
        endpoint[
            "variant"
        ]
    )

    checkpoint_path = Path(
        endpoint[
            "checkpoint"
        ]
    )

    checkpoint_sha = (
        endpoint[
            "checkpoint_sha256"
        ]
    )


    out_dir = (
        CACHE_ROOT
        / architecture
        / f"S{seed}"
        / variant
    )


    print()
    print(
        "=" * 145
    )

    print(
        f"[{architecture} | "
        f"S{seed} | {variant}]"
    )

    print(
        "=" * 145
    )


    # ----------------------------------------------------------
    # Resume only when complete and audited.
    # ----------------------------------------------------------

    if (
        out_dir.exists()
        and
        (
            out_dir
            / "cache_manifest.json"
        ).exists()
    ):

        try:

            result = (
                verify_cache(
                    out_dir,
                    endpoint,
                )
            )

            print(
                "  EXISTING CACHE AUDIT: PASS"
            )

            return {
                **endpoint,
                **result,
                "status":
                    "AUDITED_EXISTING",
            }

        except Exception as exc:

            raise RuntimeError(
                (
                    "Existing cache failed "
                    "verification; refusing "
                    "overwrite:\n"
                    f"{out_dir}\n"
                    f"{exc}"
                )
            )


    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    existing = list(
        out_dir.iterdir()
    )

    require(
        len(existing) == 0,
        (
            "Non-empty partial cache "
            "directory detected; "
            "refusing overwrite:\n"
            f"{out_dir}\n"
            f"{existing}"
        ),
    )


    # ----------------------------------------------------------
    # Parent checkpoint provenance
    # ----------------------------------------------------------

    require(
        checkpoint_path.exists(),
        (
            "Checkpoint missing: "
            f"{checkpoint_path}"
        ),
    )

    require(
        sha256_file(
            checkpoint_path
        )
        == checkpoint_sha,
        (
            "Checkpoint SHA mismatch: "
            f"{checkpoint_path}"
        ),
    )


    ckpt = torch_load(
        checkpoint_path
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
        "Post-test-retuning violation.",
    )


    # ----------------------------------------------------------
    # Exact canonical E9_19 model reconstruction
    # ----------------------------------------------------------

    wp = torch.nn.Linear(
        768,
        128,
        bias=False,
    )

    content_extractor = (
        e9.ContentExtractor()
    )


    e9.load_by_unique_shape(
        wp,
        ckpt[
            "wp_state_dict"
        ],
        "Wp",
    )

    e9.load_by_unique_shape(
        content_extractor,
        ckpt[
            "content_extractor_state_dict"
        ],
        "ContentExtractor",
    )


    gate_logits = (
        ckpt[
            "gate_logits"
        ]
        .detach()
        .clone()
        .float()
        .to(
            device
        )
    )


    wp.to(
        device
    )

    content_extractor.to(
        device
    )


    wp.eval()
    content_extractor.eval()


    for p in (
        wp.parameters()
    ):

        p.requires_grad = False


    for p in (
        content_extractor
        .parameters()
    ):

        p.requires_grad = False


    mode = (
        ckpt[
            "input_transform"
        ]
    )

    input_scale = (
        e9.scalarize_scale(
            ckpt[
                "input_scale"
            ]
        )
    )


    # ----------------------------------------------------------
    # Exact architecture-specific frozen H cache
    # ----------------------------------------------------------

    h_train_path = (
        e9.CACHE_PATHS[
            architecture
        ][
            "train"
        ]
    )

    h_val_path = (
        e9.CACHE_PATHS[
            architecture
        ][
            "val"
        ]
    )


    require(
        h_train_path.exists(),
        (
            "Frozen H train missing: "
            f"{h_train_path}"
        ),
    )

    require(
        h_val_path.exists(),
        (
            "Frozen H val missing: "
            f"{h_val_path}"
        ),
    )


    # ----------------------------------------------------------
    # Exact canonical E9_19 representation extraction
    # ----------------------------------------------------------

    (
        zraw_train,
        z_train,
    ) = (
        e9_export.extract_zc(
            h_train_path,
            train_indices,
            mode,
            input_scale,
            wp,
            content_extractor,
            gate_logits,
            device,
        )
    )


    (
        zraw_val,
        z_val,
    ) = (
        e9_export.extract_zc(
            h_val_path,
            val_indices,
            mode,
            input_scale,
            wp,
            content_extractor,
            gate_logits,
            device,
        )
    )


    require(
        zraw_train.shape
        == (30000, 128),
        (
            "Bad raw train ZC shape: "
            f"{zraw_train.shape}"
        ),
    )

    require(
        zraw_val.shape
        == (10000, 128),
        (
            "Bad raw val ZC shape: "
            f"{zraw_val.shape}"
        ),
    )

    require(
        z_train.shape
        == (30000, 128),
        (
            "Bad normalized train ZC "
            f"shape: {z_train.shape}"
        ),
    )

    require(
        z_val.shape
        == (10000, 128),
        (
            "Bad normalized val ZC "
            f"shape: {z_val.shape}"
        ),
    )


    for name, array in [

        (
            "zraw_train",
            zraw_train,
        ),

        (
            "zraw_val",
            zraw_val,
        ),

        (
            "z_train",
            z_train,
        ),

        (
            "z_val",
            z_val,
        ),
    ]:

        require(
            np.all(
                np.isfinite(
                    array
                )
            ),
            (
                "Non-finite representation: "
                f"{name}"
            ),
        )


    train_norm = (
        check_unit_norm(
            z_train,
            "train normalized ZC",
        )
    )

    val_norm = (
        check_unit_norm(
            z_val,
            "val normalized ZC",
        )
    )


    # ----------------------------------------------------------
    # Save fixed population arrays
    #
    # Use canonical E9_19 np.save behavior.
    # ----------------------------------------------------------

    np.save(
        out_dir
        / "train_indices.npy",
        train_indices,
    )

    np.save(
        out_dir
        / "val_indices.npy",
        val_indices,
    )


    for name in label_names:

        np.save(
            out_dir
            / name,
            reference_labels[
                name
            ],
        )


    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_RAW_train.npy",
        zraw_train,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_RAW_val.npy",
        zraw_val,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_train.npy",
        z_train,
    )

    np.save(
        out_dir
        / "ZC_FINAL_ADVV2_val.npy",
        z_val,
    )


    # ----------------------------------------------------------
    # Exact fixed-index identity after save
    # ----------------------------------------------------------

    require(
        sha256_file(
            out_dir
            / "train_indices.npy"
        )
        == TRAIN_INDEX_SHA,
        (
            "Saved train-index SHA "
            "changed."
        ),
    )

    require(
        sha256_file(
            out_dir
            / "val_indices.npy"
        )
        == VAL_INDEX_SHA,
        (
            "Saved val-index SHA "
            "changed."
        ),
    )


    # ----------------------------------------------------------
    # Endpoint cache manifest
    # ----------------------------------------------------------

    cache_manifest = {

        "experiment":
            "E11",

        "stage":
            "E11_10B_FIXED_PROBE_ABLATION_ZC",

        "version":
            "V001",

        "architecture":
            architecture,

        "seed":
            seed,

        "variant":
            variant,

        "checkpoint":
            str(
                checkpoint_path
            ),

        "checkpoint_sha256":
            checkpoint_sha,

        "e11_10a_export_lock":
            str(
                EXPORT_LOCK
            ),

        "e11_10a_export_lock_sha256":
            EXPECTED_EXPORT_LOCK_SHA,

        "e9_exporter":
            str(
                E9_EXPORTER
            ),

        "e9_exporter_sha256":
            lock[
                "e9_exporter_sha256"
            ],

        "e9_trainer_sha256":
            lock[
                "e9_trainer_sha256"
            ],

        "representation_flow":
            (
                "canonical_E9_19_"
                "extract_zc"
            ),

        "representation":
            "L2_NORMALIZED_ZC",

        "raw_representation_saved":
            True,

        "zc_dimension":
            128,

        "input_transform":
            str(
                mode
            ),

        "input_scale":
            float(
                input_scale
            ),

        "h_train_path":
            str(
                h_train_path
            ),

        "h_val_path":
            str(
                h_val_path
            ),

        "train_samples":
            30000,

        "val_samples":
            10000,

        "train_indices_sha256":
            TRAIN_INDEX_SHA,

        "val_indices_sha256":
            VAL_INDEX_SHA,

        "zc_train_shape":
            list(
                z_train.shape
            ),

        "zc_val_shape":
            list(
                z_val.shape
            ),

        "zc_raw_train_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_RAW_train.npy"
            ),

        "zc_raw_val_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_RAW_val.npy"
            ),

        "zc_train_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_train.npy"
            ),

        "zc_val_sha256":
            sha256_file(
                out_dir
                / "ZC_FINAL_ADVV2_val.npy"
            ),

        "train_norm_mean":
            train_norm[0],

        "train_norm_std":
            train_norm[1],

        "train_norm_max_error":
            train_norm[2],

        "val_norm_mean":
            val_norm[0],

        "val_norm_std":
            val_norm[1],

        "val_norm_max_error":
            val_norm[2],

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

        "project2_used":
            False,

        "old_e10_used":
            False,
    }


    cache_manifest_path = (
        out_dir
        / "cache_manifest.json"
    )


    cache_manifest_path.write_text(
        json.dumps(
            cache_manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


    # ----------------------------------------------------------
    # Full post-write audit
    # ----------------------------------------------------------

    result = (
        verify_cache(
            out_dir,
            endpoint,
        )
    )


    print(
        "  PASS"
        f" | transform={mode}"
        f" | train={z_train.shape}"
        f" | val={z_val.shape}"
        f" | norm="
        f"{train_norm[0]:.6f}/"
        f"{val_norm[0]:.6f}"
    )


    # ----------------------------------------------------------
    # Release memory
    # ----------------------------------------------------------

    del (
        ckpt,
        wp,
        content_extractor,
        gate_logits,
        zraw_train,
        zraw_val,
        z_train,
        z_val,
    )


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


    return {

        **endpoint,
        **result,

        "status":
            "EXPORTED_AND_AUDITED",
    }


# ======================================================================
# PREFLIGHT
# ======================================================================

print("=" * 150)
print(
    "E11_10B — EXPORT FIXED-PROBE "
    "CURRENT ADV-v2 ABLATION ZC"
)
print("=" * 150)

print(
    "E11_10A LOCK SHA           : PASS"
)

print(
    "CANONICAL EXPORTER SHA     : PASS"
)

print(
    "CANONICAL E9 TRAINER SHA   : PASS"
)

print(
    "REPRESENTATION FLOW        : E9_19.extract_zc"
)

print(
    "DEVICE                     :",
    device,
)

print(
    "FIXED TRAIN SAMPLES        : 30000"
)

print(
    "FIXED VAL SAMPLES          : 10000"
)

print(
    "OUTPUT DIMENSION           : 128"
)

print(
    "FULL CACHES REGENERATED    : FALSE"
)

print(
    "LEGACY TEST USED           : FALSE"
)

print("=" * 150)


# ======================================================================
# EXPORT ALL 30 E11 ABLATIONS
# ======================================================================

ablation_endpoints = (
    lock[
        "ablation_endpoints"
    ]
)


require(
    isinstance(
        ablation_endpoints,
        list,
    ),
    "Ablation endpoint list invalid.",
)

require(
    len(
        ablation_endpoints
    )
    == 30,
    (
        "Expected 30 ablation endpoints."
    ),
)


CACHE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


new_rows = []


for index, endpoint in enumerate(
    ablation_endpoints,
    start=1,
):

    print()
    print(
        f"[{index:02d}/30] "
        f"{endpoint['architecture']} "
        f"S{endpoint['seed']} "
        f"{endpoint['variant']}"
    )

    result = (
        export_endpoint(
            endpoint
        )
    )

    new_rows.append(
        result
    )


require(
    len(
        new_rows
    )
    == 30,
    "30 exports did not complete.",
)


# ======================================================================
# RE-AUDIT SIX EXISTING FULL CACHES FROM LOCK
# ======================================================================

full_rows = []


for endpoint in (
    lock[
        "full_endpoints"
    ]
):

    architecture = (
        endpoint[
            "architecture"
        ]
    )

    seed = int(
        endpoint[
            "seed"
        ]
    )

    cache_dir = Path(
        endpoint[
            "cache_dir"
        ]
    )


    require(
        cache_dir.exists(),
        (
            "Canonical FULL cache "
            f"missing: {cache_dir}"
        ),
    )


    for name, shape in [

        (
            "train_indices.npy",
            (30000,),
        ),

        (
            "val_indices.npy",
            (10000,),
        ),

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

        (
            "ZC_FINAL_ADVV2_train.npy",
            (30000, 128),
        ),

        (
            "ZC_FINAL_ADVV2_val.npy",
            (10000, 128),
        ),
    ]:

        arr = np.load(
            cache_dir
            / name,
            mmap_mode="r",
        )

        require(
            tuple(
                arr.shape
            )
            == shape,
            (
                f"FULL cache bad shape: "
                f"{architecture} "
                f"S{seed} {name}"
            ),
        )


    require(
        sha256_file(
            cache_dir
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
            cache_dir
            / "val_indices.npy"
        )
        == VAL_INDEX_SHA,
        (
            "FULL val-index SHA "
            "mismatch."
        ),
    )


    z_train = np.load(
        cache_dir
        / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    z_val = np.load(
        cache_dir
        / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )


    train_norm = (
        check_unit_norm(
            z_train,
            (
                f"FULL {architecture} "
                f"S{seed} train"
            ),
        )
    )

    val_norm = (
        check_unit_norm(
            z_val,
            (
                f"FULL {architecture} "
                f"S{seed} val"
            ),
        )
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
                cache_dir
            ),

        "cache_manifest":
            endpoint[
                "cache_manifest"
            ],

        "cache_manifest_sha256":
            endpoint[
                "cache_manifest_sha256"
            ],

        "checkpoint":
            endpoint[
                "checkpoint"
            ],

        "checkpoint_sha256":
            endpoint[
                "checkpoint_sha256"
            ],

        "train_norm_mean":
            train_norm[0],

        "val_norm_mean":
            val_norm[0],

        "source":
            "E9_CANONICAL_FULL_CACHE",

        "status":
            "AUDITED_REUSED",
    })


require(
    len(
        full_rows
    )
    == 6,
    "Six FULL cache audits required.",
)


# ======================================================================
# FINAL 36-ENDPOINT CACHE MANIFEST
# ======================================================================

all_rows = [
    *full_rows,
]


for row in new_rows:

    all_rows.append({

        **row,

        "source":
            "E11_10B_NEW_ABLATION_CACHE",
    })


require(
    len(
        all_rows
    )
    == 36,
    (
        f"Expected 36 cache endpoints; "
        f"got {len(all_rows)}"
    ),
)


key_set = {

    (
        row[
            "architecture"
        ],
        int(
            row[
                "seed"
            ]
        ),
        row[
            "variant"
        ],
    )

    for row in all_rows
}


require(
    len(
        key_set
    )
    == 36,
    "Duplicate cache endpoints detected.",
)


final_manifest = {

    "experiment":
        "E11",

    "stage":
        "E11_10B_ALL36_FIXED_PROBE_CACHES",

    "version":
        "V001",

    "status":
        "COMPLETE",

    "e11_10a_export_lock":
        str(
            EXPORT_LOCK
        ),

    "e11_10a_export_lock_sha256":
        EXPECTED_EXPORT_LOCK_SHA,

    "e9_exporter":
        str(
            E9_EXPORTER
        ),

    "e9_exporter_sha256":
        lock[
            "e9_exporter_sha256"
        ],

    "e9_trainer_sha256":
        lock[
            "e9_trainer_sha256"
        ],

    "representation":
        "L2_NORMALIZED_ZC",

    "representation_dimension":
        128,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        TRAIN_INDEX_SHA,

    "val_indices_sha256":
        VAL_INDEX_SHA,

    "architectures":
        [
            "GPT2_DECODER_ONLY",
            "BART_ENCODER_SIDE",
        ],

    "seeds":
        [
            42,
            43,
            44,
        ],

    "variants":
        [
            "FULL",
            "NOADV",
            "FIXEDCRITIC",
            "NOREF",
            "FROZENGATE",
            "NONORM",
        ],

    "total_cache_endpoints":
        36,

    "canonical_full_caches_reused":
        6,

    "new_ablation_caches":
        30,

    "legacy_test_used":
        False,

    "validation_used_for_selection":
        False,

    "post_test_retuning":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "project2_used":
        False,

    "old_e10_used":
        False,

    "endpoints":
        all_rows,
}


FINAL_MANIFEST.write_text(
    json.dumps(
        final_manifest,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


final_manifest_sha = (
    sha256_file(
        FINAL_MANIFEST
    )
)


FINAL_MANIFEST.with_suffix(
    ".sha256"
).write_text(
    (
        f"{final_manifest_sha}  "
        f"{FINAL_MANIFEST.name}\n"
    )
)


# ======================================================================
# FINAL
# ======================================================================

print()
print("=" * 150)
print(
    "E11_10B FINAL FIXED-PROBE "
    "CACHE AUDIT"
)
print("=" * 150)

print(
    "TOTAL REPRESENTATION CACHES : 36/36"
)

print(
    "E9 FULL CACHES REUSED        : 6/6"
)

print(
    "E11 ABLATION CACHES          : 30/30"
)

print(
    "GPT2 CACHES                  : 18/18"
)

print(
    "BART CACHES                  : 18/18"
)

print(
    "REPRESENTATION               : L2-NORMALIZED ZC"
)

print(
    "DIMENSION                    : 128"
)

print(
    "FIXED TRAIN                  : 30000"
)

print(
    "FIXED VAL                    : 10000"
)

print(
    "TRAIN INDEX SHA              : PASS"
)

print(
    "VAL INDEX SHA                : PASS"
)

print(
    "FULL REGENERATED             : FALSE"
)

print(
    "VALIDATION SELECTION         : FALSE"
)

print(
    "LEGACY TEST                  : FALSE"
)

print(
    "PROJECT2 USED                : FALSE"
)

print(
    "OLD E10 USED                 : FALSE"
)

print()
print(
    "FINAL CACHE MANIFEST:"
)

print(
    FINAL_MANIFEST
)

print()
print(
    "FINAL CACHE MANIFEST SHA256:"
)

print(
    final_manifest_sha
)

print()
print("=" * 150)
print(
    "FINAL: E11_10B ALL 36 "
    "FIXED-PROBE CACHES PASS"
)
print("=" * 150)
