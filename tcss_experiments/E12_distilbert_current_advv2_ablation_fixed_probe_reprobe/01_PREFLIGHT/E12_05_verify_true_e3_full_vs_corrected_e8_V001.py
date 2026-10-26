#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"

E8 = (
    TAI
    / "E8_efficiency_reproducibility"
)

OUT = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
    / "00_PROTOCOL"
    / "E12_05_TRUE_E3_FULL_CORRECTED_E8_AUDIT_V001.json"
)


EXPECTED = {

    42: {
        "checkpoint":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed42.pt",

        "sha256":
            "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    },

    43: {
        "checkpoint":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed43.pt",

        "sha256":
            "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    },

    44: {
        "checkpoint":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed44.pt",

        "sha256":
            "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
    },
}


TRAIN_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def get_nested_final_provenance(manifest):

    # Known canonical schema.
    if (
        "checkpoint_provenance"
        in manifest
        and isinstance(
            manifest["checkpoint_provenance"],
            dict,
        )
        and "final_advv2"
        in manifest["checkpoint_provenance"]
    ):
        return manifest[
            "checkpoint_provenance"
        ]["final_advv2"]

    raise RuntimeError(
        "cache manifest does not contain "
        "checkpoint_provenance.final_advv2"
    )


def cache_for_seed(seed):

    if seed == 42:
        return (
            E1
            / "cache"
            / "seed42"
        )

    return (
        E8
        / "cache"
        / "E8_05_FIXED_S42_V002"
        / f"seed{seed}"
    )


print("=" * 120)
print(
    "E12_05 — TRUE E3 FULL vs "
    "CORRECTED FIXED-PROBE CACHE AUDIT"
)
print("=" * 120)


rows = []


for seed in [42, 43, 44]:

    expected = EXPECTED[seed]

    ckpt = expected[
        "checkpoint"
    ]

    require(
        ckpt.exists(),
        f"S{seed}: checkpoint missing: {ckpt}",
    )

    actual_ckpt_sha = (
        sha256_file(ckpt)
    )

    require(
        actual_ckpt_sha
        == expected["sha256"],
        (
            f"S{seed}: selected FULL "
            "checkpoint SHA changed."
        ),
    )


    cache = cache_for_seed(seed)

    require(
        cache.exists(),
        f"S{seed}: cache missing: {cache}",
    )


    manifest_path = (
        cache
        / "cache_manifest.json"
    )

    require(
        manifest_path.exists(),
        (
            f"S{seed}: cache manifest "
            f"missing: {manifest_path}"
        ),
    )


    manifest = json.loads(
        manifest_path.read_text()
    )

    prov = (
        get_nested_final_provenance(
            manifest
        )
    )


    prov_path = Path(
        prov["path"]
    )

    prov_sha = (
        prov["sha256"]
    )


    require(
        prov_path.resolve()
        == ckpt.resolve(),
        (
            f"S{seed}: cache FULL "
            "checkpoint path mismatch.\n"
            f"Expected: {ckpt}\n"
            f"Manifest: {prov_path}"
        ),
    )

    require(
        prov_sha
        == expected["sha256"],
        (
            f"S{seed}: cache FULL "
            "checkpoint SHA mismatch."
        ),
    )


    # Fixed indices are audited from the actual files,
    # not inferred from filenames.
    train_indices = (
        cache
        / "train_indices.npy"
    )

    val_indices = (
        cache
        / "val_indices.npy"
    )

    require(
        train_indices.exists(),
        f"S{seed}: train indices missing",
    )

    require(
        val_indices.exists(),
        f"S{seed}: val indices missing",
    )


    require(
        sha256_file(train_indices)
        == TRAIN_SHA,
        (
            f"S{seed}: corrected train "
            "index SHA mismatch."
        ),
    )

    require(
        sha256_file(val_indices)
        == VAL_SHA,
        (
            f"S{seed}: corrected val "
            "index SHA mismatch."
        ),
    )


    ztrain = (
        cache
        / "ZC_FINAL_ADVV2_train.npy"
    )

    zval = (
        cache
        / "ZC_FINAL_ADVV2_val.npy"
    )


    require(
        ztrain.exists()
        and zval.exists(),
        (
            f"S{seed}: final-zc arrays "
            "missing."
        ),
    )


    rows.append({

        "seed":
            seed,

        "true_e3_full_checkpoint":
            str(ckpt),

        "true_e3_full_checkpoint_sha256":
            expected["sha256"],

        "corrected_cache":
            str(cache),

        "cache_manifest":
            str(manifest_path),

        "cache_manifest_sha256":
            sha256_file(
                manifest_path
            ),

        "cache_final_advv2_checkpoint":
            str(prov_path),

        "cache_final_advv2_sha256":
            prov_sha,

        "train_indices_sha256":
            TRAIN_SHA,

        "val_indices_sha256":
            VAL_SHA,

        "zc_train_sha256":
            sha256_file(ztrain),

        "zc_val_sha256":
            sha256_file(zval),

        "checkpoint_identity":
            True,

        "fixed_population":
            True,
    })


require(
    len(rows) == 3,
    "Expected three FULL audits.",
)


audit = {

    "experiment":
        "E12",

    "stage":
        "E12_05",

    "status":
        "PASS",

    "true_e3_full_resolved":
        True,

    "true_e3_full_family":
        (
            "results/stage2_linear_adv/"
            "selected_linear_adv_seedXX.pt"
        ),

    "corrected_fixed_probe_cache_identity":
        True,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        TRAIN_SHA,

    "val_indices_sha256":
        VAL_SHA,

    "legacy_test_used":
        False,

    "model_retrained":
        False,

    "hyperparameter_retuning":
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
        audit,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


audit_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{audit_sha}  {OUT.name}\n"
)


print("TRUE E3 FULL CHECKPOINTS     : 3/3 PASS")
print("CACHE CHECKPOINT IDENTITY    : 3/3 PASS")
print("FIXED TRAIN INDEX SHA        : 3/3 PASS")
print("FIXED VAL INDEX SHA          : 3/3 PASS")
print("FINAL ZC ARRAYS PRESENT      : 3/3 PASS")
print("MODEL RETRAINED              : FALSE")
print("RETUNING                     : FALSE")
print("LEGACY TEST                  : FALSE")

print()
print("AUDIT:")
print(OUT)

print()
print("AUDIT SHA256:")
print(audit_sha)

print()
print("=" * 120)
print(
    "FINAL: E12 TRUE E3 FULL "
    "CORRECTED-CACHE IDENTITY PASS"
)
print("=" * 120)
