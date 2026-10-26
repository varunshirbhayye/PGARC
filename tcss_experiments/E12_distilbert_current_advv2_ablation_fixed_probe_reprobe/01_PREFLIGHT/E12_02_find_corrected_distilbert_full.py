from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

SEARCH_ROOTS = [
    TAI / "E1_external_leakage",
    TAI / "E8_efficiency_reproducibility",
    TAI / "E9_architecture_family_generalization",
]

TRAIN_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)
    return h.hexdigest()

print("=" * 150)
print("E12_02 — CORRECTED DISTILBERT FULL CACHE / PROVENANCE SEARCH")
print("=" * 150)

found = 0

for root in SEARCH_ROOTS:

    if not root.exists():
        continue

    for p in sorted(
        root.rglob("cache_manifest.json")
    ):

        try:
            d = json.loads(
                p.read_text()
            )
        except Exception:
            continue

        train_sha = d.get(
            "train_indices_sha256"
        )

        val_sha = d.get(
            "val_indices_sha256"
        )

        train_size = (
            d.get("train_size")
            or d.get("train_samples")
            or d.get("fixed_train_size")
        )

        val_size = (
            d.get("val_size")
            or d.get("val_samples")
            or d.get("fixed_val_size")
        )

        if (
            train_sha == TRAIN_SHA
            and val_sha == VAL_SHA
            and int(train_size or -1) == 30000
            and int(val_size or -1) == 10000
        ):

            ztrain = (
                p.parent
                / "ZC_FINAL_ADVV2_train.npy"
            )

            zval = (
                p.parent
                / "ZC_FINAL_ADVV2_val.npy"
            )

            if (
                not ztrain.exists()
                or not zval.exists()
            ):
                continue

            a = np.load(
                ztrain,
                mmap_mode="r",
            )

            b = np.load(
                zval,
                mmap_mode="r",
            )

            if (
                tuple(a.shape) != (30000, 128)
                or tuple(b.shape) != (10000, 128)
            ):
                continue

            print("-" * 150)
            print("MANIFEST :", p)
            print("MAN SHA  :", sha256(p))
            print("CACHE    :", p.parent)
            print("ZTRAIN   :", sha256(ztrain))
            print("ZVAL     :", sha256(zval))

            for key in [
                "condition",
                "model_seed",
                "seed",
                "adaptive_checkpoint",
                "adaptive_checkpoint_sha256",
                "checkpoint",
                "checkpoint_sha256",
                "input_transform",
                "legacy_test_used",
                "validation_used_for_selection",
            ]:
                if key in d:
                    print(
                        f"{key:34s}:",
                        d[key],
                    )

            found += 1

print("-" * 150)
print(
    "MATCHING FIXED-PROBE CACHE MANIFESTS:",
    found,
)
print("=" * 150)
