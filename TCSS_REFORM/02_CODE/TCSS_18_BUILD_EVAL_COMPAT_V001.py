#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

SRC_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "FINAL_STAGE"
)

DST_ROOT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "EVAL_COMPAT_FINAL"
    / "MLP_CRITIC"
)

ARCHES = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(obj):
    """
    Digest tensor contents recursively.
    Metadata changes must not alter this digest.
    """
    h = hashlib.sha256()

    def walk(x, prefix="root"):
        if torch.is_tensor(x):
            t = (
                x.detach()
                .cpu()
                .contiguous()
            )

            h.update(
                prefix.encode("utf-8")
            )
            h.update(
                str(t.dtype).encode("utf-8")
            )
            h.update(
                str(tuple(t.shape)).encode("utf-8")
            )
            h.update(
                t.numpy().tobytes()
            )

        elif isinstance(x, dict):
            for k in sorted(
                x.keys(),
                key=str,
            ):
                walk(
                    x[k],
                    prefix + "." + str(k),
                )

        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(
                    v,
                    prefix + f"[{i}]",
                )

    walk(obj)
    return h.hexdigest()


for arch in ARCHES:
    for seed in SEEDS:

        src = (
            SRC_ROOT
            / arch
            / f"S{seed}"
            / "selected_adaptive_epoch03.pt"
        )

        if not src.exists():
            raise FileNotFoundError(src)

        original = torch.load(
            src,
            map_location="cpu",
            weights_only=False,
        )

        assert int(original["epoch"]) == 3
        assert original["condition"] == arch
        assert int(original["seed"]) == seed
        assert original["legacy_test_used"] is False
        assert (
            original[
                "validation_used_for_selection"
            ]
            is False
        )

        original_tensor_sha = (
            tensor_digest(original)
        )

        compat = dict(original)

        # Metadata-only compatibility field.
        compat["control"] = "MLP_CRITIC"

        out = (
            DST_ROOT
            / arch
            / f"S{seed}"
        )

        out.mkdir(
            parents=True,
            exist_ok=True,
        )

        ckpt = (
            out
            / "selected_adaptive_epoch03_evalcompat.pt"
        )

        torch.save(
            compat,
            ckpt,
        )

        reloaded = torch.load(
            ckpt,
            map_location="cpu",
            weights_only=False,
        )

        compat_tensor_sha = (
            tensor_digest(reloaded)
        )

        if (
            original_tensor_sha
            != compat_tensor_sha
        ):
            raise RuntimeError(
                f"Tensor mismatch: {arch} S{seed}"
            )

        ckpt_sha = sha256(
            ckpt
        )

        manifest = {
            "status":
                "PASS",

            "experiment":
                "TCSS_18_MLP_CRITIC",

            "stage":
                "EVAL_COMPAT_FINAL",

            "version":
                "V001",

            "control":
                "MLP_CRITIC",

            "condition":
                arch,

            "seed":
                seed,

            "selected_epoch":
                3,

            "selection_rule":
                "FIXED_EPOCH_3_NO_VALIDATION_SELECTION",

            "validation_used_for_selection":
                False,

            "legacy_test_used":
                False,

            "post_test_retuning":
                False,

            "checkpoint":
                str(ckpt),

            "checkpoint_sha256":
                ckpt_sha,

            "source_checkpoint":
                str(src),

            "source_checkpoint_sha256":
                sha256(src),

            "source_tensor_digest":
                original_tensor_sha,

            "compat_tensor_digest":
                compat_tensor_sha,

            "metadata_only_change":
                True,

            "metadata_added": {
                "control":
                    "MLP_CRITIC"
            },
        }

        (
            out
            / "run_manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            )
            + "\n"
        )

        print(
            "PASS |",
            f"{arch:28s}",
            f"S{seed}",
            "| tensor digest:",
            original_tensor_sha[:16],
        )

print()
print(
    "TASK18 EVAL-COMPAT CHECKPOINTS: 9/9 PASS"
)
