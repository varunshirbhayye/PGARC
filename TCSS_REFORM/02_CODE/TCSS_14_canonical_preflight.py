#!/usr/bin/env python3

from pathlib import Path
import json
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

PRETRAIN_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_PRETRAINING_PROTOCOL_LOCK_V001.json"
)

STAGE1_LOCK = (
    E9
    / "00_PROTOCOL"
    / "E9_STAGE1_LOCK_V001.json"
)

GATE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_11_GATE_ONLY_V002"
)

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_14_CANONICAL_PREFLIGHT"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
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


class PersonaClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 200),
        )

    def forward(self, z):
        return self.net(z)


class ContentExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
        )

    def forward(self, h):
        return self.net(h)


class ContentClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(
            128,
            50,
        )

    def forward(self, z):
        return self.classifier(z)


def load_by_unique_shape(
    module,
    source_state,
    name,
):

    target = module.state_dict()

    source_items = [
        (k, v)
        for k, v in source_state.items()
        if torch.is_tensor(v)
    ]

    used = set()
    mapped = {}

    for tk, tv in target.items():

        matches = []

        for i, (sk, sv) in enumerate(
            source_items
        ):

            if i in used:
                continue

            if tuple(sv.shape) == tuple(
                tv.shape
            ):
                matches.append(
                    (i, sk, sv)
                )

        if len(matches) != 1:
            raise RuntimeError(
                f"{name}: target={tk} "
                f"shape={tuple(tv.shape)} "
                f"matches={len(matches)}"
            )

        i, _, sv = matches[0]
        used.add(i)

        mapped[tk] = (
            sv.detach()
            .clone()
        )

    module.load_state_dict(
        mapped,
        strict=True,
    )


@torch.no_grad()
def reconstruct_gate_zc(
    H_path,
    scale,
    stage1_ckpt,
    content_ckpt,
    gate_ckpt,
    device,
):

    H = np.load(
        H_path,
        mmap_mode="r",
    )

    wp = nn.Linear(
        768,
        128,
        bias=False,
    )

    cp = PersonaClassifier()
    ec = ContentExtractor()
    cc = ContentClassifier()

    load_by_unique_shape(
        wp,
        stage1_ckpt[
            "wp_state_dict"
        ],
        "Wp",
    )

    load_by_unique_shape(
        cp,
        stage1_ckpt[
            "persona_classifier_state_dict"
        ],
        "Cp",
    )

    load_by_unique_shape(
        ec,
        content_ckpt[
            "content_extractor_state_dict"
        ],
        "Ec",
    )

    load_by_unique_shape(
        cc,
        content_ckpt[
            "content_classifier_state_dict"
        ],
        "Cc",
    )

    gate = (
        gate_ckpt["gate_logits"]
        .detach()
        .clone()
        .float()
    )

    if tuple(gate.shape) != (128,):
        raise RuntimeError(
            f"Bad gate shape: "
            f"{tuple(gate.shape)}"
        )

    wp.to(device).eval()
    cp.to(device).eval()
    ec.to(device).eval()
    cc.to(device).eval()

    gate = gate.to(device)

    chunks = []

    for start in range(
        0,
        len(H),
        2048,
    ):

        stop = min(
            start + 2048,
            len(H),
        )

        h = torch.from_numpy(
            np.asarray(
                H[start:stop],
                dtype=np.float32,
            )
        ).to(device)

        # Canonical representation scaling.
        h = h / float(scale)

        zp = wp(h)

        alpha = torch.sigmoid(
            gate
        )

        removed = (
            zp
            * alpha.unsqueeze(0)
        ) @ wp.weight

        hc = h - removed

        zc_raw = ec(hc)

        zc = F.normalize(
            zc_raw,
            p=2,
            dim=1,
            eps=1e-12,
        )

        chunks.append(
            zc.cpu().numpy()
            .astype(np.float32)
        )

    return np.concatenate(
        chunks,
        axis=0,
    )


def main():

    pre = json.loads(
        PRETRAIN_LOCK.read_text()
    )

    stage1_lock = json.loads(
        STAGE1_LOCK.read_text()
    )

    rows = []

    print(
        "=" * 120
    )
    print(
        "TCSS-14 CANONICAL PREFLIGHT"
    )
    print(
        "=" * 120
    )

    for arch in ARCHES:

        rep = (
            pre[
                "representation_summary"
            ][arch]
        )

        scale = float(
            rep[
                "frozen_train_rms"
            ]
        )

        H_val_path = Path(
            rep["val_path"]
        )

        expected_H_sha = (
            rep["val"]["sha256"]
        )

        actual_H_sha = sha256(
            H_val_path
        )

        if (
            actual_H_sha
            != expected_H_sha
        ):
            raise RuntimeError(
                f"{arch}: H val SHA mismatch"
            )

        for seed in SEEDS:

            gate_path = (
                GATE_ROOT
                / arch
                / f"S{seed}"
                / "selected_gate_epoch04.pt"
            )

            if not gate_path.exists():
                raise FileNotFoundError(
                    gate_path
                )

            gate_ckpt = torch.load(
                gate_path,
                map_location="cpu",
                weights_only=False,
            )

            if (
                gate_ckpt.get("version")
                != "V002"
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "gate is not V002"
                )

            if int(
                gate_ckpt["epoch"]
            ) != 4:
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "gate is not epoch 4"
                )

            stage1_path = Path(
                gate_ckpt[
                    "stage1_checkpoint"
                ]
            )

            content_path = Path(
                gate_ckpt[
                    "content_checkpoint"
                ]
            )

            # Gate itself records the exact
            # upstream hashes.
            if (
                sha256(stage1_path)
                !=
                gate_ckpt[
                    "stage1_checkpoint_sha256"
                ]
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "Stage1 SHA mismatch"
                )

            if (
                sha256(content_path)
                !=
                gate_ckpt[
                    "content_checkpoint_sha256"
                ]
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "content SHA mismatch"
                )

            # Also verify Stage1 against the
            # authoritative Stage1 lock.
            locked_stage1 = (
                stage1_lock[
                    "checkpoints"
                ][arch][
                    f"S{seed}"
                ]
            )

            if (
                sha256(stage1_path)
                !=
                locked_stage1[
                    "checkpoint_sha256"
                ]
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "Stage1 lock mismatch"
                )

            stage1_ckpt = torch.load(
                stage1_path,
                map_location="cpu",
                weights_only=False,
            )

            content_ckpt = torch.load(
                content_path,
                map_location="cpu",
                weights_only=False,
            )

            stage_scale = float(
                np.asarray(
                    stage1_ckpt[
                        "input_scale"
                    ]
                ).reshape(-1)[0]
            )

            content_scale = float(
                np.asarray(
                    content_ckpt[
                        "input_scale"
                    ]
                ).reshape(-1)[0]
            )

            if not np.isclose(
                scale,
                stage_scale,
                rtol=1e-6,
                atol=1e-8,
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "pretrain/stage1 scale mismatch"
                )

            if not np.isclose(
                scale,
                content_scale,
                rtol=1e-6,
                atol=1e-8,
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    "pretrain/content scale mismatch"
                )

            device = torch.device(
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

            zc = reconstruct_gate_zc(
                H_val_path,
                scale,
                stage1_ckpt,
                content_ckpt,
                gate_ckpt,
                device,
            )

            if zc.shape != (
                14667,
                128,
            ):
                raise RuntimeError(
                    f"{arch} S{seed}: "
                    f"bad zc shape {zc.shape}"
                )

            norms = np.linalg.norm(
                zc,
                axis=1,
            )

            max_norm_error = float(
                np.max(
                    np.abs(
                        norms - 1.0
                    )
                )
            )

            alpha = torch.sigmoid(
                gate_ckpt[
                    "gate_logits"
                ].float()
            )

            row = {
                "architecture":
                    arch,

                "seed":
                    seed,

                "scale":
                    scale,

                "gate_version":
                    gate_ckpt[
                        "version"
                    ],

                "gate_epoch":
                    int(
                        gate_ckpt[
                            "epoch"
                        ]
                    ),

                "alpha_mean":
                    float(
                        alpha.mean()
                    ),

                "alpha_min":
                    float(
                        alpha.min()
                    ),

                "alpha_max":
                    float(
                        alpha.max()
                    ),

                "zc_shape":
                    list(
                        zc.shape
                    ),

                "zc_norm_mean":
                    float(
                        norms.mean()
                    ),

                "zc_norm_max_abs_error":
                    max_norm_error,

                "stage1_sha256":
                    sha256(
                        stage1_path
                    ),

                "content_sha256":
                    sha256(
                        content_path
                    ),

                "gate_sha256":
                    sha256(
                        gate_path
                    ),

                "legacy_test_used":
                    False,
            }

            rows.append(row)

            print(
                f"{arch} S{seed} | "
                f"scale={scale:.9f} | "
                f"alpha={row['alpha_mean']:.6f} | "
                f"zc={zc.shape} | "
                f"norm={row['zc_norm_mean']:.8f} | "
                "PASS"
            )

    if len(rows) != 9:
        raise RuntimeError(
            f"Expected 9 rows, "
            f"found {len(rows)}"
        )

    payload = {
        "status":
            "PASS",

        "experiment":
            "TCSS_14_CANONICAL_PREFLIGHT",

        "num_arch_seed_chains":
            9,

        "all_gate_versions":
            "V002",

        "all_gate_epochs":
            4,

        "input_transform":
            "divide",

        "legacy_test_used":
            False,

        "rows":
            rows,
    }

    (
        OUT
        / "preflight.json"
    ).write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n"
    )

    (
        OUT
        / "PASS.txt"
    ).write_text(
        "TCSS-14 CANONICAL PREFLIGHT: PASS\n"
        "9/9 architecture-seed chains verified.\n"
        "Legacy test used: FALSE.\n"
    )

    print(
        "=" * 120
    )
    print(
        "FINAL: PASS | 9/9 canonical "
        "gate chains reconstructed"
    )
    print(
        "LEGACY TEST USED: FALSE"
    )
    print(
        "=" * 120
    )


if __name__ == "__main__":
    main()
