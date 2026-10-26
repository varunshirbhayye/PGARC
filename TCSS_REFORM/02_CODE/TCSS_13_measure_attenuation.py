from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import torch

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

ALPHA_JSON = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_12_ALPHA"
    / "gate_checkpoint_discovery.json"
)

OUT = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_13_ATTENUATION"
)

OUT.mkdir(parents=True, exist_ok=True)

ARCHES = {
    "DistilBERT": "DISTILBERT_ENCODER_ONLY",
    "GPT-2": "GPT2_DECODER_ONLY",
    "BART": "BART_ENCODER_SIDE",
}

SEEDS = [42, 43, 44]

EPS = 1e-12
BATCH = 2048


# =========================================================
# Helpers
# =========================================================

def arch_from_path(path):
    s = str(path)

    if "DISTILBERT_ENCODER_ONLY" in s:
        return "DistilBERT"

    if "GPT2_DECODER_ONLY" in s:
        return "GPT-2"

    if "BART_ENCODER_SIDE" in s:
        return "BART"

    return None


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            x = f.read(1024 * 1024)
            if not x:
                break
            h.update(x)

    return h.hexdigest()


def find_val_h(arch_key):

    candidates = []

    if arch_key == "BART_ENCODER_SIDE":

        candidates += [
            E9 / "05_CACHE/E9_02_FROZEN_BACKBONE_REP_V002"
            / arch_key / "H_RAW_val.npy",

            E9 / "05_CACHE/E9_02_FROZEN_BACKBONE_REP_V002"
            / arch_key / "H_val.npy",
        ]

    candidates += [
        E9 / "05_CACHE/E9_02_FROZEN_BACKBONE_REP_V001"
        / arch_key / "H_val.npy",

        E9 / "05_CACHE/E9_02_FROZEN_BACKBONE_REP_V001"
        / arch_key / "H_RAW_val.npy",
    ]

    for p in candidates:
        if p.exists():
            return p

    # controlled fallback discovery
    hits = list(
        (E9 / "05_CACHE").rglob(
            f"{arch_key}/*val*.npy"
        )
    )

    hits = [
        p for p in hits
        if "label" not in p.name.lower()
        and "index" not in p.name.lower()
        and "zc" not in p.name.lower()
        and "zp" not in p.name.lower()
    ]

    if len(hits) == 1:
        return hits[0]

    raise FileNotFoundError(
        f"Could not uniquely find validation H for {arch_key}. "
        f"Candidates={hits}"
    )


def find_stage1(arch_key, seed):

    expected = (
        E9
        / "04_RUNS"
        / "E9_04_STAGE1_V005"
        / arch_key
        / f"S{seed}"
        / "selected_stage1_epoch04.pt"
    )

    if expected.exists():
        return expected

    hits = [
        p for p in
        (E9 / "04_RUNS").rglob("selected_stage1_epoch04.pt")
        if arch_key in str(p)
        and f"S{seed}" in str(p)
    ]

    if len(hits) != 1:
        raise RuntimeError(
            f"Stage-1 checkpoint ambiguity "
            f"{arch_key} seed={seed}: {hits}"
        )

    return hits[0]


def extract_wp(stage1_ckpt):

    ckpt = torch.load(
        stage1_ckpt,
        map_location="cpu",
        weights_only=False,
    )

    # Preferred canonical location.
    if (
        isinstance(ckpt, dict)
        and "wp_state_dict" in ckpt
    ):

        sd = ckpt["wp_state_dict"]

        for key, value in sd.items():

            if (
                torch.is_tensor(value)
                and tuple(value.shape) == (128, 768)
            ):
                return (
                    value.detach()
                    .cpu()
                    .float()
                    .numpy(),
                    f"wp_state_dict.{key}",
                    ckpt,
                )

    # Recursive fallback.
    found = []

    def walk(obj, prefix=""):

        if torch.is_tensor(obj):

            if tuple(obj.shape) == (128, 768):
                found.append(
                    (
                        prefix,
                        obj.detach()
                        .cpu()
                        .float()
                        .numpy(),
                    )
                )

        elif isinstance(obj, dict):

            for k, v in obj.items():

                name = (
                    f"{prefix}.{k}"
                    if prefix
                    else str(k)
                )

                walk(v, name)

    walk(ckpt)

    if len(found) != 1:

        raise RuntimeError(
            f"Could not uniquely locate Wp in "
            f"{stage1_ckpt}: "
            f"{[x[0] for x in found]}"
        )

    key, arr = found[0]

    return arr, key, ckpt


def get_alpha_record(
    alpha_records,
    architecture,
    seed,
    stage,
):

    hits = []

    for r in alpha_records:

        if arch_from_path(
            r["relative_path"]
        ) != architecture:
            continue

        if int(r["seed"]) != seed:
            continue

        p = r["relative_path"]

        if stage == "Gate-only":

            ok = (
                "E9_11_GATE_ONLY_V002" in p
                and "selected_gate_epoch04.pt" in p
            )

        elif stage == "Final PGARC":

            ok = (
                "E9_16_ADAPTIVE_ADV_V001" in p
                and "selected_adaptive_epoch03.pt" in p
            )

        else:
            raise ValueError(stage)

        if ok:
            hits.append(r)

    if len(hits) != 1:

        raise RuntimeError(
            f"Expected exactly one alpha record "
            f"{architecture} seed={seed} "
            f"stage={stage}; got {len(hits)}"
        )

    return hits[0]


def describe(x):

    q = np.quantile(
        x,
        [0.025, 0.25, 0.50, 0.75, 0.975]
    )

    return {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "q025": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q975": float(q[4]),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


# =========================================================
# Load gate audit
# =========================================================

if not ALPHA_JSON.exists():
    raise FileNotFoundError(ALPHA_JSON)

alpha_records = json.loads(
    ALPHA_JSON.read_text()
)


# =========================================================
# Main analysis
# =========================================================

summary_rows = []
manifest_rows = []

for architecture, arch_key in ARCHES.items():

    h_path = find_val_h(arch_key)

    H = np.load(
        h_path,
        mmap_mode="r"
    )

    if H.ndim != 2 or H.shape[1] != 768:

        raise RuntimeError(
            f"Unexpected H shape for "
            f"{architecture}: {H.shape}"
        )

    print()
    print("=" * 72)
    print(architecture)
    print("H:", h_path)
    print("shape:", H.shape)
    print("=" * 72)

    for seed in SEEDS:

        stage1_path = find_stage1(
            arch_key,
            seed,
        )

        Wp, wp_key, ckpt = extract_wp(
            stage1_path
        )

        orth_error = np.linalg.norm(
            Wp @ Wp.T
            - np.eye(128),
            ord="fro",
        )

        print(
            f"\nseed={seed} "
            f"Wp orth error={orth_error:.3e}"
        )

        for stage in [
            "Gate-only",
            "Final PGARC",
        ]:

            rec = get_alpha_record(
                alpha_records,
                architecture,
                seed,
                stage,
            )

            alpha = np.asarray(
                rec["alpha_values"],
                dtype=np.float64,
            )

            if alpha.shape != (128,):
                raise RuntimeError(
                    f"Bad alpha shape: "
                    f"{alpha.shape}"
                )

            # Per-example metrics.
            hard_h = []
            adaptive_h = []
            adaptive_sub = []
            residual_sub = []
            hc_norm_ratio = []
            cosine_h_hc = []

            N = H.shape[0]

            for start in range(
                0,
                N,
                BATCH,
            ):

                end = min(
                    start + BATCH,
                    N
                )

                h = np.asarray(
                    H[start:end],
                    dtype=np.float64,
                )

                # Any global scalar input scaling cancels
                # in all reported ratios below.
                zp = h @ Wp.T

                azp = (
                    zp
                    * alpha[None, :]
                )

                residual_zp = (
                    zp
                    * (
                        1.0
                        - alpha[None, :]
                    )
                )

                # Wp rows are orthonormal up to
                # numerical precision.
                removed = azp @ Wp

                hc = h - removed

                h_norm = np.linalg.norm(
                    h,
                    axis=1,
                )

                zp_norm = np.linalg.norm(
                    zp,
                    axis=1,
                )

                azp_norm = np.linalg.norm(
                    azp,
                    axis=1,
                )

                residual_norm = np.linalg.norm(
                    residual_zp,
                    axis=1,
                )

                removed_norm = np.linalg.norm(
                    removed,
                    axis=1,
                )

                hc_norm = np.linalg.norm(
                    hc,
                    axis=1,
                )

                # Hard persona-subspace removal
                # magnitude relative to h.
                hard_h.append(
                    zp_norm
                    / np.maximum(
                        h_norm,
                        EPS,
                    )
                )

                # Faculty-requested quantity:
                # ||Wp^T(alpha*zp)|| / ||h||
                adaptive_h.append(
                    removed_norm
                    / np.maximum(
                        h_norm,
                        EPS,
                    )
                )

                # Adaptive magnitude relative to
                # full hard persona-subspace removal.
                adaptive_sub.append(
                    azp_norm
                    / np.maximum(
                        zp_norm,
                        EPS,
                    )
                )

                # Remaining persona coordinate norm.
                residual_sub.append(
                    residual_norm
                    / np.maximum(
                        zp_norm,
                        EPS,
                    )
                )

                hc_norm_ratio.append(
                    hc_norm
                    / np.maximum(
                        h_norm,
                        EPS,
                    )
                )

                dot = np.sum(
                    h * hc,
                    axis=1,
                )

                cosine_h_hc.append(
                    dot
                    /
                    np.maximum(
                        h_norm * hc_norm,
                        EPS,
                    )
                )

            metrics = {
                "hard_subspace_over_h":
                    np.concatenate(hard_h),

                "adaptive_removed_over_h":
                    np.concatenate(adaptive_h),

                "adaptive_removed_over_subspace":
                    np.concatenate(adaptive_sub),

                "residual_persona_over_original":
                    np.concatenate(residual_sub),

                "hc_norm_over_h":
                    np.concatenate(hc_norm_ratio),

                "cosine_h_hc":
                    np.concatenate(cosine_h_hc),
            }

            # Save per-example values for later
            # bootstrap/statistical analysis.
            safe_arch = (
                architecture.lower()
                .replace("-", "")
            )

            safe_stage = (
                stage.lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            np.savez_compressed(
                OUT
                / (
                    f"{safe_arch}_"
                    f"s{seed}_"
                    f"{safe_stage}_"
                    f"per_example.npz"
                ),
                **metrics,
            )

            row = {
                "architecture":
                    architecture,

                "seed":
                    seed,

                "stage":
                    stage,

                "n_examples":
                    int(N),

                "wp_orth_error_fro":
                    float(orth_error),

                "alpha_mean":
                    float(alpha.mean()),

                "alpha_median":
                    float(
                        np.median(alpha)
                    ),
            }

            for metric_name, arr in metrics.items():

                d = describe(arr)

                for stat_name, value in d.items():

                    row[
                        f"{metric_name}_{stat_name}"
                    ] = value

            summary_rows.append(row)

            manifest_rows.append({
                "architecture":
                    architecture,

                "seed":
                    seed,

                "stage":
                    stage,

                "H_path":
                    str(h_path),

                "H_sha256":
                    sha256(h_path),

                "stage1_checkpoint":
                    str(stage1_path),

                "stage1_sha256":
                    sha256(stage1_path),

                "Wp_key":
                    wp_key,

                "alpha_checkpoint":
                    rec["relative_path"],

                "alpha_key":
                    rec["key"],
            })

            print(
                f"{stage:12s} | "
                f"alpha={alpha.mean():.6f} | "
                f"hard/h="
                f"{metrics['hard_subspace_over_h'].mean():.6f} | "
                f"adaptive/h="
                f"{metrics['adaptive_removed_over_h'].mean():.6f} | "
                f"adaptive/sub="
                f"{metrics['adaptive_removed_over_subspace'].mean():.6f} | "
                f"residual/sub="
                f"{metrics['residual_persona_over_original'].mean():.6f} | "
                f"cos(h,hc)="
                f"{metrics['cosine_h_hc'].mean():.6f}"
            )


# =========================================================
# Save seed-wise summary
# =========================================================

df = pd.DataFrame(summary_rows)

df = df.sort_values(
    [
        "architecture",
        "stage",
        "seed",
    ]
)

df.to_csv(
    OUT
    / "attenuation_seedwise_summary.csv",
    index=False,
)


# =========================================================
# Aggregate seed means
# =========================================================

key_metrics = [
    "hard_subspace_over_h_mean",
    "adaptive_removed_over_h_mean",
    "adaptive_removed_over_subspace_mean",
    "residual_persona_over_original_mean",
    "hc_norm_over_h_mean",
    "cosine_h_hc_mean",
]

agg_rows = []

for (
    architecture,
    stage
) in df[
    [
        "architecture",
        "stage"
    ]
].drop_duplicates().itertuples(
    index=False,
    name=None,
):

    sub = df[
        (df.architecture == architecture)
        & (df.stage == stage)
    ]

    row = {
        "architecture":
            architecture,

        "stage":
            stage,

        "n_seeds":
            len(sub),

        "n_examples_per_seed":
            int(
                sub["n_examples"]
                .iloc[0]
            ),
    }

    for m in key_metrics:

        vals = (
            sub[m]
            .to_numpy(
                dtype=float
            )
        )

        row[m] = float(
            vals.mean()
        )

        row[
            m.replace(
                "_mean",
                "_seed_sd"
            )
        ] = float(
            vals.std(ddof=1)
        )

    agg_rows.append(row)


agg = pd.DataFrame(agg_rows)

agg = agg.sort_values(
    [
        "architecture",
        "stage"
    ]
)

agg.to_csv(
    OUT
    / "attenuation_architecture_summary.csv",
    index=False,
)


# =========================================================
# Gate-only -> final changes
# =========================================================

paired = []

for architecture in ARCHES:

    for seed in SEEDS:

        g = df[
            (df.architecture == architecture)
            & (df.seed == seed)
            & (df.stage == "Gate-only")
        ].iloc[0]

        f = df[
            (df.architecture == architecture)
            & (df.seed == seed)
            & (df.stage == "Final PGARC")
        ].iloc[0]

        paired.append({
            "architecture":
                architecture,

            "seed":
                seed,

            "gate_adaptive_removed_over_h":
                g[
                    "adaptive_removed_over_h_mean"
                ],

            "final_adaptive_removed_over_h":
                f[
                    "adaptive_removed_over_h_mean"
                ],

            "delta_removed_over_h":
                f[
                    "adaptive_removed_over_h_mean"
                ]
                -
                g[
                    "adaptive_removed_over_h_mean"
                ],

            "gate_adaptive_removed_over_subspace":
                g[
                    "adaptive_removed_over_subspace_mean"
                ],

            "final_adaptive_removed_over_subspace":
                f[
                    "adaptive_removed_over_subspace_mean"
                ],

            "delta_removed_over_subspace":
                f[
                    "adaptive_removed_over_subspace_mean"
                ]
                -
                g[
                    "adaptive_removed_over_subspace_mean"
                ],
        })


paired_df = pd.DataFrame(paired)

paired_df.to_csv(
    OUT
    / "attenuation_gate_to_final_change.csv",
    index=False,
)


# =========================================================
# Manifest
# =========================================================

manifest = {
    "task":
        "TCSS_13_ATTENUATION",

    "no_retraining":
        True,

    "evaluation_population":
        "complete cached validation representation",

    "metrics": {
        "hard_subspace_over_h":
            "||Wp^T zp|| / ||h|| = ||zp|| / ||h|| under orthonormal Wp",

        "adaptive_removed_over_h":
            "||Wp^T(alpha*zp)|| / ||h||",

        "adaptive_removed_over_subspace":
            "||alpha*zp|| / ||zp||",

        "residual_persona_over_original":
            "||(1-alpha)*zp|| / ||zp||",

        "hc_norm_over_h":
            "||hc|| / ||h||",

        "cosine_h_hc":
            "cosine(h,hc)",
    },

    "sources":
        manifest_rows,
}

(
    OUT
    / "manifest.json"
).write_text(
    json.dumps(
        manifest,
        indent=2,
    )
)


# =========================================================
# Audit text
# =========================================================

audit_path = OUT / "audit.txt"

with audit_path.open("w") as f:

    f.write(
        "TCSS-13 ACTUAL ATTENUATION MAGNITUDE\n"
    )

    f.write(
        "====================================\n\n"
    )

    f.write(
        "Population: complete cached validation representations\n"
    )

    f.write(
        "No model retraining performed.\n\n"
    )

    f.write(
        "ARCHITECTURE SUMMARY\n"
    )

    f.write(
        "--------------------\n"
    )

    f.write(
        agg.to_string(
            index=False
        )
    )

    f.write(
        "\n\nGATE-ONLY -> FINAL CHANGES\n"
    )

    f.write(
        "--------------------------\n"
    )

    f.write(
        paired_df.to_string(
            index=False
        )
    )

    f.write(
        "\n\nFINAL=PASS\n"
    )


print()
print(
    "=== TCSS-13 ARCHITECTURE SUMMARY ==="
)

print(
    agg.to_string(
        index=False
    )
)

print()
print(
    "=== GATE -> FINAL ==="
)

print(
    paired_df.to_string(
        index=False
    )
)

print()
print("WROTE:", OUT)
print("FINAL=PASS")
