from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

SRC = (
    ROOT / "TCSS_REFORM/03_RESULTS/TCSS_12_ALPHA/"
    "gate_checkpoint_discovery.json"
)

OUT = ROOT / "TCSS_REFORM/03_RESULTS/TCSS_12_ALPHA_FINAL"
FIG = ROOT / "TCSS_REFORM/07_FIGURES/TCSS_12_ALPHA"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

rows = json.loads(SRC.read_text())

ALPHA_INIT = 1.0 / (1.0 + math.exp(4.0))


def architecture(path):
    s = str(path)

    if "DISTILBERT_ENCODER_ONLY" in s:
        return "DistilBERT"

    if "GPT2_DECODER_ONLY" in s:
        return "GPT-2"

    if "BART_ENCODER_SIDE" in s:
        return "BART"

    return None


def is_gate_selected(r):
    p = r["relative_path"]

    return (
        "E9_11_GATE_ONLY_V002" in p
        and "selected_gate_epoch04.pt" in p
    )


def is_final_selected(r):
    p = r["relative_path"]

    return (
        "E9_16_ADAPTIVE_ADV_V001" in p
        and "selected_adaptive_epoch03.pt" in p
    )


def is_gate_epoch(r):
    p = r["relative_path"]

    return (
        "E9_11_GATE_ONLY_V002" in p
        and "/epoch_" in p
        and "gate_only.pt" in p
    )


def is_final_epoch(r):
    p = r["relative_path"]

    return (
        "E9_16_ADAPTIVE_ADV_V001" in p
        and "/epoch_" in p
        and "adaptive_adv.pt" in p
    )


# ---------------------------------------------------------
# Selected endpoint table
# ---------------------------------------------------------

selected = []

for r in rows:

    arch = architecture(r["relative_path"])

    if arch is None:
        continue

    if is_gate_selected(r):
        stage = "Gate-only"
        epoch = 4

    elif is_final_selected(r):
        stage = "Final PGARC"
        epoch = 3

    else:
        continue

    a = np.asarray(r["alpha_values"], dtype=float)

    selected.append({
        "architecture": arch,
        "seed": int(r["seed"]),
        "stage": stage,
        "epoch": epoch,

        "alpha_mean": a.mean(),
        "alpha_sd": a.std(ddof=1),
        "alpha_min": a.min(),
        "alpha_q05": np.quantile(a, 0.05),
        "alpha_q25": np.quantile(a, 0.25),
        "alpha_median": np.median(a),
        "alpha_q75": np.quantile(a, 0.75),
        "alpha_q95": np.quantile(a, 0.95),
        "alpha_max": a.max(),

        "n_lt_001": int((a < 0.01).sum()),
        "n_lt_005": int((a < 0.05).sum()),
        "n_gt_050": int((a > 0.50).sum()),
        "n_gt_090": int((a > 0.90).sum()),

        "mean_minus_init": a.mean() - ALPHA_INIT,
        "mean_over_init": a.mean() / ALPHA_INIT,
    })


endpoint = pd.DataFrame(selected)

endpoint = endpoint.sort_values(
    ["architecture", "stage", "seed"]
)

endpoint.to_csv(
    OUT / "alpha_selected_endpoints_seedwise.csv",
    index=False
)


# ---------------------------------------------------------
# Architecture aggregate
# ---------------------------------------------------------

agg = (
    endpoint
    .groupby(["architecture", "stage"])
    .agg(
        alpha_mean=("alpha_mean", "mean"),
        alpha_mean_seed_sd=("alpha_mean", "std"),
        alpha_median=("alpha_median", "mean"),
        alpha_min=("alpha_min", "min"),
        alpha_max=("alpha_max", "max"),
        mean_n_lt_005=("n_lt_005", "mean"),
        mean_n_gt_050=("n_gt_050", "mean"),
        mean_over_init=("mean_over_init", "mean"),
    )
    .reset_index()
)

agg["pct_lt_005"] = (
    100.0 * agg["mean_n_lt_005"] / 128.0
)

agg["pct_gt_050"] = (
    100.0 * agg["mean_n_gt_050"] / 128.0
)

agg.to_csv(
    OUT / "alpha_selected_endpoints_architecture_summary.csv",
    index=False
)


# ---------------------------------------------------------
# Gate-to-final paired change
# ---------------------------------------------------------

g = endpoint[
    endpoint["stage"] == "Gate-only"
][
    ["architecture", "seed", "alpha_mean"]
].rename(
    columns={"alpha_mean": "gate_mean"}
)

f = endpoint[
    endpoint["stage"] == "Final PGARC"
][
    ["architecture", "seed", "alpha_mean"]
].rename(
    columns={"alpha_mean": "final_mean"}
)

delta = g.merge(
    f,
    on=["architecture", "seed"],
    how="inner"
)

delta["delta_gate_to_final"] = (
    delta["final_mean"] - delta["gate_mean"]
)

delta.to_csv(
    OUT / "alpha_gate_to_final_change.csv",
    index=False
)


# ---------------------------------------------------------
# Epoch trajectory
# ---------------------------------------------------------

trajectory_rows = []

for r in rows:

    arch = architecture(r["relative_path"])

    if arch is None:
        continue

    if is_gate_epoch(r):
        phase = "Gate-only"
        epoch = int(r["epoch_from_path"])

    elif is_final_epoch(r):
        phase = "Final refinement"
        epoch = int(r["epoch_from_path"])

    else:
        continue

    a = np.asarray(r["alpha_values"], dtype=float)

    trajectory_rows.append({
        "architecture": arch,
        "seed": int(r["seed"]),
        "phase": phase,
        "epoch": epoch,
        "alpha_mean": a.mean(),
        "alpha_median": np.median(a),
        "alpha_max": a.max(),
    })


traj = pd.DataFrame(trajectory_rows)

traj.to_csv(
    OUT / "alpha_epoch_trajectory_seedwise.csv",
    index=False
)

traj_agg = (
    traj
    .groupby(["architecture", "phase", "epoch"])
    .agg(
        mean_alpha=("alpha_mean", "mean"),
        seed_sd=("alpha_mean", "std"),
        mean_median=("alpha_median", "mean"),
        mean_max=("alpha_max", "mean"),
    )
    .reset_index()
)

traj_agg.to_csv(
    OUT / "alpha_epoch_trajectory_summary.csv",
    index=False
)


# ---------------------------------------------------------
# Figure 1 — trajectory
# ---------------------------------------------------------

plt.figure(figsize=(7.2, 4.6))

for arch in ["DistilBERT", "GPT-2", "BART"]:

    gate = traj_agg[
        (traj_agg.architecture == arch)
        & (traj_agg.phase == "Gate-only")
    ].sort_values("epoch")

    final = traj_agg[
        (traj_agg.architecture == arch)
        & (traj_agg.phase == "Final refinement")
    ].sort_values("epoch")

    x = [0]
    y = [ALPHA_INIT]

    x += list(gate["epoch"])
    y += list(gate["mean_alpha"])

    # Final epochs continue after gate epoch 4.
    x += list(4 + final["epoch"])
    y += list(final["mean_alpha"])

    plt.plot(
        x,
        y,
        marker="o",
        label=arch
    )

plt.axhline(
    ALPHA_INIT,
    linestyle="--",
    linewidth=1,
    label=r"Initialization $\sigma(-4)$"
)

plt.xlabel("Training stage epoch")
plt.ylabel(r"Mean gate coefficient $\alpha$")
plt.xticks(
    range(0, 8),
    [
        "Init",
        "G1",
        "G2",
        "G3",
        "G4",
        "F1",
        "F2",
        "F3",
    ]
)

plt.legend()
plt.tight_layout()

plt.savefig(
    FIG / "alpha_training_trajectory.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    FIG / "alpha_training_trajectory.pdf",
    bbox_inches="tight"
)

plt.close()


# ---------------------------------------------------------
# Figures 2-4 — final alpha histograms
# ---------------------------------------------------------

for arch in ["DistilBERT", "GPT-2", "BART"]:

    vals = []

    for r in rows:

        if architecture(r["relative_path"]) != arch:
            continue

        if not is_final_selected(r):
            continue

        vals.extend(r["alpha_values"])

    vals = np.asarray(vals, dtype=float)

    np.savetxt(
        OUT / f"{arch.lower().replace('-', '')}_final_alpha_values.csv",
        vals,
        delimiter=","
    )

    plt.figure(figsize=(6.5, 4.2))

    plt.hist(
        vals,
        bins=np.linspace(0, 1, 31)
    )

    plt.axvline(
        ALPHA_INIT,
        linestyle="--",
        linewidth=1,
        label=r"Initialization $\sigma(-4)$"
    )

    plt.xlabel(r"Gate coefficient $\alpha$")
    plt.ylabel("Number of coordinates")
    plt.title(f"{arch}: final PGARC gate distribution")

    plt.legend()
    plt.tight_layout()

    safe = arch.lower().replace("-", "")

    plt.savefig(
        FIG / f"{safe}_final_alpha_histogram.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        FIG / f"{safe}_final_alpha_histogram.pdf",
        bbox_inches="tight"
    )

    plt.close()


# ---------------------------------------------------------
# Text audit
# ---------------------------------------------------------

with (OUT / "audit.txt").open("w") as f:

    f.write("TCSS-12 LEARNED GATE ANALYSIS\n")
    f.write("=============================\n\n")

    f.write(
        f"initial_alpha = {ALPHA_INIT:.8f}\n\n"
    )

    f.write("Architecture/stage summary\n")
    f.write("--------------------------\n")

    f.write(
        agg.to_string(index=False)
    )

    f.write("\n\nGate-to-final paired changes\n")
    f.write("----------------------------\n")

    f.write(
        delta.to_string(index=False)
    )

    f.write("\n\nFINAL=PASS\n")


print("\n=== TCSS-12 FINAL ALPHA ANALYSIS ===")
print(f"initial alpha = {ALPHA_INIT:.8f}")
print()
print(agg.to_string(index=False))
print()
print(delta.to_string(index=False))
print()
print("WROTE:", OUT)
print("FIGURES:", FIG)
print("FINAL=PASS")
