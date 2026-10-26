#!/usr/bin/env python3

from pathlib import Path
import json
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"

REPORT = (
    MASTER
    / "manuscript_reporting"
)

TABLES = REPORT / "tables"
SUMMARY = REPORT / "summary"

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# E4 — frozen validation-only sensitivity results
# ============================================================

lambda_adv = pd.DataFrame({
    "lambda_adv": [
        0.0,
        0.1,
        0.2,
        0.4,
        0.6,
        0.8,
    ],
    "Pworst_percent": [
        3.800,
        3.270,
        3.400,
        3.580,
        3.680,
        3.660,
    ],
    "Cbest_percent": [
        76.920,
        76.920,
        76.910,
        76.820,
        76.720,
        76.600,
    ],
})


lambda_ref = pd.DataFrame({
    "lambda_ref": [
        0.0,
        0.1,
        0.2,
        0.4,
    ],
    "Pworst_percent": [
        3.830,
        3.730,
        3.580,
        3.640,
    ],
    "Cbest_percent": [
        76.930,
        76.750,
        76.820,
        76.660,
    ],
})


lambda_norm = pd.DataFrame({
    "lambda_norm": [
        0.0,
        0.05,
        0.1,
        0.2,
    ],
    "Pworst_percent": [
        3.570,
        3.560,
        3.580,
        3.630,
    ],
    "Cbest_percent": [
        76.860,
        76.880,
        76.820,
        76.710,
    ],
})


persona_dim = pd.DataFrame({
    "persona_dim": [
        32,
        64,
        128,
        256,
    ],
    "Pworst_percent": [
        3.830,
        3.800,
        3.580,
        3.790,
    ],
    "Cbest_percent": [
        77.040,
        77.370,
        76.970,
        77.000,
    ],
})


critic_steps = pd.DataFrame({
    "critic_steps": [
        1,
        3,
        5,
        10,
    ],
    "Pworst_percent": [
        3.930,
        3.740,
        3.580,
        3.320,
    ],
    "Cbest_percent": [
        76.870,
        76.680,
        76.820,
        76.870,
    ],
})


# ============================================================
# E7 — frozen geometry / dependence results
# ============================================================

principal_angles = pd.DataFrame({
    "backbone": [
        "DistilBERT",
        "BERT",
        "DeBERTa",
    ],
    "principal_angle_mean_deg": [
        53.819,
        54.674,
        57.014,
    ],
    "principal_angle_sd_deg": [
        0.187,
        0.211,
        0.329,
    ],
    "subspace_affinity": [
        0.380445,
        0.372031,
        0.336149,
    ],
})


dependence = pd.DataFrame({
    "backbone": [
        "DistilBERT",
        "BERT",
        "DeBERTa",
    ],
    "correlation_reduction_percent": [
        21.42,
        16.30,
        12.51,
    ],
    "cka_reduction_percent": [
        39.64,
        29.50,
        27.83,
    ],
    "hsic_reduction_percent": [
        31.28,
        23.25,
        20.08,
    ],
})


orthogonality = {
    "backbone_seed_combinations": 9,
    "max_frobenius_error":
        2.3387569e-6,
    "max_off_diagonal":
        2.115e-7,
    "max_diagonal_deviation":
        4.502e-7,
    "max_condition_number_deviation_from_1":
        5.865e-7,
    "interpretation":
        (
            "Wp rows are numerically orthonormal. "
            "This does not imply z_p and z_c independence."
        ),
}


# ============================================================
# Save reporting registry
# ============================================================

files = {
    "E4_lambda_adv":
        TABLES
        / "R9_E4_LAMBDA_ADV_V001.csv",

    "E4_lambda_ref":
        TABLES
        / "R9_E4_LAMBDA_REF_V001.csv",

    "E4_lambda_norm":
        TABLES
        / "R9_E4_LAMBDA_NORM_V001.csv",

    "E4_persona_dim":
        TABLES
        / "R9_E4_PERSONA_DIM_V001.csv",

    "E4_critic_steps":
        TABLES
        / "R9_E4_CRITIC_STEPS_V001.csv",

    "E7_principal_angles":
        TABLES
        / "R9_E7_PRINCIPAL_ANGLES_V001.csv",

    "E7_dependence":
        TABLES
        / "R9_E7_DEPENDENCE_REDUCTION_V001.csv",
}


lambda_adv.to_csv(
    files["E4_lambda_adv"],
    index=False,
)

lambda_ref.to_csv(
    files["E4_lambda_ref"],
    index=False,
)

lambda_norm.to_csv(
    files["E4_lambda_norm"],
    index=False,
)

persona_dim.to_csv(
    files["E4_persona_dim"],
    index=False,
)

critic_steps.to_csv(
    files["E4_critic_steps"],
    index=False,
)

principal_angles.to_csv(
    files["E7_principal_angles"],
    index=False,
)

dependence.to_csv(
    files["E7_dependence"],
    index=False,
)


registry = {
    "artifact":
        "R9_MANUSCRIPT_FIGURE_REGISTRY",

    "version":
        "V001",

    "status":
        "REPORTING_ONLY",

    "E4_interpretation":
        (
            "Retrospective validation-only "
            "sensitivity analysis. "
            "No configuration change resulted."
        ),

    "frozen_adv_v2_configuration": {
        "lambda_adv": 0.4,
        "lambda_ref": 0.2,
        "lambda_norm": 0.1,
        "persona_dim": 128,
        "critic_steps": 5,
    },

    "E7_orthogonality":
        orthogonality,

    "E7_interpretation":
        (
            "Measured dependence decreases under several "
            "diagnostics, but no statistical-independence "
            "claim is made."
        ),

    "source_experiments": {
        "E4":
            "E4_FINAL_STATUS_V003",

        "E7":
            "frozen E7 geometry/dependence results",
    },

    "model_retraining":
        False,

    "benchmark_evaluation":
        False,

    "protocol_retuning":
        False,
}


registry_path = (
    SUMMARY
    / "R9_MANUSCRIPT_FIGURE_REGISTRY_V001.json"
)

registry_path.write_text(
    json.dumps(
        registry,
        indent=2
    ) + "\n"
)


print()
print("=" * 96)
print("R9 FIGURE REGISTRY")
print("=" * 96)

for name, path in files.items():
    print(
        f"{name:24s}: {path}"
    )

print()
print(
    "REGISTRY:",
    registry_path
)

print(
    "EXPERIMENTAL COMPUTATION : FALSE"
)

print(
    "MODEL RETRAINING         : FALSE"
)

print(
    "PROTOCOL RETUNING        : FALSE"
)

print("=" * 96)
