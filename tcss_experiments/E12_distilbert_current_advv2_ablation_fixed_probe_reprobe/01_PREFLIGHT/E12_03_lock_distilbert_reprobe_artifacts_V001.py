#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E3 = TAI / "E3_component_ablations"
E8 = TAI / "E8_efficiency_reproducibility"
E9 = TAI / "E9_architecture_family_generalization"

OUT = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
    / "00_PROTOCOL"
    / "E12_03_DISTILBERT_REPROBE_ARTIFACT_LOCK_V001.json"
)


E3_TRAINER = (
    E3
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

E3_PROTOCOL = (
    E3
    / "summary"
    / "E3_PROTOCOL_LOCK_V001.json"
)

EXPECTED_E3_TRAINER_SHA = (
    "8938c9ab9d0efb74dfd10c9867f6bd032"
    "baeb974534974476eb4f673a0560673"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


SEEDS = [42, 43, 44]

VARIANTS = [
    "no_adv",
    "fixed_critic",
    "no_ref",
    "frozen_gate",
    "no_norm",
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


def load_torch(path):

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


print("=" * 150)
print("E12_03 — DISTILBERT CORRECTED REPROBE ARTIFACT LOCK")
print("=" * 150)


# =====================================================================
# 1. E3 source/protocol
# =====================================================================

require(
    E3_TRAINER.exists(),
    f"Missing E3 trainer: {E3_TRAINER}",
)

require(
    sha256_file(E3_TRAINER)
    == EXPECTED_E3_TRAINER_SHA,
    "E3 trainer SHA mismatch.",
)

require(
    E3_PROTOCOL.exists(),
    f"Missing E3 protocol: {E3_PROTOCOL}",
)


protocol = json.loads(
    E3_PROTOCOL.read_text()
)


require(
    protocol.get("reference_model")
    == "Adv-v2",
    "E3 reference model mismatch.",
)

require(
    protocol.get("reference_retrained")
    is False,
    "E3 FULL was unexpectedly retrained.",
)

require(
    "reuse verified existing results"
    in protocol["ablations"]["E3_00"].lower(),
    "E3_00 is not explicitly a reused FULL reference.",
)


print("E3 TRAINER SHA              : PASS")
print("E3 FULL RETRAINED           : FALSE")
print("E3_00 FULL POLICY           : REUSE VERIFIED REFERENCE")


# =====================================================================
# 2. Resolve exactly 15 selected ablation checkpoints
# =====================================================================

endpoint_rows = []


expected_semantics = {

    "no_adv": {
        "adaptive_critic": False,
        "adversarial_objective_active": False,
        "gate_trainable": True,
        "effective_lambda_adv": 0.0,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "fixed_critic": {
        "adaptive_critic": False,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "no_ref": {
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.0,
        "effective_lambda_norm": 0.1,
    },

    "frozen_gate": {
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": False,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.1,
    },

    "no_norm": {
        "adaptive_critic": True,
        "adversarial_objective_active": True,
        "gate_trainable": True,
        "effective_lambda_adv": 0.4,
        "effective_lambda_ref": 0.2,
        "effective_lambda_norm": 0.0,
    },
}


for variant in VARIANTS:

    for seed in SEEDS:

        basename = (
            f"selected_{variant}_seed{seed}.pt"
        )

        matches = list(
            (E3 / "runs").rglob(
                basename
            )
        )

        require(
            len(matches) == 1,
            (
                f"{variant} S{seed}: "
                f"expected one selected checkpoint, "
                f"found {len(matches)}\n{matches}"
            ),
        )

        selected = matches[0]

        ckpt = load_torch(
            selected
        )

        require(
            int(ckpt["epoch"]) == 3,
            f"{variant} S{seed}: epoch != 3",
        )

        require(
            int(ckpt["seed"]) == seed,
            f"{variant} S{seed}: seed mismatch",
        )

        require(
            ckpt["ablation_mode"]
            == variant,
            (
                f"{variant} S{seed}: "
                "ablation mode mismatch"
            ),
        )

        require(
            "model_state_dict"
            in ckpt,
            (
                f"{variant} S{seed}: "
                "model_state_dict missing"
            ),
        )


        args = ckpt["args"]

        require(
            int(args["epochs"]) == 3,
            "E3 epochs changed.",
        )

        require(
            int(args["batch_size"]) == 64,
            "E3 batch size changed.",
        )

        require(
            int(args["max_length"]) == 128,
            "E3 max length changed.",
        )

        require(
            int(args["critic_steps"]) == 5,
            "E3 critic steps changed.",
        )

        require(
            float(args["lambda_adv"]) == 0.4,
            "E3 lambda_adv changed.",
        )

        require(
            float(args["lambda_ref"]) == 0.2,
            "E3 lambda_ref changed.",
        )

        require(
            float(args["lambda_zc_norm"]) == 0.1,
            "E3 lambda_norm changed.",
        )


        expected = expected_semantics[
            variant
        ]

        for key, value in expected.items():

            actual = ckpt[key]

            if isinstance(value, float):
                require(
                    abs(float(actual) - value)
                    < 1e-12,
                    (
                        f"{variant} S{seed}: "
                        f"{key}={actual} != {value}"
                    ),
                )

            else:
                require(
                    actual is value,
                    (
                        f"{variant} S{seed}: "
                        f"{key}={actual} != {value}"
                    ),
                )


        # selected_* must be the exact epoch-03 artifact.
        epoch3 = (
            selected.parent
            / "epoch_03_linear_adv.pt"
        )

        require(
            epoch3.exists(),
            (
                f"Missing epoch-03 checkpoint: "
                f"{epoch3}"
            ),
        )

        selected_sha = sha256_file(
            selected
        )

        epoch3_sha = sha256_file(
            epoch3
        )

        require(
            selected_sha == epoch3_sha,
            (
                f"{variant} S{seed}: "
                "selected checkpoint differs "
                "from epoch-03."
            ),
        )


        endpoint_rows.append({
            "seed": seed,
            "variant": variant,
            "selected_checkpoint":
                str(selected),
            "selected_checkpoint_sha256":
                selected_sha,
            "epoch03_checkpoint":
                str(epoch3),
            "epoch03_checkpoint_sha256":
                epoch3_sha,
        })


require(
    len(endpoint_rows) == 15,
    "Expected 15 canonical E3 ablation endpoints.",
)


print("E3 SELECTED ABLATIONS       : 15/15 PASS")
print("SELECTED == EPOCH03         : 15/15 PASS")
print("E3 COMPONENT SEMANTICS      : 15/15 PASS")


# =====================================================================
# 3. Corrected FULL cache identity
# =====================================================================

def corrected_full_cache(seed):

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


def e9_distil_full_cache(seed):

    return (
        E9
        / "05_CACHE"
        / "E9_19_FIXED_PROBE_FINAL_ZC_V001"
        / "DISTILBERT_ENCODER_ONLY"
        / f"S{seed}"
    )


identity_rows = []


for seed in SEEDS:

    corrected = corrected_full_cache(
        seed
    )

    e9_cache = e9_distil_full_cache(
        seed
    )


    require(
        corrected.exists(),
        f"Corrected FULL cache missing: {corrected}",
    )

    require(
        e9_cache.exists(),
        f"E9 DistilBERT FULL cache missing: {e9_cache}",
    )


    # Fixed population must be identical.
    for name, expected_sha in [
        ("train_indices.npy", TRAIN_INDEX_SHA),
        ("val_indices.npy", VAL_INDEX_SHA),
    ]:

        require(
            sha256_file(corrected / name)
            == expected_sha,
            (
                f"S{seed} corrected "
                f"{name} SHA mismatch"
            ),
        )

        require(
            sha256_file(e9_cache / name)
            == expected_sha,
            (
                f"S{seed} E9 "
                f"{name} SHA mismatch"
            ),
        )


    # Labels also must be bitwise identical.
    for name in [
        "train_persona_labels.npy",
        "val_persona_labels.npy",
        "train_content_labels.npy",
        "val_content_labels.npy",
    ]:

        a = np.load(
            corrected / name
        )

        b = np.load(
            e9_cache / name
        )

        require(
            np.array_equal(a, b),
            (
                f"S{seed}: fixed label "
                f"mismatch: {name}"
            ),
        )


    rep_identity = {}


    for name in [
        "ZC_FINAL_ADVV2_train.npy",
        "ZC_FINAL_ADVV2_val.npy",
    ]:

        a_path = corrected / name
        b_path = e9_cache / name

        a = np.load(
            a_path,
            mmap_mode="r",
        )

        b = np.load(
            b_path,
            mmap_mode="r",
        )

        require(
            tuple(a.shape)
            == tuple(b.shape),
            (
                f"S{seed} {name}: "
                "shape mismatch"
            ),
        )

        exact_equal = bool(
            np.array_equal(
                np.asarray(a),
                np.asarray(b),
            )
        )

        require(
            exact_equal,
            (
                f"S{seed}: corrected FULL "
                f"representation differs from "
                f"E9 DistilBERT FULL: {name}"
            ),
        )

        rep_identity[name] = {
            "exact_array_equal": True,
            "corrected_sha256":
                sha256_file(a_path),
            "e9_sha256":
                sha256_file(b_path),
        }


    identity_rows.append({
        "seed": seed,
        "corrected_cache":
            str(corrected),
        "e9_distilbert_cache":
            str(e9_cache),
        "representations":
            rep_identity,
    })


require(
    len(identity_rows) == 3,
    "Expected three FULL identity audits.",
)


print("FULL FIXED POPULATION       : 3/3 PASS")
print("FULL FIXED LABELS           : 3/3 PASS")
print("FULL ZC ARRAY IDENTITY      : 3/3 PASS")
print("E3 FULL REUSE PROVEN        : TRUE")


# =====================================================================
# 4. Freeze E12 path
# =====================================================================

lock = {

    "experiment":
        "E12",

    "purpose":
        (
            "Re-probe current DistilBERT E3 "
            "component ablations under the "
            "corrected fixed external-probe protocol."
        ),

    "status":
        "LOCKED",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "seeds":
        SEEDS,

    "variants": [
        "FULL",
        *VARIANTS,
    ],

    "e3_trainer":
        str(E3_TRAINER),

    "e3_trainer_sha256":
        EXPECTED_E3_TRAINER_SHA,

    "e3_protocol":
        str(E3_PROTOCOL),

    "e3_protocol_sha256":
        sha256_file(E3_PROTOCOL),

    "full_reference_policy":
        "REUSE_EXISTING_ADV_V2",

    "full_reference_retrained":
        False,

    "full_representation_identity_proven":
        True,

    "full_corrected_fixed_probe_results_reused":
        15,

    "new_ablation_representation_endpoints":
        15,

    "new_external_attacker_runs":
        75,

    "final_attacker_results":
        90,

    "attacker_seed":
        42,

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        TRAIN_INDEX_SHA,

    "val_indices_sha256":
        VAL_INDEX_SHA,

    "representation":
        "L2_NORMALIZED_ZC",

    "model_retraining":
        False,

    "ablation_retraining":
        False,

    "hyperparameter_retuning":
        False,

    "validation_model_selection":
        False,

    "legacy_test_used":
        False,

    "canonical_e3_ablation_endpoints":
        endpoint_rows,

    "full_cache_identity_audit":
        identity_rows,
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


lock_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{lock_sha}  {OUT.name}\n"
)


print()
print("=" * 150)
print("E12_03 FINAL REPROBE DECISION")
print("=" * 150)

print("E3 FULL RETRAINED            : FALSE")
print("FULL REPRESENTATION IDENTICAL: TRUE")
print("FULL ATTACK RESULTS REUSED   : 15")
print("E3 ABLATION ENDPOINTS        : 15")
print("NEW REPRESENTATION EXPORTS   : 15")
print("NEW EXTERNAL ATTACKS         : 75")
print("FINAL RESULT CELLS           : 90")
print("ATTACKER RNG                 : 42")
print("LEGACY TEST                  : FALSE")
print("RETUNING                     : FALSE")

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 150)
print(
    "FINAL: E12 DISTILBERT "
    "CORRECTED REPROBE ARTIFACT LOCK PASS"
)
print("=" * 150)
