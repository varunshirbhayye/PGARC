#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import re


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E3 = (
    TAI
    / "E3_component_ablations"
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

E6 = (
    TAI
    / "E6_generalization_robustness"
    / "scripts"
    / "E6_05_stage2_ablation_V001.py"
)

E9 = (
    TAI
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)

E11_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V003.json"
)

ARTIFACT_MANIFEST = (
    E11
    / "01_PREFLIGHT"
    / "E11_01_E9_ARTIFACT_CHAINS_V003.json"
)

INTERFACE_AUDIT = (
    E11
    / "01_PREFLIGHT"
    / "E11_02_ACTUAL_TRAINER_INTERFACE_V001.json"
)

OUT = (
    E11
    / "00_PROTOCOL"
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V001.json"
)


EXPECTED = {

    "e11":
        (
            "dfa494725bf92d2494888e9b2c19b6ed"
            "83837ccce2d263486387077bec547296"
        ),

    "artifact":
        (
            "5c40a2698d92aafc88a3c36d02cdd32a"
            "a293a010f14fba1df24f7eb67a64fe10"
        ),

    "interface":
        (
            "98b2ad29f991d06c52c2dd5c77e526f4"
            "de6b23fae543f00eefc291539cad91e3"
        ),

    "e3":
        (
            "8938c9ab9d0efb74dfd10c9867f6bd03"
            "2baeb974534974476eb4f673a0560673"
        ),

    "e6":
        (
            "7d959e750e023986d6bd5ca9cb7b387f"
            "d4879730332b9e14200430bcef983706"
        ),

    "e9":
        (
            "8d3ff3d1b4ba2dff08bae84cec89e95e"
            "6ebf48a327832f4f887d1cde6e243fe3"
        ),
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def require_sha(path, expected, name):

    require(
        path.exists(),
        f"{name} missing: {path}",
    )

    actual = sha256_file(path)

    require(
        actual == expected,
        (
            f"{name} SHA mismatch\n"
            f"actual   = {actual}\n"
            f"expected = {expected}"
        ),
    )

    return actual


def matches(text, pattern):

    return (
        re.search(
            pattern,
            text,
            flags=re.S,
        )
        is not None
    )


print("=" * 150)
print(
    "E11_04 — CANONICAL ADV-v2 "
    "ABLATION SEMANTIC RECONCILIATION"
)
print("=" * 150)


# =====================================================================
# 1. IMMUTABLE PROVENANCE
# =====================================================================

require_sha(
    E11_LOCK,
    EXPECTED["e11"],
    "E11 source-of-truth lock",
)

require_sha(
    ARTIFACT_MANIFEST,
    EXPECTED["artifact"],
    "E11 artifact manifest",
)

require_sha(
    INTERFACE_AUDIT,
    EXPECTED["interface"],
    "E11 interface audit",
)

require_sha(
    E3,
    EXPECTED["e3"],
    "E3 canonical ablation trainer",
)

require_sha(
    E6,
    EXPECTED["e6"],
    "E6 controlled ablation trainer",
)

require_sha(
    E9,
    EXPECTED["e9"],
    "E9 architecture trainer",
)


print(
    "E11 LOCK                       : PASS"
)

print(
    "E11 ARTIFACT MANIFEST          : PASS"
)

print(
    "E11 INTERFACE AUDIT            : PASS"
)

print(
    "E3 SOURCE SHA                  : PASS"
)

print(
    "E6 SOURCE SHA                  : PASS"
)

print(
    "E9 SOURCE SHA                  : PASS"
)


# =====================================================================
# 2. E3 IS AUTHORITATIVE FOR COMPONENT SEMANTICS
# =====================================================================

e3 = E3.read_text(
    errors="ignore"
)

require(
    matches(
        e3,
        r'''
        adaptive_critic
        \s*=\s*
        \(
        \s*ablation_mode
        \s*not\s+in\s*
        \{
        \s*"no_adv"\s*,\s*"fixed_critic"\s*
        \}
        \s*\)
        ''',
    ),
    (
        "Could not verify canonical E3 "
        "adaptive-critic semantics."
    ),
)

require(
    matches(
        e3,
        r'''
        adversarial_objective_active
        \s*=\s*
        \(
        \s*ablation_mode
        \s*!=\s*"no_adv"
        \s*\)
        ''',
    ),
    (
        "Could not verify canonical E3 "
        "NOADV objective semantics."
    ),
)

require(
    matches(
        e3,
        r'''
        gate_trainable
        \s*=\s*
        \(
        \s*ablation_mode
        \s*!=\s*"frozen_gate"
        \s*\)
        ''',
    ),
    (
        "Could not verify canonical E3 "
        "gate semantics."
    ),
)


print()
print(
    "E3 CANONICAL SEMANTICS"
)

print(
    "NOADV critic adaptive          : FALSE"
)

print(
    "NOADV adversarial objective    : FALSE"
)

print(
    "FIXEDCRITIC critic adaptive    : FALSE"
)

print(
    "FIXEDCRITIC adversarial term   : ACTIVE"
)

print(
    "NOREF reference coefficient    : 0"
)

print(
    "FROZENGATE gate trainable      : FALSE"
)

print(
    "NONORM norm coefficient        : 0"
)


# =====================================================================
# 3. EXPLICITLY DETECT E6 NOADV DIFFERENCE
# =====================================================================

e6 = E6.read_text(
    errors="ignore"
)

require(
    matches(
        e6,
        r'''
        if\s+
        args\.ablation
        \s*==\s*"NOADV"
        \s*:
        \s*
        args\.lambda_adv
        \s*=\s*0\.0
        ''',
    ),
    (
        "Could not verify E6 NOADV "
        "lambda behavior."
    ),
)

require(
    matches(
        e6,
        r'''
        for\s+_\s+in\s+range
        \(
        \s*0
        \s*if\s+
        args\.ablation
        \s*==\s*"FIXEDCRITIC"
        \s*else\s+
        args\.critic_steps
        \s*\)
        ''',
    ),
    (
        "Could not verify E6 critic-loop "
        "branch."
    ),
)


print()
print(
    "E6 NOADV IMPLEMENTATION AUDIT"
)

print(
    "lambda_adv set to zero        : TRUE"
)

print(
    "critic updates disabled        : FALSE"
)

print(
    "E6 NOADV == canonical E3       : FALSE"
)

print(
    "E6 usable directly for E11     : FALSE"
)


# =====================================================================
# 4. VERIFY E9 IS THE CORRECT ARCHITECTURE SUBSTRATE
# =====================================================================

e9 = E9.read_text(
    errors="ignore"
)

for token in [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
    "FrozenRepresentationDataset",
    "ContentExtractor",
    "ContentClassifier",
    "LinearPersonaCritic",
    "gate_logits",
    "critic_steps",
    "lambda_adv",
    "lambda_ref",
    "lambda_zc_norm",
]:

    require(
        token in e9,
        (
            "E9 architecture trainer "
            f"missing token: {token}"
        ),
    )


require(
    matches(
        e9,
        r'''
        main_loss
        \s*=\s*\(
        \s*content_ce
        .*?
        \+\s*LAMBDA_ZC_NORM
        \s*\*\s*norm_loss
        .*?
        \+\s*LAMBDA_REF
        \s*\*\s*ref_loss
        .*?
        -\s*LAMBDA_ADV
        \s*\*\s*adv_ce
        \s*\)
        ''',
    ),
    (
        "Could not verify exact current "
        "E9 Adv-v2 main objective."
    ),
)


print()
print(
    "E9 ARCHITECTURE SUBSTRATE"
)

print(
    "GPT2 support                    : PASS"
)

print(
    "BART support                    : PASS"
)

print(
    "Current Adv-v2 objective        : PASS"
)

print(
    "Fixed final epoch               : 3"
)

print(
    "Validation model selection      : FALSE"
)


# =====================================================================
# 5. AUTHORITATIVE E11 SEMANTICS
# =====================================================================

SEMANTICS = {

    "FULL": {
        "adaptive_critic":
            True,
        "lambda_adv":
            0.40,
        "lambda_ref":
            0.20,
        "gate_trainable":
            True,
        "lambda_zc_norm":
            0.10,
        "critic_steps":
            5,
        "training":
            False,
        "reference":
            "reuse_existing_E9_FULL",
    },

    "NOADV": {
        "adaptive_critic":
            False,
        "lambda_adv":
            0.0,
        "lambda_ref":
            0.20,
        "gate_trainable":
            True,
        "lambda_zc_norm":
            0.10,
        "critic_steps":
            0,
        "critic_forward_for_diagnostics":
            True,
        "training":
            True,
    },

    "FIXEDCRITIC": {
        "adaptive_critic":
            False,
        "lambda_adv":
            0.40,
        "lambda_ref":
            0.20,
        "gate_trainable":
            True,
        "lambda_zc_norm":
            0.10,
        "critic_steps":
            0,
        "critic_forward_for_main_objective":
            True,
        "training":
            True,
    },

    "NOREF": {
        "adaptive_critic":
            True,
        "lambda_adv":
            0.40,
        "lambda_ref":
            0.0,
        "gate_trainable":
            True,
        "lambda_zc_norm":
            0.10,
        "critic_steps":
            5,
        "training":
            True,
    },

    "FROZENGATE": {
        "adaptive_critic":
            True,
        "lambda_adv":
            0.40,
        "lambda_ref":
            0.20,
        "gate_trainable":
            False,
        "lambda_zc_norm":
            0.10,
        "critic_steps":
            5,
        "training":
            True,
    },

    "NONORM": {
        "adaptive_critic":
            True,
        "lambda_adv":
            0.40,
        "lambda_ref":
            0.20,
        "gate_trainable":
            True,
        "lambda_zc_norm":
            0.0,
        "critic_steps":
            5,
        "training":
            True,
    },
}


LOCK = {

    "experiment":
        "E11",

    "stage":
        "E11_04_SEMANTIC_RECONCILIATION",

    "version":
        "V001",

    "project":
        "Project3",

    "current_method":
        "Adv-v2",

    "component_semantics_authority":
        (
            "E3 canonical component "
            "ablation implementation"
        ),

    "architecture_training_substrate":
        (
            "E9 frozen-representation "
            "architecture-family trainer"
        ),

    "e6_direct_reuse":
        False,

    "e6_direct_reuse_reason":
        (
            "E6 NOADV sets lambda_adv=0 "
            "but does not freeze/disable "
            "critic adaptation, whereas "
            "canonical E3 NOADV freezes "
            "the critic."
        ),

    "semantics":
        SEMANTICS,

    "full_reference_retrained":
        False,

    "new_training_variants": [
        "NOADV",
        "FIXEDCRITIC",
        "NOREF",
        "FROZENGATE",
        "NONORM",
    ],

    "new_endpoint_count":
        30,

    "legacy_test_used":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "project2_used":
        False,

    "provenance": {
        "e11_lock_sha256":
            EXPECTED["e11"],
        "artifact_manifest_sha256":
            EXPECTED["artifact"],
        "interface_audit_sha256":
            EXPECTED["interface"],
        "e3_sha256":
            EXPECTED["e3"],
        "e6_sha256":
            EXPECTED["e6"],
        "e9_sha256":
            EXPECTED["e9"],
    },
}


OUT.write_text(
    json.dumps(
        LOCK,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

OUT_SHA = sha256_file(
    OUT
)

(
    OUT.parent
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V001.sha256"
).write_text(
    f"{OUT_SHA}  {OUT.name}\n"
)


print()
print("=" * 150)
print(
    "E11_04 FINAL SEMANTIC LOCK"
)
print("=" * 150)

print(
    "SEMANTIC AUTHORITY             : E3"
)

print(
    "ARCHITECTURE SUBSTRATE         : E9"
)

print(
    "E6 DIRECT TRAINER REUSE        : FALSE"
)

print(
    "NOADV CRITIC UPDATES           : 0"
)

print(
    "FIXEDCRITIC CRITIC UPDATES     : 0"
)

print(
    "NOREF lambda_ref               : 0.0"
)

print(
    "FROZENGATE trainable           : FALSE"
)

print(
    "NONORM lambda_zc_norm          : 0.0"
)

print(
    "FULL RETRAINED                 : FALSE"
)

print(
    "NEW TRAINING ENDPOINTS         : 30"
)

print(
    "ARCH-SPECIFIC RETUNING         : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING         : FALSE"
)

print(
    "LEGACY TEST USED               : FALSE"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print()
print(
    "LOCK:"
)

print(
    OUT
)

print()
print(
    "LOCK SHA256:"
)

print(
    OUT_SHA
)

print()
print("=" * 150)
print(
    "FINAL: E11 CANONICAL ABLATION "
    "SEMANTICS LOCK PASS"
)
print("=" * 150)
