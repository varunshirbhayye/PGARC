#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json


# ======================================================================
# PROJECT3 PATHS
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)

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
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V002.json"
)


# ======================================================================
# FROZEN SHAS
# ======================================================================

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


# ======================================================================
# HELPERS
# ======================================================================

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


def require_sha(path, expected, label):

    require(
        path.exists(),
        f"{label} missing: {path}",
    )

    actual = sha256_file(path)

    require(
        actual == expected,
        (
            f"{label} SHA mismatch\n"
            f"actual   : {actual}\n"
            f"expected : {expected}"
        ),
    )

    return actual


def compact_source(path):

    """
    Remove whitespace only.

    This avoids dependence on source formatting such as:
        x = (
            y
            not in {...}
        )

    while preserving operators, identifiers, strings,
    and exact executable source tokens.
    """

    return "".join(
        path.read_text(
            errors="ignore"
        ).split()
    )


def require_fragment(
    compact_text,
    fragment,
    label,
):

    require(
        fragment in compact_text,
        (
            f"Source verification failed: {label}\n"
            f"Expected compact fragment:\n"
            f"{fragment}"
        ),
    )


# ======================================================================
# START
# ======================================================================

print("=" * 150)
print(
    "E11_04 V002 — CANONICAL ADV-v2 "
    "ABLATION SEMANTIC RECONCILIATION"
)
print("=" * 150)


# ======================================================================
# 1. IMMUTABLE PROVENANCE
# ======================================================================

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


# ======================================================================
# 2. EXACT E3 CURRENT SEMANTICS
# ======================================================================

e3 = compact_source(E3)


require_fragment(
    e3,
    (
        'adaptive_critic=('
        'ablation_modenotin'
        '{"no_adv","fixed_critic"}'
        ')'
    ),
    "E3 adaptive critic policy",
)


require_fragment(
    e3,
    (
        'adversarial_objective_active=('
        'ablation_mode!="no_adv"'
        ')'
    ),
    "E3 adversarial objective policy",
)


require_fragment(
    e3,
    (
        'gate_trainable=('
        'ablation_mode!="frozen_gate"'
        ')'
    ),
    "E3 trainable-gate policy",
)


require_fragment(
    e3,
    (
        'effective_lambda_adv=('
        'args.lambda_adv'
        'ifadversarial_objective_active'
        'else0.0'
        ')'
    ),
    "E3 effective lambda_adv",
)


require_fragment(
    e3,
    (
        'effective_lambda_ref=('
        '0.0'
        'ifablation_mode=="no_ref"'
        'elseargs.lambda_ref'
        ')'
    ),
    "E3 effective lambda_ref",
)


require_fragment(
    e3,
    (
        'effective_lambda_norm=('
        '0.0'
        'ifablation_mode=="no_norm"'
        'elseargs.lambda_zc_norm'
        ')'
    ),
    "E3 effective lambda_norm",
)


require_fragment(
    e3,
    (
        'main_loss=('
        'content_ce'
        '+effective_lambda_norm*norm_loss'
        '+effective_lambda_ref*ref_loss'
        '-effective_lambda_adv*adv_ce'
        ')'
    ),
    "E3 effective main objective",
)


print()
print(
    "E3 CANONICAL SOURCE SEMANTICS     : PASS"
)

print(
    "NOADV adaptive critic             : FALSE"
)

print(
    "NOADV adversarial objective       : FALSE"
)

print(
    "FIXEDCRITIC adaptive critic       : FALSE"
)

print(
    "FIXEDCRITIC adversarial objective : TRUE"
)

print(
    "NOREF lambda_ref                  : 0.0"
)

print(
    "FROZENGATE gate trainable         : FALSE"
)

print(
    "NONORM lambda_zc_norm             : 0.0"
)


# ======================================================================
# 3. VERIFY E6 DIFFERENCE
# ======================================================================

e6 = compact_source(E6)


require_fragment(
    e6,
    (
        'ifargs.ablation=="NOADV":'
        'args.lambda_adv=0.0'
    ),
    "E6 NOADV lambda behavior",
)


require_fragment(
    e6,
    (
        'for_inrange('
        '0'
        'ifargs.ablation=="FIXEDCRITIC"'
        'elseargs.critic_steps'
        '):'
    ),
    "E6 critic-update policy",
)


require_fragment(
    e6,
    (
        'model.gate_logits.requires_grad=('
        'args.ablation!="FROZENGATE"'
        ')'
    ),
    "E6 frozen-gate policy",
)


print()
print(
    "E6 IMPLEMENTATION CROSSCHECK"
)

print(
    "NOADV lambda_adv                  : 0.0"
)

print(
    "NOADV critic updates disabled     : FALSE"
)

print(
    "FIXEDCRITIC critic updates        : 0"
)

print(
    "E6 NOADV == canonical E3          : FALSE"
)

print(
    "E6 DIRECT TRAINER REUSE           : FALSE"
)


# ======================================================================
# 4. VERIFY E9 ARCHITECTURE-GENERIC SUBSTRATE
# ======================================================================

e9 = compact_source(E9)


for fragment, label in [

    (
        '"GPT2_DECODER_ONLY"',
        "E9 GPT2 support",
    ),

    (
        '"BART_ENCODER_SIDE"',
        "E9 BART support",
    ),

    (
        "classFrozenRepresentationDataset",
        "E9 frozen representation dataset",
    ),

    (
        "classContentExtractor",
        "E9 content extractor",
    ),

    (
        "classContentClassifier",
        "E9 content classifier",
    ),

    (
        "classLinearPersonaCritic",
        "E9 linear critic",
    ),

]:

    require_fragment(
        e9,
        fragment,
        label,
    )


require_fragment(
    e9,
    (
        'main_loss=('
        'content_ce'
        '+LAMBDA_ZC_NORM*norm_loss'
        '+LAMBDA_REF*ref_loss'
        '-LAMBDA_ADV*adv_ce'
        ')'
    ),
    "E9 canonical Adv-v2 main objective",
)


require_fragment(
    e9,
    (
        'final_source=('
        'args.output_dir'
        '/"epoch_03_adaptive_adv.pt"'
        ')'
    ),
    "E9 fixed epoch-3 final source",
)


require_fragment(
    e9,
    '"validation_used_for_selection":False',
    "E9 no validation model selection",
)


require_fragment(
    e9,
    '"legacy_test_used":False',
    "E9 no legacy test",
)


print()
print(
    "E9 ARCHITECTURE SUBSTRATE         : PASS"
)

print(
    "GPT2 support                      : PASS"
)

print(
    "BART support                      : PASS"
)

print(
    "Current Adv-v2 objective          : PASS"
)

print(
    "Fixed final epoch                 : 3"
)

print(
    "Validation selection              : FALSE"
)

print(
    "Legacy test                       : FALSE"
)


# ======================================================================
# 5. AUTHORITATIVE E11 SEMANTICS
# ======================================================================

SEMANTICS = {

    "FULL": {

        "adaptive_critic":
            True,

        "critic_steps":
            5,

        "adversarial_objective":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "gate_trainable":
            True,

        "lambda_zc_norm":
            0.10,

        "new_training":
            False,

        "reference":
            "reuse_existing_E9_FULL",
    },


    "NOADV": {

        "adaptive_critic":
            False,

        "critic_steps":
            0,

        "adversarial_objective":
            False,

        "lambda_adv":
            0.0,

        "lambda_ref":
            0.20,

        "gate_trainable":
            True,

        "lambda_zc_norm":
            0.10,

        "new_training":
            True,
    },


    "FIXEDCRITIC": {

        "adaptive_critic":
            False,

        "critic_steps":
            0,

        "adversarial_objective":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "gate_trainable":
            True,

        "lambda_zc_norm":
            0.10,

        "new_training":
            True,
    },


    "NOREF": {

        "adaptive_critic":
            True,

        "critic_steps":
            5,

        "adversarial_objective":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.0,

        "gate_trainable":
            True,

        "lambda_zc_norm":
            0.10,

        "new_training":
            True,
    },


    "FROZENGATE": {

        "adaptive_critic":
            True,

        "critic_steps":
            5,

        "adversarial_objective":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "gate_trainable":
            False,

        "lambda_zc_norm":
            0.10,

        "new_training":
            True,
    },


    "NONORM": {

        "adaptive_critic":
            True,

        "critic_steps":
            5,

        "adversarial_objective":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "gate_trainable":
            True,

        "lambda_zc_norm":
            0.0,

        "new_training":
            True,
    },
}


# ======================================================================
# 6. INTERNAL SEMANTIC ASSERTIONS
# ======================================================================

require(
    SEMANTICS["NOADV"]["critic_steps"] == 0,
    "NOADV critic must be frozen.",
)

require(
    SEMANTICS["NOADV"]["lambda_adv"] == 0.0,
    "NOADV lambda_adv must be zero.",
)

require(
    SEMANTICS["FIXEDCRITIC"]["critic_steps"] == 0,
    "FIXEDCRITIC critic must be frozen.",
)

require(
    SEMANTICS["FIXEDCRITIC"]["lambda_adv"] == 0.40,
    (
        "FIXEDCRITIC must retain "
        "the adversarial objective."
    ),
)

require(
    SEMANTICS["NOREF"]["lambda_ref"] == 0.0,
    "NOREF lambda_ref must be zero.",
)

require(
    SEMANTICS["FROZENGATE"]["gate_trainable"]
    is False,
    "FROZENGATE must freeze the gate.",
)

require(
    SEMANTICS["NONORM"]["lambda_zc_norm"] == 0.0,
    "NONORM lambda_zc_norm must be zero.",
)

require(
    SEMANTICS["FULL"]["new_training"] is False,
    "FULL must reuse E9.",
)


# ======================================================================
# 7. WRITE IMMUTABLE SEMANTIC LOCK
# ======================================================================

LOCK_DATA = {

    "experiment":
        "E11",

    "stage":
        "E11_04_SEMANTIC_RECONCILIATION",

    "version":
        "V002",

    "project":
        "Project3",

    "method":
        "Adv-v2",

    "component_semantics_authority":
        (
            "Project3 E3 canonical "
            "component-ablation trainer"
        ),

    "architecture_training_substrate":
        (
            "Project3 E9 frozen-representation "
            "architecture-family trainer"
        ),

    "verification_method":
        (
            "exact source SHA plus "
            "whitespace-normalized executable "
            "source fragments"
        ),

    "failed_v001_reason":
        (
            "V001 used verbose-style multiline "
            "regular expressions without re.X; "
            "the verification failure was caused "
            "by the audit regex, not E3 semantics."
        ),

    "e6_direct_reuse":
        False,

    "e6_direct_reuse_reason":
        (
            "E6 NOADV zeros lambda_adv but its "
            "critic-update loop is disabled only "
            "for FIXEDCRITIC. Canonical E3 NOADV "
            "uses a non-adaptive critic."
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

    "architectures": [
        "GPT2_DECODER_ONLY",
        "BART_ENCODER_SIDE",
    ],

    "seeds": [
        42,
        43,
        44,
    ],

    "new_endpoint_count":
        30,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "post_result_retuning":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "old_e10_used":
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


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        LOCK_DATA,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


OUT_SHA = sha256_file(
    OUT
)


SHA_PATH = (
    OUT.parent
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V002.sha256"
)

SHA_PATH.write_text(
    f"{OUT_SHA}  {OUT.name}\n"
)


# ======================================================================
# FINAL
# ======================================================================

print()
print("=" * 150)
print(
    "E11_04 V002 FINAL SEMANTIC LOCK"
)
print("=" * 150)

print(
    "SOURCE SHAS                     : PASS"
)

print(
    "E3 CANONICAL SEMANTICS          : PASS"
)

print(
    "E6 DIFFERENCE VERIFIED          : PASS"
)

print(
    "E9 ARCHITECTURE SUBSTRATE       : PASS"
)

print(
    "SEMANTIC AUTHORITY              : E3"
)

print(
    "ARCHITECTURE SUBSTRATE          : E9"
)

print(
    "E6 DIRECT REUSE                 : FALSE"
)

print(
    "NOADV CRITIC STEPS              : 0"
)

print(
    "NOADV lambda_adv                : 0.0"
)

print(
    "FIXEDCRITIC CRITIC STEPS        : 0"
)

print(
    "FIXEDCRITIC lambda_adv          : 0.4"
)

print(
    "NOREF lambda_ref                : 0.0"
)

print(
    "FROZENGATE trainable            : FALSE"
)

print(
    "NONORM lambda_zc_norm           : 0.0"
)

print(
    "FULL RETRAINED                  : FALSE"
)

print(
    "NEW TRAINING ENDPOINTS          : 30"
)

print(
    "ARCH-SPECIFIC RETUNING          : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING          : FALSE"
)

print(
    "LEGACY TEST USED                : FALSE"
)

print(
    "PROJECT2 USED                   : FALSE"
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
    "SEMANTICS LOCK V002 PASS"
)
print("=" * 150)
