#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import torch


# ======================================================================
# PROJECT3 ONLY
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E3 = TAI / "E3_component_ablations"

E6 = (
    TAI
    / "E6_generalization_robustness"
)

E9 = (
    TAI
    / "E9_architecture_family_generalization"
)

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)


# ======================================================================
# CURRENT PROJECT3 SOURCES
# ======================================================================

E3_LOCK = (
    E3
    / "summary"
    / "E3_PROTOCOL_LOCK_V001.json"
)

E3_TRAINER = (
    E3
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

E6_TRAINER = (
    E6
    / "scripts"
    / "E6_05_stage2_ablation_V001.py"
)

E9_TRAINER = (
    E9
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V003.json"
)


# ======================================================================
# ARCHITECTURES / SEEDS
# ======================================================================

ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]


# ======================================================================
# CURRENT ADV-v2 VARIANTS ONLY
# ======================================================================

VARIANTS = [
    "FULL",
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

TRAINED_ABLATIONS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]


# ======================================================================
# FROZEN E9 REPRESENTATIONS
# ======================================================================

H_PATHS = {

    "GPT2_DECODER_ONLY": {

        "train":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_train.npy",

        "val":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V001"
            / "GPT2_DECODER_ONLY"
            / "H_val.npy",
    },

    "BART_ENCODER_SIDE": {

        "train":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_train.npy",

        "val":
            E9
            / "05_CACHE"
            / "E9_02_FROZEN_BACKBONE_REP_V002"
            / "BART_ENCODER_SIDE"
            / "H_RAW_val.npy",
    },
}


# ======================================================================
# CURRENT PROJECT3 PRODUCTION DISTILBERT REFERENCES
# ======================================================================

def production_final_checkpoint(seed):

    return (
        ROOT
        / "results"
        / "stage2_linear_adv"
        / f"selected_linear_adv_seed{seed}.pt"
    )


# ======================================================================
# HELPERS
# ======================================================================

def require(
    condition,
    message,
):

    if not condition:
        raise RuntimeError(
            message
        )


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def torch_load(path):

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


def args_to_dict(
    args,
):

    if isinstance(
        args,
        dict,
    ):
        return args

    try:
        return vars(args)

    except Exception:

        raise RuntimeError(
            "Checkpoint args cannot "
            "be converted to dictionary."
        )


def equal_value(
    actual,
    expected,
):

    if isinstance(
        expected,
        float,
    ):

        try:

            return (
                abs(
                    float(actual)
                    - expected
                )
                < 1e-12
            )

        except Exception:

            return False

    return actual == expected


def project2_strings(
    obj,
):

    found = []

    def visit(x):

        if isinstance(
            x,
            dict,
        ):

            for k, v in x.items():

                visit(k)
                visit(v)

        elif isinstance(
            x,
            (list, tuple, set),
        ):

            for v in x:
                visit(v)

        else:

            s = str(x)

            if (
                "/Project2/" in s
                or "\\Project2\\" in s
            ):
                found.append(s)

    visit(obj)

    return found


# ======================================================================
# START
# ======================================================================

print("=" * 150)
print(
    "E11_00 V003 — CURRENT PROJECT3 ADV-V2 "
    "SOURCE-OF-TRUTH PREFLIGHT"
)
print("=" * 150)


# ======================================================================
# 1. PROJECT BOUNDARY
# ======================================================================

require(
    ROOT.exists(),
    f"Missing Project3 root: {ROOT}",
)

require(
    "/Project3/" in str(ROOT),
    "Project root is not Project3.",
)

require(
    "/Project2/" not in str(ROOT),
    "Project2 root detected.",
)

print(
    "PROJECT ROOT                       : PROJECT3 PASS"
)

print(
    "PROJECT2 USED                      : FALSE"
)


# ======================================================================
# 2. REQUIRED CURRENT SOURCE FILES
# ======================================================================

for path in [
    E3_LOCK,
    E3_TRAINER,
    E6_TRAINER,
    E9_TRAINER,
]:

    require(
        path.exists(),
        f"Required Project3 source missing: {path}",
    )


print(
    "E3 PROTOCOL LOCK                   : FOUND"
)

print(
    "E3 CURRENT ABLATION TRAINER        : FOUND"
)

print(
    "E6 CONTROLLED ABLATION TRAINER     : FOUND"
)

print(
    "E9 CURRENT FINAL TRAINER           : FOUND"
)


# ======================================================================
# 3. READ CURRENT E3 PROTOCOL LOCK
# ======================================================================

protocol = json.loads(
    E3_LOCK.read_text()
)

require(
    protocol.get(
        "experiment"
    ) == "E3",
    "Unexpected E3 experiment.",
)

require(
    protocol.get(
        "reference_model"
    ) == "Adv-v2",
    "E3 reference model is not Adv-v2.",
)

require(
    protocol.get(
        "reference_retrained"
    ) is False,
    (
        "Canonical E3 did not preserve "
        "the full reference."
    ),
)

require(
    protocol.get(
        "test_split_used"
    ) is False,
    "E3 protocol used test split.",
)


# ======================================================================
# 4. EXACT LOCKED CURRENT ADV-v2 SETTINGS
# ======================================================================

EXPECTED = {

    "epochs":
        3,

    "batch_size":
        64,

    "max_length":
        128,

    "gate_lr":
        0.001,

    "content_lr":
        0.0001,

    "critic_lr":
        0.003,

    "critic_steps":
        5,

    "weight_decay":
        0.01,

    "grad_clip":
        1.0,

    "lambda_adv":
        0.40,

    "lambda_ref":
        0.20,

    "lambda_zc_norm":
        0.10,

    "zc_norm_target":
        1.0,
}


for key, expected in EXPECTED.items():

    require(
        key in protocol,
        (
            f"E3 protocol missing "
            f"locked field: {key}"
        ),
    )

    actual = protocol[
        key
    ]

    require(
        equal_value(
            actual,
            expected,
        ),
        (
            f"E3 protocol mismatch for "
            f"{key}: actual={actual}, "
            f"expected={expected}"
        ),
    )


print(
    "CURRENT LOCKED HYPERPARAMETERS     : PASS"
)

for key in [
    "epochs",
    "batch_size",
    "gate_lr",
    "content_lr",
    "critic_lr",
    "critic_steps",
    "lambda_adv",
    "lambda_ref",
    "lambda_zc_norm",
]:

    print(
        f"  {key:27s}: "
        f"{protocol[key]}"
    )


# ======================================================================
# 5. VERIFY EXACT CURRENT ABLATION DEFINITIONS
# ======================================================================

ablations = protocol.get(
    "ablations"
)

require(
    isinstance(
        ablations,
        dict,
    ),
    "E3 ablation definitions missing.",
)

require(
    set(
        ablations.keys()
    )
    == {
        "E3_00",
        "E3_01",
        "E3_02",
        "E3_03",
        "E3_04",
        "E3_05",
    },
    (
        "Unexpected E3 component "
        "ablation set."
    ),
)


definition_checks = {

    "FULL":
        "Full Adv-v2",

    "NOADV":
        "No adversarial objective",

    "FIXEDCRITIC":
        "Fixed pretrained critic",

    "NOREF":
        "lambda_ref=0",

    "FROZENGATE":
        "Gate frozen",

    "NONORM":
        "lambda_zc_norm=0",
}


mapping = {

    "FULL":
        ablations["E3_00"],

    "NOADV":
        ablations["E3_01"],

    "FIXEDCRITIC":
        ablations["E3_02"],

    "NOREF":
        ablations["E3_03"],

    "FROZENGATE":
        ablations["E3_04"],

    "NONORM":
        ablations["E3_05"],
}


for variant, phrase in (
    definition_checks.items()
):

    require(
        phrase.lower()
        in mapping[
            variant
        ].lower(),
        (
            f"Current E3 definition "
            f"mismatch for {variant}: "
            f"{mapping[variant]}"
        ),
    )


print(
    "CURRENT ADV-V2 ABLATIONS           : 6/6 PASS"
)

for variant in VARIANTS:

    print(
        f"  {variant:27s}: PASS"
    )


# ======================================================================
# 6. VERIFY CURRENT E3 IMPLEMENTATION
# ======================================================================

e3_text = E3_TRAINER.read_text(
    errors="ignore"
)

for token in [

    "no_adv",
    "fixed_critic",
    "no_ref",
    "frozen_gate",
    "no_norm",

    "adaptive_critic",
    "adversarial_objective_active",
    "gate_trainable",

    "effective_lambda_adv",
    "effective_lambda_ref",
    "effective_lambda_norm",
]:

    require(
        token in e3_text,
        (
            "Current E3 trainer missing "
            f"expected implementation token: "
            f"{token}"
        ),
    )


print(
    "E3 IMPLEMENTATION SEMANTICS        : PASS"
)


# ======================================================================
# 7. VERIFY INDEPENDENT E6 IMPLEMENTATION
# ======================================================================

e6_text = E6_TRAINER.read_text(
    errors="ignore"
)

for token in [

    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",

    "lambda_adv",
    "lambda_ref",
    "lambda_zc_norm",
    "gate_logits",
]:

    require(
        token in e6_text,
        (
            "E6 controlled implementation "
            f"missing token: {token}"
        ),
    )


print(
    "E6 INDEPENDENT SEMANTIC CROSSCHECK : PASS"
)


# ======================================================================
# 8. VERIFY CURRENT E9 FINAL OBJECTIVE EXISTS
#
# NO ASSUMPTION IS MADE ABOUT argparse / CLI INTERFACE.
# ======================================================================

e9_text = E9_TRAINER.read_text(
    errors="ignore"
)

required_e9_tokens = [

    "critic_steps",
    "lambda_adv",
    "lambda_ref",
    "lambda_zc_norm",

    "gate_logits",

    "content_ce",
    "norm_loss",
    "ref_loss",
    "adv_ce",
]


for token in required_e9_tokens:

    require(
        token in e9_text,
        (
            "Current E9 final trainer "
            f"missing objective/control "
            f"token: {token}"
        ),
    )


print(
    "E9 CURRENT OBJECTIVE IMPLEMENTATION: PASS"
)

print(
    "E9 CLI/ARGPARSE ASSUMPTION          : FALSE"
)


# ======================================================================
# 9. CROSSCHECK LOCK AGAINST ACTUAL CURRENT PROJECT3 PRODUCTION
#    DISTILBERT FINAL CHECKPOINTS.
# ======================================================================

checkpoint_audit = []

for seed in SEEDS:

    checkpoint_path = (
        production_final_checkpoint(
            seed
        )
    )

    require(
        checkpoint_path.exists(),
        (
            "Current Project3 production "
            f"checkpoint missing: "
            f"{checkpoint_path}"
        ),
    )

    checkpoint = torch_load(
        checkpoint_path
    )

    require(
        isinstance(
            checkpoint,
            dict,
        ),
        (
            f"Invalid checkpoint "
            f"for seed {seed}"
        ),
    )

    require(
        int(
            checkpoint.get(
                "seed"
            )
        ) == seed,
        (
            f"Production checkpoint "
            f"seed mismatch: S{seed}"
        ),
    )

    args = args_to_dict(
        checkpoint.get(
            "args"
        )
    )

    bad = project2_strings(
        {
            "path":
                str(
                    checkpoint_path
                ),

            "checkpoint":
                checkpoint,
        }
    )

    require(
        not bad,
        (
            f"Project2 provenance found "
            f"in current production "
            f"checkpoint S{seed}: "
            f"{bad[:5]}"
        ),
    )

    for key, expected in EXPECTED.items():

        require(
            key in args,
            (
                f"S{seed} production checkpoint "
                f"missing args[{key}]"
            ),
        )

        require(
            equal_value(
                args[key],
                expected,
            ),
            (
                f"S{seed} production checkpoint "
                f"{key}={args[key]} "
                f"!= locked {expected}"
            ),
        )


    require(
        int(
            checkpoint.get(
                "epoch"
            )
        ) == 3,
        (
            f"S{seed} production final "
            f"epoch != 3"
        ),
    )


    checkpoint_audit.append({

        "seed":
            seed,

        "path":
            str(
                checkpoint_path
            ),

        "sha256":
            sha256_file(
                checkpoint_path
            ),

        "epoch":
            int(
                checkpoint[
                    "epoch"
                ]
            ),

        "args_verified_against_e3_lock":
            True,

        "project2_provenance":
            False,
    })


print(
    "DISTILBERT PRODUCTION CONFIG       : 3/3 PASS"
)

print(
    "E3 LOCK ↔ PRODUCTION CHECKPOINTS   : EXACT MATCH"
)


# ======================================================================
# 10. VERIFY E9 FROZEN GPT2/BART REPRESENTATIONS
# ======================================================================

representation_audit = {}

for arch in ARCHITECTURES:

    representation_audit[
        arch
    ] = {}

    for split in [
        "train",
        "val",
    ]:

        path = H_PATHS[
            arch
        ][split]

        require(
            path.exists(),
            (
                f"Missing frozen E9 "
                f"representation: {path}"
            ),
        )

        arr = np.load(
            path,
            mmap_mode="r",
        )

        expected_shape = (
            (117676, 768)
            if split == "train"
            else
            (14667, 768)
        )

        require(
            tuple(
                arr.shape
            )
            == expected_shape,
            (
                f"{arch} {split} "
                f"shape={arr.shape}; "
                f"expected={expected_shape}"
            ),
        )

        require(
            arr.dtype
            == np.float32,
            (
                f"{arch} {split} "
                f"dtype={arr.dtype}; "
                f"expected=float32"
            ),
        )

        representation_audit[
            arch
        ][split] = {

            "path":
                str(path),

            "shape":
                list(
                    arr.shape
                ),

            "dtype":
                str(
                    arr.dtype
                ),
        }


print(
    "GPT2 FROZEN REPRESENTATION         : PASS"
)

print(
    "BART FROZEN REPRESENTATION         : PASS"
)

print(
    "BACKBONE RETRAINING REQUIRED       : FALSE"
)


# ======================================================================
# 11. LOCK EXACT CURRENT ABLATION SEMANTICS
# ======================================================================

SEMANTICS = {

    "FULL": {

        "reference":
            True,

        "reuse_existing_e9_full":
            True,

        "new_training":
            False,

        "adaptive_critic":
            True,

        "adversarial_objective":
            True,

        "gate_trainable":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "critic_steps":
            5,
    },


    "NOADV": {

        "reference":
            False,

        "reuse_existing_e9_full":
            False,

        "new_training":
            True,

        "adaptive_critic":
            False,

        "adversarial_objective":
            False,

        "gate_trainable":
            True,

        "lambda_adv":
            0.0,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "critic_steps":
            0,
    },


    "FIXEDCRITIC": {

        "reference":
            False,

        "reuse_existing_e9_full":
            False,

        "new_training":
            True,

        "adaptive_critic":
            False,

        "adversarial_objective":
            True,

        "gate_trainable":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "critic_steps":
            0,
    },


    "NOREF": {

        "reference":
            False,

        "reuse_existing_e9_full":
            False,

        "new_training":
            True,

        "adaptive_critic":
            True,

        "adversarial_objective":
            True,

        "gate_trainable":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.0,

        "lambda_zc_norm":
            0.10,

        "critic_steps":
            5,
    },


    "FROZENGATE": {

        "reference":
            False,

        "reuse_existing_e9_full":
            False,

        "new_training":
            True,

        "adaptive_critic":
            True,

        "adversarial_objective":
            True,

        "gate_trainable":
            False,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,

        "critic_steps":
            5,
    },


    "NONORM": {

        "reference":
            False,

        "reuse_existing_e9_full":
            False,

        "new_training":
            True,

        "adaptive_critic":
            True,

        "adversarial_objective":
            True,

        "gate_trainable":
            True,

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.0,

        "critic_steps":
            5,
    },
}


# ======================================================================
# 12. INTERNAL SEMANTIC CONSISTENCY AUDIT
# ======================================================================

require(
    SEMANTICS[
        "FULL"
    ][
        "new_training"
    ] is False,
    "FULL must not be retrained.",
)

require(
    SEMANTICS[
        "FULL"
    ][
        "reuse_existing_e9_full"
    ] is True,
    "FULL must reuse E9 reference.",
)

require(
    SEMANTICS[
        "NOADV"
    ][
        "lambda_adv"
    ] == 0.0,
    "NOADV lambda_adv must be zero.",
)

require(
    SEMANTICS[
        "NOADV"
    ][
        "adaptive_critic"
    ] is False,
    (
        "NOADV critic must not "
        "be adaptively trained."
    ),
)

require(
    SEMANTICS[
        "FIXEDCRITIC"
    ][
        "lambda_adv"
    ] == 0.40,
    (
        "FIXEDCRITIC must retain "
        "adversarial objective."
    ),
)

require(
    SEMANTICS[
        "FIXEDCRITIC"
    ][
        "adaptive_critic"
    ] is False,
    (
        "FIXEDCRITIC critic must "
        "remain fixed."
    ),
)

require(
    SEMANTICS[
        "NOREF"
    ][
        "lambda_ref"
    ] == 0.0,
    "NOREF lambda_ref must be zero.",
)

require(
    SEMANTICS[
        "FROZENGATE"
    ][
        "gate_trainable"
    ] is False,
    "FROZENGATE gate must be frozen.",
)

require(
    SEMANTICS[
        "NONORM"
    ][
        "lambda_zc_norm"
    ] == 0.0,
    (
        "NONORM lambda_zc_norm "
        "must be zero."
    ),
)


# ======================================================================
# 13. OLD INVALID E10 COMPONENTS MUST NOT ENTER E11
# ======================================================================

for forbidden in [
    "NO_ORTH",
    "NO_HSIC",
    "NO_CONTENT",
]:

    require(
        forbidden
        not in VARIANTS,
        (
            f"Historical invalid E10 "
            f"component entered E11: "
            f"{forbidden}"
        ),
    )


# ======================================================================
# 14. CREATE E11 LOCK
# ======================================================================

LOCK.parent.mkdir(
    parents=True,
    exist_ok=True,
)

LOCK_DATA = {

    "experiment":
        "E11",

    "version":
        "V003",

    "title":
        (
            "Current Project3 Adv-v2 "
            "Component Ablation Across "
            "Architecture Families"
        ),

    "project_root":
        str(ROOT),

    "project3_only":
        True,

    "project2_used":
        False,

    "current_method":
        "Adv-v2",

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants":
        VARIANTS,

    "new_training_variants":
        TRAINED_ABLATIONS,

    "full_reference_policy":
        (
            "Reuse already-completed E9 "
            "FULL Adv-v2 endpoint for each "
            "architecture and seed; do not "
            "retrain FULL."
        ),

    "new_training_endpoint_count":
        (
            len(
                ARCHITECTURES
            )
            * len(
                SEEDS
            )
            * len(
                TRAINED_ABLATIONS
            )
        ),

    "variant_semantics":
        SEMANTICS,

    "canonical_final_training":
        {
            key:
                protocol[key]
            for key in EXPECTED
        },

    "source_of_truth": {

        "e3_protocol_lock":
            str(
                E3_LOCK
            ),

        "e3_protocol_lock_sha256":
            sha256_file(
                E3_LOCK
            ),

        "e3_current_ablation_trainer":
            str(
                E3_TRAINER
            ),

        "e3_current_ablation_trainer_sha256":
            sha256_file(
                E3_TRAINER
            ),

        "e6_controlled_ablation_trainer":
            str(
                E6_TRAINER
            ),

        "e6_controlled_ablation_trainer_sha256":
            sha256_file(
                E6_TRAINER
            ),

        "e9_current_final_trainer":
            str(
                E9_TRAINER
            ),

        "e9_current_final_trainer_sha256":
            sha256_file(
                E9_TRAINER
            ),

        "distilbert_production_checkpoints":
            checkpoint_audit,
    },

    "frozen_representations":
        representation_audit,

    "external_probe_protocol": {

        "probe_train_n":
            30000,

        "probe_val_n":
            10000,

        "attacker_rng_seed":
            42,

        "attackers": [
            "RIDGE",
            "LOGREG",
            "MLP2",
            "MLP3",
            "KNN5",
        ],

        "P_worst":
            (
                "maximum persona accuracy "
                "over five attackers"
            ),

        "C_best":
            (
                "maximum content accuracy "
                "over five attackers"
            ),
    },

    "backbone_training":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "post_result_retuning":
        False,

    "legacy_test_used":
        False,

    "previous_invalid_e10_old_objective_used":
        False,
}


bad_lock = project2_strings(
    LOCK_DATA
)

require(
    not bad_lock,
    (
        "Project2 provenance entered "
        f"E11 lock: {bad_lock[:10]}"
    ),
)


LOCK.write_text(
    json.dumps(
        LOCK_DATA,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


LOCK_SHA = sha256_file(
    LOCK
)

(
    LOCK.parent
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V003.sha256"
).write_text(
    f"{LOCK_SHA}  "
    f"{LOCK.name}\n"
)


# ======================================================================
# FINAL AUDIT
# ======================================================================

print()
print("=" * 150)
print(
    "E11_00 V003 FINAL PREFLIGHT AUDIT"
)
print("=" * 150)

print(
    "PROJECT                          : PROJECT3"
)

print(
    "PROJECT2 USED                    : FALSE"
)

print(
    "CURRENT METHOD                   : ADV-v2"
)

print(
    "CURRENT COMPONENT VARIANTS       : 6/6 PASS"
)

print(
    "FULL REFERENCE RETRAINED         : FALSE"
)

print(
    "FULL REFERENCE SOURCE            : EXISTING E9"
)

print(
    "NEW ABLATION VARIANTS            : 5"
)

print(
    "ARCHITECTURES                    : 2"
)

print(
    "SEEDS                            : 3"
)

print(
    "NEW TRAINING ENDPOINTS           :",
    (
        len(
            ARCHITECTURES
        )
        * len(
            SEEDS
        )
        * len(
            TRAINED_ABLATIONS
        )
    ),
)

print(
    "EXPECTED NEW ENDPOINTS           : 30"
)

print(
    "E3 LOCK ↔ PRODUCTION CONFIG      : EXACT MATCH"
)

print(
    "E9 CLI/ARGPARSE ASSUMPTION       : FALSE"
)

print(
    "GPT2 FROZEN H                    : PASS"
)

print(
    "BART FROZEN H                    : PASS"
)

print(
    "BACKBONE TRAINING                : FALSE"
)

print(
    "ARCHITECTURE-SPECIFIC RETUNING   : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING           : FALSE"
)

print(
    "POST-RESULT RETUNING             : FALSE"
)

print(
    "LEGACY TEST USED                 : FALSE"
)

print(
    "OLD E10 NO_ORTH INCLUDED         : FALSE"
)

print(
    "OLD E10 NO_HSIC INCLUDED         : FALSE"
)

print(
    "OLD E10 NO_CONTENT INCLUDED      : FALSE"
)

print(
    "OLD E10 RESULTS USED             : FALSE"
)

print()
print(
    "LOCK:"
)

print(
    LOCK
)

print()
print(
    "LOCK SHA256:"
)

print(
    LOCK_SHA
)

print()
print("=" * 150)
print(
    "FINAL: E11 CURRENT ADV-V2 "
    "SOURCE-OF-TRUTH PREFLIGHT PASS"
)
print("=" * 150)
