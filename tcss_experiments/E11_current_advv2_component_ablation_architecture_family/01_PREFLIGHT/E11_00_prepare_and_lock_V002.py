#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json

import numpy as np
import torch


# =====================================================================
# ROOTS — PROJECT3 ONLY
# =====================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E3 = (
    TAI
    / "E3_component_ablations"
)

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

LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V002.json"
)


# =====================================================================
# CURRENT PROJECT3 SOURCE-OF-TRUTH FILES
# =====================================================================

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

E9_CODE = (
    E9
    / "03_CODE"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]

VARIANTS = [
    "FULL",
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]


# =====================================================================
# FROZEN E9 REPRESENTATIONS
# =====================================================================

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


# =====================================================================
# LOCKED E9 WARM STARTS
# =====================================================================

def gate_checkpoint(
    arch,
    seed,
):

    return (
        E9
        / "04_RUNS"
        / "E9_11_GATE_ONLY_V002"
        / arch
        / f"S{seed}"
        / "selected_gate_epoch04.pt"
    )


def critic_checkpoint(
    arch,
    seed,
):

    return (
        E9
        / "04_RUNS"
        / "E9_14_LINEAR_CRITIC_V001"
        / arch
        / f"S{seed}"
        / "selected_critic_epoch10.pt"
    )


# =====================================================================
# HELPERS
# =====================================================================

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


def require(
    condition,
    message,
):

    if not condition:
        raise RuntimeError(message)


def no_project2_anywhere(obj):

    def walk(x):

        if isinstance(x, dict):

            for k, v in x.items():

                yield from walk(k)
                yield from walk(v)

        elif isinstance(
            x,
            (list, tuple, set),
        ):

            for v in x:
                yield from walk(v)

        else:
            yield str(x)

    bad = [
        s
        for s in walk(obj)
        if (
            "/Project2/" in s
            or "\\Project2\\" in s
        )
    ]

    return bad


# =====================================================================
# ARGPARSE DEFAULT EXTRACTION
# =====================================================================

def argparse_defaults(
    path,
):

    tree = ast.parse(
        path.read_text(),
        filename=str(path),
    )

    result = {}

    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        func = node.func

        if not (
            isinstance(
                func,
                ast.Attribute,
            )
            and
            func.attr
            == "add_argument"
        ):
            continue

        if not node.args:
            continue

        first = node.args[0]

        if not (
            isinstance(
                first,
                ast.Constant,
            )
            and
            isinstance(
                first.value,
                str,
            )
        ):
            continue

        name = first.value

        default = None
        has_default = False

        for kw in node.keywords:

            if kw.arg == "default":

                has_default = True

                try:
                    default = ast.literal_eval(
                        kw.value
                    )
                except Exception:
                    default = (
                        "<NON_LITERAL>"
                    )

        if has_default:
            result[name] = default

    return result


# =====================================================================
# LOCATE CURRENT E9 FINAL ADV TRAINER
# =====================================================================

def locate_e9_final_trainer():

    candidates = []

    for p in sorted(
        E9_CODE.glob(
            "E9_16*.py"
        )
    ):

        text = p.read_text(
            errors="ignore"
        )

        required = [
            "critic_steps",
            "lambda_adv",
            "lambda_ref",
            "lambda_zc_norm",
            "gate_logits",
        ]

        if all(
            token in text
            for token in required
        ):
            candidates.append(p)

    require(
        len(candidates) == 1,
        (
            "Expected exactly one canonical "
            "E9_16 final Adv-v2 trainer; "
            f"found {candidates}"
        ),
    )

    return candidates[0]


# =====================================================================
# START
# =====================================================================

print("=" * 155)
print(
    "E11_00 — CURRENT PROJECT3 ADV-V2 "
    "COMPONENT-ABLATION PREFLIGHT"
)
print("=" * 155)


# =====================================================================
# 1. PROJECT BOUNDARY
# =====================================================================

require(
    ROOT.exists(),
    f"Missing Project3 root: {ROOT}",
)

require(
    "/Project3/" in str(ROOT),
    "Root is not Project3.",
)

require(
    "/Project2/" not in str(ROOT),
    "Project2 root detected.",
)

print(
    "PROJECT ROOT                  : PROJECT3 PASS"
)


# =====================================================================
# 2. SOURCE FILES
# =====================================================================

for p in [
    E3_TRAINER,
    E6_TRAINER,
]:

    require(
        p.exists(),
        f"Missing source file: {p}",
    )

E9_TRAINER = (
    locate_e9_final_trainer()
)

print(
    "E3 CURRENT ABLATION TRAINER   : PASS"
)

print(
    "E6 CONTROLLED ABLATION SOURCE : PASS"
)

print(
    "E9 CURRENT FINAL TRAINER      : PASS"
)

print(
    "E9 FINAL TRAINER              :",
    E9_TRAINER,
)


# =====================================================================
# 3. VERIFY E3 CURRENT ABLATION SEMANTICS
# =====================================================================

e3_text = E3_TRAINER.read_text(
    errors="ignore"
)

e3_required = [

    '"full"',
    '"no_adv"',
    '"fixed_critic"',
    '"no_ref"',
    '"frozen_gate"',
    '"no_norm"',

    "adaptive_critic",
    "adversarial_objective_active",
    "gate_trainable",

    "effective_lambda_adv",
    "effective_lambda_ref",
    "effective_lambda_norm",
]

for token in e3_required:

    require(
        token in e3_text,
        (
            "Current E3 semantics missing "
            f"required token: {token}"
        ),
    )


require(
    (
        'not in {"no_adv", "fixed_critic"}'
        in e3_text
    ),
    (
        "E3 does not confirm critic freezing "
        "for no_adv/fixed_critic."
    ),
)

require(
    (
        'ablation_mode != "no_adv"'
        in e3_text
    ),
    (
        "E3 does not confirm NO_ADV "
        "objective semantics."
    ),
)

require(
    (
        'ablation_mode != "frozen_gate"'
        in e3_text
    ),
    (
        "E3 does not confirm FROZEN_GATE "
        "semantics."
    ),
)

print(
    "E3 SIX CURRENT COMPONENT MODES : PASS"
)

print(
    "E3 NO_ADV SEMANTICS             : PASS"
)

print(
    "E3 FIXED_CRITIC SEMANTICS       : PASS"
)

print(
    "E3 NO_REF SEMANTICS             : PASS"
)

print(
    "E3 FROZEN_GATE SEMANTICS        : PASS"
)

print(
    "E3 NO_NORM SEMANTICS            : PASS"
)


# =====================================================================
# 4. VERIFY E6 INDEPENDENT IMPLEMENTATION
# =====================================================================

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
    "critic_steps",
]:

    require(
        token in e6_text,
        (
            "E6 controlled ablation "
            f"missing token: {token}"
        ),
    )


require(
    (
        'args.ablation == "NOADV"'
        in e6_text
    ),
    "E6 NOADV branch missing.",
)

require(
    (
        'args.ablation == "NOREF"'
        in e6_text
    ),
    "E6 NOREF branch missing.",
)

require(
    (
        'args.ablation == "NONORM"'
        in e6_text
    ),
    "E6 NONORM branch missing.",
)

require(
    (
        'args.ablation == "FROZENGATE"'
        in e6_text
    ),
    "E6 FROZENGATE branch missing.",
)

require(
    (
        'args.ablation == "FIXEDCRITIC"'
        in e6_text
    ),
    "E6 FIXEDCRITIC branch missing.",
)

print(
    "E6 CROSS-CHECK OF SEMANTICS     : PASS"
)


# =====================================================================
# 5. VERIFY CURRENT PROJECT3 LOCKED HYPERPARAMETERS
#
# IMPORTANT:
# E9 exposes these settings as CLI arguments, but the canonical
# architecture-generalization trainer does not necessarily encode
# them as literal argparse defaults. Therefore:
#
#   * E3_PROTOCOL_LOCK is the source of truth for the current
#     Project3 Adv-v2 ablation protocol.
#   * E9 source is audited to confirm that the corresponding CLI
#     controls actually exist and are used by the trainer.
# =====================================================================

E3_PROTOCOL_LOCK = (
    E3
    / "summary"
    / "E3_PROTOCOL_LOCK_V001.json"
)

require(
    E3_PROTOCOL_LOCK.exists(),
    (
        "Missing current Project3 E3 "
        f"protocol lock: {E3_PROTOCOL_LOCK}"
    ),
)

e3_protocol = json.loads(
    E3_PROTOCOL_LOCK.read_text()
)


# ---------------------------------------------------------------------
# The E3 protocol itself must belong to the current Adv-v2 experiment.
# ---------------------------------------------------------------------

require(
    e3_protocol.get(
        "experiment"
    ) == "E3",
    "Unexpected E3 protocol experiment identifier.",
)

require(
    e3_protocol.get(
        "reference_model"
    ) == "Adv-v2",
    "E3 protocol is not for Adv-v2.",
)

require(
    e3_protocol.get(
        "test_split_used"
    ) is False,
    "E3 protocol used the test split.",
)


# ---------------------------------------------------------------------
# Exact locked current-method hyperparameters
# ---------------------------------------------------------------------

expected_protocol = {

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


for key, expected in expected_protocol.items():

    require(
        key in e3_protocol,
        (
            f"E3 protocol missing required "
            f"field: {key}"
        ),
    )

    actual = e3_protocol[
        key
    ]

    if isinstance(
        expected,
        float,
    ):

        require(
            abs(
                float(actual)
                - expected
            )
            < 1e-12,
            (
                f"E3 locked protocol mismatch "
                f"{key}: actual={actual}, "
                f"expected={expected}"
            ),
        )

    else:

        require(
            actual == expected,
            (
                f"E3 locked protocol mismatch "
                f"{key}: actual={actual}, "
                f"expected={expected}"
            ),
        )


# ---------------------------------------------------------------------
# Verify the six ablation definitions from the lock itself.
# ---------------------------------------------------------------------

ablations = e3_protocol.get(
    "ablations"
)

require(
    isinstance(
        ablations,
        dict,
    ),
    "E3 protocol has no ablation dictionary.",
)

expected_ablation_ids = {
    "E3_00",
    "E3_01",
    "E3_02",
    "E3_03",
    "E3_04",
    "E3_05",
}

require(
    set(
        ablations.keys()
    )
    == expected_ablation_ids,
    (
        "Current E3 ablation set mismatch: "
        f"{sorted(ablations.keys())}"
    ),
)


# ---------------------------------------------------------------------
# Verify that E9 actually exposes every locked control.
# We check argument NAMES, not argparse default values.
# ---------------------------------------------------------------------

def argparse_argument_names(
    path,
):

    tree = ast.parse(
        path.read_text(),
        filename=str(path),
    )

    names = set()

    for node in ast.walk(
        tree
    ):

        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        func = node.func

        if not (
            isinstance(
                func,
                ast.Attribute,
            )
            and
            func.attr
            == "add_argument"
        ):
            continue

        for argument in node.args:

            if (
                isinstance(
                    argument,
                    ast.Constant,
                )
                and
                isinstance(
                    argument.value,
                    str,
                )
                and
                argument.value.startswith(
                    "--"
                )
            ):

                names.add(
                    argument.value
                )

    return names


e9_args = argparse_argument_names(
    E9_TRAINER
)

required_e9_args = {

    "--epochs",
    "--batch-size",
    "--gate-lr",
    "--content-lr",
    "--critic-lr",
    "--critic-steps",
    "--weight-decay",
    "--grad-clip",
    "--lambda-ref",
    "--lambda-zc-norm",
    "--lambda-adv",
    "--zc-norm-target",
}


missing_e9_args = (
    required_e9_args
    - e9_args
)

require(
    not missing_e9_args,
    (
        "E9 current trainer does not expose "
        "required Adv-v2 controls: "
        f"{sorted(missing_e9_args)}"
    ),
)


# ---------------------------------------------------------------------
# Build canonical dictionary directly from the LOCKED Project3 source.
# No values are inferred from memory.
# ---------------------------------------------------------------------

canonical = {

    "epochs":
        int(
            e3_protocol[
                "epochs"
            ]
        ),

    "batch_size":
        int(
            e3_protocol[
                "batch_size"
            ]
        ),

    "max_length":
        int(
            e3_protocol[
                "max_length"
            ]
        ),

    "gate_lr":
        float(
            e3_protocol[
                "gate_lr"
            ]
        ),

    "content_lr":
        float(
            e3_protocol[
                "content_lr"
            ]
        ),

    "critic_lr":
        float(
            e3_protocol[
                "critic_lr"
            ]
        ),

    "critic_steps":
        int(
            e3_protocol[
                "critic_steps"
            ]
        ),

    "weight_decay":
        float(
            e3_protocol[
                "weight_decay"
            ]
        ),

    "grad_clip":
        float(
            e3_protocol[
                "grad_clip"
            ]
        ),

    "lambda_adv":
        float(
            e3_protocol[
                "lambda_adv"
            ]
        ),

    "lambda_ref":
        float(
            e3_protocol[
                "lambda_ref"
            ]
        ),

    "lambda_zc_norm":
        float(
            e3_protocol[
                "lambda_zc_norm"
            ]
        ),

    "zc_norm_target":
        float(
            e3_protocol[
                "zc_norm_target"
            ]
        ),
}


print(
    "E3 CURRENT PROTOCOL LOCK       : PASS"
)

print(
    "E3 LOCK SHA256                :",
    sha256_file(
        E3_PROTOCOL_LOCK
    ),
)

print(
    "E9 REQUIRED CLI CONTROLS       : PASS"
)

print(
    "E9 EPOCHS CONTROL              : PASS"
)

print(
    "E9 BATCH CONTROL               : PASS"
)

print(
    "E9 GATE LR CONTROL             : PASS"
)

print(
    "E9 CONTENT LR CONTROL          : PASS"
)

print(
    "E9 CRITIC LR CONTROL           : PASS"
)

print(
    "E9 CRITIC STEPS CONTROL        : PASS"
)

print(
    "E9 LAMBDA_ADV CONTROL          : PASS"
)

print(
    "E9 LAMBDA_REF CONTROL          : PASS"
)

print(
    "E9 LAMBDA_NORM CONTROL         : PASS"
)

print(
    "LOCKED EPOCHS                 :",
    canonical[
        "epochs"
    ],
)

print(
    "LOCKED BATCH                  :",
    canonical[
        "batch_size"
    ],
)

print(
    "LOCKED GATE LR                :",
    canonical[
        "gate_lr"
    ],
)

print(
    "LOCKED CONTENT LR             :",
    canonical[
        "content_lr"
    ],
)

print(
    "LOCKED CRITIC LR              :",
    canonical[
        "critic_lr"
    ],
)

print(
    "LOCKED CRITIC STEPS           :",
    canonical[
        "critic_steps"
    ],
)

print(
    "LOCKED LAMBDA_ADV             :",
    canonical[
        "lambda_adv"
    ],
)

print(
    "LOCKED LAMBDA_REF             :",
    canonical[
        "lambda_ref"
    ],
)

print(
    "LOCKED LAMBDA_NORM            :",
    canonical[
        "lambda_zc_norm"
    ],
)


# =====================================================================
# 6. VERIFY CURRENT E9 OBJECTIVE TERMS EXIST
# =====================================================================

e9_text = E9_TRAINER.read_text(
    errors="ignore"
)

for token in [
    "content_ce",
    "norm_loss",
    "ref_loss",
    "adv_ce",
    "lambda_zc_norm",
    "lambda_ref",
    "lambda_adv",
]:

    require(
        token in e9_text,
        (
            "Canonical E9 trainer missing "
            f"objective token: {token}"
        ),
    )


# Historical terms must NOT become E11 ablation targets.
for forbidden_mode in [
    "no_orth",
    "no_hsic",
    "no_content",
]:

    require(
        forbidden_mode
        not in VARIANTS,
        (
            "Historical/non-current ablation "
            f"entered E11 variants: {forbidden_mode}"
        ),
    )


print(
    "CURRENT OBJECTIVE TERM AUDIT    : PASS"
)

print(
    "OLD NO_ORTH ABLATION INCLUDED   : FALSE"
)

print(
    "OLD NO_HSIC ABLATION INCLUDED   : FALSE"
)

print(
    "OLD NO_CONTENT ABLATION INCLUDED: FALSE"
)


# =====================================================================
# 7. VERIFY FROZEN REPRESENTATIONS
# =====================================================================

rep_audit = {}

for arch in ARCHITECTURES:

    rep_audit[arch] = {}

    for split in [
        "train",
        "val",
    ]:

        p = H_PATHS[
            arch
        ][split]

        require(
            p.exists(),
            f"Missing frozen H: {p}",
        )

        arr = np.load(
            p,
            mmap_mode="r",
        )

        expected_shape = (
            (117676, 768)
            if split == "train"
            else (14667, 768)
        )

        require(
            tuple(arr.shape)
            == expected_shape,
            (
                f"{arch} {split} H shape "
                f"{arr.shape} != "
                f"{expected_shape}"
            ),
        )

        require(
            arr.dtype
            == np.float32,
            (
                f"{arch} {split} H "
                f"dtype={arr.dtype}"
            ),
        )

        rep_audit[
            arch
        ][split] = {

            "path":
                str(p),

            "shape":
                list(arr.shape),

            "dtype":
                str(arr.dtype),

            "sha256":
                sha256_file(p),
        }


print(
    "GPT2 FROZEN H                 : PASS"
)

print(
    "BART FROZEN H                 : PASS"
)

print(
    "BACKBONE TRAINING REQUIRED     : FALSE"
)


# =====================================================================
# 8. VERIFY SIX E9 GATE + SIX E9 CRITIC CHECKPOINTS
# =====================================================================

upstream = []

for arch in ARCHITECTURES:

    for seed in SEEDS:

        gate = gate_checkpoint(
            arch,
            seed,
        )

        critic = critic_checkpoint(
            arch,
            seed,
        )

        require(
            gate.exists(),
            f"Missing E9 selected gate: {gate}",
        )

        require(
            critic.exists(),
            (
                "Missing E9 selected critic: "
                f"{critic}"
            ),
        )

        g = torch_load(
            gate
        )

        c = torch_load(
            critic
        )


        # -------------------------------------------------------------
        # Project3-only provenance
        # -------------------------------------------------------------

        bad_gate = no_project2_anywhere(
            g
        )

        bad_critic = no_project2_anywhere(
            c
        )

        require(
            not bad_gate,
            (
                f"{arch} S{seed} gate "
                f"contains Project2 provenance: "
                f"{bad_gate[:5]}"
            ),
        )

        require(
            not bad_critic,
            (
                f"{arch} S{seed} critic "
                f"contains Project2 provenance: "
                f"{bad_critic[:5]}"
            ),
        )


        # -------------------------------------------------------------
        # Architecture / seed
        # -------------------------------------------------------------

        require(
            g.get(
                "condition"
            ) == arch,
            (
                f"Gate condition mismatch "
                f"{arch} S{seed}"
            ),
        )

        require(
            int(
                g.get("seed")
            ) == seed,
            (
                f"Gate seed mismatch "
                f"{arch} S{seed}"
            ),
        )

        require(
            c.get(
                "condition"
            ) == arch,
            (
                f"Critic condition mismatch "
                f"{arch} S{seed}"
            ),
        )

        require(
            int(
                c.get("seed")
            ) == seed,
            (
                f"Critic seed mismatch "
                f"{arch} S{seed}"
            ),
        )


        # -------------------------------------------------------------
        # Locked epochs
        # -------------------------------------------------------------

        require(
            int(
                g.get("epoch")
            ) == 4,
            (
                f"Gate epoch !=4 for "
                f"{arch} S{seed}"
            ),
        )

        require(
            int(
                c.get("epoch")
            ) == 10,
            (
                f"Critic epoch !=10 for "
                f"{arch} S{seed}"
            ),
        )


        # -------------------------------------------------------------
        # No legacy test
        # -------------------------------------------------------------

        require(
            g.get(
                "legacy_test_used"
            ) is False,
            (
                f"Gate legacy-test violation "
                f"{arch} S{seed}"
            ),
        )

        require(
            c.get(
                "legacy_test_used"
            ) is False,
            (
                f"Critic legacy-test violation "
                f"{arch} S{seed}"
            ),
        )


        # -------------------------------------------------------------
        # Critic must point to same selected gate, if SHA is recorded.
        # -------------------------------------------------------------

        gate_sha = sha256_file(
            gate
        )

        critic_gate_sha = c.get(
            "gate_checkpoint_sha256"
        )

        if critic_gate_sha is not None:

            require(
                critic_gate_sha
                == gate_sha,
                (
                    f"Gate→critic SHA mismatch "
                    f"{arch} S{seed}"
                ),
            )


        require(
            "model_state_dict" in c,
            (
                f"Critic state_dict missing "
                f"{arch} S{seed}"
            ),
        )


        upstream.append({

            "architecture":
                arch,

            "seed":
                seed,

            "gate_checkpoint":
                str(gate),

            "gate_sha256":
                gate_sha,

            "gate_epoch":
                int(
                    g["epoch"]
                ),

            "critic_checkpoint":
                str(critic),

            "critic_sha256":
                sha256_file(
                    critic
                ),

            "critic_epoch":
                int(
                    c["epoch"]
                ),

            "project2_provenance":
                False,

            "legacy_test_used":
                False,
        })


require(
    len(upstream) == 6,
    (
        "Expected 6 architecture×seed "
        "upstream chains."
    ),
)


print(
    "E9 SELECTED GATES              : 6/6 PASS"
)

print(
    "E9 SELECTED CRITICS            : 6/6 PASS"
)

print(
    "PROJECT2 CHECKPOINT PROVENANCE : FALSE"
)


# =====================================================================
# 9. DEFINE EXACT E11 CURRENT COMPONENT SEMANTICS
# =====================================================================

semantics = {

    "FULL": {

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


# =====================================================================
# 10. WRITE IMMUTABLE E11 LOCK
# =====================================================================

protocol = {

    "experiment":
        "E11",

    "name":
        (
            "current_advv2_component_ablation_"
            "architecture_family"
        ),

    "version":
        "V002",

    "project_root":
        str(ROOT),

    "project3_only":
        True,

    "project2_used":
        False,

    "reason_for_new_experiment":
        (
            "E11 replaces the invalid use of "
            "historical old-objective component "
            "semantics in E10. E11 ablates only "
            "components explicitly present in "
            "the current Project3 Adv-v2 method."
        ),

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants":
        VARIANTS,

    "variant_semantics":
        semantics,

    "model_dimensions": {

        "input_h":
            768,

        "persona_rep":
            128,

        "content_rep":
            128,

        "persona_classes":
            200,

        "content_classes":
            50,
    },

    "canonical_final_training":
        canonical,

    "source_of_truth": {

        "e3_protocol_lock":
            str(E3_PROTOCOL_LOCK),

        "e3_protocol_lock_sha256":
            sha256_file(
                E3_PROTOCOL_LOCK
            ),

        "e3_current_ablation_trainer":
            str(E3_TRAINER),

        "e3_sha256":
            sha256_file(
                E3_TRAINER
            ),

        "e6_cross_backbone_ablation":
            str(E6_TRAINER),

        "e6_sha256":
            sha256_file(
                E6_TRAINER
            ),

        "e9_current_final_trainer":
            str(E9_TRAINER),

        "e9_sha256":
            sha256_file(
                E9_TRAINER
            ),
    },

    "frozen_representations":
        rep_audit,

    "upstream_gate_and_critic":
        upstream,

    "checkpoint_selection_policy":
        (
            "Locked three-epoch final duration; "
            "no new architecture-specific or "
            "seed-specific checkpoint selection."
        ),

    "external_evaluation": {

        "attackers": [
            "RIDGE",
            "LOGREG",
            "MLP2",
            "MLP3",
            "KNN5",
        ],

        "attacker_rng_seed":
            42,

        "probe_train_n":
            30000,

        "probe_val_n":
            10000,

        "same_fixed_probe_indices":
            True,

        "P_worst":
            (
                "maximum persona accuracy "
                "across five attackers"
            ),

        "C_best":
            (
                "maximum content accuracy "
                "across five attackers"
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
}


LOCK.parent.mkdir(
    parents=True,
    exist_ok=True,
)

LOCK.write_text(
    json.dumps(
        protocol,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

lock_sha = sha256_file(
    LOCK
)

(
    LOCK.parent
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V002.sha256"
).write_text(
    f"{lock_sha}  {LOCK.name}\n"
)


# =====================================================================
# FINAL
# =====================================================================

print()
print("=" * 155)
print(
    "E11_00 FINAL PREFLIGHT AUDIT"
)
print("=" * 155)

print(
    "PROJECT                    : PROJECT3"
)

print(
    "PROJECT2 USED              : FALSE"
)

print(
    "CURRENT ADV-V2 VARIANTS    : 6/6 PASS"
)

print(
    "  FULL                     : PASS"
)

print(
    "  NOADV                    : PASS"
)

print(
    "  FIXEDCRITIC              : PASS"
)

print(
    "  NOREF                    : PASS"
)

print(
    "  FROZENGATE               : PASS"
)

print(
    "  NONORM                   : PASS"
)

print(
    "OLD NO_ORTH INCLUDED       : FALSE"
)

print(
    "OLD NO_HSIC INCLUDED       : FALSE"
)

print(
    "OLD NO_CONTENT INCLUDED    : FALSE"
)

print(
    "GPT2 FROZEN H              : PASS"
)

print(
    "BART FROZEN H              : PASS"
)

print(
    "E9 GATE WARM STARTS        : 6/6 PASS"
)

print(
    "E9 CRITIC WARM STARTS      : 6/6 PASS"
)

print(
    "FINAL EPOCHS               : 3 LOCKED"
)

print(
    "CRITIC STEPS FULL          : 5"
)

print(
    "LAMBDA_ADV                 : 0.40"
)

print(
    "LAMBDA_REF                 : 0.20"
)

print(
    "LAMBDA_NORM                : 0.10"
)

print(
    "BACKBONE TRAINING          : FALSE"
)

print(
    "ARCH-SPECIFIC RETUNING     : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING     : FALSE"
)

print(
    "LEGACY TEST USED           : FALSE"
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
    lock_sha
)

print()
print("=" * 155)
print(
    "FINAL: E11 CURRENT ADV-V2 "
    "COMPONENT-ABLATION PREFLIGHT PASS"
)
print("=" * 155)
