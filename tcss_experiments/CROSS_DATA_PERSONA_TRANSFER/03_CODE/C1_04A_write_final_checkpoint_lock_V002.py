#!/usr/bin/env python3

from pathlib import Path
import datetime
import hashlib
import json
import sys

import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

PROTOCOL = CDPT / "00_PROTOCOL"
AUDIT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# FINAL OUTPUTS
# ============================================================

LOCK_TXT = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.json"
)

DECISION = (
    SUMMARY
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_DECISION_V002.txt"
)


# ============================================================
# IMMUTABILITY
# Do not silently overwrite an existing final lock.
# ============================================================

for path in [
    LOCK_TXT,
    LOCK_JSON,
    DECISION,
]:
    if path.exists():
        raise RuntimeError(
            "Refusing to overwrite existing V002 lock artifact: "
            f"{path}"
        )


# ============================================================
# VERIFIED SOURCE AUTHORITIES
# ============================================================

STAGE1_SOURCE = (
    ROOT
    / "training"
    / "train_stage1_persona_subspace.py"
)

STAGE2_SOURCE = (
    ROOT
    / "training"
    / "train_stage2_gated_teacher.py"
)

EXPECTED_STAGE1_SOURCE_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_STAGE2_SOURCE_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


# ============================================================
# PREVIOUSLY PASSED AUDIT AUTHORITIES
# ============================================================

SUPPORTING_AUDITS = {
    "persona_representation_rule": {
        "path":
            PROTOCOL
            / "C1_03C_PERSONA_REPRESENTATION_RULE_LOCK_V001.txt",

        "sha256":
            "8284ae0665a8b548eaadbd005c546f1231188854277920eba439f8b8e9f42fa5",
    },

    "exact_full_teacher_state_audit": {
        "path":
            AUDIT
            / "C1_04A3_EXACT_FULL_TEACHER_STATE_AUDIT_V001.txt",

        "sha256":
            "2f178ffe3f56cf319bf0c445c61aa4a7d316604896bf8bb352a063faed96664e",
    },

    "strict_reconstruction_audit": {
        "path":
            AUDIT
            / "C1_04A4_STRICT_RECONSTRUCTION_SMOKE_TEST_V002.txt",

        "sha256":
            "c8ccc8309d5578d8ab8995402be8962c35cbddae211604caed0b9bb2ce6e7f4c",
    },

    "strict_reconstruction_decision": {
        "path":
            SUMMARY
            / "C1_04A4_STRICT_RECONSTRUCTION_DECISION_V002.txt",

        "sha256":
            "b6f453c259871a4331459d6dc4b77e1dc5cab936941bf71b03af8388a3520233",
    },

    "runtime_api_inspection": {
        "path":
            CDPT
            / "logs"
            / "C1_04A4A_runtime_api_inspection_V001.log",

        "sha256":
            "ece44eaf3555bb33d456608271002d7adc49dc59f325fdc9f73abce7286e228c",
    },
}


# ============================================================
# CANONICAL ARTIFACTS
# ============================================================

ARTIFACTS = {
    42: {
        "full": {
            "path":
                ROOT
                / "results"
                / "stage2_linear_adv"
                / "selected_linear_adv_seed42.pt",

            "sha256":
                "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
        },

        "teacher": {
            "path":
                ROOT
                / "stage1_checkpoints"
                / "selected_persona_teacher_seed42.pt",

            "sha256":
                "fdab583d257605a8698770fff5dc3e3c39184b72cab6bbfc2708868d5d1030ab",
        },

        "gate": {
            "path":
                ROOT
                / "results"
                / "stage2_gated_teacher"
                / "selected_gate_teacher_seed42.pt",

            "sha256":
                "1a4452dd663651cf07ac755e9c7e2b40fa46531b98711e85b7adebe8b6c17eb8",
        },

        "critic": {
            "path":
                ROOT
                / "diagnostics"
                / "stage2_linear_critic_seed42"
                / "best_linear_critic.pt",

            "sha256":
                "ef79ecd53e80a237390438e4922856153c1ea3d78edf00e2e056516696ebd137",
        },
    },

    43: {
        "full": {
            "path":
                ROOT
                / "results"
                / "stage2_linear_adv"
                / "selected_linear_adv_seed43.pt",

            "sha256":
                "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
        },

        "teacher": {
            "path":
                ROOT
                / "stage1_checkpoints"
                / "selected_persona_teacher_seed43.pt",

            "sha256":
                "3aa2d853463ffdbffb8508a1f20d1e97c205e4a6146debe2f5eae3c4c75be94a",
        },

        "gate": {
            "path":
                ROOT
                / "results"
                / "stage2_gated_teacher"
                / "selected_gate_teacher_seed43.pt",

            "sha256":
                "77065b6b7ce6cec80f59cf588699b88e8dbb982da912e363b8581f405ff18f60",
        },

        "critic": {
            "path":
                ROOT
                / "diagnostics"
                / "stage2_linear_critic_seed43_locked"
                / "best_linear_critic.pt",

            "sha256":
                "85977b72b8cf696cc29c0b2a39e223c1ab98b789772d54e5c873754aaf2d3b03",
        },
    },

    44: {
        "full": {
            "path":
                ROOT
                / "results"
                / "stage2_linear_adv"
                / "selected_linear_adv_seed44.pt",

            "sha256":
                "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
        },

        "teacher": {
            "path":
                ROOT
                / "stage1_checkpoints"
                / "selected_persona_teacher_seed44.pt",

            "sha256":
                "5cdfd4ce7b3dfeb01d3eeab3a6a8bc20ad0061fe06751b1ecbf74b9fc79ba085",
        },

        "gate": {
            "path":
                ROOT
                / "results"
                / "stage2_gated_teacher"
                / "selected_gate_teacher_seed44.pt",

            "sha256":
                "9beb82755468639fa61816015c83832737d27479bc344e7dca9e933d9ee8a471",
        },

        "critic": {
            "path":
                ROOT
                / "diagnostics"
                / "stage2_linear_critic_seed44_locked"
                / "best_linear_critic.pt",

            "sha256":
                "8a5453811fcd040da58acf3a38812f6f1e49a805c6aa55dbbd077a1fd3fba458",
        },
    },
}


# ============================================================
# HELPERS
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def load_checkpoint(path: Path):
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


def args_dict(value):
    if value is None:
        return {}

    if isinstance(value, dict):
        return dict(value)

    if hasattr(value, "__dict__"):
        return dict(vars(value))

    raise TypeError(
        f"Unsupported checkpoint args type: "
        f"{type(value).__name__}"
    )


def exact_path(value, expected: Path) -> bool:
    if value is None:
        return False

    return (
        Path(str(value)).resolve()
        ==
        expected.resolve()
    )


# ============================================================
# AUDIT RESULT
# ============================================================

result = {
    "status": "PASS",

    "lock_version": "C1.04A_V002",

    "generated_at":
        datetime.datetime.now(
            datetime.timezone.utc
        ).astimezone().isoformat(),

    "source_authorities": {},

    "supporting_audits": {},

    "seeds": {},

    "representation_contract": {
        "architecture":
            "DistilBERT canonical Adv-v2 FULL",

        "model_name":
            "distilbert-base-uncased",

        "pooling":
            "CLS = last_hidden_state[:,0]",

        "hidden_dim":
            768,

        "Kp":
            200,

        "Kc":
            50,

        "persona_dim":
            128,

        "content_dim":
            128,

        "persona_sentence_representation":
            "z_p = persona_subspace(h)",

        "persona_profile_representation":
            (
                "L2Norm(mean over explicit PersonaChat "
                "profile-sentence z_p vectors)"
            ),

        "content_representation":
            "forward(...)[z_c_normalized]",

        "matched_seed_required":
            True,

        "cross_seed_mixing_allowed":
            False,

        "use_FULL_checkpoint_as_final_state_authority":
            True,

        "stage1_teacher_role":
            (
                "Warm-start/provenance authority; its 105 "
                "tensors are bit-identical to the corresponding "
                "105 tensors inside canonical FULL."
            ),

        "gate_checkpoint_role":
            "Recorded Stage2 warm-start provenance.",

        "critic_checkpoint_role":
            "Recorded adversarial critic provenance; not needed for inference.",

        "E9_checkpoints_allowed":
            False,

        "historical_E10_checkpoints_allowed":
            False,
    },

    "verified_state_contract": {
        "full_state_key_count":
            112,

        "teacher_state_key_count":
            105,

        "teacher_tensors_inside_FULL_bit_identical":
            True,

        "additional_FULL_key_count":
            7,

        "additional_FULL_keys": [
            "content_classifier.bias",
            "content_classifier.weight",
            "content_extractor.net.0.bias",
            "content_extractor.net.0.weight",
            "content_extractor.net.3.bias",
            "content_extractor.net.3.weight",
            "gate_logits",
        ],

        "persona_subspace_weight_shape":
            [128, 768],

        "strict_reconstruction_passed":
            True,

        "runtime_stage1_FULL_h_exact":
            True,

        "runtime_stage1_FULL_zp_exact":
            True,

        "runtime_forward_zp_equals_Wp_h":
            True,

        "runtime_zc_normalized_unit_norm":
            True,

        "runtime_deterministic_eval_forward":
            True,
    },

    "safety": {
        "training_performed":
            False,

        "embeddings_generated":
            False,

        "dataset_modified":
            False,

        "DailyDialog_downloaded":
            False,

        "test_used_for_selection":
            False,
    },
}


# ============================================================
# 1. VERIFY SOURCE FILES AGAIN
# ============================================================

for name, path, expected in [
    (
        "stage1",
        STAGE1_SOURCE,
        EXPECTED_STAGE1_SOURCE_SHA,
    ),
    (
        "stage2",
        STAGE2_SOURCE,
        EXPECTED_STAGE2_SOURCE_SHA,
    ),
]:

    if not path.exists():
        raise RuntimeError(
            f"Missing source authority: {path}"
        )

    actual = sha256(path)

    match = (
        actual == expected
    )

    result[
        "source_authorities"
    ][name] = {
        "path":
            str(path),

        "sha256":
            actual,

        "expected_sha256":
            expected,

        "hash_match":
            match,
    }

    if not match:
        raise RuntimeError(
            f"{name} source SHA mismatch"
        )


# ============================================================
# 2. VERIFY PREVIOUS PASSED AUDITS
# ============================================================

for name, info in SUPPORTING_AUDITS.items():

    path = info["path"]

    if not path.exists():
        raise RuntimeError(
            f"Missing supporting audit: {path}"
        )

    actual = sha256(path)

    match = (
        actual == info["sha256"]
    )

    result[
        "supporting_audits"
    ][name] = {
        "path":
            str(path),

        "sha256":
            actual,

        "expected_sha256":
            info["sha256"],

        "hash_match":
            match,
    }

    if not match:
        raise RuntimeError(
            f"Supporting audit SHA mismatch: {name}"
        )


# Explicitly require the passed reconstruction decision.
decision_text = (
    SUPPORTING_AUDITS[
        "strict_reconstruction_decision"
    ]["path"]
    .read_text(
        encoding="utf-8",
        errors="replace",
    )
)

if "FINAL=PASS" not in decision_text:
    raise RuntimeError(
        "Strict reconstruction decision is not PASS"
    )


# ============================================================
# 3. VERIFY EACH ARTIFACT + FULL METADATA
# ============================================================

for seed in [42, 43, 44]:

    seed_result = {
        "seed":
            seed,

        "status":
            "PASS",
    }


    # --------------------------------------------------------
    # Exact files + SHA
    # --------------------------------------------------------

    for role in [
        "full",
        "teacher",
        "gate",
        "critic",
    ]:

        info = ARTIFACTS[
            seed
        ][role]

        path = info[
            "path"
        ]

        if not path.exists():
            raise RuntimeError(
                f"Missing {role} artifact "
                f"for seed {seed}: {path}"
            )

        actual = sha256(
            path
        )

        match = (
            actual
            == info[
                "sha256"
            ]
        )

        seed_result[
            role
        ] = {
            "path":
                str(path),

            "sha256":
                actual,

            "expected_sha256":
                info[
                    "sha256"
                ],

            "hash_match":
                match,
        }

        if not match:
            raise RuntimeError(
                f"{role} SHA mismatch "
                f"for seed {seed}"
            )


    # --------------------------------------------------------
    # Verify FULL checkpoint metadata/reference chain.
    # --------------------------------------------------------

    full_ckpt = load_checkpoint(
        ARTIFACTS[
            seed
        ][
            "full"
        ][
            "path"
        ]
    )

    teacher_ckpt = load_checkpoint(
        ARTIFACTS[
            seed
        ][
            "teacher"
        ][
            "path"
        ]
    )


    if full_ckpt.get(
        "seed"
    ) != seed:
        raise RuntimeError(
            f"FULL seed mismatch: {seed}"
        )


    if full_ckpt.get(
        "epoch"
    ) != 3:
        raise RuntimeError(
            f"Unexpected FULL epoch "
            f"for seed {seed}"
        )


    if teacher_ckpt.get(
        "seed"
    ) != seed:
        raise RuntimeError(
            f"Teacher seed mismatch: {seed}"
        )


    if teacher_ckpt.get(
        "epoch"
    ) != 4:
        raise RuntimeError(
            f"Unexpected Stage1 teacher epoch "
            f"for seed {seed}"
        )


    full_args = args_dict(
        full_ckpt.get(
            "args"
        )
    )


    required_training_contract = {
        "lambda_adv":
            0.4,

        "lambda_ref":
            0.2,

        "lambda_zc_norm":
            0.1,

        "critic_steps":
            5,

        "seed":
            seed,
    }


    for key, expected in (
        required_training_contract.items()
    ):

        actual = full_args.get(
            key
        )

        if actual != expected:
            raise RuntimeError(
                f"FULL training contract mismatch "
                f"seed={seed}, "
                f"{key}: "
                f"expected={expected}, "
                f"actual={actual}"
            )


    if not exact_path(
        full_args.get(
            "teacher_checkpoint"
        ),
        ARTIFACTS[
            seed
        ][
            "teacher"
        ][
            "path"
        ],
    ):
        raise RuntimeError(
            f"Teacher reference mismatch "
            f"for seed {seed}"
        )


    if not exact_path(
        full_args.get(
            "gate_checkpoint"
        ),
        ARTIFACTS[
            seed
        ][
            "gate"
        ][
            "path"
        ],
    ):
        raise RuntimeError(
            f"Gate reference mismatch "
            f"for seed {seed}"
        )


    if not exact_path(
        full_args.get(
            "critic_checkpoint"
        ),
        ARTIFACTS[
            seed
        ][
            "critic"
        ][
            "path"
        ],
    ):
        raise RuntimeError(
            f"Critic reference mismatch "
            f"for seed {seed}"
        )


    full_state = (
        full_ckpt.get(
            "model_state_dict"
        )
    )

    teacher_state = (
        teacher_ckpt.get(
            "model_state_dict"
        )
    )


    if not isinstance(
        full_state,
        dict,
    ):
        raise RuntimeError(
            f"Missing FULL state_dict "
            f"for seed {seed}"
        )


    if not isinstance(
        teacher_state,
        dict,
    ):
        raise RuntimeError(
            f"Missing teacher state_dict "
            f"for seed {seed}"
        )


    if len(
        full_state
    ) != 112:
        raise RuntimeError(
            f"Unexpected FULL state key count "
            f"for seed {seed}: "
            f"{len(full_state)}"
        )


    if len(
        teacher_state
    ) != 105:
        raise RuntimeError(
            f"Unexpected teacher state key count "
            f"for seed {seed}: "
            f"{len(teacher_state)}"
        )


    wp_key = (
        "persona_subspace.weight"
    )


    if wp_key not in full_state:
        raise RuntimeError(
            f"{wp_key} absent from FULL "
            f"seed {seed}"
        )


    if list(
        full_state[
            wp_key
        ].shape
    ) != [128, 768]:
        raise RuntimeError(
            f"Unexpected W_p shape "
            f"for seed {seed}"
        )


    seed_result[
        "full_epoch"
    ] = 3

    seed_result[
        "teacher_epoch"
    ] = 4

    seed_result[
        "training_contract"
    ] = {
        k: full_args[
            k
        ]
        for k
        in required_training_contract
    }

    seed_result[
        "full_state_key_count"
    ] = 112

    seed_result[
        "teacher_state_key_count"
    ] = 105

    seed_result[
        "persona_subspace_weight_shape"
    ] = [128, 768]

    seed_result[
        "strict_reconstruction_verified_by"
    ] = str(
        SUPPORTING_AUDITS[
            "strict_reconstruction_audit"
        ][
            "path"
        ]
    )


    result[
        "seeds"
    ][str(seed)] = (
        seed_result
    )


# ============================================================
# 4. FINAL MACHINE-READABLE LOCK
# ============================================================

LOCK_JSON.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    )
    + "\n",
    encoding="utf-8",
)


# ============================================================
# 5. FINAL HUMAN-READABLE LOCK
# ============================================================

lines = []

lines.append(
    "C1.04A CANONICAL FULL ADVV2 CHECKPOINT LOCK"
)

lines.append(
    "VERSION=V002"
)

lines.append("=" * 96)

lines.append(
    "FINAL_STATUS=LOCKED_PASS"
)

lines.append("")

lines.append(
    "SCOPE"
)

lines.append("-" * 96)

lines.append(
    "This file is the final checkpoint authority for the "
    "primary DistilBERT cross-dataset persona-content "
    "transfer experiment."
)

lines.append("")

lines.append(
    "The earlier C1.04A V001 result is retained only as a "
    "failed historical diagnostic. It is NOT an authority."
)

lines.append("")

lines.append(
    "C1.04A2, C1.04A3 and C1.04A4 V002 resolved and "
    "validated the actual checkpoint/storage/runtime contract."
)

lines.append("")


lines.append(
    "SOURCE IMPLEMENTATION"
)

lines.append("-" * 96)

lines.append(
    f"Stage1={STAGE1_SOURCE}"
)

lines.append(
    f"Stage1_SHA256={EXPECTED_STAGE1_SOURCE_SHA}"
)

lines.append(
    f"Stage2={STAGE2_SOURCE}"
)

lines.append(
    f"Stage2_SHA256={EXPECTED_STAGE2_SOURCE_SHA}"
)

lines.append("")


lines.append(
    "MODEL CONTRACT"
)

lines.append("-" * 96)

lines.append(
    "architecture=DistilBERT canonical FULL Adv-v2"
)

lines.append(
    "model_name=distilbert-base-uncased"
)

lines.append(
    "pooling=CLS / last_hidden_state[:,0]"
)

lines.append(
    "hidden_dim=768"
)

lines.append(
    "Kp=200"
)

lines.append(
    "Kc=50"
)

lines.append(
    "persona_dim=128"
)

lines.append(
    "content_dim=128"
)

lines.append(
    "W_p_key=persona_subspace.weight"
)

lines.append(
    "W_p_shape=[128,768]"
)

lines.append("")


lines.append(
    "REPRESENTATION CONTRACT"
)

lines.append("-" * 96)

lines.append(
    "Sentence persona representation:"
)

lines.append(
    "    h = encoder(...).last_hidden_state[:,0]"
)

lines.append(
    "    z_p = persona_subspace(h)"
)

lines.append("")

lines.append(
    "Explicit PersonaChat profile representation:"
)

lines.append(
    "    z_p(profile) = "
    "L2Norm(mean(sentence-level z_p vectors))"
)

lines.append("")

lines.append(
    "Canonical content representation:"
)

lines.append(
    "    z_c = "
    "Stage2GatedTeacher.forward(...)["
    "'z_c_normalized']"
)

lines.append("")

lines.append(
    "For seed s, z_p and z_c MUST be generated from "
    "the SAME canonical FULL checkpoint seed s."
)

lines.append(
    "Cross-seed mixing is prohibited."
)

lines.append("")

lines.append(
    "The FULL checkpoint is the final representation-state "
    "authority."
)

lines.append(
    "The matching Stage1 teacher is retained as warm-start "
    "and provenance authority."
)

lines.append(
    "All 105 Stage1 tensors were verified bit-identical "
    "to the corresponding tensors inside FULL."
)

lines.append("")

lines.append(
    "FULL contains exactly seven additional Stage2 parameters:"
)

for key in result[
    "verified_state_contract"
][
    "additional_FULL_keys"
]:
    lines.append(
        f"    {key}"
    )

lines.append("")


lines.append(
    "CANONICAL SEED ARTIFACTS"
)

lines.append("=" * 96)


for seed in [42, 43, 44]:

    seed_info = ARTIFACTS[
        seed
    ]

    lines.append("")
    lines.append(
        f"[SEED {seed}]"
    )

    lines.append("-" * 96)

    for role in [
        "full",
        "teacher",
        "gate",
        "critic",
    ]:

        lines.append(
            f"{role}_path="
            f"{seed_info[role]['path']}"
        )

        lines.append(
            f"{role}_sha256="
            f"{seed_info[role]['sha256']}"
        )

    lines.append(
        "FULL_epoch=3"
    )

    lines.append(
        "Stage1_teacher_epoch=4"
    )

    lines.append(
        "lambda_adv=0.4"
    )

    lines.append(
        "lambda_ref=0.2"
    )

    lines.append(
        "lambda_zc_norm=0.1"
    )

    lines.append(
        "critic_steps=5"
    )

    lines.append(
        "strict_reconstruction=PASS"
    )

    lines.append(
        "runtime_equivalence=PASS"
    )


lines.append("")
lines.append(
    "LOCKED RULES"
)

lines.append("=" * 96)

locked_rules = [
    (
        "1. No new Adv-v2 training is permitted for the "
        "primary cross-dataset experiment."
    ),

    (
        "2. FULL checkpoints above are the canonical final "
        "representation-state authorities."
    ),

    (
        "3. z_p and z_c must use matched model seed "
        "42, 43, or 44."
    ),

    (
        "4. Cross-seed representation mixing is prohibited."
    ),

    (
        "5. E9 architecture-generalization checkpoints are "
        "not permitted for the primary DistilBERT experiment."
    ),

    (
        "6. Historical E10 checkpoints are prohibited."
    ),

    (
        "7. Ablation checkpoints may only be used in "
        "explicitly labelled downstream baseline/ablation "
        "experiments."
    ),

    (
        "8. Primary z_p must follow the already frozen "
        "C1.03C explicit-profile representation rule."
    ),

    (
        "9. Primary z_c is the normalized Stage2 content "
        "representation z_c_normalized."
    ),

    (
        "10. Test data must not be used for model selection, "
        "threshold tuning, checkpoint selection, or prompt "
        "selection."
    ),

    (
        "11. Any future extraction script must verify the "
        "checkpoint SHA before loading."
    ),

    (
        "12. Any future reconstruction must use strict=True "
        "and fail on missing/unexpected state keys."
    ),
]


for rule in locked_rules:
    lines.append(rule)


lines.append("")
lines.append(
    "VALIDATION EVIDENCE"
)

lines.append("=" * 96)

for name, info in (
    SUPPORTING_AUDITS.items()
):
    lines.append(
        f"{name}_path={info['path']}"
    )

    lines.append(
        f"{name}_sha256={info['sha256']}"
    )


lines.append("")
lines.append(
    "SAFETY"
)

lines.append("-" * 96)

lines.append(
    "training_performed=False"
)

lines.append(
    "embeddings_generated=False"
)

lines.append(
    "dataset_modified=False"
)

lines.append(
    "DailyDialog_downloaded=False"
)

lines.append(
    "test_used_for_selection=False"
)


LOCK_TXT.write_text(
    "\n".join(lines)
    + "\n",
    encoding="utf-8",
)


# ============================================================
# 6. FINAL DECISION
# ============================================================

decision = []

decision.append(
    "C1.04A CANONICAL FULL CHECKPOINT DECISION V002"
)

decision.append("=" * 96)

decision.append(
    "FINAL=PASS"
)

decision.append(
    "Canonical FULL Adv-v2 checkpoints for seeds "
    "42/43/44 are now immutably locked."
)

decision.append(
    "All source, teacher, gate, critic and FULL artifact "
    "hashes match the verified provenance chain."
)

decision.append(
    "The canonical FULL checkpoint is the final "
    "representation-state authority."
)

decision.append(
    "Matched-seed persona/content extraction is authorized "
    "after source split topology is locked."
)

decision.append(
    "Persona-bank construction has NOT yet occurred."
)

decision.append(
    "DailyDialog acquisition has NOT yet occurred."
)

decision.append("")

decision.append(
    "NEXT=C1.04B_SOURCE_PERSONA_SPLIT_LOCK"
)


DECISION.write_text(
    "\n".join(decision)
    + "\n",
    encoding="utf-8",
)


print(
    "\n".join(decision)
)

print("")

print(
    f"LOCK_TXT={LOCK_TXT}"
)

print(
    f"LOCK_TXT_SHA256={sha256(LOCK_TXT)}"
)

print(
    f"LOCK_JSON={LOCK_JSON}"
)

print(
    f"LOCK_JSON_SHA256={sha256(LOCK_JSON)}"
)

print(
    f"DECISION={DECISION}"
)

print(
    f"DECISION_SHA256={sha256(DECISION)}"
)
