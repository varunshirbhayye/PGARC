#!/usr/bin/env python3

from pathlib import Path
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

OUT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Canonical FULL Adv-v2 checkpoints already validated by E12.
# ============================================================

FULL = {
    42: {
        "path":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed42.pt",

        "sha256":
            "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    },

    43: {
        "path":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed43.pt",

        "sha256":
            "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    },

    44: {
        "path":
            ROOT
            / "results"
            / "stage2_linear_adv"
            / "selected_linear_adv_seed44.pt",

        "sha256":
            "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
    },
}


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


EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_STAGE2_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


JSON_OUT = (
    OUT
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_AUDIT_V001.json"
)

TXT_OUT = (
    OUT
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_AUDIT_V001.txt"
)

LOCK_OUT = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_DECISION_V001.txt"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def load_checkpoint(path):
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


def tensors_identical(a, b):
    if a.shape != b.shape:
        return False

    if a.dtype != b.dtype:
        return False

    return torch.equal(
        a.detach().cpu(),
        b.detach().cpu(),
    )


# ============================================================
# Global source validation
# ============================================================

result = {
    "status": "PASS",

    "source_code": {},

    "seeds": {},

    "locked_usage": {
        "persona_representation":
            (
                "Use teacher.encoder + "
                "teacher.persona_subspace "
                "contained in the selected canonical "
                "FULL Stage-2 checkpoint."
            ),

        "content_representation":
            (
                "Use complete selected canonical "
                "FULL Stage-2 checkpoint and canonical "
                "extract_representations implementation."
            ),

        "seed_matching":
            (
                "For seed s, z_p and z_c must both "
                "come from FULL checkpoint seed s."
            ),

        "cross_seed_mixing_allowed":
            False,

        "E9_checkpoint_allowed":
            False,

        "E10_checkpoint_allowed":
            False,

        "ablation_checkpoint_allowed_for_FULL":
            False,
    },

    "safety": {
        "training_performed": False,
        "embeddings_generated": False,
        "dataset_modified": False,
        "DailyDialog_downloaded": False,
        "test_used_for_selection": False,
    },
}


for name, path, expected in [
    (
        "stage1",
        STAGE1_SOURCE,
        EXPECTED_STAGE1_SHA,
    ),
    (
        "stage2",
        STAGE2_SOURCE,
        EXPECTED_STAGE2_SHA,
    ),
]:
    exists = path.exists()

    actual = (
        sha256(path)
        if exists
        else None
    )

    result["source_code"][name] = {
        "path": str(path),
        "exists": exists,
        "sha256": actual,
        "expected_sha256": expected,
        "hash_match":
            exists and actual == expected,
    }

    if (
        not exists
        or actual != expected
    ):
        result["status"] = "FAIL"


# ============================================================
# Validate each canonical FULL model
# ============================================================

for seed in [42, 43, 44]:

    info = FULL[seed]
    path = info["path"]
    expected_sha = info["sha256"]

    row = {
        "seed": seed,
        "checkpoint":
            str(path),

        "expected_sha256":
            expected_sha,
    }

    if not path.exists():

        row["exists"] = False
        row["status"] = "FAIL"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue

    row["exists"] = True

    actual_sha = sha256(path)

    row["sha256"] = actual_sha
    row["sha_match"] = (
        actual_sha == expected_sha
    )

    if actual_sha != expected_sha:
        row["status"] = "FAIL"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    # --------------------------------------------------------
    # Load final selected checkpoint
    # --------------------------------------------------------

    ckpt = load_checkpoint(path)

    row["top_level_keys"] = sorted(
        str(k)
        for k in ckpt.keys()
    )

    row["checkpoint_seed"] = int(
        ckpt.get("seed", -1)
    )

    row["epoch"] = int(
        ckpt.get("epoch", -1)
    )

    row["ablation_mode"] = str(
        ckpt.get(
            "ablation_mode",
            "MISSING",
        )
    )

    row["adaptive_critic"] = ckpt.get(
        "adaptive_critic"
    )

    row[
        "adversarial_objective_active"
    ] = ckpt.get(
        "adversarial_objective_active"
    )

    row["gate_trainable"] = ckpt.get(
        "gate_trainable"
    )


    expected_semantics = (
        row["checkpoint_seed"] == seed
        and
        row["epoch"] == 3
        and
        row["ablation_mode"]
        == "linear_adv"
        and
        row["adaptive_critic"] is True
        and
        row[
            "adversarial_objective_active"
        ] is True
        and
        row["gate_trainable"] is True
    )

    row[
        "full_semantics_match"
    ] = expected_semantics

    if not expected_semantics:
        result["status"] = "FAIL"


    # --------------------------------------------------------
    # Full Stage2 state
    # --------------------------------------------------------

    state = ckpt.get(
        "model_state_dict"
    )

    if not isinstance(
        state,
        dict,
    ):
        row["model_state_dict"] = "MISSING"
        row["status"] = "FAIL"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue

    state_keys = sorted(
        state.keys()
    )

    teacher_keys = [
        k
        for k in state_keys
        if k.startswith("teacher.")
    ]

    row[
        "model_state_key_count"
    ] = len(state_keys)

    row[
        "embedded_teacher_key_count"
    ] = len(teacher_keys)

    row[
        "embedded_teacher_present"
    ] = len(teacher_keys) > 0

    if not teacher_keys:
        result["status"] = "FAIL"


    # --------------------------------------------------------
    # Identify exact persona subspace parameters
    # --------------------------------------------------------

    wp_weight_key = (
        "teacher.persona_subspace.weight"
    )

    wp_bias_key = (
        "teacher.persona_subspace.bias"
    )

    row[
        "persona_subspace_weight_key"
    ] = wp_weight_key

    row[
        "persona_subspace_bias_key"
    ] = wp_bias_key

    if wp_weight_key not in state:

        row[
            "persona_subspace_present"
        ] = False

        result["status"] = "FAIL"

    else:

        row[
            "persona_subspace_present"
        ] = True

        weight = state[
            wp_weight_key
        ]

        row[
            "persona_subspace_weight_shape"
        ] = list(
            weight.shape
        )

        row[
            "persona_subspace_weight_dtype"
        ] = str(
            weight.dtype
        )

        expected_wp_shape = (
            tuple(weight.shape)
            == (128, 768)
        )

        row[
            "persona_subspace_shape_match"
        ] = expected_wp_shape

        if not expected_wp_shape:
            result["status"] = "FAIL"


    if wp_bias_key in state:

        row[
            "persona_subspace_bias_shape"
        ] = list(
            state[
                wp_bias_key
            ].shape
        )

        if (
            tuple(
                state[
                    wp_bias_key
                ].shape
            )
            != (128,)
        ):
            result["status"] = "FAIL"

    else:
        row[
            "persona_subspace_bias_shape"
        ] = None


    # --------------------------------------------------------
    # Warm-start provenance
    # --------------------------------------------------------

    args = ckpt.get(
        "args",
        {}
    )

    row["args_present"] = isinstance(
        args,
        dict,
    )

    for arg_name in [
        "teacher_checkpoint",
        "gate_checkpoint",
        "critic_checkpoint",
        "data_dir",
        "labels_dir",
    ]:

        value = (
            args.get(arg_name)
            if isinstance(args, dict)
            else None
        )

        row[arg_name] = (
            str(value)
            if value is not None
            else None
        )


    teacher_path_value = row[
        "teacher_checkpoint"
    ]

    if teacher_path_value is None:

        row[
            "teacher_checkpoint_exists"
        ] = False

        result["status"] = "FAIL"

    else:

        teacher_path = Path(
            teacher_path_value
        )

        row[
            "teacher_checkpoint_exists"
        ] = teacher_path.exists()

        if not teacher_path.exists():

            result["status"] = "FAIL"

        else:

            teacher_sha = sha256(
                teacher_path
            )

            row[
                "teacher_checkpoint_sha256"
            ] = teacher_sha

            teacher_ckpt = load_checkpoint(
                teacher_path
            )

            teacher_state = teacher_ckpt.get(
                "model_state_dict"
            )

            row[
                "teacher_model_state_present"
            ] = isinstance(
                teacher_state,
                dict,
            )

            if not isinstance(
                teacher_state,
                dict,
            ):
                result["status"] = "FAIL"

            else:

                # Stage2 checkpoint keys are:
                # teacher.<Stage1 key>
                #
                # Strip teacher. and compare directly
                # against the original Stage1 checkpoint.

                embedded_teacher = {
                    k[len("teacher."):]: v
                    for k, v in state.items()
                    if k.startswith(
                        "teacher."
                    )
                }

                final_keys = set(
                    embedded_teacher
                )

                warm_keys = set(
                    teacher_state
                )

                row[
                    "teacher_state_key_sets_equal"
                ] = (
                    final_keys
                    == warm_keys
                )

                if final_keys != warm_keys:
                    result["status"] = "FAIL"


                common = sorted(
                    final_keys
                    & warm_keys
                )

                mismatch = []

                for key in common:

                    a = embedded_teacher[key]
                    b = teacher_state[key]

                    if (
                        torch.is_tensor(a)
                        and
                        torch.is_tensor(b)
                    ):

                        if not tensors_identical(
                            a,
                            b,
                        ):
                            mismatch.append(
                                key
                            )

                    else:

                        if a != b:
                            mismatch.append(
                                key
                            )

                row[
                    "teacher_tensor_mismatch_count"
                ] = len(
                    mismatch
                )

                row[
                    "teacher_tensor_mismatches"
                ] = mismatch[:50]

                row[
                    "embedded_teacher_exactly_matches_warm_start"
                ] = (
                    len(mismatch) == 0
                    and
                    final_keys
                    == warm_keys
                )

                if (
                    not row[
                        "embedded_teacher_exactly_matches_warm_start"
                    ]
                ):
                    result["status"] = "FAIL"


    # --------------------------------------------------------
    # Hash any referenced gate/critic checkpoints
    # --------------------------------------------------------

    for ref_name in [
        "gate_checkpoint",
        "critic_checkpoint",
    ]:

        ref_value = row.get(
            ref_name
        )

        if ref_value is None:
            row[
                ref_name + "_exists"
            ] = False

            result["status"] = "FAIL"

            continue

        ref_path = Path(
            ref_value
        )

        exists = ref_path.exists()

        row[
            ref_name + "_exists"
        ] = exists

        if exists:
            row[
                ref_name + "_sha256"
            ] = sha256(
                ref_path
            )

        else:
            result["status"] = "FAIL"


    # --------------------------------------------------------
    # Per-seed result
    # --------------------------------------------------------

    seed_pass = all([
        row["sha_match"],
        row["full_semantics_match"],
        row["embedded_teacher_present"],
        row["persona_subspace_present"],
        row.get(
            "persona_subspace_shape_match",
            False,
        ),
        row.get(
            "teacher_checkpoint_exists",
            False,
        ),
        row.get(
            "teacher_state_key_sets_equal",
            False,
        ),
        row.get(
            "embedded_teacher_exactly_matches_warm_start",
            False,
        ),
        row.get(
            "gate_checkpoint_exists",
            False,
        ),
        row.get(
            "critic_checkpoint_exists",
            False,
        ),
    ])

    row["status"] = (
        "PASS"
        if seed_pass
        else "FAIL"
    )

    if not seed_pass:
        result["status"] = "FAIL"

    result["seeds"][str(seed)] = row


# ============================================================
# Save audit JSON
# ============================================================

JSON_OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# ============================================================
# Human-readable report
# ============================================================

lines = []

lines.append(
    "C1.04A CANONICAL FULL CHECKPOINT AUDIT"
)

lines.append("=" * 84)

lines.append(
    f"STATUS={result['status']}"
)

lines.append("")

lines.append(
    "SOURCE CODE"
)

lines.append("-" * 84)

for name, x in result[
    "source_code"
].items():

    lines.append(
        f"{name}_path={x['path']}"
    )

    lines.append(
        f"{name}_sha256={x['sha256']}"
    )

    lines.append(
        f"{name}_expected_sha256="
        f"{x['expected_sha256']}"
    )

    lines.append(
        f"{name}_hash_match="
        f"{x['hash_match']}"
    )


for seed in [42, 43, 44]:

    x = result[
        "seeds"
    ][str(seed)]

    lines.append("")
    lines.append(
        f"[SEED {seed}]"
    )
    lines.append("-" * 84)

    keep = [
        "checkpoint",
        "sha256",
        "expected_sha256",
        "sha_match",
        "checkpoint_seed",
        "epoch",
        "ablation_mode",
        "adaptive_critic",
        "adversarial_objective_active",
        "gate_trainable",
        "full_semantics_match",
        "model_state_key_count",
        "embedded_teacher_key_count",
        "embedded_teacher_present",
        "persona_subspace_weight_shape",
        "persona_subspace_bias_shape",
        "persona_subspace_shape_match",
        "teacher_checkpoint",
        "teacher_checkpoint_sha256",
        "teacher_state_key_sets_equal",
        "teacher_tensor_mismatch_count",
        "embedded_teacher_exactly_matches_warm_start",
        "gate_checkpoint",
        "gate_checkpoint_sha256",
        "critic_checkpoint",
        "critic_checkpoint_sha256",
        "status",
    ]

    for k in keep:
        lines.append(
            f"{k}={x.get(k)}"
        )


lines.append("")
lines.append(
    "LOCKED USAGE"
)

lines.append("-" * 84)

for k, v in result[
    "locked_usage"
].items():
    lines.append(
        f"{k}={v}"
    )


lines.append("")
lines.append(
    "SAFETY"
)

lines.append("-" * 84)

for k, v in result[
    "safety"
].items():
    lines.append(
        f"{k}={v}"
    )


TXT_OUT.write_text(
    "\n".join(lines)
    + "\n",
    encoding="utf-8",
)


# ============================================================
# Protocol lock
# ============================================================

lock_lines = []

lock_lines.append(
    "C1.04A CANONICAL FULL ADVV2 CHECKPOINT LOCK"
)

lock_lines.append(
    "Version: V001"
)

lock_lines.append("")

lock_lines.append(
    "The following checkpoints are the ONLY canonical "
    "FULL Adv-v2 representation authorities for the "
    "cross-dataset experiment."
)

lock_lines.append("")


for seed in [42, 43, 44]:

    x = result[
        "seeds"
    ][str(seed)]

    lock_lines.append(
        f"SEED {seed}"
    )

    lock_lines.append(
        f"  checkpoint={x.get('checkpoint')}"
    )

    lock_lines.append(
        f"  sha256={x.get('sha256')}"
    )

    lock_lines.append(
        "  persona_source="
        "embedded teacher.encoder + "
        "teacher.persona_subspace"
    )

    lock_lines.append(
        "  content_source="
        "complete selected FULL Stage2 model"
    )

    lock_lines.append(
        f"  teacher_checkpoint="
        f"{x.get('teacher_checkpoint')}"
    )

    lock_lines.append(
        f"  teacher_checkpoint_sha256="
        f"{x.get('teacher_checkpoint_sha256')}"
    )

    lock_lines.append("")


lock_lines.extend([
    "LOCKED RULES",
    "",
    "1. z_p and z_c for seed s must be produced from the "
    "same FULL Adv-v2 seed s.",
    "",
    "2. Cross-seed representation mixing is prohibited.",
    "",
    "3. E9 architecture-generalization checkpoints are not "
    "canonical for the primary DistilBERT transfer experiment.",
    "",
    "4. Historical E10 checkpoints are prohibited.",
    "",
    "5. Ablation checkpoints may only be used in explicitly "
    "labelled downstream ablation/baseline experiments.",
    "",
    "6. The embedded teacher in each selected FULL checkpoint "
    "must exactly equal its recorded frozen Stage1 teacher.",
    "",
    "7. Primary persona vector uses the frozen embedded "
    "teacher persona subspace W_p.",
    "",
    "8. Primary content vector uses the canonical FULL "
    "Stage2 z_c representation.",
    "",
    "9. No new Adv-v2 training is performed for the "
    "cross-dataset experiment.",
])

LOCK_OUT.write_text(
    "\n".join(lock_lines)
    + "\n",
    encoding="utf-8",
)


# ============================================================
# Decision
# ============================================================

decision = []

decision.append(
    "C1.04A CANONICAL CHECKPOINT DECISION"
)

decision.append("=" * 84)


if result["status"] == "PASS":

    final = "PASS"

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "Canonical FULL Adv-v2 checkpoints for seeds "
        "42/43/44 are verified and locked."
    )

    decision.append(
        "Embedded frozen Stage1 teachers exactly match "
        "their recorded teacher checkpoints."
    )

    decision.append(
        "Persona projection W_p is present with shape "
        "[128, 768] for every seed."
    )

    decision.append(
        "Matched-seed z_p/z_c extraction is authorized."
    )

    decision.append(
        "Actual persona-bank construction remains deferred "
        "until the source persona split is locked."
    )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "One or more canonical checkpoint provenance "
        "checks failed."
    )

    decision.append(
        "Do not construct persona embeddings."
    )


decision.append("")

decision.append(
    "training_performed=False"
)

decision.append(
    "embeddings_generated=False"
)

decision.append(
    "DailyDialog_downloaded=False"
)

decision.append(
    "test_used_for_selection=False"
)


DECISION.write_text(
    "\n".join(decision)
    + "\n",
    encoding="utf-8",
)


print(
    "\n".join(lines)
)

print("")

print(
    "\n".join(decision)
)


if final != "PASS":
    sys.exit(2)
