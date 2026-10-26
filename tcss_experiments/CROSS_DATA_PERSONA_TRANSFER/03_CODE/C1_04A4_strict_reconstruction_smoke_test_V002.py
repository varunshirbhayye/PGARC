#!/usr/bin/env python3

import os

# ------------------------------------------------------------
# Fail closed: no network access during provenance validation.
# ------------------------------------------------------------
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import gc
import hashlib
import importlib
import inspect
import json
import sys
import traceback

import torch
from transformers import AutoTokenizer


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

TRAINING = ROOT / "training"
OUT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Verified source authorities
# ============================================================

STAGE1_SOURCE = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

STAGE2_SOURCE = (
    TRAINING
    / "train_stage2_gated_teacher.py"
)

EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_STAGE2_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


# ============================================================
# Canonical FULL checkpoints
# ============================================================

FULL = {
    42: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed42.pt",

        "sha256":
            "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    },

    43: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed43.pt",

        "sha256":
            "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    },

    44: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed44.pt",

        "sha256":
            "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
    },
}


# ============================================================
# Matching Stage-1 teacher checkpoints
# ============================================================

TEACHER = {
    42: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed42.pt",

        "sha256":
            "fdab583d257605a8698770fff5dc3e3c39184b72cab6bbfc2708868d5d1030ab",
    },

    43: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed43.pt",

        "sha256":
            "3aa2d853463ffdbffb8508a1f20d1e97c205e4a6146debe2f5eae3c4c75be94a",
    },

    44: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed44.pt",

        "sha256":
            "5cdfd4ce7b3dfeb01d3eeab3a6a8bc20ad0061fe06751b1ecbf74b9fc79ba085",
    },
}


# ============================================================
# Matching Stage-2 gate warm-start checkpoints
# ============================================================

GATE = {
    42: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed42.pt",

        "sha256":
            "1a4452dd663651cf07ac755e9c7e2b40fa46531b98711e85b7adebe8b6c17eb8",
    },

    43: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed43.pt",

        "sha256":
            "77065b6b7ce6cec80f59cf588699b88e8dbb982da912e363b8581f405ff18f60",
    },

    44: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed44.pt",

        "sha256":
            "9beb82755468639fa61816015c83832737d27479bc344e7dca9e933d9ee8a471",
    },
}


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    OUT
    / "C1_04A4_STRICT_RECONSTRUCTION_SMOKE_TEST_V002.json"
)

TXT_OUT = (
    OUT
    / "C1_04A4_STRICT_RECONSTRUCTION_SMOKE_TEST_V002.txt"
)

DECISION = (
    SUMMARY
    / "C1_04A4_STRICT_RECONSTRUCTION_DECISION_V002.txt"
)


# ============================================================
# Utility functions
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


def args_to_dict(value):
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


def strict_load(model, state):
    if not isinstance(state, dict):
        raise TypeError(
            "model_state_dict is not a dictionary"
        )

    result = model.load_state_dict(
        state,
        strict=True,
    )

    missing = list(
        result.missing_keys
    )

    unexpected = list(
        result.unexpected_keys
    )

    if missing or unexpected:
        raise RuntimeError(
            "strict=True did not produce an exact load: "
            f"missing={missing}, "
            f"unexpected={unexpected}"
        )

    return {
        "strict_success": True,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def exact_tensor_equal(a, b):
    if not (
        torch.is_tensor(a)
        and torch.is_tensor(b)
    ):
        return False

    return (
        a.shape == b.shape
        and
        a.dtype == b.dtype
        and
        torch.equal(
            a.detach().cpu(),
            b.detach().cpu(),
        )
    )


def max_abs_diff(a, b):
    if not (
        torch.is_tensor(a)
        and torch.is_tensor(b)
    ):
        return None

    if a.shape != b.shape:
        return None

    return float(
        (
            a.detach().cpu().float()
            -
            b.detach().cpu().float()
        )
        .abs()
        .max()
        .item()
    )


def resolve_constructor_from_sources(
    cls,
    source_dicts,
    explicit=None,
):
    """
    Resolve constructor parameters ONLY from:
      1. explicit objects;
      2. checkpoint arguments;
      3. verified source-code constructor defaults.

    If two checkpoints explicitly provide different values
    for the same constructor parameter, fail.
    """

    if explicit is None:
        explicit = {}

    signature = inspect.signature(
        cls.__init__
    )

    kwargs = {}
    provenance = {}

    for name, param in signature.parameters.items():

        if name == "self":
            continue

        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        if name in explicit:
            kwargs[name] = explicit[name]

            provenance[name] = (
                "explicit_object"
            )

            continue

        observed = []

        for source_name, source in source_dicts:

            if name in source:
                observed.append(
                    (
                        source_name,
                        source[name],
                    )
                )

        if observed:

            first_name, first_value = observed[0]

            for other_name, other_value in observed[1:]:

                if other_value != first_value:

                    raise RuntimeError(
                        "Conflicting checkpoint constructor "
                        f"argument '{name}': "
                        f"{first_name}={first_value!r}, "
                        f"{other_name}={other_value!r}"
                    )

            kwargs[name] = first_value

            provenance[name] = (
                "checkpoint:"
                + ",".join(
                    x[0]
                    for x in observed
                )
            )

            continue

        if (
            param.default
            is not inspect.Parameter.empty
        ):

            kwargs[name] = param.default

            provenance[name] = (
                "verified_source_default"
            )

            continue

        raise RuntimeError(
            f"Cannot resolve required constructor "
            f"parameter '{name}' for {cls.__name__}"
        )

    return (
        kwargs,
        provenance,
        str(signature),
    )


def path_matches(value, expected: Path):
    if value is None:
        return False

    return (
        Path(str(value)).resolve()
        ==
        expected.resolve()
    )


# ============================================================
# Global audit state
# ============================================================

result = {
    "status": "PASS",

    "source": {},

    "runtime_contract": {},

    "seeds": {},

    "safety": {
        "training_performed": False,
        "optimizer_created": False,
        "backward_called": False,
        "dataset_embeddings_generated": False,
        "embeddings_saved": False,
        "dataset_modified": False,
        "DailyDialog_downloaded": False,
        "test_used_for_selection": False,
    },
}


# ============================================================
# 1. Source SHA validation
# ============================================================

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

    match = (
        exists
        and actual == expected
    )

    result["source"][name] = {
        "path": str(path),
        "exists": exists,
        "sha256": actual,
        "expected_sha256": expected,
        "hash_match": match,
    }

    if not match:
        result["status"] = "FAIL"


# ============================================================
# 2. Import exact canonical modules only if source passes
# ============================================================

stage1 = None
stage2 = None
TeacherClass = None
Stage2Class = None


if result["status"] == "PASS":

    try:
        sys.path.insert(
            0,
            str(TRAINING),
        )

        stage1 = importlib.import_module(
            "train_stage1_persona_subspace"
        )

        stage2 = importlib.import_module(
            "train_stage2_gated_teacher"
        )

        stage1_loaded_path = Path(
            stage1.__file__
        ).resolve()

        stage2_loaded_path = Path(
            stage2.__file__
        ).resolve()

        result[
            "runtime_contract"
        ][
            "stage1_import_path"
        ] = str(
            stage1_loaded_path
        )

        result[
            "runtime_contract"
        ][
            "stage2_import_path"
        ] = str(
            stage2_loaded_path
        )

        result[
            "runtime_contract"
        ][
            "stage1_import_exact"
        ] = (
            stage1_loaded_path
            ==
            STAGE1_SOURCE.resolve()
        )

        result[
            "runtime_contract"
        ][
            "stage2_import_exact"
        ] = (
            stage2_loaded_path
            ==
            STAGE2_SOURCE.resolve()
        )

        if not (
            result[
                "runtime_contract"
            ][
                "stage1_import_exact"
            ]
            and
            result[
                "runtime_contract"
            ][
                "stage2_import_exact"
            ]
        ):
            raise RuntimeError(
                "Imported module path does not match "
                "verified source path."
            )


        TeacherClass = (
            stage1.PersonaSubspaceModel
        )

        Stage2Class = (
            stage2.Stage2GatedTeacher
        )


        result[
            "runtime_contract"
        ][
            "teacher_constructor_signature"
        ] = str(
            inspect.signature(
                TeacherClass.__init__
            )
        )

        result[
            "runtime_contract"
        ][
            "teacher_encode_signature"
        ] = str(
            inspect.signature(
                TeacherClass.encode
            )
        )

        result[
            "runtime_contract"
        ][
            "stage2_constructor_signature"
        ] = str(
            inspect.signature(
                Stage2Class.__init__
            )
        )

        result[
            "runtime_contract"
        ][
            "stage2_forward_signature"
        ] = str(
            inspect.signature(
                Stage2Class.forward
            )
        )

        result[
            "runtime_contract"
        ][
            "extract_representations_signature"
        ] = str(
            inspect.signature(
                stage2.extract_representations
            )
        )


        # Exact API discovered in C1.04A4A.
        expected_forward = (
            "(self, input_ids, attention_mask)"
        )

        if (
            result[
                "runtime_contract"
            ][
                "stage2_forward_signature"
            ]
            != expected_forward
        ):
            raise RuntimeError(
                "Stage2 forward signature changed: "
                + result[
                    "runtime_contract"
                ][
                    "stage2_forward_signature"
                ]
            )


    except Exception as exc:

        result["status"] = "FAIL"

        result[
            "runtime_contract"
        ][
            "import_error"
        ] = (
            f"{type(exc).__name__}: {exc}"
        )

        result[
            "runtime_contract"
        ][
            "import_traceback"
        ] = traceback.format_exc()


# ============================================================
# 3. Fixed synthetic smoke-test text
# ============================================================

SMOKE_TEXT = [
    "I enjoy hiking on weekends.",
    "My favorite hobby is reading mystery novels.",
    "I work as a teacher and I have two dogs.",
]


# ============================================================
# 4. Per-seed strict reconstruction
# ============================================================

if result["status"] == "PASS":

    for seed in [42, 43, 44]:

        row = {
            "seed": seed,
            "status": "FAIL",
        }

        try:

            # ------------------------------------------------
            # Exact artifact existence + SHA
            # ------------------------------------------------

            artifacts = {
                "full": FULL[seed],
                "teacher": TEACHER[seed],
                "gate": GATE[seed],
            }


            for label, info in artifacts.items():

                path = info["path"]

                row[
                    f"{label}_path"
                ] = str(path)

                row[
                    f"{label}_exists"
                ] = path.exists()

                if not path.exists():
                    raise FileNotFoundError(
                        f"{label} checkpoint missing: "
                        f"{path}"
                    )

                actual_sha = sha256(
                    path
                )

                row[
                    f"{label}_sha256"
                ] = actual_sha

                row[
                    f"{label}_sha_match"
                ] = (
                    actual_sha
                    == info["sha256"]
                )

                if not row[
                    f"{label}_sha_match"
                ]:

                    raise RuntimeError(
                        f"{label} SHA mismatch "
                        f"for seed {seed}"
                    )


            # ------------------------------------------------
            # Load raw checkpoint dictionaries
            # ------------------------------------------------

            full_ckpt = load_checkpoint(
                FULL[seed]["path"]
            )

            teacher_ckpt = load_checkpoint(
                TEACHER[seed]["path"]
            )

            gate_ckpt = load_checkpoint(
                GATE[seed]["path"]
            )


            row["full_seed"] = (
                full_ckpt.get("seed")
            )

            row["teacher_seed"] = (
                teacher_ckpt.get("seed")
            )

            row["gate_seed"] = (
                gate_ckpt.get("seed")
            )


            if row["full_seed"] != seed:
                raise RuntimeError(
                    "FULL checkpoint seed mismatch"
                )


            if row["teacher_seed"] != seed:
                raise RuntimeError(
                    "Teacher checkpoint seed mismatch"
                )


            if (
                row["gate_seed"] is not None
                and
                row["gate_seed"] != seed
            ):
                raise RuntimeError(
                    "Gate checkpoint seed mismatch"
                )


            full_args = args_to_dict(
                full_ckpt.get("args")
            )

            teacher_args = args_to_dict(
                teacher_ckpt.get("args")
            )

            gate_args = args_to_dict(
                gate_ckpt.get("args")
            )


            row[
                "full_args_keys"
            ] = sorted(
                str(k)
                for k in full_args
            )

            row[
                "teacher_args_keys"
            ] = sorted(
                str(k)
                for k in teacher_args
            )

            row[
                "gate_args_keys"
            ] = sorted(
                str(k)
                for k in gate_args
            )


            # ------------------------------------------------
            # Validate FULL recorded artifact references
            # ------------------------------------------------

            row[
                "full_teacher_reference_exact"
            ] = path_matches(
                full_args.get(
                    "teacher_checkpoint"
                ),
                TEACHER[seed]["path"],
            )

            row[
                "full_gate_reference_exact"
            ] = path_matches(
                full_args.get(
                    "gate_checkpoint"
                ),
                GATE[seed]["path"],
            )


            if not row[
                "full_teacher_reference_exact"
            ]:
                raise RuntimeError(
                    "FULL checkpoint does not reference "
                    "the locked teacher checkpoint."
                )


            if not row[
                "full_gate_reference_exact"
            ]:
                raise RuntimeError(
                    "FULL checkpoint does not reference "
                    "the locked gate checkpoint."
                )


            # ------------------------------------------------
            # Resolve Stage-1 constructor strictly from
            # Stage-1 checkpoint args + source defaults.
            # ------------------------------------------------

            (
                teacher_kwargs,
                teacher_provenance,
                teacher_signature,
            ) = resolve_constructor_from_sources(
                TeacherClass,
                [
                    (
                        "teacher_checkpoint_args",
                        teacher_args,
                    ),
                ],
            )


            row[
                "teacher_constructor_signature"
            ] = teacher_signature

            row[
                "teacher_constructor_provenance"
            ] = teacher_provenance

            row[
                "teacher_constructor_kwargs"
            ] = {
                k: str(v)
                for k, v in teacher_kwargs.items()
            }


            row[
                "resolved_num_persona_classes"
            ] = int(
                teacher_kwargs[
                    "num_persona_classes"
                ]
            )


            row[
                "resolved_persona_rep_dim"
            ] = int(
                teacher_kwargs[
                    "rep_dim"
                ]
            )


            if (
                row[
                    "resolved_num_persona_classes"
                ]
                != 200
            ):
                raise RuntimeError(
                    "Unexpected persona class count: "
                    f"{row['resolved_num_persona_classes']}"
                )


            if (
                row[
                    "resolved_persona_rep_dim"
                ]
                != 128
            ):
                raise RuntimeError(
                    "Unexpected persona rep_dim"
                )


            # ------------------------------------------------
            # Instantiate canonical Stage-1 model.
            # ------------------------------------------------

            teacher = TeacherClass(
                **teacher_kwargs
            )


            teacher_state = (
                teacher_ckpt.get(
                    "model_state_dict"
                )
            )


            row[
                "teacher_strict_load"
            ] = strict_load(
                teacher,
                teacher_state,
            )


            teacher.eval()


            # ------------------------------------------------
            # Tokenizer from exact resolved Stage-1 model.
            # ------------------------------------------------

            model_name = (
                teacher_kwargs[
                    "model_name"
                ]
            )


            row[
                "resolved_model_name"
            ] = str(
                model_name
            )


            tokenizer = (
                AutoTokenizer
                .from_pretrained(
                    str(model_name),
                    local_files_only=True,
                )
            )


            encoded = tokenizer(
                SMOKE_TEXT,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )


            input_ids = (
                encoded[
                    "input_ids"
                ]
            )

            attention_mask = (
                encoded[
                    "attention_mask"
                ]
            )


            # ------------------------------------------------
            # Reference Stage-1 representations BEFORE the
            # Stage-2 model is constructed/loaded.
            # ------------------------------------------------

            with torch.no_grad():

                h_teacher_reference = (
                    teacher.encode(
                        input_ids,
                        attention_mask,
                    )
                    .detach()
                    .clone()
                )


                zp_teacher_reference = (
                    teacher
                    .persona_subspace(
                        h_teacher_reference
                    )
                    .detach()
                    .clone()
                )


            # ------------------------------------------------
            # Resolve exact Stage-2 constructor.
            #
            # Priority:
            #   explicit teacher
            #   checkpoint args
            #   verified source default
            #
            # Gate + FULL explicit values must agree.
            # ------------------------------------------------

            (
                stage2_kwargs,
                stage2_provenance,
                stage2_signature,
            ) = resolve_constructor_from_sources(
                Stage2Class,
                [
                    (
                        "gate_checkpoint_args",
                        gate_args,
                    ),
                    (
                        "full_checkpoint_args",
                        full_args,
                    ),
                ],
                explicit={
                    "teacher": teacher,
                },
            )


            row[
                "stage2_constructor_signature"
            ] = stage2_signature

            row[
                "stage2_constructor_provenance"
            ] = stage2_provenance

            row[
                "stage2_constructor_kwargs"
            ] = {
                k: (
                    "<strict-loaded PersonaSubspaceModel>"
                    if k == "teacher"
                    else str(v)
                )
                for k, v
                in stage2_kwargs.items()
            }


            row[
                "resolved_num_content_classes"
            ] = int(
                stage2_kwargs[
                    "num_content_classes"
                ]
            )


            row[
                "resolved_content_rep_dim"
            ] = int(
                stage2_kwargs[
                    "rep_dim"
                ]
            )


            if (
                row[
                    "resolved_num_content_classes"
                ]
                != 50
            ):
                raise RuntimeError(
                    "Unexpected content class count"
                )


            if (
                row[
                    "resolved_content_rep_dim"
                ]
                != 128
            ):
                raise RuntimeError(
                    "Unexpected Stage-2 rep_dim"
                )


            # ------------------------------------------------
            # Instantiate exact Stage-2 architecture.
            # ------------------------------------------------

            model = Stage2Class(
                **stage2_kwargs
            )


            initial_model_keys = set(
                model.state_dict().keys()
            )


            gate_state = gate_ckpt.get(
                "model_state_dict"
            )


            full_state = full_ckpt.get(
                "model_state_dict"
            )


            if not isinstance(
                gate_state,
                dict,
            ):
                raise RuntimeError(
                    "Gate checkpoint has no "
                    "model_state_dict"
                )


            if not isinstance(
                full_state,
                dict,
            ):
                raise RuntimeError(
                    "FULL checkpoint has no "
                    "model_state_dict"
                )


            row[
                "initial_model_key_count"
            ] = len(
                initial_model_keys
            )

            row[
                "gate_state_key_count"
            ] = len(
                gate_state
            )

            row[
                "full_state_key_count"
            ] = len(
                full_state
            )


            row[
                "gate_key_set_exact_before_load"
            ] = (
                initial_model_keys
                ==
                set(
                    gate_state.keys()
                )
            )


            row[
                "full_key_set_exact_before_load"
            ] = (
                initial_model_keys
                ==
                set(
                    full_state.keys()
                )
            )


            if not row[
                "gate_key_set_exact_before_load"
            ]:
                raise RuntimeError(
                    "Reconstructed model key set does "
                    "not exactly match gate checkpoint."
                )


            if not row[
                "full_key_set_exact_before_load"
            ]:
                raise RuntimeError(
                    "Reconstructed model key set does "
                    "not exactly match FULL checkpoint."
                )


            # ------------------------------------------------
            # Strict gate warm-start load
            # ------------------------------------------------

            row[
                "gate_strict_load"
            ] = strict_load(
                model,
                gate_state,
            )


            # ------------------------------------------------
            # Strict canonical FULL load
            # ------------------------------------------------

            row[
                "full_strict_load"
            ] = strict_load(
                model,
                full_state,
            )


            # ------------------------------------------------
            # Exact post-load state equality
            # ------------------------------------------------

            loaded_state = (
                model.state_dict()
            )


            row[
                "post_load_key_set_exact"
            ] = (
                set(
                    loaded_state.keys()
                )
                ==
                set(
                    full_state.keys()
                )
            )


            mismatch_keys = []


            if row[
                "post_load_key_set_exact"
            ]:

                for key in sorted(
                    full_state.keys()
                ):

                    if not exact_tensor_equal(
                        loaded_state[key],
                        full_state[key],
                    ):
                        mismatch_keys.append(
                            key
                        )


            row[
                "post_load_tensor_mismatch_count"
            ] = len(
                mismatch_keys
            )


            row[
                "post_load_tensor_mismatch_keys"
            ] = mismatch_keys


            row[
                "post_load_state_exact"
            ] = (
                row[
                    "post_load_key_set_exact"
                ]
                and
                len(
                    mismatch_keys
                ) == 0
            )


            if not row[
                "post_load_state_exact"
            ]:
                raise RuntimeError(
                    "Reconstructed model is not "
                    "tensor-identical to FULL checkpoint."
                )


            # ------------------------------------------------
            # Runtime mode
            # ------------------------------------------------

            model.eval()
            model.frozen_eval()


            row[
                "model_training_flag"
            ] = bool(
                model.training
            )


            row[
                "encoder_training_flag"
            ] = bool(
                model.encoder.training
            )


            row[
                "persona_subspace_training_flag"
            ] = bool(
                model.persona_subspace.training
            )


            row[
                "persona_classifier_training_flag"
            ] = bool(
                model.persona_classifier.training
            )


            # ------------------------------------------------
            # Exact runtime forward() from verified source.
            # ------------------------------------------------

            with torch.no_grad():

                out1 = model(
                    input_ids,
                    attention_mask,
                )


                out2 = model(
                    input_ids,
                    attention_mask,
                )


            expected_output_keys = {
                "h",
                "z_p",
                "alpha",
                "removed_zp",
                "h_c",
                "residual_zp",
                "ref_persona_logits",
                "z_c",
                "z_c_normalized",
                "content_logits",
            }


            row[
                "forward_output_keys"
            ] = sorted(
                out1.keys()
            )


            row[
                "forward_output_keys_exact"
            ] = (
                set(
                    out1.keys()
                )
                ==
                expected_output_keys
            )


            if not row[
                "forward_output_keys_exact"
            ]:
                raise RuntimeError(
                    "Stage2 forward output keys differ "
                    "from verified source contract."
                )


            # ------------------------------------------------
            # Shapes
            # ------------------------------------------------

            row[
                "representation_shapes"
            ] = {
                key: list(
                    out1[key].shape
                )
                for key in [
                    "h",
                    "z_p",
                    "alpha",
                    "removed_zp",
                    "h_c",
                    "residual_zp",
                    "ref_persona_logits",
                    "z_c",
                    "z_c_normalized",
                    "content_logits",
                ]
            }


            expected_shapes = {
                "h": [3, 768],
                "z_p": [3, 128],
                "alpha": [128],
                "removed_zp": [3, 128],
                "h_c": [3, 768],
                "residual_zp": [3, 128],
                "ref_persona_logits": [3, 200],
                "z_c": [3, 128],
                "z_c_normalized": [3, 128],
                "content_logits": [3, 50],
            }


            row[
                "representation_shapes_expected"
            ] = expected_shapes


            row[
                "representation_shapes_match"
            ] = (
                row[
                    "representation_shapes"
                ]
                ==
                expected_shapes
            )


            if not row[
                "representation_shapes_match"
            ]:
                raise RuntimeError(
                    "Runtime representation shape "
                    "contract failed."
                )


            # ------------------------------------------------
            # Frozen Stage1 runtime equivalence.
            # ------------------------------------------------

            row[
                "h_teacher_full_exact"
            ] = exact_tensor_equal(
                h_teacher_reference,
                out1["h"],
            )


            row[
                "h_teacher_full_max_abs_diff"
            ] = max_abs_diff(
                h_teacher_reference,
                out1["h"],
            )


            row[
                "zp_teacher_full_exact"
            ] = exact_tensor_equal(
                zp_teacher_reference,
                out1["z_p"],
            )


            row[
                "zp_teacher_full_max_abs_diff"
            ] = max_abs_diff(
                zp_teacher_reference,
                out1["z_p"],
            )


            if not row[
                "h_teacher_full_exact"
            ]:
                raise RuntimeError(
                    "Stage1 reference h and FULL h "
                    "are not exactly equal."
                )


            if not row[
                "zp_teacher_full_exact"
            ]:
                raise RuntimeError(
                    "Stage1 reference z_p and FULL z_p "
                    "are not exactly equal."
                )


            # ------------------------------------------------
            # Verify z_p in forward is exactly W_p h.
            # ------------------------------------------------

            with torch.no_grad():

                zp_direct = (
                    model.persona_subspace(
                        out1["h"]
                    )
                )


            row[
                "forward_zp_equals_Wp_h_exact"
            ] = exact_tensor_equal(
                zp_direct,
                out1["z_p"],
            )


            if not row[
                "forward_zp_equals_Wp_h_exact"
            ]:
                raise RuntimeError(
                    "Forward z_p != persona_subspace(h)"
                )


            # ------------------------------------------------
            # Determinism: all returned tensors exact.
            # ------------------------------------------------

            deterministic_by_key = {}


            for key in sorted(
                expected_output_keys
            ):

                deterministic_by_key[
                    key
                ] = exact_tensor_equal(
                    out1[key],
                    out2[key],
                )


            row[
                "repeated_forward_exact_by_key"
            ] = deterministic_by_key


            row[
                "repeated_forward_exact"
            ] = all(
                deterministic_by_key.values()
            )


            if not row[
                "repeated_forward_exact"
            ]:
                raise RuntimeError(
                    "Repeated eval forward is not "
                    "bit-deterministic."
                )


            # ------------------------------------------------
            # Finite values
            # ------------------------------------------------

            finite_by_key = {}


            for key in sorted(
                expected_output_keys
            ):

                finite_by_key[
                    key
                ] = bool(
                    torch.isfinite(
                        out1[key]
                    )
                    .all()
                    .item()
                )


            row[
                "finite_by_key"
            ] = finite_by_key


            row[
                "all_outputs_finite"
            ] = all(
                finite_by_key.values()
            )


            if not row[
                "all_outputs_finite"
            ]:
                raise RuntimeError(
                    "Non-finite runtime value detected."
                )


            # ------------------------------------------------
            # Canonical z_c normalization
            # ------------------------------------------------

            zc_norms = (
                torch.linalg.vector_norm(
                    out1[
                        "z_c_normalized"
                    ].float(),
                    ord=2,
                    dim=1,
                )
            )


            row[
                "zc_normalized_l2_norms"
            ] = [
                float(x)
                for x in zc_norms.tolist()
            ]


            row[
                "zc_unit_norm_max_error"
            ] = float(
                (
                    zc_norms
                    - 1.0
                )
                .abs()
                .max()
                .item()
            )


            row[
                "zc_unit_norm"
            ] = bool(
                torch.allclose(
                    zc_norms,
                    torch.ones_like(
                        zc_norms
                    ),
                    atol=1e-5,
                    rtol=1e-5,
                )
            )


            if not row[
                "zc_unit_norm"
            ]:
                raise RuntimeError(
                    "z_c_normalized is not unit norm."
                )


            # ------------------------------------------------
            # Frozen teacher parameters remain frozen.
            # ------------------------------------------------

            frozen_parameter_groups = {
                "encoder":
                    list(
                        model
                        .encoder
                        .parameters()
                    ),

                "persona_subspace":
                    list(
                        model
                        .persona_subspace
                        .parameters()
                    ),

                "persona_classifier":
                    list(
                        model
                        .persona_classifier
                        .parameters()
                    ),
            }


            row[
                "frozen_requires_grad"
            ] = {
                name:
                    all(
                        p.requires_grad is False
                        for p in params
                    )
                for name, params
                in frozen_parameter_groups.items()
            }


            row[
                "all_frozen_groups_require_grad_false"
            ] = all(
                row[
                    "frozen_requires_grad"
                ].values()
            )


            if not row[
                "all_frozen_groups_require_grad_false"
            ]:
                raise RuntimeError(
                    "A frozen Stage1 parameter unexpectedly "
                    "has requires_grad=True."
                )


            # ------------------------------------------------
            # No gradient was allocated during smoke test.
            # ------------------------------------------------

            row[
                "any_parameter_grad_allocated"
            ] = any(
                p.grad is not None
                for p in model.parameters()
            )


            if row[
                "any_parameter_grad_allocated"
            ]:
                raise RuntimeError(
                    "Unexpected parameter gradient detected."
                )


            # ------------------------------------------------
            # Final per-seed PASS.
            # ------------------------------------------------

            row["status"] = "PASS"


        except Exception as exc:

            row["status"] = "FAIL"

            row["error_type"] = (
                type(exc).__name__
            )

            row["error"] = str(
                exc
            )

            row["traceback"] = (
                traceback.format_exc()
            )

            result["status"] = "FAIL"


        result[
            "seeds"
        ][str(seed)] = row


        # Release model memory before next seed.
        for name in [
            "model",
            "teacher",
            "tokenizer",
            "full_ckpt",
            "teacher_ckpt",
            "gate_ckpt",
            "out1",
            "out2",
        ]:

            if name in locals():
                try:
                    del locals()[name]
                except Exception:
                    pass

        gc.collect()


# ============================================================
# 5. Cross-seed decision
# ============================================================

seed_statuses = {
    str(seed):
        result[
            "seeds"
        ].get(
            str(seed),
            {}
        ).get(
            "status",
            "NOT_RUN",
        )
    for seed in [42, 43, 44]
}


result[
    "seed_statuses"
] = seed_statuses


if not all(
    value == "PASS"
    for value in seed_statuses.values()
):
    result["status"] = "FAIL"


# ============================================================
# 6. Save machine-readable result
# ============================================================

JSON_OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    ),
    encoding="utf-8",
)


# ============================================================
# 7. Human-readable report
# ============================================================

lines = []

lines.append(
    "C1.04A4 V002 STRICT RECONSTRUCTION + FORWARD SMOKE TEST"
)

lines.append("=" * 96)

lines.append(
    f"STATUS={result['status']}"
)

lines.append("")


lines.append(
    "VERIFIED RUNTIME CONTRACT"
)

lines.append("-" * 96)

for k, v in result[
    "runtime_contract"
].items():

    if k != "import_traceback":
        lines.append(
            f"{k}={v}"
        )


for seed in [42, 43, 44]:

    row = result[
        "seeds"
    ].get(
        str(seed),
        {
            "status": "NOT_RUN"
        },
    )

    lines.append("")
    lines.append(
        f"[SEED {seed}]"
    )

    lines.append("-" * 96)

    keep = [
        "full_sha_match",
        "teacher_sha_match",
        "gate_sha_match",

        "full_seed",
        "teacher_seed",
        "gate_seed",

        "full_teacher_reference_exact",
        "full_gate_reference_exact",

        "teacher_constructor_signature",
        "teacher_constructor_provenance",
        "teacher_constructor_kwargs",

        "resolved_model_name",
        "resolved_num_persona_classes",
        "resolved_persona_rep_dim",

        "teacher_strict_load",

        "stage2_constructor_signature",
        "stage2_constructor_provenance",
        "stage2_constructor_kwargs",

        "resolved_num_content_classes",
        "resolved_content_rep_dim",

        "initial_model_key_count",
        "gate_state_key_count",
        "full_state_key_count",

        "gate_key_set_exact_before_load",
        "full_key_set_exact_before_load",

        "gate_strict_load",
        "full_strict_load",

        "post_load_key_set_exact",
        "post_load_tensor_mismatch_count",
        "post_load_state_exact",

        "model_training_flag",
        "encoder_training_flag",
        "persona_subspace_training_flag",
        "persona_classifier_training_flag",

        "forward_output_keys",
        "forward_output_keys_exact",

        "representation_shapes",
        "representation_shapes_match",

        "h_teacher_full_exact",
        "h_teacher_full_max_abs_diff",

        "zp_teacher_full_exact",
        "zp_teacher_full_max_abs_diff",

        "forward_zp_equals_Wp_h_exact",

        "repeated_forward_exact",

        "all_outputs_finite",

        "zc_normalized_l2_norms",
        "zc_unit_norm_max_error",
        "zc_unit_norm",

        "frozen_requires_grad",
        "all_frozen_groups_require_grad_false",

        "any_parameter_grad_allocated",

        "error_type",
        "error",

        "status",
    ]


    for key in keep:
        if key in row:
            lines.append(
                f"{key}={row[key]}"
            )


lines.append("")
lines.append(
    "SEED STATUSES"
)

lines.append("-" * 96)

for seed, status in seed_statuses.items():
    lines.append(
        f"seed_{seed}={status}"
    )


lines.append("")
lines.append(
    "SAFETY"
)

lines.append("-" * 96)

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
# 8. Decision
# ============================================================

decision = []

decision.append(
    "C1.04A4 V002 STRICT RECONSTRUCTION DECISION"
)

decision.append("=" * 96)


if result["status"] == "PASS":

    final = "PASS"

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "Verified source files were imported from their exact "
        "locked paths and hashes."
    )

    decision.append(
        "For seeds 42/43/44, the Stage1 teacher checkpoint "
        "loaded with strict=True."
    )

    decision.append(
        "For seeds 42/43/44, the Stage2 gate warm-start "
        "checkpoint loaded with strict=True."
    )

    decision.append(
        "For seeds 42/43/44, the canonical FULL checkpoint "
        "loaded with strict=True."
    )

    decision.append(
        "The reconstructed model state is tensor-identical "
        "to each canonical FULL checkpoint."
    )

    decision.append(
        "Stage1-reference h and z_p are exactly identical "
        "to the corresponding canonical FULL forward outputs."
    )

    decision.append(
        "Canonical forward z_p equals W_p h exactly."
    )

    decision.append(
        "Repeated eval-mode forward passes are bit-identical."
    )

    decision.append(
        "Canonical z_c_normalized is finite, 128-dimensional, "
        "and unit L2 norm."
    )

    decision.append(
        "Checkpoint reconstruction contract is now validated."
    )

    decision.append(
        "Next step is the corrected immutable C1.04A V002 lock; "
        "no persona bank has been generated yet."
    )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "At least one strict reconstruction or runtime "
        "validation failed."
    )

    decision.append(
        "Do not generate persona/content representations."
    )

    for seed in [42, 43, 44]:

        row = result[
            "seeds"
        ].get(
            str(seed),
            {},
        )

        if row.get(
            "status"
        ) != "PASS":

            decision.append(
                f"seed_{seed}_status="
                f"{row.get('status', 'NOT_RUN')}"
            )

            if "error" in row:
                decision.append(
                    f"seed_{seed}_error="
                    f"{row['error']}"
                )


decision.append("")

decision.append(
    "training_performed=False"
)

decision.append(
    "dataset_embeddings_generated=False"
)

decision.append(
    "embeddings_saved=False"
)

decision.append(
    "DailyDialog_downloaded=False"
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
