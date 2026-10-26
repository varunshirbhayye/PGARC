#!/usr/bin/env python3

import os

# Fail closed: use only locally available pretrained assets.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import sys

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


FULL = {
    42: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed42.pt",

        "sha":
            "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    },

    43: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed43.pt",

        "sha":
            "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    },

    44: {
        "path":
            ROOT
            / "results/stage2_linear_adv/"
              "selected_linear_adv_seed44.pt",

        "sha":
            "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
    },
}


TEACHER = {
    42: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed42.pt",

        "sha":
            "fdab583d257605a8698770fff5dc3e3c39184b72cab6bbfc2708868d5d1030ab",
    },

    43: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed43.pt",

        "sha":
            "3aa2d853463ffdbffb8508a1f20d1e97c205e4a6146debe2f5eae3c4c75be94a",
    },

    44: {
        "path":
            ROOT
            / "stage1_checkpoints/"
              "selected_persona_teacher_seed44.pt",

        "sha":
            "5cdfd4ce7b3dfeb01d3eeab3a6a8bc20ad0061fe06751b1ecbf74b9fc79ba085",
    },
}


GATE = {
    42: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed42.pt",

        "sha":
            "1a4452dd663651cf07ac755e9c7e2b40fa46531b98711e85b7adebe8b6c17eb8",
    },

    43: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed43.pt",

        "sha":
            "77065b6b7ce6cec80f59cf588699b88e8dbb982da912e363b8581f405ff18f60",
    },

    44: {
        "path":
            ROOT
            / "results/stage2_gated_teacher/"
              "selected_gate_teacher_seed44.pt",

        "sha":
            "9beb82755468639fa61816015c83832737d27479bc344e7dca9e933d9ee8a471",
    },
}


JSON_OUT = (
    OUT
    / "C1_04A4_STRICT_RECONSTRUCTION_SMOKE_TEST_V001.json"
)

TXT_OUT = (
    OUT
    / "C1_04A4_STRICT_RECONSTRUCTION_SMOKE_TEST_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_04A4_STRICT_RECONSTRUCTION_DECISION_V001.txt"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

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


def args_dict(x):
    if x is None:
        return {}

    if isinstance(x, dict):
        return dict(x)

    if hasattr(x, "__dict__"):
        return dict(vars(x))

    raise TypeError(
        f"Unsupported args object: {type(x)}"
    )


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


def strict_load(model, state):
    """
    strict=True must succeed.
    Return explicit missing/unexpected keys for audit.
    """

    incompatible = model.load_state_dict(
        state,
        strict=True,
    )

    missing = list(
        incompatible.missing_keys
    )

    unexpected = list(
        incompatible.unexpected_keys
    )

    if missing or unexpected:
        raise RuntimeError(
            "strict=True returned incompatible keys: "
            f"missing={missing} "
            f"unexpected={unexpected}"
        )

    return {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "strict_success": True,
    }


def resolve_constructor(
    cls,
    saved_args,
    explicit=None,
):
    """
    Resolve constructor arguments only from:
      1. explicit supplied objects;
      2. saved checkpoint args;
      3. source-defined constructor defaults.

    No guessed architectural values.
    """

    explicit = (
        {}
        if explicit is None
        else dict(explicit)
    )

    sig = inspect.signature(
        cls.__init__
    )

    kwargs = {}
    provenance = {}

    unresolved = []

    for name, param in sig.parameters.items():

        if name == "self":
            continue

        if (
            param.kind
            in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        ):
            continue

        if name in explicit:

            kwargs[name] = explicit[name]

            provenance[name] = (
                "explicit_object"
            )

            continue

        if name in saved_args:

            kwargs[name] = saved_args[name]

            provenance[name] = (
                "checkpoint_args"
            )

            continue

        if (
            param.default
            is not inspect.Parameter.empty
        ):

            kwargs[name] = param.default

            provenance[name] = (
                "source_constructor_default"
            )

            continue

        unresolved.append(name)

    if unresolved:
        raise RuntimeError(
            f"Cannot resolve constructor "
            f"{cls.__name__}; "
            f"unresolved={unresolved}"
        )

    return kwargs, provenance, str(sig)


def tensor_equal(a, b):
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


# ============================================================
# 1. Verify source before importing.
# ============================================================

result = {
    "status": "PASS",

    "source": {},

    "extract_signature": None,

    "seeds": {},

    "safety": {
        "training_performed": False,
        "optimizer_created": False,
        "backward_called": False,
        "embeddings_saved": False,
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

    match = (
        exists
        and actual == expected
    )

    result["source"][name] = {
        "path": str(path),
        "sha256": actual,
        "expected_sha256": expected,
        "hash_match": match,
    }

    if not match:
        result["status"] = "FAIL"


if result["status"] != "PASS":

    JSON_OUT.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    raise SystemExit(
        "Source SHA validation failed."
    )


# ============================================================
# 2. Import exact verified implementation.
# ============================================================

sys.path.insert(
    0,
    str(TRAINING),
)

stage1 = import_module(
    "c104a4_stage1",
    STAGE1_SOURCE,
)

stage2 = import_module(
    "c104a4_stage2",
    STAGE2_SOURCE,
)


if not hasattr(
    stage1,
    "PersonaSubspaceModel",
):
    raise RuntimeError(
        "PersonaSubspaceModel not found."
    )


if not hasattr(
    stage2,
    "Stage2GatedTeacher",
):
    raise RuntimeError(
        "Stage2GatedTeacher not found."
    )


if not hasattr(
    stage2,
    "extract_representations",
):
    raise RuntimeError(
        "extract_representations not found."
    )


TeacherClass = (
    stage1.PersonaSubspaceModel
)

Stage2Class = (
    stage2.Stage2GatedTeacher
)


extract_sig = inspect.signature(
    stage2.extract_representations
)

result["extract_signature"] = str(
    extract_sig
)


required_extract_names = [
    "model",
    "input_ids",
    "attention_mask",
]

extract_names = list(
    extract_sig.parameters.keys()
)


if extract_names[:3] != required_extract_names:

    raise RuntimeError(
        "Unexpected extract_representations "
        f"signature: {extract_sig}"
    )


# ============================================================
# 3. Fixed synthetic smoke-test inputs.
# ============================================================

SMOKE_TEXT = [
    "I enjoy hiking on weekends.",
    "My favorite hobby is reading mystery novels.",
    "I work as a teacher and I have two dogs.",
]


for seed in [42, 43, 44]:

    row = {
        "seed": seed,
    }

    # --------------------------------------------------------
    # Exact artifact validation
    # --------------------------------------------------------

    artifact_group = {
        "full": FULL[seed],
        "teacher": TEACHER[seed],
        "gate": GATE[seed],
    }


    for label, info in artifact_group.items():

        path = info["path"]

        if not path.exists():

            row[
                f"{label}_exists"
            ] = False

            row["status"] = "FAIL"
            result["status"] = "FAIL"
            break


        row[
            f"{label}_exists"
        ] = True

        actual = sha256(path)

        row[
            f"{label}_sha256"
        ] = actual

        row[
            f"{label}_sha_match"
        ] = (
            actual == info["sha"]
        )

        if actual != info["sha"]:

            row["status"] = "FAIL"
            result["status"] = "FAIL"
            break


    if row.get(
        "status"
    ) == "FAIL":

        result[
            "seeds"
        ][str(seed)] = row

        continue


    full_ckpt = load_checkpoint(
        FULL[seed]["path"]
    )

    teacher_ckpt = load_checkpoint(
        TEACHER[seed]["path"]
    )

    gate_ckpt = load_checkpoint(
        GATE[seed]["path"]
    )


    if full_ckpt.get("seed") != seed:
        raise RuntimeError(
            f"FULL seed mismatch for {seed}"
        )


    if teacher_ckpt.get("seed") != seed:
        raise RuntimeError(
            f"Teacher seed mismatch for {seed}"
        )


    # --------------------------------------------------------
    # Resolve Stage1 constructor from its OWN saved args.
    # --------------------------------------------------------

    teacher_args = args_dict(
        teacher_ckpt.get("args")
    )


    teacher_kwargs, teacher_provenance, teacher_signature = (
        resolve_constructor(
            TeacherClass,
            teacher_args,
        )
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


    # --------------------------------------------------------
    # Instantiate Stage1.
    # --------------------------------------------------------

    teacher = TeacherClass(
        **teacher_kwargs
    )


    teacher_load = strict_load(
        teacher,
        teacher_ckpt[
            "model_state_dict"
        ],
    )


    row[
        "teacher_strict_load"
    ] = teacher_load


    teacher.eval()


    # --------------------------------------------------------
    # Resolve Stage2 constructor from gate checkpoint args.
    # --------------------------------------------------------

    gate_args = args_dict(
        gate_ckpt.get("args")
    )


    stage2_kwargs, stage2_provenance, stage2_signature = (
        resolve_constructor(
            Stage2Class,
            gate_args,
            explicit={
                "teacher": teacher,
            },
        )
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
            "<PersonaSubspaceModel>"
            if k == "teacher"
            else str(v)
        )
        for k, v in stage2_kwargs.items()
    }


    model = Stage2Class(
        **stage2_kwargs
    )


    # --------------------------------------------------------
    # First strict-load the recorded gate checkpoint.
    # This validates the reconstruction contract before FULL.
    # --------------------------------------------------------

    gate_state = gate_ckpt.get(
        "model_state_dict"
    )


    if not isinstance(
        gate_state,
        dict,
    ):
        raise RuntimeError(
            f"Gate model_state_dict missing seed {seed}"
        )


    gate_load = strict_load(
        model,
        gate_state,
    )


    row[
        "gate_strict_load"
    ] = gate_load


    # --------------------------------------------------------
    # Then strict-load canonical FULL checkpoint.
    # --------------------------------------------------------

    full_state = full_ckpt.get(
        "model_state_dict"
    )


    if not isinstance(
        full_state,
        dict,
    ):
        raise RuntimeError(
            f"FULL model_state_dict missing seed {seed}"
        )


    full_load = strict_load(
        model,
        full_state,
    )


    row[
        "full_strict_load"
    ] = full_load


    model.eval()


    # --------------------------------------------------------
    # Post-load exact state comparison.
    # --------------------------------------------------------

    loaded_state = model.state_dict()

    checkpoint_keys = set(
        full_state.keys()
    )

    loaded_keys = set(
        loaded_state.keys()
    )


    row[
        "loaded_key_set_exact"
    ] = (
        checkpoint_keys
        == loaded_keys
    )


    state_mismatches = []

    if row[
        "loaded_key_set_exact"
    ]:

        for key in sorted(
            checkpoint_keys
        ):

            if not tensor_equal(
                loaded_state[key],
                full_state[key],
            ):

                state_mismatches.append(
                    key
                )


    row[
        "post_load_tensor_mismatch_count"
    ] = len(
        state_mismatches
    )

    row[
        "post_load_state_exact"
    ] = (
        row[
            "loaded_key_set_exact"
        ]
        and
        len(
            state_mismatches
        ) == 0
    )


    # --------------------------------------------------------
    # Find model name actually resolved.
    # --------------------------------------------------------

    model_name = teacher_kwargs.get(
        "model_name"
    )


    if model_name is None:
        raise RuntimeError(
            "Resolved teacher constructor has no "
            "model_name. Cannot instantiate exact tokenizer."
        )


    row["model_name"] = str(
        model_name
    )


    tokenizer = AutoTokenizer.from_pretrained(
        str(model_name),
        local_files_only=True,
    )


    encoded = tokenizer(
        SMOKE_TEXT,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )


    input_ids = encoded[
        "input_ids"
    ]

    attention_mask = encoded[
        "attention_mask"
    ]


    # --------------------------------------------------------
    # Runtime extraction
    # --------------------------------------------------------

    with torch.no_grad():

        h_teacher = teacher.encode(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )


        zp_teacher = (
            teacher.persona_subspace(
                h_teacher
            )
        )


        reps1 = (
            stage2.extract_representations(
                model,
                input_ids,
                attention_mask,
            )
        )


        reps2 = (
            stage2.extract_representations(
                model,
                input_ids,
                attention_mask,
            )
        )


    if not isinstance(
        reps1,
        (tuple, list),
    ):

        raise RuntimeError(
            "extract_representations did not "
            "return tuple/list."
        )


    if len(reps1) != 3:

        raise RuntimeError(
            "Expected exactly 3 extracted representations "
            f"(h,h_c,z_c); got {len(reps1)}"
        )


    h_full, h_c, z_c = reps1


    row[
        "representation_shapes"
    ] = {
        "h":
            list(h_full.shape),

        "h_c":
            list(h_c.shape),

        "z_c":
            list(z_c.shape),

        "z_p":
            list(zp_teacher.shape),
    }


    # --------------------------------------------------------
    # Runtime teacher ↔ FULL persona-path equivalence.
    # FULL checkpoint contains identical encoder + Wp.
    # --------------------------------------------------------

    zp_full = (
        model.persona_subspace(
            h_full
        )
    )


    row[
        "h_teacher_full_exact"
    ] = tensor_equal(
        h_teacher,
        h_full,
    )


    row[
        "h_teacher_full_max_abs_diff"
    ] = max_abs_diff(
        h_teacher,
        h_full,
    )


    row[
        "zp_teacher_full_exact"
    ] = tensor_equal(
        zp_teacher,
        zp_full,
    )


    row[
        "zp_teacher_full_max_abs_diff"
    ] = max_abs_diff(
        zp_teacher,
        zp_full,
    )


    # --------------------------------------------------------
    # Determinism.
    # --------------------------------------------------------

    deterministic = []

    for a, b in zip(
        reps1,
        reps2,
    ):

        deterministic.append(
            tensor_equal(
                a,
                b,
            )
        )


    row[
        "repeated_extraction_exact"
    ] = all(
        deterministic
    )


    # --------------------------------------------------------
    # Finite values.
    # --------------------------------------------------------

    row[
        "h_finite"
    ] = bool(
        torch.isfinite(
            h_full
        ).all().item()
    )


    row[
        "hc_finite"
    ] = bool(
        torch.isfinite(
            h_c
        ).all().item()
    )


    row[
        "zc_finite"
    ] = bool(
        torch.isfinite(
            z_c
        ).all().item()
    )


    row[
        "zp_finite"
    ] = bool(
        torch.isfinite(
            zp_teacher
        ).all().item()
    )


    # --------------------------------------------------------
    # Expected representation dimensions.
    # --------------------------------------------------------

    row[
        "h_dim_correct"
    ] = (
        h_full.ndim == 2
        and h_full.shape[1] == 768
    )


    row[
        "hc_dim_correct"
    ] = (
        h_c.ndim == 2
        and h_c.shape[1] == 768
    )


    row[
        "zc_dim_correct"
    ] = (
        z_c.ndim == 2
        and z_c.shape[1] == 128
    )


    row[
        "zp_dim_correct"
    ] = (
        zp_teacher.ndim == 2
        and zp_teacher.shape[1] == 128
    )


    # --------------------------------------------------------
    # z_c normalization contract.
    # --------------------------------------------------------

    zc_norms = torch.linalg.vector_norm(
        z_c.float(),
        dim=1,
    )


    row[
        "zc_norms"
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


    # --------------------------------------------------------
    # Ensure no gradients / training behavior involved.
    # --------------------------------------------------------

    row[
        "teacher_training_flag"
    ] = teacher.training

    row[
        "stage2_training_flag"
    ] = model.training


    # --------------------------------------------------------
    # Per-seed PASS criteria.
    # --------------------------------------------------------

    required = [
        row["full_sha_match"],
        row["teacher_sha_match"],
        row["gate_sha_match"],

        row[
            "teacher_strict_load"
        ][
            "strict_success"
        ],

        row[
            "gate_strict_load"
        ][
            "strict_success"
        ],

        row[
            "full_strict_load"
        ][
            "strict_success"
        ],

        row[
            "post_load_state_exact"
        ],

        row[
            "h_teacher_full_exact"
        ],

        row[
            "zp_teacher_full_exact"
        ],

        row[
            "repeated_extraction_exact"
        ],

        row[
            "h_finite"
        ],

        row[
            "hc_finite"
        ],

        row[
            "zc_finite"
        ],

        row[
            "zp_finite"
        ],

        row[
            "h_dim_correct"
        ],

        row[
            "hc_dim_correct"
        ],

        row[
            "zc_dim_correct"
        ],

        row[
            "zp_dim_correct"
        ],

        row[
            "zc_unit_norm"
        ],

        row[
            "teacher_training_flag"
        ] is False,

        row[
            "stage2_training_flag"
        ] is False,
    ]


    row["status"] = (
        "PASS"
        if all(required)
        else "FAIL"
    )


    if row["status"] != "PASS":
        result["status"] = "FAIL"


    result[
        "seeds"
    ][str(seed)] = row


# ============================================================
# Save JSON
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
# Human-readable output
# ============================================================

lines = []

lines.append(
    "C1.04A4 STRICT MODEL RECONSTRUCTION + RUNTIME SMOKE TEST"
)

lines.append("=" * 92)

lines.append(
    f"STATUS={result['status']}"
)

lines.append(
    f"extract_representations_signature="
    f"{result['extract_signature']}"
)

lines.append("")


for seed in [42, 43, 44]:

    x = result[
        "seeds"
    ][str(seed)]

    lines.append(
        f"[SEED {seed}]"
    )

    lines.append("-" * 92)


    keep = [
        "full_sha_match",
        "teacher_sha_match",
        "gate_sha_match",

        "teacher_constructor_signature",
        "teacher_constructor_provenance",
        "teacher_constructor_kwargs",

        "stage2_constructor_signature",
        "stage2_constructor_provenance",
        "stage2_constructor_kwargs",

        "teacher_strict_load",
        "gate_strict_load",
        "full_strict_load",

        "loaded_key_set_exact",
        "post_load_tensor_mismatch_count",
        "post_load_state_exact",

        "model_name",

        "representation_shapes",

        "h_teacher_full_exact",
        "h_teacher_full_max_abs_diff",

        "zp_teacher_full_exact",
        "zp_teacher_full_max_abs_diff",

        "repeated_extraction_exact",

        "h_finite",
        "hc_finite",
        "zc_finite",
        "zp_finite",

        "h_dim_correct",
        "hc_dim_correct",
        "zc_dim_correct",
        "zp_dim_correct",

        "zc_norms",
        "zc_unit_norm_max_error",
        "zc_unit_norm",

        "teacher_training_flag",
        "stage2_training_flag",

        "status",
    ]


    for k in keep:
        lines.append(
            f"{k}={x.get(k)}"
        )


    lines.append("")


lines.append(
    "SAFETY"
)

lines.append("-" * 92)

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
# Decision
# ============================================================

decision = []

decision.append(
    "C1.04A4 STRICT RECONSTRUCTION DECISION"
)

decision.append("=" * 92)


if result["status"] == "PASS":

    final = "PASS"

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "All canonical seeds 42/43/44 were reconstructed "
        "from the verified source implementation."
    )

    decision.append(
        "Stage1 teacher, gate checkpoint, and canonical FULL "
        "checkpoint all loaded with strict=True and zero "
        "missing/unexpected keys."
    )

    decision.append(
        "The reconstructed model state is tensor-identical "
        "to each canonical FULL checkpoint after loading."
    )

    decision.append(
        "Stage1 and FULL runtime h and z_p are exactly equal."
    )

    decision.append(
        "Canonical z_c extraction is deterministic, finite, "
        "128-dimensional, and L2-normalized."
    )

    decision.append(
        "Checkpoint reconstruction is authorized for the "
        "cross-dataset experiment."
    )

    decision.append(
        "Next step: write corrected immutable C1.04A V002 "
        "checkpoint lock."
    )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "Strict model reconstruction or runtime equivalence "
        "failed. Do not generate persona/content vectors."
    )


decision.append("")

decision.append(
    "training_performed=False"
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
