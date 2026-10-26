#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import importlib.util
import inspect
import json
import torch


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E3 = TAI / "E3_component_ablations"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

E3_TRAINER = (
    E3
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)

E12_05 = (
    E12
    / "00_PROTOCOL"
    / "E12_05_TRUE_E3_FULL_CORRECTED_E8_AUDIT_V001.json"
)

OUT = (
    E12
    / "01_PREFLIGHT"
    / "E12_06A_DISTILBERT_EXPORT_CONTRACT_AUDIT_V001.json"
)


EXPECTED_E3_TRAINER_SHA = (
    "8938c9ab9d0efb74dfd10c9867f6bd032"
    "baeb974534974476eb4f673a0560673"
)

EXPECTED_E12_05_SHA = (
    "293621842a7ef9cdc706707da641c90a"
    "5d4a2a52d131a4d34839470f14105531"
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
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    require(
        spec is not None
        and spec.loader is not None,
        f"Cannot import {path}",
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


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


print("=" * 125)
print(
    "E12_06A — EXACT DISTILBERT "
    "EXPORT CONTRACT AUDIT"
)
print("=" * 125)


# =====================================================================
# Frozen provenance
# =====================================================================

require(
    sha256_file(E12_05)
    == EXPECTED_E12_05_SHA,
    "E12_05 audit SHA mismatch.",
)

require(
    sha256_file(E3_TRAINER)
    == EXPECTED_E3_TRAINER_SHA,
    "E3 trainer SHA mismatch.",
)

print("E12_05 AUDIT SHA             : PASS")
print("E3 TRAINER SHA               : PASS")


# =====================================================================
# Import exact modules used by E3
# =====================================================================

e3 = import_module(
    "e12_e3_trainer",
    E3_TRAINER,
)


require(
    hasattr(e3, "stage1"),
    "E3 trainer has no stage1 module.",
)

require(
    hasattr(e3, "gated"),
    "E3 trainer has no gated module.",
)


STAGE1_SOURCE = Path(
    inspect.getfile(
        e3.stage1
    )
).resolve()

GATED_SOURCE = Path(
    inspect.getfile(
        e3.gated
    )
).resolve()


require(
    STAGE1_SOURCE.exists(),
    "Stage1 source missing.",
)

require(
    GATED_SOURCE.exists(),
    "Gated source missing.",
)


print("STAGE1 SOURCE                :", STAGE1_SOURCE)
print("STAGE1 SHA                   :", sha256_file(STAGE1_SOURCE))

print("GATED SOURCE                 :", GATED_SOURCE)
print("GATED SHA                    :", sha256_file(GATED_SOURCE))


# =====================================================================
# Exact model class / forward contract
# =====================================================================

require(
    hasattr(
        e3.gated,
        "Stage2GatedTeacher",
    ),
    "Stage2GatedTeacher missing.",
)


model_class = (
    e3.gated.Stage2GatedTeacher
)

forward_source = inspect.getsource(
    model_class.forward
)


for required_token in [
    "gate_logits",
    "persona_subspace",
    "content_extractor",
    "z_c_normalized",
]:

    require(
        required_token
        in forward_source,
        (
            "Forward source missing required "
            f"token: {required_token}"
        ),
    )


print("MODEL CLASS                  : Stage2GatedTeacher")
print("FORWARD RETURNS ZC_NORMALIZED: PASS")


# =====================================================================
# Dataset / label API contract
# =====================================================================

for symbol in [
    "PersonaContentDataset",
    "find_split_file",
    "load_records",
    "load_content_labels",
]:

    require(
        hasattr(
            e3.stage1,
            symbol,
        ),
        (
            "Missing Stage1 API: "
            f"{symbol}"
        ),
    )


print("DATASET API                  : PASS")
print("CONTENT-LABEL API            : PASS")


# =====================================================================
# Discover exact tokenizer / collate / probe helpers from E3 source
# =====================================================================

trainer_source = E3_TRAINER.read_text()

for token in [
    "AutoTokenizer",
    "DataLoader",
    "run_mini_probe",
]:

    require(
        token in trainer_source,
        (
            "E3 trainer source missing "
            f"{token}"
        ),
    )


print("TOKENIZER CONSTRUCTION       : FOUND IN E3 SOURCE")
print("DATALOADER CONSTRUCTION      : FOUND IN E3 SOURCE")
print("RUN_MINI_PROBE               : FOUND IN E3 SOURCE")


# =====================================================================
# Inspect gated helper functions
# =====================================================================

gated_text = GATED_SOURCE.read_text()

tree = ast.parse(
    gated_text
)

candidate_helpers = []


for node in tree.body:

    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef),
    ):

        name_lower = node.name.lower()

        if (
            "extract" in name_lower
            or "probe" in name_lower
        ):

            try:
                obj = getattr(
                    e3.gated,
                    node.name,
                )

                signature = str(
                    inspect.signature(
                        obj
                    )
                )

                src = inspect.getsource(
                    obj
                )

            except Exception:
                continue


            candidate_helpers.append({
                "name":
                    node.name,

                "signature":
                    signature,

                "uses_z_c_normalized":
                    (
                        "z_c_normalized"
                        in src
                    ),

                "uses_indices":
                    (
                        "indices"
                        in src
                    ),

                "uses_dataloader":
                    (
                        "DataLoader"
                        in src
                    ),
            })


print("GATED EXTRACTION/PROBE HELPERS:")

for row in candidate_helpers:
    print(
        "  -",
        row["name"],
        row["signature"],
        "| zc_norm=",
        row["uses_z_c_normalized"],
        "| indices=",
        row["uses_indices"],
        "| loader=",
        row["uses_dataloader"],
    )


# =====================================================================
# Canonical 15 E3 checkpoint state contract
# =====================================================================

checkpoint_rows = []

reference_keyset = None


for variant in VARIANTS:

    for seed in SEEDS:

        matches = list(
            (E3 / "runs").rglob(
                f"selected_{variant}_seed{seed}.pt"
            )
        )

        require(
            len(matches) == 1,
            (
                f"{variant} S{seed}: expected "
                f"one selected checkpoint; "
                f"found {len(matches)}"
            ),
        )


        path = matches[0]

        ckpt = load_torch(
            path
        )


        require(
            int(ckpt["epoch"]) == 3,
            f"{variant} S{seed}: epoch != 3",
        )

        require(
            "model_state_dict"
            in ckpt,
            (
                f"{variant} S{seed}: "
                "model_state_dict missing"
            ),
        )


        keyset = set(
            ckpt[
                "model_state_dict"
            ].keys()
        )


        if reference_keyset is None:
            reference_keyset = keyset

        else:
            require(
                keyset
                == reference_keyset,
                (
                    f"{variant} S{seed}: "
                    "model state keyset differs"
                ),
            )


        required_state_tokens = [
            "gate_logits",
            "persona_subspace",
            "content_extractor",
        ]


        for token in required_state_tokens:

            require(
                any(
                    token in key
                    for key in keyset
                ),
                (
                    f"{variant} S{seed}: "
                    f"state missing {token}"
                ),
            )


        args = ckpt["args"]


        for required_arg in [
            "data_dir",
            "labels_dir",
            "teacher_checkpoint",
            "gate_checkpoint",
            "critic_checkpoint",
            "max_length",
        ]:

            require(
                required_arg in args,
                (
                    f"{variant} S{seed}: "
                    f"missing arg {required_arg}"
                ),
            )


        checkpoint_rows.append({
            "seed":
                seed,

            "variant":
                variant,

            "checkpoint":
                str(path),

            "checkpoint_sha256":
                sha256_file(path),

            "data_dir":
                str(args["data_dir"]),

            "labels_dir":
                str(args["labels_dir"]),

            "teacher_checkpoint":
                str(
                    args[
                        "teacher_checkpoint"
                    ]
                ),

            "gate_checkpoint":
                str(
                    args[
                        "gate_checkpoint"
                    ]
                ),

            "max_length":
                int(
                    args[
                        "max_length"
                    ]
                ),
        })


require(
    len(checkpoint_rows) == 15,
    "Expected 15 E3 ablation endpoints.",
)


print("E3 CHECKPOINTS               : 15/15 PASS")
print("MODEL STATE KEYSET           : IDENTICAL 15/15")
print("CHECKPOINT DATA PROVENANCE   : 15/15 PASS")


# =====================================================================
# Locate exact relevant state keys
# =====================================================================

interesting_keys = sorted([
    key
    for key in reference_keyset
    if (
        "gate_logits" in key
        or "persona_subspace" in key
        or "content_extractor" in key
    )
])


print("RELEVANT MODEL STATE KEYS:")

for key in interesting_keys:
    print("  ", key)


# =====================================================================
# Freeze source-contract audit
# =====================================================================

audit = {

    "experiment":
        "E12",

    "stage":
        "E12_06A",

    "status":
        "PASS",

    "e12_05_audit":
        str(E12_05),

    "e12_05_audit_sha256":
        EXPECTED_E12_05_SHA,

    "e3_trainer":
        str(E3_TRAINER),

    "e3_trainer_sha256":
        EXPECTED_E3_TRAINER_SHA,

    "stage1_source":
        str(STAGE1_SOURCE),

    "stage1_source_sha256":
        sha256_file(
            STAGE1_SOURCE
        ),

    "gated_source":
        str(GATED_SOURCE),

    "gated_source_sha256":
        sha256_file(
            GATED_SOURCE
        ),

    "model_class":
        "Stage2GatedTeacher",

    "representation":
        "z_c_normalized",

    "forward_contract_verified":
        True,

    "dataset_contract_verified":
        True,

    "checkpoint_state_contract_verified":
        True,

    "candidate_helpers":
        candidate_helpers,

    "relevant_model_state_keys":
        interesting_keys,

    "ablation_endpoints":
        checkpoint_rows,

    "model_training":
        False,

    "retuning":
        False,

    "legacy_test_used":
        False,
}


OUT.write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


audit_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{audit_sha}  {OUT.name}\n"
)


print()
print("AUDIT:")
print(OUT)

print()
print("AUDIT SHA256:")
print(audit_sha)

print()
print("=" * 125)
print(
    "FINAL: E12 DISTILBERT "
    "EXPORT CONTRACT AUDIT PASS"
)
print("=" * 125)
