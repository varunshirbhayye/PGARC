#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import inspect
import json
import re

import torch


# ======================================================================
# PATHS — PROJECT3 ONLY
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


LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_00_CURRENT_ADVV2_ABLATION_LOCK_V003.json"
)

EXPECTED_LOCK_SHA = (
    "dfa494725bf92d2494888e9b2c19b6ed"
    "83837ccce2d263486387077bec547296"
)


ARTIFACT_MANIFEST = (
    E11
    / "01_PREFLIGHT"
    / "E11_01_E9_ARTIFACT_CHAINS_V003.json"
)

EXPECTED_ARTIFACT_SHA = (
    "5c40a2698d92aafc88a3c36d02cdd32a"
    "a293a010f14fba1df24f7eb67a64fe10"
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


OUT = (
    E11
    / "01_PREFLIGHT"
    / "E11_02_ACTUAL_TRAINER_INTERFACE_V001.json"
)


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


def function_signature(node):

    args = []

    all_args = (
        list(node.args.posonlyargs)
        + list(node.args.args)
    )

    for arg in all_args:
        args.append(arg.arg)

    if node.args.vararg is not None:
        args.append(
            "*" + node.args.vararg.arg
        )

    for arg in node.args.kwonlyargs:
        args.append(arg.arg)

    if node.args.kwarg is not None:
        args.append(
            "**" + node.args.kwarg.arg
        )

    return args


def source_lines(path):

    return path.read_text(
        errors="ignore"
    ).splitlines()


def context_blocks(
    path,
    patterns,
    radius=3,
):

    lines = source_lines(path)

    wanted = set()

    compiled = [
        re.compile(
            p,
            re.I,
        )
        for p in patterns
    ]

    for i, line in enumerate(lines):

        if any(
            pattern.search(line)
            for pattern in compiled
        ):

            for j in range(
                max(0, i - radius),
                min(
                    len(lines),
                    i + radius + 1,
                ),
            ):
                wanted.add(j)

    blocks = []

    current = []

    previous = None

    for j in sorted(wanted):

        if (
            previous is not None
            and
            j > previous + 1
        ):

            if current:
                blocks.append(current)

            current = []

        current.append(
            {
                "line":
                    j + 1,

                "text":
                    lines[j][:240],
            }
        )

        previous = j

    if current:
        blocks.append(current)

    return blocks


def ast_inventory(path):

    src = path.read_text(
        errors="ignore"
    )

    tree = ast.parse(
        src,
        filename=str(path),
    )

    classes = []

    functions = []

    cli_strings = set()

    ablation_conditionals = []

    for node in tree.body:

        if isinstance(
            node,
            ast.ClassDef,
        ):

            methods = []

            for child in node.body:

                if isinstance(
                    child,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                    ),
                ):

                    methods.append({

                        "name":
                            child.name,

                        "args":
                            function_signature(
                                child
                            ),
                    })

            classes.append({

                "name":
                    node.name,

                "methods":
                    methods,
            })

        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):

            functions.append({

                "name":
                    node.name,

                "args":
                    function_signature(
                        node
                    ),
            })

    for node in ast.walk(tree):

        if isinstance(
            node,
            ast.Constant,
        ):

            if (
                isinstance(
                    node.value,
                    str,
                )
                and
                node.value.startswith(
                    "--"
                )
            ):

                cli_strings.add(
                    node.value
                )

        if isinstance(
            node,
            ast.If,
        ):

            segment = ast.get_source_segment(
                src,
                node.test,
            )

            if segment is None:
                continue

            lower = segment.lower()

            if any(
                token in lower
                for token in [
                    "noadv",
                    "no_adv",
                    "fixedcritic",
                    "fixed_critic",
                    "noref",
                    "no_ref",
                    "frozengate",
                    "frozen_gate",
                    "nonorm",
                    "no_norm",
                    "ablation",
                ]
            ):

                ablation_conditionals.append(
                    segment
                )

    return {

        "classes":
            classes,

        "functions":
            functions,

        "cli_strings":
            sorted(
                cli_strings
            ),

        "ablation_conditionals":
            ablation_conditionals,
    }


def checkpoint_summary(path):

    ckpt = torch_load(path)

    require(
        isinstance(
            ckpt,
            dict,
        ),
        f"Checkpoint is not dict: {path}",
    )

    summary = {

        "path":
            str(path),

        "sha256":
            sha256_file(path),

        "top_level_keys":
            sorted(
                str(k)
                for k in ckpt.keys()
            ),
    }

    nested = {}

    for key, value in ckpt.items():

        if not isinstance(
            value,
            dict,
        ):
            continue

        nested[
            str(key)
        ] = {

            "n_keys":
                len(value),

            "first_keys":
                sorted(
                    str(k)
                    for k in value.keys()
                )[:40],
        }

    summary[
        "nested_dicts"
    ] = nested

    return summary


# ======================================================================
# START
# ======================================================================

print("=" * 155)
print(
    "E11_02 — ACTUAL PROJECT3 TRAINER "
    "INTERFACE / COMPATIBILITY AUDIT"
)
print("=" * 155)


# ======================================================================
# 1. LOCKS
# ======================================================================

require(
    LOCK.exists(),
    f"Missing E11 lock: {LOCK}",
)

require(
    sha256_file(LOCK)
    == EXPECTED_LOCK_SHA,
    "E11 lock SHA mismatch.",
)


require(
    ARTIFACT_MANIFEST.exists(),
    (
        "Missing E11_01 artifact "
        f"manifest: {ARTIFACT_MANIFEST}"
    ),
)

require(
    sha256_file(
        ARTIFACT_MANIFEST
    )
    == EXPECTED_ARTIFACT_SHA,
    (
        "E11_01 artifact manifest "
        "SHA mismatch."
    ),
)


print(
    "E11 LOCK SHA256              : PASS"
)

print(
    "E11_01 ARTIFACT SHA256       : PASS"
)

print(
    "PROJECT                     : PROJECT3"
)

print(
    "PROJECT2 USED               : FALSE"
)


# ======================================================================
# 2. SOURCE FILES
# ======================================================================

for path in [
    E3_TRAINER,
    E6_TRAINER,
    E9_TRAINER,
]:

    require(
        path.exists(),
        f"Missing source: {path}",
    )


source_info = {}

for name, path in [

    (
        "E3_CURRENT_DISTILBERT_ABLATION",
        E3_TRAINER,
    ),

    (
        "E6_CONTROLLED_ABLATION",
        E6_TRAINER,
    ),

    (
        "E9_ARCHITECTURE_FINAL",
        E9_TRAINER,
    ),
]:

    inventory = ast_inventory(
        path
    )

    blocks = context_blocks(
        path,
        [
            r"ablation",
            r"NOADV",
            r"no_adv",
            r"FIXEDCRITIC",
            r"fixed_critic",
            r"NOREF",
            r"no_ref",
            r"FROZENGATE",
            r"frozen_gate",
            r"NONORM",
            r"no_norm",
            r"gate_logits",
            r"critic_steps",
            r"lambda_adv",
            r"lambda_ref",
            r"lambda_zc_norm",
            r"content_ce",
            r"adv_ce",
            r"ref_loss",
            r"norm_loss",
            r"optimizer",
            r"AdamW",
            r"DataLoader",
            r"torch\.load",
            r"load_state_dict",
        ],
        radius=2,
    )

    source_info[name] = {

        "path":
            str(path),

        "sha256":
            sha256_file(path),

        "inventory":
            inventory,

        "relevant_source_blocks":
            blocks,
    }


# ======================================================================
# 3. VERIFY REQUIRED CURRENT ABLATIONS ACTUALLY EXIST
# ======================================================================

combined = (
    E3_TRAINER.read_text(
        errors="ignore"
    )
    +
    "\n"
    +
    E6_TRAINER.read_text(
        errors="ignore"
    )
)


required_semantics = {

    "NOADV": [
        "no_adv",
        "NOADV",
    ],

    "FIXEDCRITIC": [
        "fixed_critic",
        "FIXEDCRITIC",
    ],

    "NOREF": [
        "no_ref",
        "NOREF",
    ],

    "FROZENGATE": [
        "frozen_gate",
        "FROZENGATE",
    ],

    "NONORM": [
        "no_norm",
        "NONORM",
    ],
}


for variant, alternatives in (
    required_semantics.items()
):

    require(
        any(
            token in combined
            for token in alternatives
        ),
        (
            f"Current Project3 implementation "
            f"missing variant: {variant}"
        ),
    )


print(
    "CURRENT ABLATION SEMANTICS   : 5/5 PASS"
)


# ======================================================================
# 4. ARTIFACT STRUCTURE
# ======================================================================

manifest = json.loads(
    ARTIFACT_MANIFEST.read_text()
)

require(
    len(
        manifest[
            "chains"
        ]
    ) == 6,
    "Artifact chain count != 6",
)


# Use one representative chain only for structural inspection.
reference = None

for row in manifest[
    "chains"
]:

    if (
        row[
            "architecture"
        ]
        == "GPT2_DECODER_ONLY"
        and
        int(
            row[
                "seed"
            ]
        ) == 42
    ):

        reference = row
        break


require(
    reference is not None,
    "GPT2 S42 reference chain missing.",
)


gate_path = Path(
    reference[
        "gate"
    ][
        "canonical_path"
    ]
)

critic_path = Path(
    reference[
        "initial_critic"
    ][
        "canonical_path"
    ]
)

full_path = Path(
    reference[
        "full_reference"
    ][
        "canonical_path"
    ]
)


for path in [
    gate_path,
    critic_path,
    full_path,
]:

    require(
        path.exists(),
        f"Missing artifact: {path}",
    )


artifact_structure = {

    "gate":
        checkpoint_summary(
            gate_path
        ),

    "initial_critic":
        checkpoint_summary(
            critic_path
        ),

    "existing_full":
        checkpoint_summary(
            full_path
        ),
}


# ======================================================================
# 5. PRINT ACTUAL INTERFACE
# ======================================================================

for name in [

    "E3_CURRENT_DISTILBERT_ABLATION",
    "E6_CONTROLLED_ABLATION",
    "E9_ARCHITECTURE_FINAL",
]:

    info = source_info[
        name
    ]

    print()
    print("=" * 155)
    print(name)
    print("=" * 155)

    print(
        "PATH   :",
        info[
            "path"
        ],
    )

    print(
        "SHA256 :",
        info[
            "sha256"
        ],
    )

    print()
    print(
        "TOP-LEVEL CLASSES:"
    )

    for cls in (
        info[
            "inventory"
        ][
            "classes"
        ]
    ):

        print(
            f"  CLASS {cls['name']}"
        )

        for method in cls[
            "methods"
        ]:

            if method[
                "name"
            ] in {
                "__init__",
                "forward",
                "load",
                "train",
            }:

                print(
                    "    ",
                    method[
                        "name"
                    ],
                    "(",
                    ", ".join(
                        method[
                            "args"
                        ]
                    ),
                    ")",
                )

    print()
    print(
        "TOP-LEVEL FUNCTIONS:"
    )

    for fn in (
        info[
            "inventory"
        ][
            "functions"
        ]
    ):

        if any(
            token
            in fn[
                "name"
            ].lower()
            for token in [
                "main",
                "train",
                "load",
                "extract",
                "model",
                "critic",
                "gate",
                "loss",
                "dataset",
                "seed",
            ]
        ):

            print(
                f"  {fn['name']}("
                + ", ".join(
                    fn[
                        "args"
                    ]
                )
                + ")"
            )

    print()
    print(
        "CLI-LIKE STRING OPTIONS:"
    )

    options = (
        info[
            "inventory"
        ][
            "cli_strings"
        ]
    )

    if options:

        for option in options:
            print(
                " ",
                option
            )

    else:

        print(
            "  NONE"
        )

    print()
    print(
        "ABLATION CONDITIONALS:"
    )

    conditionals = (
        info[
            "inventory"
        ][
            "ablation_conditionals"
        ]
    )

    if conditionals:

        for x in conditionals:
            print(
                " ",
                x
            )

    else:

        print(
            "  NONE"
        )


# ======================================================================
# 6. CHECKPOINT STRUCTURE OUTPUT
# ======================================================================

print()
print("=" * 155)
print(
    "ACTUAL E9 CHECKPOINT STRUCTURES "
    "(GPT2 S42 REFERENCE CHAIN)"
)
print("=" * 155)


for role in [
    "gate",
    "initial_critic",
    "existing_full",
]:

    info = artifact_structure[
        role
    ]

    print()
    print(
        role.upper()
    )

    print(
        "PATH:",
        info[
            "path"
        ],
    )

    print(
        "TOP-LEVEL KEYS:"
    )

    for key in info[
        "top_level_keys"
    ]:

        print(
            " ",
            key
        )

    print(
        "NESTED DICTS:"
    )

    for key, value in (
        info[
            "nested_dicts"
        ].items()
    ):

        print(
            f"  {key}: "
            f"n={value['n_keys']}"
        )

        for child in value[
            "first_keys"
        ]:

            print(
                "    ",
                child
            )


# ======================================================================
# 7. SAVE AUDIT
# ======================================================================

audit = {

    "experiment":
        "E11",

    "stage":
        "E11_02_ACTUAL_TRAINER_INTERFACE_AUDIT",

    "version":
        "V001",

    "e11_lock_sha256":
        EXPECTED_LOCK_SHA,

    "e11_01_artifact_manifest_sha256":
        EXPECTED_ARTIFACT_SHA,

    "project3_only":
        True,

    "project2_used":
        False,

    "source_info":
        source_info,

    "representative_artifact_structure":
        artifact_structure,

    "training_executed":
        False,

    "model_modified":
        False,

    "artifact_modified":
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


print()
print("=" * 155)
print(
    "E11_02 FINAL AUDIT"
)
print("=" * 155)

print(
    "E11 LOCK                       : PASS"
)

print(
    "E11_01 ARTIFACT MANIFEST       : PASS"
)

print(
    "CURRENT ABLATIONS              : 5/5 PASS"
)

print(
    "E3 INTERFACE INSPECTED          : PASS"
)

print(
    "E6 INTERFACE INSPECTED          : PASS"
)

print(
    "E9 INTERFACE INSPECTED          : PASS"
)

print(
    "GATE CHECKPOINT STRUCTURE       : PASS"
)

print(
    "CRITIC CHECKPOINT STRUCTURE     : PASS"
)

print(
    "FULL CHECKPOINT STRUCTURE       : PASS"
)

print(
    "TRAINING EXECUTED               : FALSE"
)

print(
    "PROJECT                        : PROJECT3"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print(
    "LEGACY TEST USED               : FALSE"
)

print()
print(
    "AUDIT MANIFEST:"
)

print(
    OUT
)

print()
print(
    "AUDIT MANIFEST SHA256:"
)

print(
    audit_sha
)

print()
print("=" * 155)
print(
    "FINAL: E11 ACTUAL TRAINER "
    "INTERFACE AUDIT PASS"
)
print("=" * 155)
