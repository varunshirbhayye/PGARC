#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import ast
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
SUMMARY = CDPT / "07_SUMMARY"

STAGE1_SOURCE = (
    ROOT / "training" / "train_stage1_persona_subspace.py"
)

STAGE2_SOURCE = (
    ROOT / "training" / "train_stage2_gated_teacher.py"
)

FULL = {
    42: ROOT / "results/stage2_linear_adv/selected_linear_adv_seed42.pt",
    43: ROOT / "results/stage2_linear_adv/selected_linear_adv_seed43.pt",
    44: ROOT / "results/stage2_linear_adv/selected_linear_adv_seed44.pt",
}

EXPECTED_FULL_SHA = {
    42: "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    43: "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    44: "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
}

JSON_OUT = (
    OUT
    / "C1_04A2_ACTUAL_CHECKPOINT_CONTRACT_V001.json"
)

TXT_OUT = (
    OUT
    / "C1_04A2_ACTUAL_CHECKPOINT_CONTRACT_V001.txt"
)

SOURCE_OUT = (
    OUT
    / "C1_04A2_STAGE2_RELEVANT_SOURCE_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_04A2_CHECKPOINT_CONTRACT_DECISION_V001.txt"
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


def load(path):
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


def prefix_summary(state):
    c = Counter()

    for k in state:
        first = k.split(".", 1)[0]
        c[first] += 1

    return dict(sorted(c.items()))


def tensor_shapes(state):
    out = {}

    for k, v in state.items():
        if torch.is_tensor(v):
            out[k] = {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
            }
        else:
            out[k] = {
                "type": type(v).__name__,
            }

    return out


def find_persona_subspace(state):
    hits = {}

    for k, v in state.items():
        if "persona_subspace" in k:
            hits[k] = {
                "shape":
                    list(v.shape)
                    if torch.is_tensor(v)
                    else None,

                "dtype":
                    str(v.dtype)
                    if torch.is_tensor(v)
                    else type(v).__name__,
            }

    return hits


def args_to_dict(args):
    if args is None:
        return {}

    if isinstance(args, dict):
        return args

    if hasattr(args, "__dict__"):
        return vars(args)

    return {
        "_repr": repr(args),
        "_type": type(args).__name__,
    }


def relevant_source_blocks(path):
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    tree = ast.parse(text)

    keywords = (
        "Stage2GatedTeacher",
        "teacher_checkpoint",
        "gate_checkpoint",
        "critic_checkpoint",
        "model_state_dict",
        "state_dict",
        "linear_adv",
        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
        "extract_representations",
        "teacher",
        "content_extractor",
        "persona_gate",
        "gate_logits",
    )

    blocks = []

    for node in ast.walk(tree):

        if not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue

        start = node.lineno
        end = getattr(
            node,
            "end_lineno",
            start,
        )

        block = "\n".join(
            lines[start - 1:end]
        )

        hay = (
            getattr(node, "name", "")
            + "\n"
            + block
        ).lower()

        hits = [
            k
            for k in keywords
            if k.lower() in hay
        ]

        if hits:
            blocks.append(
                {
                    "type":
                        type(node).__name__,

                    "name":
                        node.name,

                    "start":
                        start,

                    "end":
                        end,

                    "hits":
                        hits,

                    "source":
                        block,
                }
            )

    blocks.sort(
        key=lambda x: (
            -len(x["hits"]),
            x["start"],
        )
    )

    return blocks


result = {
    "status": "PASS",

    "reason_for_V001_failure": (
        "To be determined from actual checkpoint "
        "and source-code contract."
    ),

    "seeds": {},

    "source": {},

    "safety": {
        "training_performed": False,
        "embeddings_generated": False,
        "dataset_modified": False,
        "DailyDialog_downloaded": False,
        "test_used_for_selection": False,
    },
}


# ============================================================
# Source hashes + relevant Stage2 implementation
# ============================================================

for name, path in [
    ("stage1", STAGE1_SOURCE),
    ("stage2", STAGE2_SOURCE),
]:

    result["source"][name] = {
        "path": str(path),
        "exists": path.exists(),
        "sha256":
            sha256(path)
            if path.exists()
            else None,
    }

    if not path.exists():
        result["status"] = "FAIL"


blocks = (
    relevant_source_blocks(STAGE2_SOURCE)
    if STAGE2_SOURCE.exists()
    else []
)

source_lines = []

source_lines.append(
    "C1.04A2 RELEVANT STAGE2 SOURCE"
)

source_lines.append("=" * 88)

for b in blocks[:12]:

    source_lines.append("")
    source_lines.append(
        f"[{b['type']}] {b['name']} "
        f"lines {b['start']}-{b['end']}"
    )

    source_lines.append(
        "HITS=" + ",".join(b["hits"])
    )

    source_lines.append("-" * 88)
    source_lines.append(b["source"])


SOURCE_OUT.write_text(
    "\n".join(source_lines) + "\n",
    encoding="utf-8",
)


# ============================================================
# Per-seed actual contract
# ============================================================

for seed in [42, 43, 44]:

    full_path = FULL[seed]

    row = {
        "seed": seed,
        "full_checkpoint": str(full_path),
    }

    if not full_path.exists():

        row["status"] = "FAIL"
        row["error"] = "FULL checkpoint missing"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    actual_sha = sha256(full_path)

    row["full_sha256"] = actual_sha

    row["full_expected_sha256"] = (
        EXPECTED_FULL_SHA[seed]
    )

    row["full_sha_match"] = (
        actual_sha
        == EXPECTED_FULL_SHA[seed]
    )

    if not row["full_sha_match"]:
        result["status"] = "FAIL"


    full = load(full_path)

    row["full_top_level_keys"] = sorted(
        str(k)
        for k in full.keys()
    )


    # --------------------------------------------------------
    # Actual metadata
    # --------------------------------------------------------

    row["checkpoint_seed"] = full.get(
        "seed"
    )

    row["checkpoint_epoch"] = full.get(
        "epoch"
    )

    args = args_to_dict(
        full.get("args")
    )

    row["args_type"] = type(
        full.get("args")
    ).__name__

    row["args_keys"] = sorted(
        str(k)
        for k in args.keys()
    )

    relevant_args = {}

    for k in [
        "teacher_checkpoint",
        "gate_checkpoint",
        "critic_checkpoint",
        "epochs",
        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
        "gate_lr",
        "content_lr",
        "critic_lr",
        "critic_steps",
        "weight_decay",
        "grad_clip",
        "seed",
        "model_name",
        "persona_dim",
        "rep_dim",
        "content_dim",
        "num_persona_classes",
        "num_content_classes",
    ]:

        if k in args:
            relevant_args[k] = args[k]

    row["relevant_args"] = relevant_args


    # --------------------------------------------------------
    # Stage2 state itself
    # --------------------------------------------------------

    state = full.get(
        "model_state_dict"
    )

    if not isinstance(
        state,
        dict,
    ):

        row["status"] = "FAIL"
        row["error"] = "model_state_dict missing"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    row["stage2_state_key_count"] = len(
        state
    )

    row["stage2_prefix_summary"] = (
        prefix_summary(state)
    )

    row["stage2_state_keys"] = sorted(
        state.keys()
    )

    row["stage2_persona_subspace_hits"] = (
        find_persona_subspace(state)
    )

    row["stage2_has_teacher_prefix"] = any(
        k.startswith("teacher.")
        for k in state
    )


    # --------------------------------------------------------
    # External Stage1 teacher
    # --------------------------------------------------------

    teacher_value = args.get(
        "teacher_checkpoint"
    )

    row["teacher_checkpoint"] = (
        str(teacher_value)
        if teacher_value is not None
        else None
    )

    if teacher_value is None:

        row["status"] = "FAIL"
        row["error"] = "teacher_checkpoint not recorded"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    teacher_path = Path(
        str(teacher_value)
    )

    row["teacher_exists"] = (
        teacher_path.exists()
    )

    if not teacher_path.exists():

        row["status"] = "FAIL"
        row["error"] = "teacher checkpoint missing"

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    row["teacher_sha256"] = sha256(
        teacher_path
    )

    teacher = load(
        teacher_path
    )

    row["teacher_top_level_keys"] = sorted(
        str(k)
        for k in teacher.keys()
    )

    tstate = teacher.get(
        "model_state_dict"
    )

    if not isinstance(
        tstate,
        dict,
    ):

        row["status"] = "FAIL"
        row["error"] = (
            "teacher model_state_dict missing"
        )

        result["status"] = "FAIL"
        result["seeds"][str(seed)] = row

        continue


    row["teacher_state_key_count"] = len(
        tstate
    )

    row["teacher_prefix_summary"] = (
        prefix_summary(tstate)
    )

    row["teacher_state_keys"] = sorted(
        tstate.keys()
    )

    row["teacher_persona_subspace_hits"] = (
        find_persona_subspace(tstate)
    )


    # Exact expected Wp contract.
    wp_weight = None
    wp_bias = None

    for key in tstate:

        if (
            key.endswith(
                "persona_subspace.weight"
            )
        ):
            wp_weight = key

        if (
            key.endswith(
                "persona_subspace.bias"
            )
        ):
            wp_bias = key


    row["wp_weight_key"] = wp_weight
    row["wp_bias_key"] = wp_bias

    if wp_weight is None:

        row["wp_weight_shape"] = None

        result["status"] = "FAIL"

    else:

        row["wp_weight_shape"] = list(
            tstate[
                wp_weight
            ].shape
        )

        row["wp_weight_dtype"] = str(
            tstate[
                wp_weight
            ].dtype
        )

        if tuple(
            tstate[
                wp_weight
            ].shape
        ) != (128, 768):

            result["status"] = "FAIL"


    if wp_bias is not None:

        row["wp_bias_shape"] = list(
            tstate[
                wp_bias
            ].shape
        )

    else:
        row["wp_bias_shape"] = None


    # --------------------------------------------------------
    # Gate/critic referenced artifacts
    # --------------------------------------------------------

    for name in [
        "gate_checkpoint",
        "critic_checkpoint",
    ]:

        value = args.get(name)

        row[name] = (
            str(value)
            if value is not None
            else None
        )

        if value is None:
            row[name + "_exists"] = False
            continue

        p = Path(str(value))

        row[name + "_exists"] = p.exists()

        if p.exists():

            row[name + "_sha256"] = (
                sha256(p)
            )

            obj = load(p)

            row[
                name + "_top_level_keys"
            ] = sorted(
                str(k)
                for k in obj.keys()
            ) if isinstance(
                obj,
                dict,
            ) else [
                f"NON_DICT:{type(obj).__name__}"
            ]


    # --------------------------------------------------------
    # Determine storage contract only from observed structure.
    # --------------------------------------------------------

    external_teacher_contract = (
        not row[
            "stage2_has_teacher_prefix"
        ]
        and
        row["teacher_exists"]
        and
        wp_weight is not None
    )

    row[
        "external_teacher_storage_contract"
    ] = external_teacher_contract


    row["status"] = (
        "PASS"
        if (
            row["full_sha_match"]
            and
            row["checkpoint_seed"] == seed
            and
            row["checkpoint_epoch"] == 3
            and
            external_teacher_contract
        )
        else "FAIL"
    )

    if row["status"] != "PASS":
        result["status"] = "FAIL"

    result["seeds"][str(seed)] = row


# ============================================================
# Cross-seed consistency
# ============================================================

if result["status"] == "PASS":

    prefixes = [
        result[
            "seeds"
        ][str(s)][
            "stage2_prefix_summary"
        ]
        for s in [42, 43, 44]
    ]

    teacher_prefixes = [
        result[
            "seeds"
        ][str(s)][
            "teacher_prefix_summary"
        ]
        for s in [42, 43, 44]
    ]

    result[
        "cross_seed_stage2_schema_equal"
    ] = (
        prefixes[0]
        == prefixes[1]
        == prefixes[2]
    )

    result[
        "cross_seed_teacher_schema_equal"
    ] = (
        teacher_prefixes[0]
        == teacher_prefixes[1]
        == teacher_prefixes[2]
    )

    if not (
        result[
            "cross_seed_stage2_schema_equal"
        ]
        and
        result[
            "cross_seed_teacher_schema_equal"
        ]
    ):
        result["status"] = "FAIL"


# ============================================================
# Save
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


lines = []

lines.append(
    "C1.04A2 ACTUAL CHECKPOINT CONTRACT AUDIT"
)

lines.append("=" * 88)

lines.append(
    f"STATUS={result['status']}"
)

lines.append("")

for seed in [42, 43, 44]:

    x = result[
        "seeds"
    ][str(seed)]

    lines.append(
        f"[SEED {seed}]"
    )

    lines.append("-" * 88)

    for k in [
        "full_checkpoint",
        "full_sha256",
        "full_sha_match",
        "checkpoint_seed",
        "checkpoint_epoch",
        "full_top_level_keys",
        "args_type",
        "args_keys",
        "relevant_args",
        "stage2_state_key_count",
        "stage2_prefix_summary",
        "stage2_has_teacher_prefix",
        "stage2_persona_subspace_hits",
        "teacher_checkpoint",
        "teacher_exists",
        "teacher_sha256",
        "teacher_top_level_keys",
        "teacher_state_key_count",
        "teacher_prefix_summary",
        "teacher_persona_subspace_hits",
        "wp_weight_key",
        "wp_weight_shape",
        "wp_bias_key",
        "wp_bias_shape",
        "gate_checkpoint",
        "gate_checkpoint_exists",
        "gate_checkpoint_sha256",
        "critic_checkpoint",
        "critic_checkpoint_exists",
        "critic_checkpoint_sha256",
        "external_teacher_storage_contract",
        "status",
    ]:

        lines.append(
            f"{k}={x.get(k)}"
        )

    lines.append("")


lines.append(
    "CROSS-SEED"
)

lines.append("-" * 88)

lines.append(
    "cross_seed_stage2_schema_equal="
    + str(
        result.get(
            "cross_seed_stage2_schema_equal"
        )
    )
)

lines.append(
    "cross_seed_teacher_schema_equal="
    + str(
        result.get(
            "cross_seed_teacher_schema_equal"
        )
    )
)

lines.append("")

lines.append(
    "SAFETY"
)

lines.append("-" * 88)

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
    "C1.04A2 CHECKPOINT CONTRACT DECISION"
)

decision.append("=" * 88)


if result["status"] == "PASS":

    final = "PASS"

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "The canonical FULL Stage2 checkpoints use an "
        "external frozen Stage1 teacher contract."
    )

    decision.append(
        "The absence of teacher.* parameters inside the "
        "Stage2 checkpoint is therefore expected."
    )

    decision.append(
        "The persona subspace W_p is stored in the matching "
        "external Stage1 teacher checkpoint."
    )

    decision.append(
        "C1.04A V001 failed because it incorrectly assumed "
        "an embedded-teacher checkpoint format and newer "
        "E3 ablation metadata."
    )

    decision.append(
        "Do not generate embeddings yet; create corrected "
        "C1.04A V002 lock next."
    )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "Actual storage contract is still unresolved."
    )

    decision.append(
        "Do not generate embeddings."
    )


decision.append("")
decision.append("training_performed=False")
decision.append("embeddings_generated=False")
decision.append("DailyDialog_downloaded=False")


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
