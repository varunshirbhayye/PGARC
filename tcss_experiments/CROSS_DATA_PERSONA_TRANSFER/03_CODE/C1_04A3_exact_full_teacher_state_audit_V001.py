#!/usr/bin/env python3

from pathlib import Path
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


EXPECTED_STAGE1_SOURCE_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_STAGE2_SOURCE_SHA = (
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


JSON_OUT = (
    OUT
    / "C1_04A3_EXACT_FULL_TEACHER_STATE_AUDIT_V001.json"
)

TXT_OUT = (
    OUT
    / "C1_04A3_EXACT_FULL_TEACHER_STATE_AUDIT_V001.txt"
)

SOURCE_OUT = (
    OUT
    / "C1_04A3_MODEL_CONTRACT_SOURCE_V001.txt"
)

DECISION = (
    SUMMARY
    / "C1_04A3_EXACT_STATE_DECISION_V001.txt"
)


def sha256(path: Path):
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


def state_digest(state):
    """
    Deterministic digest over:
      key
      dtype
      shape
      raw tensor bytes

    Used only for tensor state dictionaries.
    """

    h = hashlib.sha256()

    for key in sorted(state):

        value = state[key]

        if not torch.is_tensor(value):
            raise TypeError(
                f"Non-tensor value in state_dict: {key}"
            )

        tensor = (
            value
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(
            key.encode("utf-8")
        )

        h.update(
            str(tensor.dtype).encode("utf-8")
        )

        h.update(
            str(tuple(tensor.shape)).encode("utf-8")
        )

        # Reinterpret tensor memory as bytes.
        raw = (
            tensor
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

        h.update(raw)

    return h.hexdigest()


def extract_source_blocks(path: Path, names):
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    tree = ast.parse(text)

    blocks = []

    for node in ast.walk(tree):

        if not isinstance(
            node,
            (
                ast.ClassDef,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            continue

        name = getattr(
            node,
            "name",
            "",
        )

        if name not in names:
            continue

        start = node.lineno

        end = getattr(
            node,
            "end_lineno",
            start,
        )

        body = "\n".join(
            f"{i:5d}: {lines[i - 1]}"
            for i in range(
                start,
                end + 1,
            )
        )

        blocks.append(
            {
                "name": name,
                "type":
                    type(node).__name__,
                "start": start,
                "end": end,
                "body": body,
            }
        )

    return blocks


result = {
    "status": "PASS",

    "source_code": {},

    "seeds": {},

    "cross_seed": {},

    "safety": {
        "training_performed": False,
        "embeddings_generated": False,
        "dataset_modified": False,
        "DailyDialog_downloaded": False,
        "test_used_for_selection": False,
    },
}


# ============================================================
# 1. Verify source code before reasoning about state semantics.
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

    result["source_code"][name] = {
        "path": str(path),
        "exists": exists,
        "sha256": actual,
        "expected_sha256": expected,
        "hash_match": match,
    }

    if not match:
        result["status"] = "FAIL"


# ============================================================
# 2. Save exact relevant model implementation.
# ============================================================

source_report = []

source_report.append(
    "C1.04A3 EXACT MODEL CONTRACT SOURCE"
)

source_report.append("=" * 88)


stage1_blocks = extract_source_blocks(
    STAGE1_SOURCE,
    {
        "PersonaSubspaceModel",
    },
)

stage2_blocks = extract_source_blocks(
    STAGE2_SOURCE,
    {
        "Stage2GatedTeacher",
        "extract_representations",
        "load_teacher",
        "load_gate_teacher",
        "load_critic",
        "main",
    },
)


for label, blocks in [
    ("STAGE1", stage1_blocks),
    ("STAGE2", stage2_blocks),
]:

    source_report.append("")
    source_report.append(label)
    source_report.append("=" * 88)

    for b in blocks:

        source_report.append("")

        source_report.append(
            f"[{b['type']}] "
            f"{b['name']} "
            f"lines {b['start']}-{b['end']}"
        )

        source_report.append("-" * 88)

        source_report.append(
            b["body"]
        )


SOURCE_OUT.write_text(
    "\n".join(source_report)
    + "\n",
    encoding="utf-8",
)


# ============================================================
# 3. Exact FULL ↔ Stage1 comparison for each seed.
# ============================================================

for seed in [42, 43, 44]:

    full_info = FULL[seed]
    teacher_info = TEACHER[seed]

    row = {
        "seed": seed,

        "full_checkpoint":
            str(full_info["path"]),

        "teacher_checkpoint":
            str(teacher_info["path"]),
    }


    # --------------------------------------------------------
    # Presence + SHA
    # --------------------------------------------------------

    for label, info in [
        ("full", full_info),
        ("teacher", teacher_info),
    ]:

        path = info["path"]

        exists = path.exists()

        row[
            f"{label}_exists"
        ] = exists

        if not exists:

            row[
                f"{label}_sha256"
            ] = None

            row[
                f"{label}_sha_match"
            ] = False

            result["status"] = "FAIL"

            continue

        actual = sha256(path)

        row[
            f"{label}_sha256"
        ] = actual

        row[
            f"{label}_expected_sha256"
        ] = info["sha"]

        row[
            f"{label}_sha_match"
        ] = (
            actual
            == info["sha"]
        )

        if actual != info["sha"]:
            result["status"] = "FAIL"


    if not (
        row["full_exists"]
        and
        row["teacher_exists"]
        and
        row["full_sha_match"]
        and
        row["teacher_sha_match"]
    ):

        row["status"] = "FAIL"

        result[
            "seeds"
        ][str(seed)] = row

        continue


    # --------------------------------------------------------
    # Load checkpoint objects.
    # --------------------------------------------------------

    full_ckpt = load_checkpoint(
        full_info["path"]
    )

    teacher_ckpt = load_checkpoint(
        teacher_info["path"]
    )


    row["full_seed"] = full_ckpt.get(
        "seed"
    )

    row["full_epoch"] = full_ckpt.get(
        "epoch"
    )

    row["teacher_seed"] = teacher_ckpt.get(
        "seed"
    )

    row["teacher_epoch"] = teacher_ckpt.get(
        "epoch"
    )


    full_state = full_ckpt.get(
        "model_state_dict"
    )

    teacher_state = teacher_ckpt.get(
        "model_state_dict"
    )


    if not isinstance(
        full_state,
        dict,
    ):

        row["status"] = "FAIL"
        row["error"] = (
            "FULL model_state_dict missing"
        )

        result["status"] = "FAIL"

        result[
            "seeds"
        ][str(seed)] = row

        continue


    if not isinstance(
        teacher_state,
        dict,
    ):

        row["status"] = "FAIL"
        row["error"] = (
            "Teacher model_state_dict missing"
        )

        result["status"] = "FAIL"

        result[
            "seeds"
        ][str(seed)] = row

        continue


    full_keys = set(
        full_state.keys()
    )

    teacher_keys = set(
        teacher_state.keys()
    )


    row["full_state_key_count"] = len(
        full_keys
    )

    row["teacher_state_key_count"] = len(
        teacher_keys
    )


    # --------------------------------------------------------
    # Structural relation.
    # --------------------------------------------------------

    missing_teacher_keys = sorted(
        teacher_keys
        - full_keys
    )

    extra_full_keys = sorted(
        full_keys
        - teacher_keys
    )


    row[
        "teacher_keys_subset_of_full"
    ] = (
        len(
            missing_teacher_keys
        )
        == 0
    )

    row[
        "missing_teacher_keys_in_full"
    ] = missing_teacher_keys

    row[
        "extra_full_keys"
    ] = extra_full_keys

    row[
        "extra_full_key_count"
    ] = len(
        extra_full_keys
    )


    extra_prefixes = sorted(
        set(
            k.split(".", 1)[0]
            for k in extra_full_keys
        )
    )

    row[
        "extra_full_prefixes"
    ] = extra_prefixes


    expected_extra_prefixes = sorted([
        "content_classifier",
        "content_extractor",
        "gate_logits",
    ])


    row[
        "extra_prefixes_match_expected_stage2"
    ] = (
        extra_prefixes
        == expected_extra_prefixes
    )


    # Based on observed 112 FULL and 105 teacher keys.
    row[
        "expected_extra_key_count_match"
    ] = (
        len(
            extra_full_keys
        )
        == 7
    )


    # --------------------------------------------------------
    # Exact tensor equality.
    # --------------------------------------------------------

    mismatch_keys = []

    shape_mismatch_keys = []

    dtype_mismatch_keys = []


    if row[
        "teacher_keys_subset_of_full"
    ]:

        for key in sorted(
            teacher_keys
        ):

            a = full_state[key]
            b = teacher_state[key]

            if not (
                torch.is_tensor(a)
                and
                torch.is_tensor(b)
            ):

                mismatch_keys.append(
                    key
                )

                continue


            if a.shape != b.shape:

                shape_mismatch_keys.append(
                    key
                )

                mismatch_keys.append(
                    key
                )

                continue


            if a.dtype != b.dtype:

                dtype_mismatch_keys.append(
                    key
                )

                mismatch_keys.append(
                    key
                )

                continue


            if not torch.equal(
                a.detach().cpu(),
                b.detach().cpu(),
            ):

                mismatch_keys.append(
                    key
                )


    row[
        "teacher_tensor_mismatch_count"
    ] = len(
        mismatch_keys
    )

    row[
        "teacher_tensor_mismatch_keys"
    ] = mismatch_keys

    row[
        "shape_mismatch_count"
    ] = len(
        shape_mismatch_keys
    )

    row[
        "dtype_mismatch_count"
    ] = len(
        dtype_mismatch_keys
    )


    row[
        "full_teacher_common_state_exactly_equal"
    ] = (
        row[
            "teacher_keys_subset_of_full"
        ]
        and
        len(
            mismatch_keys
        ) == 0
    )


    # --------------------------------------------------------
    # Category-specific equality.
    # --------------------------------------------------------

    for prefix in [
        "encoder",
        "persona_subspace",
        "persona_classifier",
    ]:

        keys = sorted(
            k
            for k in teacher_keys
            if (
                k == prefix
                or k.startswith(
                    prefix + "."
                )
            )
        )

        mismatches = [
            k
            for k in keys
            if k in mismatch_keys
        ]

        row[
            f"{prefix}_key_count"
        ] = len(
            keys
        )

        row[
            f"{prefix}_mismatch_count"
        ] = len(
            mismatches
        )

        row[
            f"{prefix}_exact_equal"
        ] = (
            len(keys) > 0
            and
            len(mismatches) == 0
        )


    # --------------------------------------------------------
    # Persona subspace contract.
    # --------------------------------------------------------

    wp_key = (
        "persona_subspace.weight"
    )


    row[
        "wp_present_in_full"
    ] = (
        wp_key
        in full_state
    )

    row[
        "wp_present_in_teacher"
    ] = (
        wp_key
        in teacher_state
    )


    if (
        wp_key in full_state
        and
        wp_key in teacher_state
    ):

        row[
            "wp_full_shape"
        ] = list(
            full_state[
                wp_key
            ].shape
        )

        row[
            "wp_teacher_shape"
        ] = list(
            teacher_state[
                wp_key
            ].shape
        )

        row[
            "wp_exact_equal"
        ] = torch.equal(
            full_state[
                wp_key
            ].detach().cpu(),

            teacher_state[
                wp_key
            ].detach().cpu(),
        )

    else:

        row[
            "wp_full_shape"
        ] = None

        row[
            "wp_teacher_shape"
        ] = None

        row[
            "wp_exact_equal"
        ] = False


    # --------------------------------------------------------
    # Deterministic tensor-state digests.
    # --------------------------------------------------------

    if row[
        "teacher_keys_subset_of_full"
    ]:

        full_teacher_subset = {
            key: full_state[key]
            for key in teacher_keys
        }

        row[
            "full_teacher_subset_digest"
        ] = state_digest(
            full_teacher_subset
        )

        row[
            "teacher_state_digest"
        ] = state_digest(
            teacher_state
        )

        row[
            "teacher_state_digest_match"
        ] = (
            row[
                "full_teacher_subset_digest"
            ]
            ==
            row[
                "teacher_state_digest"
            ]
        )

    else:

        row[
            "full_teacher_subset_digest"
        ] = None

        row[
            "teacher_state_digest"
        ] = None

        row[
            "teacher_state_digest_match"
        ] = False


    # --------------------------------------------------------
    # FULL semantics from its own recorded args.
    # --------------------------------------------------------

    args = full_ckpt.get(
        "args",
        {}
    )

    if not isinstance(
        args,
        dict,
    ):
        args = {}


    row["lambda_adv"] = args.get(
        "lambda_adv"
    )

    row["lambda_ref"] = args.get(
        "lambda_ref"
    )

    row["lambda_zc_norm"] = args.get(
        "lambda_zc_norm"
    )

    row["critic_steps"] = args.get(
        "critic_steps"
    )

    row["args_seed"] = args.get(
        "seed"
    )


    row[
        "recorded_full_training_contract_match"
    ] = (
        row["full_seed"] == seed
        and
        row["full_epoch"] == 3
        and
        row["args_seed"] == seed
        and
        row["lambda_adv"] == 0.4
        and
        row["lambda_ref"] == 0.2
        and
        row["lambda_zc_norm"] == 0.1
        and
        row["critic_steps"] == 5
    )


    # --------------------------------------------------------
    # Final per-seed PASS criteria.
    # --------------------------------------------------------

    required = [
        row["full_sha_match"],
        row["teacher_sha_match"],

        row["teacher_keys_subset_of_full"],

        row[
            "extra_prefixes_match_expected_stage2"
        ],

        row[
            "expected_extra_key_count_match"
        ],

        row[
            "full_teacher_common_state_exactly_equal"
        ],

        row[
            "encoder_exact_equal"
        ],

        row[
            "persona_subspace_exact_equal"
        ],

        row[
            "persona_classifier_exact_equal"
        ],

        row["wp_present_in_full"],

        row["wp_present_in_teacher"],

        row[
            "wp_full_shape"
        ] == [128, 768],

        row[
            "wp_teacher_shape"
        ] == [128, 768],

        row["wp_exact_equal"],

        row[
            "teacher_state_digest_match"
        ],

        row[
            "recorded_full_training_contract_match"
        ],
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
# 4. Cross-seed schema checks.
# ============================================================

if all(
    str(seed) in result["seeds"]
    for seed in [42, 43, 44]
):

    extra_lists = [
        result[
            "seeds"
        ][str(seed)].get(
            "extra_full_keys"
        )
        for seed in [42, 43, 44]
    ]

    result[
        "cross_seed"
    ][
        "extra_stage2_key_schema_equal"
    ] = (
        extra_lists[0]
        == extra_lists[1]
        == extra_lists[2]
    )


    teacher_key_counts = [
        result[
            "seeds"
        ][str(seed)].get(
            "teacher_state_key_count"
        )
        for seed in [42, 43, 44]
    ]

    result[
        "cross_seed"
    ][
        "teacher_state_key_count_equal"
    ] = (
        teacher_key_counts[0]
        == teacher_key_counts[1]
        == teacher_key_counts[2]
        == 105
    )


    full_key_counts = [
        result[
            "seeds"
        ][str(seed)].get(
            "full_state_key_count"
        )
        for seed in [42, 43, 44]
    ]

    result[
        "cross_seed"
    ][
        "full_state_key_count_equal"
    ] = (
        full_key_counts[0]
        == full_key_counts[1]
        == full_key_counts[2]
        == 112
    )


    if not all(
        result[
            "cross_seed"
        ].values()
    ):
        result["status"] = "FAIL"


# ============================================================
# 5. Save JSON.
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
# 6. Human-readable report.
# ============================================================

lines = []

lines.append(
    "C1.04A3 EXACT FULL ↔ STAGE1 STATE AUDIT"
)

lines.append("=" * 88)

lines.append(
    f"STATUS={result['status']}"
)

lines.append("")


lines.append(
    "SOURCE CODE"
)

lines.append("-" * 88)

for name, x in result[
    "source_code"
].items():

    lines.append(
        f"{name}_sha256="
        f"{x['sha256']}"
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
    lines.append("-" * 88)

    keep = [
        "full_checkpoint",
        "full_sha256",
        "full_sha_match",

        "teacher_checkpoint",
        "teacher_sha256",
        "teacher_sha_match",

        "full_seed",
        "full_epoch",
        "teacher_seed",
        "teacher_epoch",

        "full_state_key_count",
        "teacher_state_key_count",

        "teacher_keys_subset_of_full",
        "missing_teacher_keys_in_full",

        "extra_full_key_count",
        "extra_full_prefixes",
        "extra_full_keys",

        "extra_prefixes_match_expected_stage2",
        "expected_extra_key_count_match",

        "teacher_tensor_mismatch_count",
        "shape_mismatch_count",
        "dtype_mismatch_count",

        "full_teacher_common_state_exactly_equal",

        "encoder_key_count",
        "encoder_mismatch_count",
        "encoder_exact_equal",

        "persona_subspace_key_count",
        "persona_subspace_mismatch_count",
        "persona_subspace_exact_equal",

        "persona_classifier_key_count",
        "persona_classifier_mismatch_count",
        "persona_classifier_exact_equal",

        "wp_present_in_full",
        "wp_present_in_teacher",
        "wp_full_shape",
        "wp_teacher_shape",
        "wp_exact_equal",

        "full_teacher_subset_digest",
        "teacher_state_digest",
        "teacher_state_digest_match",

        "lambda_adv",
        "lambda_ref",
        "lambda_zc_norm",
        "critic_steps",
        "args_seed",

        "recorded_full_training_contract_match",

        "status",
    ]

    for k in keep:
        lines.append(
            f"{k}={x.get(k)}"
        )


lines.append("")
lines.append(
    "CROSS-SEED"
)

lines.append("-" * 88)

for k, v in result[
    "cross_seed"
].items():

    lines.append(
        f"{k}={v}"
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
# 7. Decision.
# ============================================================

decision = []

decision.append(
    "C1.04A3 EXACT STATE DECISION"
)

decision.append("=" * 88)


if result["status"] == "PASS":

    final = "PASS"

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "For all seeds 42/43/44, every Stage1 teacher "
        "parameter is present inside the canonical FULL "
        "Stage2 model_state_dict under the same key."
    )

    decision.append(
        "All 105 teacher tensors are bit-identical between "
        "the FULL checkpoint and its recorded Stage1 teacher."
    )

    decision.append(
        "The seven additional FULL parameters belong only "
        "to the Stage2 gate/content modules."
    )

    decision.append(
        "persona_subspace.weight is [128,768] and is exactly "
        "identical in FULL and Stage1 teacher checkpoints."
    )

    decision.append(
        "Therefore the canonical FULL selected checkpoint "
        "contains the frozen teacher state required for "
        "both persona and content representation extraction."
    )

    decision.append(
        "Next step: strict model reconstruction/load smoke "
        "test before writing the final V002 checkpoint lock."
    )

else:

    final = "FAIL"

    decision.append(
        "FINAL=FAIL"
    )

    decision.append(
        "FULL ↔ Stage1 parameter identity has not been "
        "verified. Do not generate representations."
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
