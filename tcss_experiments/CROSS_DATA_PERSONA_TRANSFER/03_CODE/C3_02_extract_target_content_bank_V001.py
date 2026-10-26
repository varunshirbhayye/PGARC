#!/usr/bin/env python3

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from collections import Counter
import gc
import hashlib
import importlib
import inspect
import json
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer


# ============================================================
# Deterministic extraction configuration
# ============================================================

DEVICE = torch.device("cpu")
BATCH_SIZE = 64
TORCH_NUM_THREADS = 4

torch.set_num_threads(
    TORCH_NUM_THREADS
)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

torch.use_deterministic_algorithms(True)


# ============================================================
# Paths
# ============================================================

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
AUDIT = CDPT / "02_DATA_AUDIT"
PROTOCOL = CDPT / "00_PROTOCOL"
CACHE = CDPT / "05_CACHE"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Canonical implementation
# ============================================================

STAGE1_SOURCE = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

STAGE2_SOURCE = (
    TRAINING
    / "train_stage2_gated_teacher.py"
)

EXPECTED_STAGE1_SOURCE_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)

EXPECTED_STAGE2_SOURCE_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


# ============================================================
# Canonical checkpoint authority
# ============================================================

CHECKPOINT_LOCK = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.json"
)

EXPECTED_CHECKPOINT_LOCK_SHA = (
    "e05bdb8dd05946f4772afdde2156323cc1dd984e2eda836239f29c6d390744d8"
)


# ============================================================
# Frozen C3.01B authority
# ============================================================

CONTENT_REGISTRY = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_REGISTRY_V001.jsonl"
)

EXPECTED_CONTENT_REGISTRY_SHA = (
    "81bd5e371aa5bd64649ff5518ad23c885ff1fc58d9cac6eea841953c7108a95d"
)

CONTENT_INDEX = (
    AUDIT
    / "C3_01B_TARGET_CONTENT_INPUT_INDEX_V001.tsv"
)

EXPECTED_CONTENT_INDEX_SHA = (
    "78d53a3e2e5f36d29a070e4fa67a15d518bb5ec06023a783a4d88e0e88ffe4a6"
)

CONTENT_LOCK = (
    PROTOCOL
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_LOCK_V001.json"
)

EXPECTED_CONTENT_LOCK_SHA = (
    "96c7b3f32806c931da68cb5ee92d306ecf9c5a699602cfc60c06218434a2f9d2"
)

CONTENT_DECISION = (
    SUMMARY
    / "C3_01B_TARGET_CONTENT_SERIALIZATION_DECISION_V001.txt"
)

EXPECTED_CONTENT_DECISION_SHA = (
    "2d831c2d075a6ceaa171847f48b113df888101f77c162cbcc57ebe7ed10dffb0"
)


# ============================================================
# Frozen topology
# ============================================================

SEEDS = [42, 43, 44]

EXPECTED_COUNTS = {
    "TARGET_TRAIN": 76053,
    "TARGET_DEV": 5577,
    "TARGET_TEST": 4862,
}

TOTAL = 86492

REP_DIM = 128
NUM_CONTENT_CLASSES = 50
FULL_STATE_KEYS = 112

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128


# ============================================================
# Output
# ============================================================

BANK_FINAL = (
    CACHE
    / "C3_TARGET_CONTENT_BANK_V001"
)

BANK_STAGING = (
    CACHE
    / "C3_TARGET_CONTENT_BANK_V001.staging"
)

AUDIT_JSON = (
    AUDIT
    / "C3_02_TARGET_CONTENT_BANK_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C3_02_TARGET_CONTENT_BANK_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C3_02_TARGET_CONTENT_BANK_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C3_02_TARGET_CONTENT_BANK_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_02_TARGET_CONTENT_BANK_DECISION_V001.txt"
)

FINAL_METADATA = [
    AUDIT_JSON,
    AUDIT_TXT,
    LOCK_JSON,
    LOCK_TXT,
    DECISION,
]


# ============================================================
# Utility
# ============================================================

def sha256_path(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def verify_file(
    path,
    expected_sha,
    label,
):

    if not path.exists():
        raise RuntimeError(
            f"Missing {label}: {path}"
        )

    actual = sha256_path(path)

    if actual != expected_sha:
        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected_sha}\n"
            f"actual={actual}"
        )

    return actual


def atomic_write_text(
    path,
    text,
):

    temp = Path(
        str(path) + ".tmp"
    )

    if temp.exists():
        raise RuntimeError(
            f"Unexpected temporary file: {temp}"
        )

    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())

    temp.replace(path)


def atomic_write_json(
    path,
    obj,
):

    atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
    )


def atomic_save_npy(
    path,
    array,
):

    temp = Path(
        str(path) + ".tmp"
    )

    if temp.exists():
        raise RuntimeError(
            f"Unexpected temporary file: {temp}"
        )

    with temp.open("wb") as f:
        np.save(
            f,
            array,
            allow_pickle=False,
        )
        f.flush()
        os.fsync(f.fileno())

    temp.replace(path)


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


def args_to_dict(value):

    if value is None:
        return {}

    if isinstance(value, dict):
        return dict(value)

    if hasattr(value, "__dict__"):
        return dict(vars(value))

    raise RuntimeError(
        f"Unsupported checkpoint args "
        f"type={type(value).__name__}"
    )


def tensor_exact(a, b):

    return (
        torch.is_tensor(a)
        and
        torch.is_tensor(b)
        and
        a.shape == b.shape
        and
        a.dtype == b.dtype
        and
        torch.equal(
            a.detach().cpu(),
            b.detach().cpu(),
        )
    )


def strict_load(
    model,
    state,
):

    result = model.load_state_dict(
        state,
        strict=True,
    )

    if (
        result.missing_keys
        or
        result.unexpected_keys
    ):
        raise RuntimeError(
            "strict=True load unexpectedly "
            "reported incompatible keys"
        )

    return True


def resolve_constructor(
    cls,
    sources,
    explicit=None,
):

    if explicit is None:
        explicit = {}

    signature = inspect.signature(
        cls.__init__
    )

    kwargs = {}
    provenance = {}

    for name, parameter in (
        signature.parameters.items()
    ):

        if name == "self":
            continue

        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        if name in explicit:
            kwargs[name] = explicit[name]
            provenance[name] = (
                "explicit"
            )
            continue

        observed = []

        for source_name, source in sources:
            if name in source:
                observed.append(
                    (
                        source_name,
                        source[name],
                    )
                )

        if observed:
            first_source, first_value = (
                observed[0]
            )

            for other_source, other_value in (
                observed[1:]
            ):
                if other_value != first_value:
                    raise RuntimeError(
                        "Conflicting constructor "
                        f"argument {name}: "
                        f"{first_source}="
                        f"{first_value!r}; "
                        f"{other_source}="
                        f"{other_value!r}"
                    )

            kwargs[name] = first_value
            provenance[name] = (
                "checkpoint:"
                +
                ",".join(
                    item[0]
                    for item in observed
                )
            )

            continue

        if (
            parameter.default
            is not
            inspect.Parameter.empty
        ):
            kwargs[name] = (
                parameter.default
            )
            provenance[name] = (
                "verified_source_default"
            )
            continue

        raise RuntimeError(
            f"Could not resolve required "
            f"constructor argument "
            f"{cls.__name__}.{name}"
        )

    return (
        kwargs,
        provenance,
        str(signature),
    )


# ============================================================
# Content registry
# ============================================================

def load_content_registry():

    rows = []
    texts = []
    split_counts = Counter()
    seen_ids = set()

    with CONTENT_REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for expected_row, line in enumerate(f):

            line = line.rstrip("\n")

            if not line:
                raise RuntimeError(
                    f"Blank content registry "
                    f"line {expected_row}"
                )

            row = json.loads(line)

            if int(
                row[
                    "content_row"
                ]
            ) != expected_row:
                raise RuntimeError(
                    f"Non-sequential content_row "
                    f"at {expected_row}"
                )

            if int(
                row[
                    "resolved_example_row"
                ]
            ) != expected_row:
                raise RuntimeError(
                    "content_row/resolved_example_row "
                    f"misalignment at {expected_row}"
                )

            example_id = row[
                "example_id"
            ]

            if example_id in seen_ids:
                raise RuntimeError(
                    f"Duplicate example_id "
                    f"{example_id}"
                )

            seen_ids.add(example_id)

            split = row[
                "target_split"
            ]

            if split not in EXPECTED_COUNTS:
                raise RuntimeError(
                    f"Unexpected split {split}"
                )

            text = row[
                "content_input_text"
            ]

            if not isinstance(
                text,
                str,
            ) or not text:
                raise RuntimeError(
                    f"Invalid content text "
                    f"row {expected_row}"
                )

            if (
                sha256_text(text)
                !=
                row[
                    "content_input_sha256"
                ]
            ):
                raise RuntimeError(
                    f"Content SHA mismatch "
                    f"row {expected_row}"
                )

            if (
                row[
                    "content_source_rule"
                ]
                !=
                "LATEST_PRECEDING_UTTERANCE"
            ):
                raise RuntimeError(
                    "Content source rule changed"
                )

            if (
                row[
                    "target_response_used"
                ]
                is not False
                or
                row[
                    "future_turn_used"
                ]
                is not False
            ):
                raise RuntimeError(
                    f"Leakage flag changed "
                    f"row {expected_row}"
                )

            rows.append(row)
            texts.append(text)

            split_counts[
                split
            ] += 1

    if len(rows) != TOTAL:
        raise RuntimeError(
            f"Expected {TOTAL} rows; "
            f"observed {len(rows)}"
        )

    if dict(
        split_counts
    ) != EXPECTED_COUNTS:
        raise RuntimeError(
            "Content registry topology changed"
        )

    return (
        rows,
        texts,
        split_counts,
    )


# ============================================================
# Exact model reconstruction
# ============================================================

def reconstruct_model(
    seed,
    checkpoint_lock,
    TeacherClass,
    Stage2Class,
):

    seed_info = (
        checkpoint_lock[
            "seeds"
        ][
            str(seed)
        ]
    )

    artifacts = {}

    for role in [
        "teacher",
        "gate",
        "full",
    ]:

        item = seed_info[
            role
        ]

        path = Path(
            item[
                "path"
            ]
        )

        if not path.exists():
            raise RuntimeError(
                f"Missing {role} checkpoint "
                f"for seed {seed}: {path}"
            )

        actual = sha256_path(path)

        if (
            actual
            !=
            item[
                "sha256"
            ]
        ):
            raise RuntimeError(
                f"{role} checkpoint SHA "
                f"mismatch seed {seed}"
            )

        artifacts[role] = {
            "path":
                path,

            "sha256":
                actual,
        }

    teacher_ckpt = load_checkpoint(
        artifacts[
            "teacher"
        ][
            "path"
        ]
    )

    gate_ckpt = load_checkpoint(
        artifacts[
            "gate"
        ][
            "path"
        ]
    )

    full_ckpt = load_checkpoint(
        artifacts[
            "full"
        ][
            "path"
        ]
    )

    if (
        teacher_ckpt.get("seed")
        != seed
    ):
        raise RuntimeError(
            f"Teacher seed mismatch "
            f"for {seed}"
        )

    if (
        full_ckpt.get("seed")
        != seed
    ):
        raise RuntimeError(
            f"FULL seed mismatch for {seed}"
        )

    if gate_ckpt.get("seed") not in (
        None,
        seed,
    ):
        raise RuntimeError(
            f"Gate seed mismatch for {seed}"
        )

    teacher_args = args_to_dict(
        teacher_ckpt.get(
            "args"
        )
    )

    gate_args = args_to_dict(
        gate_ckpt.get(
            "args"
        )
    )

    full_args = args_to_dict(
        full_ckpt.get(
            "args"
        )
    )

    # Full checkpoint provenance must still
    # refer to these exact locked checkpoints.
    if "teacher_checkpoint" in full_args:
        if (
            Path(
                str(
                    full_args[
                        "teacher_checkpoint"
                    ]
                )
            ).resolve()
            !=
            artifacts[
                "teacher"
            ][
                "path"
            ].resolve()
        ):
            raise RuntimeError(
                f"FULL teacher provenance "
                f"mismatch seed {seed}"
            )

    if "gate_checkpoint" in full_args:
        if (
            Path(
                str(
                    full_args[
                        "gate_checkpoint"
                    ]
                )
            ).resolve()
            !=
            artifacts[
                "gate"
            ][
                "path"
            ].resolve()
        ):
            raise RuntimeError(
                f"FULL gate provenance "
                f"mismatch seed {seed}"
            )

    (
        teacher_kwargs,
        teacher_provenance,
        teacher_signature,
    ) = resolve_constructor(
        TeacherClass,
        [
            (
                "teacher_checkpoint_args",
                teacher_args,
            )
        ],
    )

    teacher = TeacherClass(
        **teacher_kwargs
    )

    strict_load(
        teacher,
        teacher_ckpt[
            "model_state_dict"
        ],
    )

    teacher.eval()

    (
        stage2_kwargs,
        stage2_provenance,
        stage2_signature,
    ) = resolve_constructor(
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
            "teacher":
                teacher,
        },
    )

    model = Stage2Class(
        **stage2_kwargs
    )

    # Reproduce validated reconstruction path.
    strict_load(
        model,
        gate_ckpt[
            "model_state_dict"
        ],
    )

    full_state = full_ckpt[
        "model_state_dict"
    ]

    if len(
        full_state
    ) != FULL_STATE_KEYS:
        raise RuntimeError(
            f"Unexpected FULL state-key "
            f"count seed {seed}: "
            f"{len(full_state)}"
        )

    strict_load(
        model,
        full_state,
    )

    loaded_state = model.state_dict()

    if set(
        loaded_state
    ) != set(
        full_state
    ):
        raise RuntimeError(
            f"FULL state key mismatch "
            f"seed {seed}"
        )

    for key in full_state:
        if not tensor_exact(
            loaded_state[key],
            full_state[key],
        ):
            raise RuntimeError(
                f"FULL state tensor mismatch "
                f"seed {seed}: {key}"
            )

    if hasattr(
        model,
        "frozen_eval",
    ):
        model.frozen_eval()

    model.eval()

    if int(
        stage2_kwargs[
            "num_content_classes"
        ]
    ) != NUM_CONTENT_CLASSES:
        raise RuntimeError(
            f"Kc mismatch seed {seed}"
        )

    if int(
        stage2_kwargs[
            "rep_dim"
        ]
    ) != REP_DIM:
        raise RuntimeError(
            f"rep_dim mismatch seed {seed}"
        )

    model_name = str(
        teacher_kwargs[
            "model_name"
        ]
    )

    if model_name != MODEL_NAME:
        raise RuntimeError(
            f"model_name mismatch seed {seed}: "
            f"{model_name}"
        )

    observed_max_lengths = []

    for source_name, args in [
        (
            "teacher",
            teacher_args,
        ),
        (
            "gate",
            gate_args,
        ),
        (
            "full",
            full_args,
        ),
    ]:
        if "max_length" in args:
            observed_max_lengths.append(
                (
                    source_name,
                    int(
                        args[
                            "max_length"
                        ]
                    ),
                )
            )

    if not observed_max_lengths:
        raise RuntimeError(
            f"No checkpoint max_length "
            f"recorded seed {seed}"
        )

    if any(
        value != MAX_LENGTH
        for _, value
        in observed_max_lengths
    ):
        raise RuntimeError(
            f"Checkpoint max_length "
            f"does not equal locked "
            f"C3.01B max_length=128 "
            f"for seed {seed}: "
            f"{observed_max_lengths}"
        )

    return {
        "model":
            model,

        "teacher":
            teacher,

        "artifacts":
            artifacts,

        "teacher_kwargs":
            teacher_kwargs,

        "teacher_signature":
            teacher_signature,

        "teacher_provenance":
            teacher_provenance,

        "stage2_kwargs":
            stage2_kwargs,

        "stage2_signature":
            stage2_signature,

        "stage2_provenance":
            stage2_provenance,

        "max_length_sources":
            observed_max_lengths,
    }


# ============================================================
# Per-seed extraction
# ============================================================

def extract_seed(
    seed,
    runtime,
    texts,
    registry_rows,
    seed_dir,
):

    model = runtime[
        "model"
    ].to(DEVICE)

    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            MODEL_NAME,
            use_fast=True,
            local_files_only=True,
        )
    )

    # --------------------------------------------------------
    # Token-length audit prior to canonical truncation
    # --------------------------------------------------------

    token_lengths = []

    for start in range(
        0,
        TOTAL,
        512,
    ):
        chunk = texts[
            start:
            start + 512
        ]

        result = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )

        token_lengths.extend(
            int(value)
            for value
            in result[
                "length"
            ]
        )

    if len(
        token_lengths
    ) != TOTAL:
        raise RuntimeError(
            f"Token audit count mismatch "
            f"seed {seed}"
        )

    truncation_count = sum(
        length > MAX_LENGTH
        for length in token_lengths
    )

    # --------------------------------------------------------
    # Representation arrays
    # --------------------------------------------------------

    zc_raw = np.empty(
        (
            TOTAL,
            REP_DIM,
        ),
        dtype=np.float32,
    )

    zc_norm = np.empty(
        (
            TOTAL,
            REP_DIM,
        ),
        dtype=np.float32,
    )

    first_batch_check = None

    with torch.inference_mode():

        for start in range(
            0,
            TOTAL,
            BATCH_SIZE,
        ):

            end = min(
                start + BATCH_SIZE,
                TOTAL,
            )

            encoded = tokenizer(
                texts[
                    start:end
                ],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            input_ids = (
                encoded[
                    "input_ids"
                ]
                .to(DEVICE)
            )

            attention_mask = (
                encoded[
                    "attention_mask"
                ]
                .to(DEVICE)
            )

            output = model(
                input_ids,
                attention_mask,
            )

            required_keys = {
                "z_c",
                "z_c_normalized",
                "content_logits",
            }

            missing = (
                required_keys
                -
                set(output)
            )

            if missing:
                raise RuntimeError(
                    f"Missing Stage2 output "
                    f"keys seed {seed}: "
                    f"{sorted(missing)}"
                )

            raw = output[
                "z_c"
            ]

            normalized = output[
                "z_c_normalized"
            ]

            if tuple(
                raw.shape
            ) != (
                end - start,
                REP_DIM,
            ):
                raise RuntimeError(
                    f"z_c shape mismatch "
                    f"seed {seed}, batch {start}"
                )

            if tuple(
                normalized.shape
            ) != (
                end - start,
                REP_DIM,
            ):
                raise RuntimeError(
                    f"z_c_normalized shape "
                    f"mismatch seed {seed}, "
                    f"batch {start}"
                )

            if tuple(
                output[
                    "content_logits"
                ].shape
            ) != (
                end - start,
                NUM_CONTENT_CLASSES,
            ):
                raise RuntimeError(
                    f"content_logits shape "
                    f"mismatch seed {seed}, "
                    f"batch {start}"
                )

            if not torch.isfinite(
                raw
            ).all():
                raise RuntimeError(
                    f"Non-finite z_c "
                    f"seed {seed}"
                )

            if not torch.isfinite(
                normalized
            ).all():
                raise RuntimeError(
                    f"Non-finite normalized z_c "
                    f"seed {seed}"
                )

            reconstructed = (
                F.normalize(
                    raw,
                    p=2,
                    dim=1,
                )
            )

            if not tensor_exact(
                reconstructed,
                normalized,
            ):
                raise RuntimeError(
                    "Stage2 z_c_normalized "
                    "is not bit-exact F.normalize("
                    f"z_c,p=2,dim=1) seed {seed}"
                )

            if first_batch_check is None:

                repeated = model(
                    input_ids,
                    attention_mask,
                )

                if not tensor_exact(
                    normalized,
                    repeated[
                        "z_c_normalized"
                    ],
                ):
                    raise RuntimeError(
                        f"Repeated first-batch "
                        f"normalized z_c differs "
                        f"seed {seed}"
                    )

                if not tensor_exact(
                    raw,
                    repeated[
                        "z_c"
                    ],
                ):
                    raise RuntimeError(
                        f"Repeated first-batch "
                        f"raw z_c differs "
                        f"seed {seed}"
                    )

                first_batch_check = {
                    "raw_repeat_bit_exact":
                        True,

                    "normalized_repeat_bit_exact":
                        True,

                    "normalized_reconstruction_bit_exact":
                        True,

                    "first_batch_input_shape":
                        list(
                            input_ids.shape
                        ),
                }

            zc_raw[
                start:end
            ] = (
                raw.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            zc_norm[
                start:end
            ] = (
                normalized.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            if (
                start
                %
                (
                    BATCH_SIZE
                    *
                    100
                )
                ==
                0
            ):
                print(
                    f"seed={seed} "
                    f"encoded={end}/{TOTAL}",
                    flush=True,
                )

    # --------------------------------------------------------
    # Global integrity
    # --------------------------------------------------------

    if not np.isfinite(
        zc_raw
    ).all():
        raise RuntimeError(
            f"Non-finite saved raw bank "
            f"seed {seed}"
        )

    if not np.isfinite(
        zc_norm
    ).all():
        raise RuntimeError(
            f"Non-finite saved normalized "
            f"bank seed {seed}"
        )

    norms = np.linalg.norm(
        zc_norm.astype(
            np.float64
        ),
        axis=1,
    )

    max_unit_error = float(
        np.max(
            np.abs(
                norms - 1.0
            )
        )
    )

    if max_unit_error > 1e-5:
        raise RuntimeError(
            f"Normalized z_c unit norm "
            f"failure seed {seed}: "
            f"{max_unit_error}"
        )

    # Verify entire saved-array reconstruction
    # using the same PyTorch operation.
    reconstruction_failures = 0

    for start in range(
        0,
        TOTAL,
        4096,
    ):

        end = min(
            start + 4096,
            TOTAL,
        )

        raw_block = torch.from_numpy(
            zc_raw[
                start:end
            ]
        )

        rec = (
            F.normalize(
                raw_block,
                p=2,
                dim=1,
            )
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        if (
            rec.tobytes()
            !=
            zc_norm[
                start:end
            ].tobytes()
        ):
            reconstruction_failures += 1

    if reconstruction_failures:
        raise RuntimeError(
            f"Saved normalized bank does not "
            f"reconstruct bit-exactly from "
            f"saved raw z_c seed {seed}"
        )

    # --------------------------------------------------------
    # Split statistics
    # --------------------------------------------------------

    split_stats = {}

    for split in [
        "TARGET_TRAIN",
        "TARGET_DEV",
        "TARGET_TEST",
    ]:

        indices = np.array(
            [
                i
                for i, row
                in enumerate(
                    registry_rows
                )
                if row[
                    "target_split"
                ] == split
            ],
            dtype=np.int64,
        )

        if len(
            indices
        ) != EXPECTED_COUNTS[
            split
        ]:
            raise RuntimeError(
                f"Split index count mismatch "
                f"seed {seed}: {split}"
            )

        raw_norm = np.linalg.norm(
            zc_raw[
                indices
            ].astype(
                np.float64
            ),
            axis=1,
        )

        final_norm = norms[
            indices
        ]

        split_stats[
            split
        ] = {
            "examples":
                int(
                    len(indices)
                ),

            "raw_norm_min":
                float(
                    np.min(
                        raw_norm
                    )
                ),

            "raw_norm_mean":
                float(
                    np.mean(
                        raw_norm
                    )
                ),

            "raw_norm_max":
                float(
                    np.max(
                        raw_norm
                    )
                ),

            "normalized_norm_min":
                float(
                    np.min(
                        final_norm
                    )
                ),

            "normalized_norm_mean":
                float(
                    np.mean(
                        final_norm
                    )
                ),

            "normalized_norm_max":
                float(
                    np.max(
                        final_norm
                    )
                ),
        }

    # --------------------------------------------------------
    # Save seed artifacts
    # --------------------------------------------------------

    seed_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    raw_path = (
        seed_dir
        / "target_zc_raw.npy"
    )

    norm_path = (
        seed_dir
        / "target_zc_normalized.npy"
    )

    atomic_save_npy(
        raw_path,
        zc_raw,
    )

    atomic_save_npy(
        norm_path,
        zc_norm,
    )

    # Read-back
    raw_reload = np.load(
        raw_path,
        allow_pickle=False,
        mmap_mode="r",
    )

    norm_reload = np.load(
        norm_path,
        allow_pickle=False,
        mmap_mode="r",
    )

    if raw_reload.shape != (
        TOTAL,
        REP_DIM,
    ):
        raise RuntimeError(
            f"Raw read-back shape "
            f"failure seed {seed}"
        )

    if norm_reload.shape != (
        TOTAL,
        REP_DIM,
    ):
        raise RuntimeError(
            f"Normalized read-back shape "
            f"failure seed {seed}"
        )

    if (
        raw_reload.dtype
        != np.float32
        or
        norm_reload.dtype
        != np.float32
    ):
        raise RuntimeError(
            f"Read-back dtype failure "
            f"seed {seed}"
        )

    metadata = {
        "status":
            "PASS",

        "seed":
            seed,

        "device":
            str(DEVICE),

        "batch_size":
            BATCH_SIZE,

        "torch_num_threads":
            TORCH_NUM_THREADS,

        "model_name":
            MODEL_NAME,

        "max_length":
            MAX_LENGTH,

        "counts":
            {
                **EXPECTED_COUNTS,

                "TOTAL":
                    TOTAL,
            },

        "token_length_audit": {
            "examples":
                TOTAL,

            "min_tokens":
                int(
                    min(
                        token_lengths
                    )
                ),

            "max_tokens":
                int(
                    max(
                        token_lengths
                    )
                ),

            "mean_tokens":
                float(
                    sum(
                        token_lengths
                    )
                    /
                    len(
                        token_lengths
                    )
                ),

            "examples_exceeding_max_length":
                int(
                    truncation_count
                ),
        },

        "runtime_check":
            first_batch_check,

        "representations": {
            "target_zc_raw": {
                "shape":
                    list(
                        zc_raw.shape
                    ),

                "dtype":
                    str(
                        zc_raw.dtype
                    ),

                "path":
                    str(
                        raw_path
                    ),

                "sha256":
                    sha256_path(
                        raw_path
                    ),
            },

            "target_zc_normalized": {
                "shape":
                    list(
                        zc_norm.shape
                    ),

                "dtype":
                    str(
                        zc_norm.dtype
                    ),

                "path":
                    str(
                        norm_path
                    ),

                "sha256":
                    sha256_path(
                        norm_path
                    ),
            },
        },

        "normalized_max_unit_norm_error":
            max_unit_error,

        "normalized_reconstruction":
            "BIT_EXACT_ALL_ROWS",

        "split_statistics":
            split_stats,

        "checkpoint_artifacts": {
            role: {
                "path":
                    str(
                        info[
                            "path"
                        ]
                    ),

                "sha256":
                    info[
                        "sha256"
                    ],
            }
            for role, info in (
                runtime[
                    "artifacts"
                ].items()
            )
        },

        "constructor_contract": {
            "teacher_signature":
                runtime[
                    "teacher_signature"
                ],

            "teacher_provenance":
                runtime[
                    "teacher_provenance"
                ],

            "teacher_kwargs":
                {
                    k:
                        str(v)
                    for k, v in (
                        runtime[
                            "teacher_kwargs"
                        ].items()
                    )
                },

            "stage2_signature":
                runtime[
                    "stage2_signature"
                ],

            "stage2_provenance":
                runtime[
                    "stage2_provenance"
                ],

            "stage2_kwargs":
                {
                    k:
                        (
                            "<PersonaSubspaceModel>"
                            if k == "teacher"
                            else str(v)
                        )
                    for k, v in (
                        runtime[
                            "stage2_kwargs"
                        ].items()
                    )
                },
        },

        "safety": {
            "training_performed":
                False,

            "optimizer_created":
                False,

            "backward_called":
                False,

            "target_response_used":
                False,

            "future_turn_used":
                False,

            "generator_loaded":
                False,

            "generator_output_inspected":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }

    metadata_path = (
        seed_dir
        / "metadata.json"
    )

    atomic_write_json(
        metadata_path,
        metadata,
    )

    return {
        "seed":
            seed,

        "metadata":
            metadata,

        "metadata_path":
            metadata_path,

        "metadata_sha256":
            sha256_path(
                metadata_path
            ),
    }


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # No overwrite
    # --------------------------------------------------------

    if BANK_FINAL.exists():
        raise RuntimeError(
            f"Final content bank already "
            f"exists: {BANK_FINAL}"
        )

    if BANK_STAGING.exists():
        raise RuntimeError(
            "Content-bank staging directory "
            f"already exists: {BANK_STAGING}"
        )

    existing = [
        str(path)
        for path in FINAL_METADATA
        if path.exists()
    ]

    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing "
            "C3.02 metadata:\n"
            +
            "\n".join(existing)
        )

    # --------------------------------------------------------
    # Verify upstream
    # --------------------------------------------------------

    stage1_sha = verify_file(
        STAGE1_SOURCE,
        EXPECTED_STAGE1_SOURCE_SHA,
        "Stage1 source",
    )

    stage2_sha = verify_file(
        STAGE2_SOURCE,
        EXPECTED_STAGE2_SOURCE_SHA,
        "Stage2 source",
    )

    checkpoint_lock_sha = verify_file(
        CHECKPOINT_LOCK,
        EXPECTED_CHECKPOINT_LOCK_SHA,
        "checkpoint lock",
    )

    content_registry_sha = verify_file(
        CONTENT_REGISTRY,
        EXPECTED_CONTENT_REGISTRY_SHA,
        "C3.01B content registry",
    )

    content_index_sha = verify_file(
        CONTENT_INDEX,
        EXPECTED_CONTENT_INDEX_SHA,
        "C3.01B content index",
    )

    content_lock_sha = verify_file(
        CONTENT_LOCK,
        EXPECTED_CONTENT_LOCK_SHA,
        "C3.01B lock",
    )

    content_decision_sha = verify_file(
        CONTENT_DECISION,
        EXPECTED_CONTENT_DECISION_SHA,
        "C3.01B decision",
    )

    if (
        "FINAL=PASS"
        not in
        CONTENT_DECISION.read_text(
            encoding="utf-8",
        )
    ):
        raise RuntimeError(
            "C3.01B is not PASS"
        )

    content_lock = json.loads(
        CONTENT_LOCK.read_text(
            encoding="utf-8",
        )
    )

    if (
        content_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):
        raise RuntimeError(
            "C3.01B is not LOCKED_PASS"
        )

    if (
        content_lock[
            "example_counts"
        ]
        !=
        EXPECTED_COUNTS
    ):
        raise RuntimeError(
            "C3.01B topology changed"
        )

    if int(
        content_lock[
            "total_examples"
        ]
    ) != TOTAL:
        raise RuntimeError(
            "C3.01B total changed"
        )

    rule = content_lock[
        "content_input_rule"
    ]

    if (
        rule[
            "source"
        ]
        !=
        "LATEST_PRECEDING_UTTERANCE"
        or
        rule[
            "history_concatenation"
        ]
        is not False
        or
        rule[
            "target_response"
        ]
        is not False
        or
        rule[
            "future_turn"
        ]
        is not False
    ):
        raise RuntimeError(
            "C3.01B content-input rule "
            "changed"
        )

    tokenizer_rule = (
        content_lock[
            "tokenization_rule"
        ]
    )

    expected_tokenizer_rule = {
        "model_name":
            MODEL_NAME,

        "use_fast":
            True,

        "padding":
            True,

        "truncation":
            True,

        "max_length":
            MAX_LENGTH,

        "return_tensors":
            "pt",
    }

    if (
        tokenizer_rule
        !=
        expected_tokenizer_rule
    ):
        raise RuntimeError(
            "C3.01B tokenization rule "
            "changed"
        )

    # --------------------------------------------------------
    # Registry
    # --------------------------------------------------------

    (
        registry_rows,
        texts,
        split_counts,
    ) = load_content_registry()

    # --------------------------------------------------------
    # Exact canonical imports
    # --------------------------------------------------------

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

    if (
        Path(
            stage1.__file__
        ).resolve()
        !=
        STAGE1_SOURCE.resolve()
    ):
        raise RuntimeError(
            "Imported Stage1 path mismatch"
        )

    if (
        Path(
            stage2.__file__
        ).resolve()
        !=
        STAGE2_SOURCE.resolve()
    ):
        raise RuntimeError(
            "Imported Stage2 path mismatch"
        )

    TeacherClass = (
        stage1
        .PersonaSubspaceModel
    )

    Stage2Class = (
        stage2
        .Stage2GatedTeacher
    )

    if str(
        inspect.signature(
            Stage2Class.forward
        )
    ) != (
        "(self, input_ids, "
        "attention_mask)"
    ):
        raise RuntimeError(
            "Stage2 forward signature "
            "changed"
        )

    checkpoint_lock = json.loads(
        CHECKPOINT_LOCK.read_text(
            encoding="utf-8",
        )
    )

    if (
        checkpoint_lock.get(
            "status"
        )
        !=
        "PASS"
    ):
        raise RuntimeError(
            "Checkpoint lock is not PASS"
        )

    # --------------------------------------------------------
    # Staging
    # --------------------------------------------------------

    BANK_STAGING.mkdir(
        parents=True,
        exist_ok=False,
    )

    seed_results = []

    for seed in SEEDS:

        print("")
        print("=" * 100)
        print(
            f"EXTRACTING TARGET z_c "
            f"SEED {seed}"
        )
        print("=" * 100)

        runtime = reconstruct_model(
            seed,
            checkpoint_lock,
            TeacherClass,
            Stage2Class,
        )

        result = extract_seed(
            seed,
            runtime,
            texts,
            registry_rows,
            (
                BANK_STAGING
                /
                f"seed{seed}"
            ),
        )

        seed_results.append(
            result
        )

        print(
            f"seed={seed} STATUS=PASS",
            flush=True,
        )

        del runtime

        gc.collect()

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = {
        "status":
            "PASS",

        "version":
            "C3.02_V001",

        "bank_type":
            "TARGET_CONTENT_REPRESENTATION_BANK",

        "counts":
            {
                **EXPECTED_COUNTS,

                "TOTAL":
                    TOTAL,
            },

        "seeds":
            {},

        "model_name":
            MODEL_NAME,

        "max_length":
            MAX_LENGTH,

        "representation_dim":
            REP_DIM,

        "content_input_rule":
            "LATEST_PRECEDING_UTTERANCE",

        "final_representation":
            "z_c_normalized",

        "upstream": {
            "C3_01B_content_registry": {
                "path":
                    str(
                        CONTENT_REGISTRY
                    ),

                "sha256":
                    content_registry_sha,
            },

            "C3_01B_content_index": {
                "path":
                    str(
                        CONTENT_INDEX
                    ),

                "sha256":
                    content_index_sha,
            },

            "C3_01B_lock": {
                "path":
                    str(
                        CONTENT_LOCK
                    ),

                "sha256":
                    content_lock_sha,
            },

            "checkpoint_lock": {
                "path":
                    str(
                        CHECKPOINT_LOCK
                    ),

                "sha256":
                    checkpoint_lock_sha,
            },

            "Stage1_source": {
                "path":
                    str(
                        STAGE1_SOURCE
                    ),

                "sha256":
                    stage1_sha,
            },

            "Stage2_source": {
                "path":
                    str(
                        STAGE2_SOURCE
                    ),

                "sha256":
                    stage2_sha,
            },
        },

        "matched_seed_rule": {
            "42":
                "seed42/target_zc_normalized.npy",

            "43":
                "seed43/target_zc_normalized.npy",

            "44":
                "seed44/target_zc_normalized.npy",
        },

        "cross_seed_mixing":
            "PROHIBITED",

        "safety": {
            "training_performed":
                False,

            "generator_loaded":
                False,

            "generator_output_inspected":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }

    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]

        manifest[
            "seeds"
        ][
            str(seed)
        ] = {
            "metadata_sha256":
                result[
                    "metadata_sha256"
                ],

            "target_zc_raw_sha256":
                metadata[
                    "representations"
                ][
                    "target_zc_raw"
                ][
                    "sha256"
                ],

            "target_zc_normalized_sha256":
                metadata[
                    "representations"
                ][
                    "target_zc_normalized"
                ][
                    "sha256"
                ],

            "examples_exceeding_max_length":
                metadata[
                    "token_length_audit"
                ][
                    "examples_exceeding_max_length"
                ],

            "normalized_max_unit_norm_error":
                metadata[
                    "normalized_max_unit_norm_error"
                ],
        }

    manifest_path = (
        BANK_STAGING
        / "BANK_MANIFEST_V001.json"
    )

    atomic_write_json(
        manifest_path,
        manifest,
    )

    manifest_sha = sha256_path(
        manifest_path
    )

    # --------------------------------------------------------
    # Required files
    # --------------------------------------------------------

    for seed in SEEDS:

        for filename in [
            "target_zc_raw.npy",
            "target_zc_normalized.npy",
            "metadata.json",
        ]:

            path = (
                BANK_STAGING
                /
                f"seed{seed}"
                /
                filename
            )

            if not path.exists():
                raise RuntimeError(
                    f"Missing staged artifact: "
                    f"{path}"
                )

    # --------------------------------------------------------
    # Promote atomically
    # --------------------------------------------------------

    BANK_STAGING.replace(
        BANK_FINAL
    )

    promoted_manifest = (
        BANK_FINAL
        /
        "BANK_MANIFEST_V001.json"
    )

    if (
        sha256_path(
            promoted_manifest
        )
        !=
        manifest_sha
    ):
        raise RuntimeError(
            "Manifest changed during "
            "staging promotion"
        )

    # --------------------------------------------------------
    # Audit
    # --------------------------------------------------------

    audit = {
        "status":
            "PASS",

        "version":
            "C3.02_V001",

        "bank_directory":
            str(
                BANK_FINAL
            ),

        "bank_manifest_sha256":
            manifest_sha,

        "counts":
            {
                **EXPECTED_COUNTS,

                "TOTAL":
                    TOTAL,
            },

        "seeds":
            {},

        "safety": {
            "training_performed":
                False,

            "optimizer_created":
                False,

            "backward_called":
                False,

            "generator_loaded":
                False,

            "generator_output_inspected":
                False,

            "TARGET_TEST_used_for_selection":
                False,
        },
    }

    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]

        audit[
            "seeds"
        ][
            str(seed)
        ] = {
            "raw_shape":
                metadata[
                    "representations"
                ][
                    "target_zc_raw"
                ][
                    "shape"
                ],

            "normalized_shape":
                metadata[
                    "representations"
                ][
                    "target_zc_normalized"
                ][
                    "shape"
                ],

            "normalized_reconstruction":
                metadata[
                    "normalized_reconstruction"
                ],

            "normalized_max_unit_norm_error":
                metadata[
                    "normalized_max_unit_norm_error"
                ],

            "examples_exceeding_max_length":
                metadata[
                    "token_length_audit"
                ][
                    "examples_exceeding_max_length"
                ],

            "first_batch_runtime_check":
                metadata[
                    "runtime_check"
                ],
        }

    atomic_write_json(
        AUDIT_JSON,
        audit,
    )

    # --------------------------------------------------------
    # Human audit
    # --------------------------------------------------------

    lines = [
        "C3.02 TARGET CONTENT REPRESENTATION BANK AUDIT",
        "=" * 100,
        "STATUS=PASS",
        "",
        f"bank_directory={BANK_FINAL}",
        f"bank_manifest_sha256={manifest_sha}",
        "",
        "TARGET_TRAIN_examples=76053",
        "TARGET_DEV_examples=5577",
        "TARGET_TEST_examples=4862",
        "TOTAL_examples=86492",
        "",
        "content_input=LATEST_PRECEDING_UTTERANCE",
        "representation_dim=128",
        "final_representation=z_c_normalized",
        "",
    ]

    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]

        lines.extend(
            [
                f"[SEED {seed}]",
                (
                    "raw_shape="
                    f"{metadata['representations']['target_zc_raw']['shape']}"
                ),
                (
                    "normalized_shape="
                    f"{metadata['representations']['target_zc_normalized']['shape']}"
                ),
                (
                    "examples_exceeding_max_length="
                    f"{metadata['token_length_audit']['examples_exceeding_max_length']}"
                ),
                (
                    "max_unit_norm_error="
                    f"{metadata['normalized_max_unit_norm_error']}"
                ),
                "normalized_reconstruction=BIT_EXACT_ALL_ROWS",
                "",
            ]
        )

    lines.extend(
        [
            "training_performed=False",
            "generator_loaded=False",
            "TARGET_TEST_used_for_selection=False",
        ]
    )

    atomic_write_text(
        AUDIT_TXT,
        "\n".join(lines)
        + "\n",
    )

    # --------------------------------------------------------
    # Lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C3.02_V001",

        "bank_directory":
            str(
                BANK_FINAL
            ),

        "bank_manifest_sha256":
            manifest_sha,

        "example_counts":
            EXPECTED_COUNTS,

        "total_examples":
            TOTAL,

        "representation_dim":
            REP_DIM,

        "content_input":
            "LATEST_PRECEDING_UTTERANCE",

        "stored_representations": [
            "z_c",
            "z_c_normalized",
        ],

        "downstream_primary_content_representation":
            "z_c_normalized",

        "matched_seed_rule": {
            "42":
                "seed42/target_zc_normalized.npy",

            "43":
                "seed43/target_zc_normalized.npy",

            "44":
                "seed44/target_zc_normalized.npy",
        },

        "cross_seed_mixing":
            "PROHIBITED",

        "example_topology_change":
            "PROHIBITED",

        "TARGET_TEST_rule":
            "FINAL_EVALUATION_ONLY",
    }

    atomic_write_json(
        LOCK_JSON,
        lock,
    )

    lock_lines = [
        "C3.02 TARGET CONTENT REPRESENTATION BANK LOCK",
        "VERSION=V001",
        "=" * 100,
        "FINAL_STATUS=LOCKED_PASS",
        "",
        f"bank_directory={BANK_FINAL}",
        f"bank_manifest_sha256={manifest_sha}",
        "",
        "TARGET_TRAIN_examples=76053",
        "TARGET_DEV_examples=5577",
        "TARGET_TEST_examples=4862",
        "TOTAL_examples=86492",
        "",
        "content_input=LATEST_PRECEDING_UTTERANCE",
        "representation_dim=128",
        "stored=z_c,z_c_normalized",
        "primary_downstream_representation=z_c_normalized",
        "",
        "seed42 downstream -> seed42/target_zc_normalized.npy",
        "seed43 downstream -> seed43/target_zc_normalized.npy",
        "seed44 downstream -> seed44/target_zc_normalized.npy",
        "cross_seed_mixing=PROHIBITED",
        "",
        "example_topology_change=PROHIBITED",
        "TARGET_TEST=FINAL_EVALUATION_ONLY",
    ]

    atomic_write_text(
        LOCK_TXT,
        "\n".join(lock_lines)
        + "\n",
    )

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.02 TARGET CONTENT REPRESENTATION BANK DECISION V001",
        "=" * 100,
        "FINAL=PASS",
        "Frozen target content representations were extracted for matched canonical FULL seeds 42/43/44.",
        "All 86492 resolved DailyDialog examples remain aligned one-to-one with the frozen C3.01B content registry.",
        "Both raw z_c and L2-normalized z_c were preserved.",
        "Normalized z_c reconstructs bit-exactly from raw z_c using the canonical normalization operation.",
        "No generator training or generation evaluation was performed.",
        "TARGET_TEST representations were transformed only by the already-frozen representation model and were not used for selection.",
        "",
        "NEXT=C3_03_TARGET_CONTENT_BANK_INTEGRITY_AUDIT",
    ]

    atomic_write_text(
        DECISION,
        "\n".join(decision_lines)
        + "\n",
    )

    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print("")
    print(
        "\n".join(
            decision_lines
        )
    )

    print("")
    print(
        "C3.02 CONTENT BANK SUMMARY"
    )
    print("-" * 100)

    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]

        print(
            f"seed={seed} "
            f"raw_shape="
            f"{metadata['representations']['target_zc_raw']['shape']} "
            f"normalized_shape="
            f"{metadata['representations']['target_zc_normalized']['shape']} "
            f"truncated_examples="
            f"{metadata['token_length_audit']['examples_exceeding_max_length']} "
            f"max_unit_error="
            f"{metadata['normalized_max_unit_norm_error']}"
        )

    print("")

    print(
        "bank_manifest_sha256="
        + manifest_sha
    )

    print(
        "audit_json_sha256="
        + sha256_path(
            AUDIT_JSON
        )
    )

    print(
        "audit_txt_sha256="
        + sha256_path(
            AUDIT_TXT
        )
    )

    print(
        "lock_json_sha256="
        + sha256_path(
            LOCK_JSON
        )
    )

    print(
        "lock_txt_sha256="
        + sha256_path(
            LOCK_TXT
        )
    )

    print(
        "decision_sha256="
        + sha256_path(
            DECISION
        )
    )


try:

    main()

except Exception as exc:

    print(
        "C3.02 TARGET CONTENT "
        "REPRESENTATION EXTRACTION FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    print("")
    print(
        "Do not treat C3.02 as valid "
        "unless FINAL=PASS is produced."
    )

    sys.exit(2)
