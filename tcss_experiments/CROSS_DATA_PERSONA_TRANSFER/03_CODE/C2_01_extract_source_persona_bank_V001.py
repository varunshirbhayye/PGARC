#!/usr/bin/env python3

import os

# ============================================================
# Fail closed: no network/model downloads.
# ============================================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from collections import Counter
import csv
import gc
import hashlib
import importlib
import inspect
import io
import json
import math
import shutil
import sys
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer


# ============================================================
# Fixed operational settings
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

torch.use_deterministic_algorithms(
    True
)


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

PROTOCOL = CDPT / "00_PROTOCOL"
AUDIT = CDPT / "02_DATA_AUDIT"
CACHE = CDPT / "05_CACHE"
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Verified canonical implementation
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
# Locked checkpoint authority
# ============================================================

CHECKPOINT_LOCK_JSON = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.json"
)

EXPECTED_CHECKPOINT_LOCK_JSON_SHA = (
    "e05bdb8dd05946f4772afdde2156323cc1dd984e2eda836239f29c6d390744d8"
)


# ============================================================
# Locked persona-text authority
# ============================================================

REGISTRY = (
    AUDIT
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_V001.jsonl"
)

EXPECTED_REGISTRY_SHA = (
    "f13f528fc675ed9732a7a661dd215b4af385ac8ab78ba2b27e36b6d58b150342"
)

REGISTRY_LOCK_JSON = (
    PROTOCOL
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_LOCK_V001.json"
)

EXPECTED_REGISTRY_LOCK_JSON_SHA = (
    "314ebf0ef5c7f27f813e796a13dc928b9c4dc0cb2d8dd96a9932d5002607197f"
)

REGISTRY_DECISION = (
    SUMMARY
    / "C2_00_SOURCE_PERSONA_TEXT_REGISTRY_DECISION_V001.txt"
)

EXPECTED_REGISTRY_DECISION_SHA = (
    "0fe18439352562d421c2fc5fa5c91e5980f87e1b8ca22116ff6e846e1689e6ea"
)


# ============================================================
# Expected topology
# ============================================================

EXPECTED_PROFILE_COUNT = 4743
EXPECTED_SENTENCE_COUNT = 20237

EXPECTED_SPLIT_COUNTS = {
    "SOURCE_TRAIN": 3901,
    "SOURCE_DEV": 433,
    "SOURCE_TEST": 409,
}

EXPECTED_SEEDS = [
    42,
    43,
    44,
]

EXPECTED_HIDDEN_DIM = 768
EXPECTED_PERSONA_DIM = 128
EXPECTED_KP = 200
EXPECTED_FULL_STATE_KEYS = 112


# ============================================================
# Output paths
# ============================================================

BANK_FINAL = (
    CACHE
    / "C2_SOURCE_PERSONA_BANK_V001"
)

BANK_STAGING = (
    CACHE
    / "C2_SOURCE_PERSONA_BANK_V001.staging"
)

AUDIT_JSON = (
    AUDIT
    / "C2_01_SOURCE_PERSONA_BANK_AUDIT_V001.json"
)

AUDIT_TXT = (
    AUDIT
    / "C2_01_SOURCE_PERSONA_BANK_AUDIT_V001.txt"
)

LOCK_JSON = (
    PROTOCOL
    / "C2_01_SOURCE_PERSONA_BANK_LOCK_V001.json"
)

LOCK_TXT = (
    PROTOCOL
    / "C2_01_SOURCE_PERSONA_BANK_LOCK_V001.txt"
)

DECISION = (
    SUMMARY
    / "C2_01_SOURCE_PERSONA_BANK_DECISION_V001.txt"
)


FINAL_METADATA_OUTPUTS = [
    AUDIT_JSON,
    AUDIT_TXT,
    LOCK_JSON,
    LOCK_TXT,
    DECISION,
]


# ============================================================
# Utility
# ============================================================

def sha256_path(path: Path) -> str:

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def verify_file(
    path: Path,
    expected_sha: str,
    label: str,
):

    if not path.exists():

        raise RuntimeError(
            f"Missing {label}: {path}"
        )


    actual = sha256_path(
        path
    )


    if actual != expected_sha:

        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected_sha}\n"
            f"actual={actual}"
        )


    return actual


def atomic_write_text(
    path: Path,
    text: str,
):

    temp = Path(
        str(path) + ".tmp"
    )


    if temp.exists():

        raise RuntimeError(
            f"Unexpected temporary file "
            f"already exists: {temp}"
        )


    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        f.write(
            text
        )

        f.flush()

        os.fsync(
            f.fileno()
        )


    temp.replace(
        path
    )


def atomic_write_json(
    path: Path,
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
    path: Path,
    array: np.ndarray,
):

    temp = Path(
        str(path) + ".tmp"
    )


    if temp.exists():

        raise RuntimeError(
            f"Unexpected temporary array "
            f"already exists: {temp}"
        )


    with temp.open(
        "wb"
    ) as f:

        np.save(
            f,
            array,
            allow_pickle=False,
        )

        f.flush()

        os.fsync(
            f.fileno()
        )


    temp.replace(
        path
    )


def load_checkpoint(
    path: Path,
):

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


def args_to_dict(
    value,
):

    if value is None:

        return {}


    if isinstance(
        value,
        dict,
    ):

        return dict(
            value
        )


    if hasattr(
        value,
        "__dict__",
    ):

        return dict(
            vars(
                value
            )
        )


    raise TypeError(
        "Unsupported checkpoint args type: "
        f"{type(value).__name__}"
    )


def strict_load(
    model,
    state,
):

    if not isinstance(
        state,
        dict,
    ):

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
            "strict=True load produced "
            "incompatible keys\n"
            f"missing={missing}\n"
            f"unexpected={unexpected}"
        )


    return {
        "strict_success":
            True,

        "missing_keys":
            missing,

        "unexpected_keys":
            unexpected,
    }


def resolve_constructor(
    cls,
    source_dicts,
    explicit=None,
):
    """
    Constructor values may come only from:
      1. explicit runtime objects;
      2. checkpoint args;
      3. verified source defaults.

    If two checkpoint argument sources provide
    different values for a constructor parameter,
    extraction stops.
    """

    if explicit is None:

        explicit = {}


    signature = inspect.signature(
        cls.__init__
    )


    kwargs = {}

    provenance = {}


    for name, param in (
        signature.parameters.items()
    ):

        if name == "self":
            continue


        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue


        if name in explicit:

            kwargs[
                name
            ] = explicit[
                name
            ]

            provenance[
                name
            ] = (
                "explicit_object"
            )

            continue


        observed = []


        for source_name, source in (
            source_dicts
        ):

            if name in source:

                observed.append(
                    (
                        source_name,
                        source[
                            name
                        ],
                    )
                )


        if observed:

            first_source, first_value = (
                observed[
                    0
                ]
            )


            for (
                other_source,
                other_value,
            ) in observed[
                1:
            ]:

                if (
                    other_value
                    !=
                    first_value
                ):

                    raise RuntimeError(
                        "Conflicting constructor "
                        f"argument {name!r}: "
                        f"{first_source}="
                        f"{first_value!r}, "
                        f"{other_source}="
                        f"{other_value!r}"
                    )


            kwargs[
                name
            ] = first_value

            provenance[
                name
            ] = (
                "checkpoint:"
                + ",".join(
                    source_name
                    for (
                        source_name,
                        _
                    )
                    in observed
                )
            )

            continue


        if (
            param.default
            is not
            inspect.Parameter.empty
        ):

            kwargs[
                name
            ] = param.default

            provenance[
                name
            ] = (
                "verified_source_default"
            )

            continue


        raise RuntimeError(
            f"Cannot resolve required "
            f"constructor argument "
            f"{name!r} for "
            f"{cls.__name__}"
        )


    return (
        kwargs,
        provenance,
        str(
            signature
        ),
    )


def resolve_required_scalar(
    key,
    source_dicts,
):
    """
    Retrieve a runtime scalar such as max_length
    only from recorded checkpoint arguments.

    At least one checkpoint must contain it.
    Every checkpoint that contains it must agree.
    """

    observed = []


    for source_name, source in (
        source_dicts
    ):

        if key in source:

            observed.append(
                (
                    source_name,
                    source[
                        key
                    ],
                )
            )


    if not observed:

        raise RuntimeError(
            f"Required runtime argument "
            f"{key!r} is absent from all "
            "locked checkpoint args. "
            "Refusing to guess."
        )


    first_source, first_value = (
        observed[
            0
        ]
    )


    for (
        other_source,
        other_value,
    ) in observed[
        1:
    ]:

        if (
            other_value
            !=
            first_value
        ):

            raise RuntimeError(
                f"Conflicting runtime argument "
                f"{key!r}: "
                f"{first_source}="
                f"{first_value!r}, "
                f"{other_source}="
                f"{other_value!r}"
            )


    return (
        first_value,
        [
            source_name
            for (
                source_name,
                _
            )
            in observed
        ],
    )


def exact_path(
    value,
    expected: Path,
):

    if value is None:

        return False


    return (
        Path(
            str(
                value
            )
        ).resolve()
        ==
        expected.resolve()
    )


def tensor_exact(
    left,
    right,
):

    return (
        torch.is_tensor(
            left
        )
        and
        torch.is_tensor(
            right
        )
        and
        left.shape
        ==
        right.shape
        and
        left.dtype
        ==
        right.dtype
        and
        torch.equal(
            left.detach().cpu(),
            right.detach().cpu(),
        )
    )


# ============================================================
# Registry loading
# ============================================================

def load_registry():

    rows = []


    with REGISTRY.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            line = line.rstrip(
                "\n"
            )


            if not line:

                raise RuntimeError(
                    f"Blank registry line "
                    f"at {line_number}"
                )


            row = json.loads(
                line
            )


            rows.append(
                row
            )


    if (
        len(
            rows
        )
        !=
        EXPECTED_PROFILE_COUNT
    ):

        raise RuntimeError(
            "Registry profile count changed: "
            f"{len(rows)}"
        )


    split_counts = Counter(
        row[
            "source_split"
        ]
        for row in rows
    )


    if (
        dict(
            split_counts
        )
        !=
        EXPECTED_SPLIT_COUNTS
    ):

        raise RuntimeError(
            "Registry source split topology "
            "changed."
        )


    seen_hashes = set()


    sentence_count = 0


    for row_index, row in enumerate(
        rows
    ):

        p_hash = row[
            "profile_hash"
        ]


        if p_hash in seen_hashes:

            raise RuntimeError(
                f"Duplicate registry "
                f"profile hash: {p_hash}"
            )


        seen_hashes.add(
            p_hash
        )


        sentences = row[
            "sentences"
        ]


        sentence_hashes = row[
            "sentence_sha256"
        ]


        if not isinstance(
            sentences,
            list,
        ):

            raise RuntimeError(
                f"Registry sentences are not "
                f"a list for row {row_index}"
            )


        if (
            len(
                sentences
            )
            !=
            int(
                row[
                    "profile_sentence_count"
                ]
            )
        ):

            raise RuntimeError(
                f"Sentence count mismatch "
                f"in registry row {row_index}"
            )


        if (
            len(
                sentence_hashes
            )
            !=
            len(
                sentences
            )
        ):

            raise RuntimeError(
                f"Sentence SHA count mismatch "
                f"in registry row {row_index}"
            )


        for (
            sentence,
            recorded_sha,
        ) in zip(
            sentences,
            sentence_hashes,
        ):

            actual_sha = hashlib.sha256(
                sentence.encode(
                    "utf-8"
                )
            ).hexdigest()


            if (
                actual_sha
                !=
                recorded_sha
            ):

                raise RuntimeError(
                    f"Sentence SHA mismatch "
                    f"in registry row "
                    f"{row_index}"
                )


        sentence_count += (
            len(
                sentences
            )
        )


    if (
        sentence_count
        !=
        EXPECTED_SENTENCE_COUNT
    ):

        raise RuntimeError(
            "Registry sentence count changed: "
            f"{sentence_count}"
        )


    return rows


# ============================================================
# Index construction
# ============================================================

def build_indices(
    registry_rows,
):

    profile_rows = []

    sentence_rows = []

    flat_sentences = []


    sentence_cursor = 0


    for profile_row, row in enumerate(
        registry_rows
    ):

        sentences = row[
            "sentences"
        ]


        sentence_hashes = row[
            "sentence_sha256"
        ]


        start = (
            sentence_cursor
        )


        for sentence_position, (
            sentence,
            sentence_sha,
        ) in enumerate(
            zip(
                sentences,
                sentence_hashes,
            )
        ):

            sentence_rows.append(
                {
                    "sentence_row":
                        sentence_cursor,

                    "profile_row":
                        profile_row,

                    "profile_hash":
                        row[
                            "profile_hash"
                        ],

                    "source_split":
                        row[
                            "source_split"
                        ],

                    "sentence_position":
                        sentence_position,

                    "sentence_sha256":
                        sentence_sha,
                }
            )


            flat_sentences.append(
                sentence
            )


            sentence_cursor += 1


        profile_rows.append(
            {
                "profile_row":
                    profile_row,

                "profile_hash":
                    row[
                        "profile_hash"
                    ],

                "source_split":
                    row[
                        "source_split"
                    ],

                "official_split":
                    row[
                        "official_split"
                    ],

                "sentence_start":
                    start,

                "sentence_count":
                    len(
                        sentences
                    ),

                "sentence_end_exclusive":
                    sentence_cursor,
            }
        )


    if (
        len(
            profile_rows
        )
        !=
        EXPECTED_PROFILE_COUNT
    ):

        raise RuntimeError(
            "Profile index count failure"
        )


    if (
        len(
            sentence_rows
        )
        !=
        EXPECTED_SENTENCE_COUNT
    ):

        raise RuntimeError(
            "Sentence index count failure"
        )


    if (
        len(
            flat_sentences
        )
        !=
        EXPECTED_SENTENCE_COUNT
    ):

        raise RuntimeError(
            "Flattened sentence count failure"
        )


    return (
        profile_rows,
        sentence_rows,
        flat_sentences,
    )


def tsv_text(
    rows,
    columns,
):

    buffer = io.StringIO()


    writer = csv.DictWriter(
        buffer,
        delimiter="\t",
        lineterminator="\n",
        fieldnames=columns,
    )


    writer.writeheader()


    for row in rows:

        writer.writerow(
            {
                column:
                    row[
                        column
                    ]
                for column
                in columns
            }
        )


    return buffer.getvalue()


# ============================================================
# Model reconstruction
# ============================================================

def reconstruct_seed_model(
    seed,
    checkpoint_lock,
    TeacherClass,
    Stage2Class,
):

    seed_lock = (
        checkpoint_lock[
            "seeds"
        ][
            str(
                seed
            )
        ]
    )


    role_info = {}


    for role in [
        "full",
        "teacher",
        "gate",
    ]:

        if role not in seed_lock:

            raise RuntimeError(
                f"Checkpoint lock has no "
                f"{role} artifact "
                f"for seed {seed}"
            )


        item = seed_lock[
            role
        ]


        path = Path(
            item[
                "path"
            ]
        )


        locked_sha = item[
            "sha256"
        ]


        if not path.exists():

            raise RuntimeError(
                f"Missing locked {role} "
                f"checkpoint for seed "
                f"{seed}: {path}"
            )


        actual_sha = sha256_path(
            path
        )


        if (
            actual_sha
            !=
            locked_sha
        ):

            raise RuntimeError(
                f"{role} checkpoint SHA "
                f"mismatch for seed {seed}"
            )


        role_info[
            role
        ] = {
            "path":
                path,

            "sha256":
                actual_sha,
        }


    full_ckpt = load_checkpoint(
        role_info[
            "full"
        ][
            "path"
        ]
    )


    teacher_ckpt = load_checkpoint(
        role_info[
            "teacher"
        ][
            "path"
        ]
    )


    gate_ckpt = load_checkpoint(
        role_info[
            "gate"
        ][
            "path"
        ]
    )


    if (
        full_ckpt.get(
            "seed"
        )
        !=
        seed
    ):

        raise RuntimeError(
            f"FULL seed mismatch: "
            f"expected {seed}"
        )


    if (
        teacher_ckpt.get(
            "seed"
        )
        !=
        seed
    ):

        raise RuntimeError(
            f"Teacher seed mismatch: "
            f"expected {seed}"
        )


    if (
        gate_ckpt.get(
            "seed"
        )
        not in (
            None,
            seed,
        )
    ):

        raise RuntimeError(
            f"Gate seed mismatch: "
            f"expected {seed}"
        )


    full_args = args_to_dict(
        full_ckpt.get(
            "args"
        )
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


    if not exact_path(
        full_args.get(
            "teacher_checkpoint"
        ),
        role_info[
            "teacher"
        ][
            "path"
        ],
    ):

        raise RuntimeError(
            f"FULL teacher provenance "
            f"mismatch for seed {seed}"
        )


    if not exact_path(
        full_args.get(
            "gate_checkpoint"
        ),
        role_info[
            "gate"
        ][
            "path"
        ],
    ):

        raise RuntimeError(
            f"FULL gate provenance "
            f"mismatch for seed {seed}"
        )


    # --------------------------------------------------------
    # Stage-1 reconstruction
    # --------------------------------------------------------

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
            ),
        ],
    )


    teacher = TeacherClass(
        **teacher_kwargs
    )


    teacher_load = strict_load(
        teacher,
        teacher_ckpt[
            "model_state_dict"
        ],
    )


    teacher.eval()


    # --------------------------------------------------------
    # Stage-2 reconstruction
    # --------------------------------------------------------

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


    gate_load = strict_load(
        model,
        gate_ckpt[
            "model_state_dict"
        ],
    )


    full_state = full_ckpt[
        "model_state_dict"
    ]


    if (
        len(
            full_state
        )
        !=
        EXPECTED_FULL_STATE_KEYS
    ):

        raise RuntimeError(
            f"Unexpected FULL state key "
            f"count seed {seed}: "
            f"{len(full_state)}"
        )


    full_load = strict_load(
        model,
        full_state,
    )


    loaded_state = (
        model.state_dict()
    )


    if (
        set(
            loaded_state
        )
        !=
        set(
            full_state
        )
    ):

        raise RuntimeError(
            f"Loaded FULL key-set "
            f"mismatch seed {seed}"
        )


    mismatch_keys = []


    for key in sorted(
        full_state
    ):

        left = loaded_state[
            key
        ]

        right = full_state[
            key
        ]


        if not tensor_exact(
            left,
            right,
        ):

            mismatch_keys.append(
                key
            )


    if mismatch_keys:

        raise RuntimeError(
            f"Loaded FULL tensor mismatch "
            f"seed {seed}: "
            f"{mismatch_keys[:20]}"
        )


    model.eval()


    if hasattr(
        model,
        "frozen_eval",
    ):

        model.frozen_eval()


    # --------------------------------------------------------
    # Required fixed architecture contract
    # --------------------------------------------------------

    if int(
        teacher_kwargs[
            "num_persona_classes"
        ]
    ) != EXPECTED_KP:

        raise RuntimeError(
            f"Kp mismatch seed {seed}"
        )


    if int(
        teacher_kwargs[
            "rep_dim"
        ]
    ) != EXPECTED_PERSONA_DIM:

        raise RuntimeError(
            f"Persona dim mismatch "
            f"seed {seed}"
        )


    if int(
        stage2_kwargs[
            "rep_dim"
        ]
    ) != EXPECTED_PERSONA_DIM:

        raise RuntimeError(
            f"Stage2 rep_dim mismatch "
            f"seed {seed}"
        )


    model_name = (
        teacher_kwargs[
            "model_name"
        ]
    )


    # max_length must come from recorded
    # checkpoint configuration. Never guess.
    (
        max_length,
        max_length_sources,
    ) = resolve_required_scalar(
        "max_length",
        [
            (
                "teacher_checkpoint_args",
                teacher_args,
            ),
            (
                "gate_checkpoint_args",
                gate_args,
            ),
            (
                "full_checkpoint_args",
                full_args,
            ),
        ],
    )


    max_length = int(
        max_length
    )


    if max_length <= 0:

        raise RuntimeError(
            f"Invalid max_length "
            f"for seed {seed}: "
            f"{max_length}"
        )


    return {
        "model":
            model,

        "teacher":
            teacher,

        "teacher_kwargs":
            teacher_kwargs,

        "teacher_provenance":
            teacher_provenance,

        "teacher_signature":
            teacher_signature,

        "stage2_kwargs":
            stage2_kwargs,

        "stage2_provenance":
            stage2_provenance,

        "stage2_signature":
            stage2_signature,

        "teacher_load":
            teacher_load,

        "gate_load":
            gate_load,

        "full_load":
            full_load,

        "artifact_info":
            role_info,

        "model_name":
            str(
                model_name
            ),

        "max_length":
            max_length,

        "max_length_sources":
            max_length_sources,
    }


# ============================================================
# Extraction
# ============================================================

def extract_seed(
    seed,
    runtime,
    flat_sentences,
    profile_rows,
    seed_dir,
):

    model = runtime[
        "model"
    ].to(
        DEVICE
    )


    teacher = runtime[
        "teacher"
    ].to(
        DEVICE
    )


    tokenizer = (
        AutoTokenizer
        .from_pretrained(
            runtime[
                "model_name"
            ],
            local_files_only=True,
        )
    )


    max_length = runtime[
        "max_length"
    ]


    # --------------------------------------------------------
    # Token-length audit before truncation
    # --------------------------------------------------------

    token_lengths = []


    for start in range(
        0,
        len(
            flat_sentences
        ),
        512,
    ):

        chunk = flat_sentences[
            start:
            start + 512
        ]


        encoded_lengths = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_length=True,
        )[
            "length"
        ]


        token_lengths.extend(
            int(
                value
            )
            for value in encoded_lengths
        )


    if (
        len(
            token_lengths
        )
        !=
        EXPECTED_SENTENCE_COUNT
    ):

        raise RuntimeError(
            f"Token-length audit count "
            f"failure seed {seed}"
        )


    truncated_sentence_count = sum(
        1
        for length in token_lengths
        if length > max_length
    )


    max_observed_tokens = max(
        token_lengths
    )


    # --------------------------------------------------------
    # Allocate raw sentence z_p bank
    # --------------------------------------------------------

    sentence_zp = np.empty(
        (
            EXPECTED_SENTENCE_COUNT,
            EXPECTED_PERSONA_DIM,
        ),
        dtype=np.float32,
    )


    first_batch_runtime_check = None


    # --------------------------------------------------------
    # Batched deterministic inference
    # --------------------------------------------------------

    with torch.inference_mode():

        for batch_start in range(
            0,
            EXPECTED_SENTENCE_COUNT,
            BATCH_SIZE,
        ):

            batch_end = min(
                batch_start
                +
                BATCH_SIZE,
                EXPECTED_SENTENCE_COUNT,
            )


            batch_sentences = (
                flat_sentences[
                    batch_start:
                    batch_end
                ]
            )


            encoded = tokenizer(
                batch_sentences,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )


            input_ids = (
                encoded[
                    "input_ids"
                ]
                .to(
                    DEVICE
                )
            )


            attention_mask = (
                encoded[
                    "attention_mask"
                ]
                .to(
                    DEVICE
                )
            )


            output = model(
                input_ids,
                attention_mask,
            )


            if "z_p" not in output:

                raise RuntimeError(
                    f"Stage2 forward has no "
                    f"z_p output seed {seed}"
                )


            z_p = output[
                "z_p"
            ]


            if tuple(
                z_p.shape
            ) != (
                batch_end
                -
                batch_start,
                EXPECTED_PERSONA_DIM,
            ):

                raise RuntimeError(
                    f"Unexpected z_p shape "
                    f"seed {seed}, "
                    f"batch {batch_start}: "
                    f"{tuple(z_p.shape)}"
                )


            if not torch.isfinite(
                z_p
            ).all():

                raise RuntimeError(
                    f"Non-finite z_p "
                    f"seed {seed}, "
                    f"batch {batch_start}"
                )


            # ------------------------------------------------
            # On first batch prove again that the forward
            # z_p equals the frozen teacher path exactly.
            # Also prove repeated forward is exact.
            # ------------------------------------------------

            if (
                first_batch_runtime_check
                is None
            ):

                h_direct = (
                    teacher.encode(
                        input_ids,
                        attention_mask,
                    )
                )


                z_p_direct = (
                    teacher
                    .persona_subspace(
                        h_direct
                    )
                )


                if not tensor_exact(
                    z_p,
                    z_p_direct,
                ):

                    raise RuntimeError(
                        f"Forward z_p != "
                        f"teacher Wp(E(x)) "
                        f"for seed {seed}"
                    )


                output_repeat = model(
                    input_ids,
                    attention_mask,
                )


                z_p_repeat = (
                    output_repeat[
                        "z_p"
                    ]
                )


                if not tensor_exact(
                    z_p,
                    z_p_repeat,
                ):

                    raise RuntimeError(
                        f"Repeated z_p forward "
                        f"is not exact for "
                        f"seed {seed}"
                    )


                first_batch_runtime_check = {
                    "forward_zp_equals_teacher_path_exact":
                        True,

                    "repeated_first_batch_zp_exact":
                        True,

                    "first_batch_size":
                        int(
                            z_p.shape[
                                0
                            ]
                        ),

                    "first_batch_input_shape":
                        list(
                            input_ids.shape
                        ),
                }


            sentence_zp[
                batch_start:
                batch_end
            ] = (
                z_p
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )


            if (
                batch_start
                %
                (
                    BATCH_SIZE
                    * 50
                )
                ==
                0
            ):

                print(
                    f"seed={seed} "
                    f"encoded="
                    f"{batch_end}/"
                    f"{EXPECTED_SENTENCE_COUNT}",
                    flush=True,
                )


    # --------------------------------------------------------
    # Raw sentence bank sanity
    # --------------------------------------------------------

    if sentence_zp.shape != (
        EXPECTED_SENTENCE_COUNT,
        EXPECTED_PERSONA_DIM,
    ):

        raise RuntimeError(
            f"Sentence bank shape failure "
            f"seed {seed}"
        )


    if not np.isfinite(
        sentence_zp
    ).all():

        raise RuntimeError(
            f"Non-finite sentence bank "
            f"seed {seed}"
        )


    # --------------------------------------------------------
    # Profile mean + L2 normalization
    # --------------------------------------------------------

    profile_mean = np.empty(
        (
            EXPECTED_PROFILE_COUNT,
            EXPECTED_PERSONA_DIM,
        ),
        dtype=np.float32,
    )


    profile_l2 = np.empty(
        (
            EXPECTED_PROFILE_COUNT,
            EXPECTED_PERSONA_DIM,
        ),
        dtype=np.float32,
    )


    pre_norm_values = []


    for row in profile_rows:

        profile_row = int(
            row[
                "profile_row"
            ]
        )


        start = int(
            row[
                "sentence_start"
            ]
        )


        end = int(
            row[
                "sentence_end_exclusive"
            ]
        )


        count = int(
            row[
                "sentence_count"
            ]
        )


        if (
            end
            -
            start
            !=
            count
        ):

            raise RuntimeError(
                f"Profile slice mismatch "
                f"row {profile_row}"
            )


        block = torch.from_numpy(
            sentence_zp[
                start:
                end
            ]
        )


        mean = block.mean(
            dim=0
        )


        pre_norm = torch.linalg.vector_norm(
            mean.float(),
            ord=2,
        )


        if not torch.isfinite(
            pre_norm
        ):

            raise RuntimeError(
                f"Non-finite profile mean "
                f"norm seed {seed}, "
                f"profile {profile_row}"
            )


        if float(
            pre_norm.item()
        ) <= 1e-12:

            raise RuntimeError(
                f"Near-zero profile mean "
                f"seed {seed}, "
                f"profile {profile_row}"
            )


        normalized = F.normalize(
            mean,
            p=2,
            dim=0,
            eps=1e-12,
        )


        profile_mean[
            profile_row
        ] = (
            mean
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )


        profile_l2[
            profile_row
        ] = (
            normalized
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )


        pre_norm_values.append(
            float(
                pre_norm.item()
            )
        )


    if not np.isfinite(
        profile_mean
    ).all():

        raise RuntimeError(
            f"Non-finite profile means "
            f"seed {seed}"
        )


    if not np.isfinite(
        profile_l2
    ).all():

        raise RuntimeError(
            f"Non-finite normalized profiles "
            f"seed {seed}"
        )


    profile_norms = np.linalg.norm(
        profile_l2.astype(
            np.float64
        ),
        axis=1,
    )


    max_unit_error = float(
        np.max(
            np.abs(
                profile_norms
                -
                1.0
            )
        )
    )


    if not np.allclose(
        profile_norms,
        np.ones_like(
            profile_norms
        ),
        atol=1e-5,
        rtol=1e-5,
    ):

        raise RuntimeError(
            f"Profile L2 normalization "
            f"failure seed {seed}; "
            f"max_error="
            f"{max_unit_error}"
        )


    # --------------------------------------------------------
    # Split-specific bank sanity
    # --------------------------------------------------------

    split_norm_stats = {}


    for split_name in [
        "SOURCE_TRAIN",
        "SOURCE_DEV",
        "SOURCE_TEST",
    ]:

        indices = [
            int(
                row[
                    "profile_row"
                ]
            )
            for row in profile_rows
            if row[
                "source_split"
            ]
            ==
            split_name
        ]


        if (
            len(
                indices
            )
            !=
            EXPECTED_SPLIT_COUNTS[
                split_name
            ]
        ):

            raise RuntimeError(
                f"Profile split count "
                f"failure seed {seed}, "
                f"{split_name}"
            )


        norms = profile_norms[
            indices
        ]


        split_norm_stats[
            split_name
        ] = {
            "profiles":
                len(
                    indices
                ),

            "min_l2_norm":
                float(
                    np.min(
                        norms
                    )
                ),

            "max_l2_norm":
                float(
                    np.max(
                        norms
                    )
                ),

            "mean_l2_norm":
                float(
                    np.mean(
                        norms
                    )
                ),
        }


    # --------------------------------------------------------
    # Save arrays
    # --------------------------------------------------------

    seed_dir.mkdir(
        parents=True,
        exist_ok=False,
    )


    sentence_path = (
        seed_dir
        / "sentence_zp_raw.npy"
    )


    profile_mean_path = (
        seed_dir
        / "profile_zp_mean_raw.npy"
    )


    profile_l2_path = (
        seed_dir
        / "profile_zp_l2.npy"
    )


    atomic_save_npy(
        sentence_path,
        sentence_zp,
    )


    atomic_save_npy(
        profile_mean_path,
        profile_mean,
    )


    atomic_save_npy(
        profile_l2_path,
        profile_l2,
    )


    # --------------------------------------------------------
    # Read-back integrity
    # --------------------------------------------------------

    sentence_reload = np.load(
        sentence_path,
        allow_pickle=False,
        mmap_mode="r",
    )


    mean_reload = np.load(
        profile_mean_path,
        allow_pickle=False,
        mmap_mode="r",
    )


    l2_reload = np.load(
        profile_l2_path,
        allow_pickle=False,
        mmap_mode="r",
    )


    if sentence_reload.shape != (
        EXPECTED_SENTENCE_COUNT,
        EXPECTED_PERSONA_DIM,
    ):

        raise RuntimeError(
            f"Read-back sentence shape "
            f"failure seed {seed}"
        )


    if mean_reload.shape != (
        EXPECTED_PROFILE_COUNT,
        EXPECTED_PERSONA_DIM,
    ):

        raise RuntimeError(
            f"Read-back mean shape "
            f"failure seed {seed}"
        )


    if l2_reload.shape != (
        EXPECTED_PROFILE_COUNT,
        EXPECTED_PERSONA_DIM,
    ):

        raise RuntimeError(
            f"Read-back profile shape "
            f"failure seed {seed}"
        )


    if (
        sentence_reload.dtype
        !=
        np.float32
        or
        mean_reload.dtype
        !=
        np.float32
        or
        l2_reload.dtype
        !=
        np.float32
    ):

        raise RuntimeError(
            f"Read-back dtype failure "
            f"seed {seed}"
        )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "status":
            "PASS",

        "seed":
            seed,

        "device":
            str(
                DEVICE
            ),

        "torch_num_threads":
            TORCH_NUM_THREADS,

        "batch_size":
            BATCH_SIZE,

        "model_name":
            runtime[
                "model_name"
            ],

        "max_length":
            max_length,

        "max_length_sources":
            runtime[
                "max_length_sources"
            ],

        "token_length_audit": {
            "sentences":
                len(
                    token_lengths
                ),

            "min_tokens":
                int(
                    min(
                        token_lengths
                    )
                ),

            "max_tokens":
                int(
                    max_observed_tokens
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

            "sentences_exceeding_max_length":
                int(
                    truncated_sentence_count
                ),
        },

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
            for role, info in runtime[
                "artifact_info"
            ].items()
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
                    key:
                        str(
                            value
                        )
                    for key, value
                    in runtime[
                        "teacher_kwargs"
                    ].items()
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
                    key:
                        (
                            "<PersonaSubspaceModel>"
                            if key
                            ==
                            "teacher"
                            else
                            str(
                                value
                            )
                        )
                    for key, value
                    in runtime[
                        "stage2_kwargs"
                    ].items()
                },
        },

        "strict_load": {
            "teacher":
                runtime[
                    "teacher_load"
                ],

            "gate":
                runtime[
                    "gate_load"
                ],

            "full":
                runtime[
                    "full_load"
                ],
        },

        "runtime_check":
            first_batch_runtime_check,

        "representations": {
            "sentence_zp_raw": {
                "shape":
                    list(
                        sentence_zp.shape
                    ),

                "dtype":
                    str(
                        sentence_zp.dtype
                    ),

                "path":
                    str(
                        sentence_path
                    ),

                "sha256":
                    sha256_path(
                        sentence_path
                    ),
            },

            "profile_zp_mean_raw": {
                "shape":
                    list(
                        profile_mean.shape
                    ),

                "dtype":
                    str(
                        profile_mean.dtype
                    ),

                "path":
                    str(
                        profile_mean_path
                    ),

                "sha256":
                    sha256_path(
                        profile_mean_path
                    ),
            },

            "profile_zp_l2": {
                "shape":
                    list(
                        profile_l2.shape
                    ),

                "dtype":
                    str(
                        profile_l2.dtype
                    ),

                "path":
                    str(
                        profile_l2_path
                    ),

                "sha256":
                    sha256_path(
                        profile_l2_path
                    ),
            },
        },

        "aggregation": {
            "sentence_representation":
                "Stage2GatedTeacher.forward(...)[z_p]",

            "profile_mean":
                (
                    "arithmetic mean of all "
                    "registered sentence-level "
                    "raw z_p vectors"
                ),

            "profile_post_aggregation":
                (
                    "torch.nn.functional.normalize("
                    "mean,p=2,dim=0,eps=1e-12)"
                ),

            "pre_normalization_norm_min":
                float(
                    min(
                        pre_norm_values
                    )
                ),

            "pre_normalization_norm_max":
                float(
                    max(
                        pre_norm_values
                    )
                ),

            "pre_normalization_norm_mean":
                float(
                    sum(
                        pre_norm_values
                    )
                    /
                    len(
                        pre_norm_values
                    )
                ),

            "normalized_max_unit_norm_error":
                max_unit_error,
        },

        "split_norm_stats":
            split_norm_stats,

        "safety": {
            "training_performed":
                False,

            "backward_called":
                False,

            "optimizer_created":
                False,

            "dialogue_history_used":
                False,

            "target_response_used":
                False,

            "DailyDialog_used":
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
    # 1. No overwrite of final/staging artifacts
    # --------------------------------------------------------

    if BANK_FINAL.exists():

        raise RuntimeError(
            "Final C2 persona bank already "
            f"exists: {BANK_FINAL}"
        )


    if BANK_STAGING.exists():

        raise RuntimeError(
            "A C2 persona-bank staging directory "
            f"already exists: {BANK_STAGING}\n"
            "Inspect it before any retry. "
            "It will not be overwritten."
        )


    existing_metadata = [
        str(
            path
        )
        for path in FINAL_METADATA_OUTPUTS
        if path.exists()
    ]


    if existing_metadata:

        raise RuntimeError(
            "Refusing to overwrite existing "
            "C2.01 V001 final metadata:\n"
            +
            "\n".join(
                existing_metadata
            )
        )


    # --------------------------------------------------------
    # 2. Verify upstream sources and locks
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


    checkpoint_lock_sha = (
        verify_file(
            CHECKPOINT_LOCK_JSON,
            EXPECTED_CHECKPOINT_LOCK_JSON_SHA,
            "C1.04A checkpoint lock JSON",
        )
    )


    registry_sha = verify_file(
        REGISTRY,
        EXPECTED_REGISTRY_SHA,
        "C2.00 registry",
    )


    registry_lock_sha = (
        verify_file(
            REGISTRY_LOCK_JSON,
            EXPECTED_REGISTRY_LOCK_JSON_SHA,
            "C2.00 registry lock JSON",
        )
    )


    registry_decision_sha = (
        verify_file(
            REGISTRY_DECISION,
            EXPECTED_REGISTRY_DECISION_SHA,
            "C2.00 registry decision",
        )
    )


    if (
        "FINAL=PASS"
        not in
        REGISTRY_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C2.00 registry decision "
            "is not PASS"
        )


    registry_lock = json.loads(
        REGISTRY_LOCK_JSON.read_text(
            encoding="utf-8"
        )
    )


    if (
        registry_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "C2.00 registry lock "
            "is not LOCKED_PASS"
        )


    if (
        int(
            registry_lock[
                "profile_count"
            ]
        )
        !=
        EXPECTED_PROFILE_COUNT
    ):

        raise RuntimeError(
            "C2.00 locked profile count "
            "changed"
        )


    checkpoint_lock = json.loads(
        CHECKPOINT_LOCK_JSON.read_text(
            encoding="utf-8"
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
            "Canonical checkpoint lock "
            "is not PASS"
        )


    for seed in EXPECTED_SEEDS:

        if (
            str(
                seed
            )
            not in
            checkpoint_lock[
                "seeds"
            ]
        ):

            raise RuntimeError(
                f"Checkpoint lock missing "
                f"seed {seed}"
            )


    # --------------------------------------------------------
    # 3. Import exact verified canonical sources
    # --------------------------------------------------------

    sys.path.insert(
        0,
        str(
            TRAINING
        ),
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
            "Imported Stage1 source path "
            "does not match locked source."
        )


    if (
        Path(
            stage2.__file__
        ).resolve()
        !=
        STAGE2_SOURCE.resolve()
    ):

        raise RuntimeError(
            "Imported Stage2 source path "
            "does not match locked source."
        )


    TeacherClass = (
        stage1
        .PersonaSubspaceModel
    )


    Stage2Class = (
        stage2
        .Stage2GatedTeacher
    )


    # Exact runtime API check already validated
    # in C1.04A4.
    forward_signature = str(
        inspect.signature(
            Stage2Class.forward
        )
    )


    if (
        forward_signature
        !=
        "(self, input_ids, attention_mask)"
    ):

        raise RuntimeError(
            "Stage2 forward signature "
            "changed unexpectedly: "
            f"{forward_signature}"
        )


    # --------------------------------------------------------
    # 4. Load frozen persona registry + deterministic indices
    # --------------------------------------------------------

    registry_rows = (
        load_registry()
    )


    (
        profile_rows,
        sentence_rows,
        flat_sentences,
    ) = build_indices(
        registry_rows
    )


    # --------------------------------------------------------
    # 5. Create staging directory
    # --------------------------------------------------------

    BANK_STAGING.mkdir(
        parents=True,
        exist_ok=False,
    )


    profile_index_path = (
        BANK_STAGING
        / "profile_index.tsv"
    )


    sentence_index_path = (
        BANK_STAGING
        / "sentence_index.tsv"
    )


    profile_index_text = tsv_text(
        profile_rows,
        [
            "profile_row",
            "profile_hash",
            "source_split",
            "official_split",
            "sentence_start",
            "sentence_count",
            "sentence_end_exclusive",
        ],
    )


    sentence_index_text = tsv_text(
        sentence_rows,
        [
            "sentence_row",
            "profile_row",
            "profile_hash",
            "source_split",
            "sentence_position",
            "sentence_sha256",
        ],
    )


    atomic_write_text(
        profile_index_path,
        profile_index_text,
    )


    atomic_write_text(
        sentence_index_path,
        sentence_index_text,
    )


    # --------------------------------------------------------
    # 6. Extract each seed sequentially
    # --------------------------------------------------------

    seed_results = []


    model_names = set()

    max_lengths = set()


    for seed in EXPECTED_SEEDS:

        print(
            ""
        )

        print(
            "=" * 100
        )

        print(
            f"EXTRACTING SEED {seed}"
        )

        print(
            "=" * 100,
            flush=True,
        )


        runtime = reconstruct_seed_model(
            seed,
            checkpoint_lock,
            TeacherClass,
            Stage2Class,
        )


        model_names.add(
            runtime[
                "model_name"
            ]
        )


        max_lengths.add(
            runtime[
                "max_length"
            ]
        )


        seed_dir = (
            BANK_STAGING
            / f"seed{seed}"
        )


        seed_result = extract_seed(
            seed,
            runtime,
            flat_sentences,
            profile_rows,
            seed_dir,
        )


        seed_results.append(
            seed_result
        )


        print(
            f"seed={seed} STATUS=PASS",
            flush=True,
        )


        # Explicitly release large objects
        del runtime

        gc.collect()


    # --------------------------------------------------------
    # 7. Cross-seed runtime consistency
    # --------------------------------------------------------

    if len(
        model_names
    ) != 1:

        raise RuntimeError(
            "Model name differs across "
            f"canonical seeds: {model_names}"
        )


    if len(
        max_lengths
    ) != 1:

        raise RuntimeError(
            "max_length differs across "
            f"canonical seeds: {max_lengths}"
        )


    common_model_name = next(
        iter(
            model_names
        )
    )


    common_max_length = next(
        iter(
            max_lengths
        )
    )


    # --------------------------------------------------------
    # 8. Bank manifest
    # --------------------------------------------------------

    manifest = {
        "status":
            "PASS",

        "version":
            "C2.01_V001",

        "device":
            str(
                DEVICE
            ),

        "batch_size":
            BATCH_SIZE,

        "torch_num_threads":
            TORCH_NUM_THREADS,

        "model_name":
            common_model_name,

        "max_length":
            common_max_length,

        "dimensions": {
            "hidden":
                EXPECTED_HIDDEN_DIM,

            "persona":
                EXPECTED_PERSONA_DIM,
        },

        "counts": {
            "profiles":
                EXPECTED_PROFILE_COUNT,

            "sentences":
                EXPECTED_SENTENCE_COUNT,

            "SOURCE_TRAIN_profiles":
                EXPECTED_SPLIT_COUNTS[
                    "SOURCE_TRAIN"
                ],

            "SOURCE_DEV_profiles":
                EXPECTED_SPLIT_COUNTS[
                    "SOURCE_DEV"
                ],

            "SOURCE_TEST_profiles":
                EXPECTED_SPLIT_COUNTS[
                    "SOURCE_TEST"
                ],
        },

        "upstream": {
            "registry": {
                "path":
                    str(
                        REGISTRY
                    ),

                "sha256":
                    registry_sha,
            },

            "registry_lock": {
                "path":
                    str(
                        REGISTRY_LOCK_JSON
                    ),

                "sha256":
                    registry_lock_sha,
            },

            "checkpoint_lock": {
                "path":
                    str(
                        CHECKPOINT_LOCK_JSON
                    ),

                "sha256":
                    checkpoint_lock_sha,
            },

            "stage1_source": {
                "path":
                    str(
                        STAGE1_SOURCE
                    ),

                "sha256":
                    stage1_sha,
            },

            "stage2_source": {
                "path":
                    str(
                        STAGE2_SOURCE
                    ),

                "sha256":
                    stage2_sha,
            },
        },

        "index_artifacts": {
            "profile_index": {
                "path":
                    "profile_index.tsv",

                "sha256":
                    sha256_path(
                        profile_index_path
                    ),
            },

            "sentence_index": {
                "path":
                    "sentence_index.tsv",

                "sha256":
                    sha256_path(
                        sentence_index_path
                    ),
            },
        },

        "seeds": {},

        "representation_contract": {
            "sentence_input":
                (
                    "exact registered PersonaChat "
                    "`your persona` sentence"
                ),

            "sentence_encoding":
                "independent",

            "sentence_zp":
                (
                    "Stage2GatedTeacher.forward("
                    "input_ids,attention_mask)['z_p']"
                ),

            "profile_mean":
                (
                    "arithmetic mean of raw "
                    "sentence-level z_p"
                ),

            "profile_final":
                (
                    "L2Norm(profile mean, eps=1e-12)"
                ),

            "cross_seed_mixing":
                "PROHIBITED",
        },

        "safety": {
            "training_performed":
                False,

            "optimizer_created":
                False,

            "backward_called":
                False,

            "dialogue_history_used":
                False,

            "target_response_used":
                False,

            "DailyDialog_used":
                False,

            "SOURCE_TEST_responses_used":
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
            str(
                seed
            )
        ] = {
            "metadata_path":
                (
                    f"seed{seed}/"
                    "metadata.json"
                ),

            "metadata_sha256":
                result[
                    "metadata_sha256"
                ],

            "sentence_zp_raw_sha256":
                metadata[
                    "representations"
                ][
                    "sentence_zp_raw"
                ][
                    "sha256"
                ],

            "profile_zp_mean_raw_sha256":
                metadata[
                    "representations"
                ][
                    "profile_zp_mean_raw"
                ][
                    "sha256"
                ],

            "profile_zp_l2_sha256":
                metadata[
                    "representations"
                ][
                    "profile_zp_l2"
                ][
                    "sha256"
                ],

            "normalized_max_unit_norm_error":
                metadata[
                    "aggregation"
                ][
                    "normalized_max_unit_norm_error"
                ],

            "sentences_exceeding_max_length":
                metadata[
                    "token_length_audit"
                ][
                    "sentences_exceeding_max_length"
                ],
        }


    bank_manifest_path = (
        BANK_STAGING
        / "BANK_MANIFEST_V001.json"
    )


    atomic_write_json(
        bank_manifest_path,
        manifest,
    )


    bank_manifest_sha = (
        sha256_path(
            bank_manifest_path
        )
    )


    # --------------------------------------------------------
    # 9. Final staging audit before promotion
    # --------------------------------------------------------

    required_relative_files = [
        Path(
            "profile_index.tsv"
        ),

        Path(
            "sentence_index.tsv"
        ),

        Path(
            "BANK_MANIFEST_V001.json"
        ),
    ]


    for seed in EXPECTED_SEEDS:

        required_relative_files.extend(
            [
                Path(
                    f"seed{seed}/"
                    "sentence_zp_raw.npy"
                ),

                Path(
                    f"seed{seed}/"
                    "profile_zp_mean_raw.npy"
                ),

                Path(
                    f"seed{seed}/"
                    "profile_zp_l2.npy"
                ),

                Path(
                    f"seed{seed}/"
                    "metadata.json"
                ),
            ]
        )


    missing_files = [
        str(
            relative
        )
        for relative
        in required_relative_files
        if not (
            BANK_STAGING
            /
            relative
        ).exists()
    ]


    if missing_files:

        raise RuntimeError(
            "Staging bank missing "
            f"required files: "
            f"{missing_files}"
        )


    # --------------------------------------------------------
    # 10. Promote staging -> final atomically
    # --------------------------------------------------------

    BANK_STAGING.replace(
        BANK_FINAL
    )


    # --------------------------------------------------------
    # 11. Verify promoted bank
    # --------------------------------------------------------

    promoted_manifest = (
        BANK_FINAL
        / "BANK_MANIFEST_V001.json"
    )


    if (
        sha256_path(
            promoted_manifest
        )
        !=
        bank_manifest_sha
    ):

        raise RuntimeError(
            "Bank manifest SHA changed "
            "during promotion"
        )


    # --------------------------------------------------------
    # 12. Audit artifact
    # --------------------------------------------------------

    audit = {
        "status":
            "PASS",

        "version":
            "C2.01_V001",

        "bank_directory":
            str(
                BANK_FINAL
            ),

        "bank_manifest": {
            "path":
                str(
                    promoted_manifest
                ),

            "sha256":
                bank_manifest_sha,
        },

        "profiles":
            EXPECTED_PROFILE_COUNT,

        "sentences":
            EXPECTED_SENTENCE_COUNT,

        "seeds":
            EXPECTED_SEEDS,

        "model_name":
            common_model_name,

        "max_length":
            common_max_length,

        "device":
            str(
                DEVICE
            ),

        "seed_results": {
            str(
                result[
                    "seed"
                ]
            ):
                {
                    "status":
                        "PASS",

                    "sentence_zp_shape":
                        result[
                            "metadata"
                        ][
                            "representations"
                        ][
                            "sentence_zp_raw"
                        ][
                            "shape"
                        ],

                    "profile_zp_mean_shape":
                        result[
                            "metadata"
                        ][
                            "representations"
                        ][
                            "profile_zp_mean_raw"
                        ][
                            "shape"
                        ],

                    "profile_zp_l2_shape":
                        result[
                            "metadata"
                        ][
                            "representations"
                        ][
                            "profile_zp_l2"
                        ][
                            "shape"
                        ],

                    "normalized_max_unit_norm_error":
                        result[
                            "metadata"
                        ][
                            "aggregation"
                        ][
                            "normalized_max_unit_norm_error"
                        ],

                    "sentences_exceeding_max_length":
                        result[
                            "metadata"
                        ][
                            "token_length_audit"
                        ][
                            "sentences_exceeding_max_length"
                        ],

                    "forward_zp_equals_teacher_path_exact":
                        result[
                            "metadata"
                        ][
                            "runtime_check"
                        ][
                            "forward_zp_equals_teacher_path_exact"
                        ],

                    "repeated_first_batch_zp_exact":
                        result[
                            "metadata"
                        ][
                            "runtime_check"
                        ][
                            "repeated_first_batch_zp_exact"
                        ],
                }
            for result in seed_results
        },

        "safety": {
            "training_performed":
                False,

            "backward_called":
                False,

            "optimizer_created":
                False,

            "dialogue_history_used":
                False,

            "target_response_used":
                False,

            "DailyDialog_used":
                False,
        },
    }


    atomic_write_json(
        AUDIT_JSON,
        audit,
    )


    # --------------------------------------------------------
    # 13. Human audit
    # --------------------------------------------------------

    audit_lines = []

    audit_lines.append(
        "C2.01 SOURCE PERSONA BANK EXTRACTION AUDIT"
    )

    audit_lines.append("=" * 100)

    audit_lines.append(
        "STATUS=PASS"
    )

    audit_lines.append("")

    audit_lines.append(
        f"bank_directory={BANK_FINAL}"
    )

    audit_lines.append(
        f"bank_manifest_sha256={bank_manifest_sha}"
    )

    audit_lines.append(
        f"profiles={EXPECTED_PROFILE_COUNT}"
    )

    audit_lines.append(
        f"sentences={EXPECTED_SENTENCE_COUNT}"
    )

    audit_lines.append(
        f"model_name={common_model_name}"
    )

    audit_lines.append(
        f"max_length={common_max_length}"
    )

    audit_lines.append(
        f"device={DEVICE}"
    )

    audit_lines.append("")


    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]


        audit_lines.append(
            f"[SEED {seed}]"
        )

        audit_lines.append(
            "status=PASS"
        )

        audit_lines.append(
            "sentence_zp_shape="
            f"{metadata['representations']['sentence_zp_raw']['shape']}"
        )

        audit_lines.append(
            "profile_mean_shape="
            f"{metadata['representations']['profile_zp_mean_raw']['shape']}"
        )

        audit_lines.append(
            "profile_l2_shape="
            f"{metadata['representations']['profile_zp_l2']['shape']}"
        )

        audit_lines.append(
            "sentences_exceeding_max_length="
            f"{metadata['token_length_audit']['sentences_exceeding_max_length']}"
        )

        audit_lines.append(
            "profile_l2_max_unit_error="
            f"{metadata['aggregation']['normalized_max_unit_norm_error']}"
        )

        audit_lines.append(
            "forward_zp_equals_teacher_path_exact=True"
        )

        audit_lines.append(
            "repeated_first_batch_zp_exact=True"
        )

        audit_lines.append("")


    audit_lines.append(
        "training_performed=False"
    )

    audit_lines.append(
        "dialogue_history_used=False"
    )

    audit_lines.append(
        "target_response_used=False"
    )

    audit_lines.append(
        "DailyDialog_used=False"
    )


    atomic_write_text(
        AUDIT_TXT,
        "\n".join(
            audit_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 14. Protocol lock
    # --------------------------------------------------------

    lock = {
        "status":
            "LOCKED_PASS",

        "version":
            "C2.01_V001",

        "bank_directory":
            str(
                BANK_FINAL
            ),

        "bank_manifest_sha256":
            bank_manifest_sha,

        "registry_sha256":
            registry_sha,

        "checkpoint_lock_sha256":
            checkpoint_lock_sha,

        "seeds":
            EXPECTED_SEEDS,

        "profile_count":
            EXPECTED_PROFILE_COUNT,

        "sentence_count":
            EXPECTED_SENTENCE_COUNT,

        "profile_representation":
            (
                "L2Norm(arithmetic mean of raw "
                "sentence-level canonical FULL z_p)"
            ),

        "matched_seed_rule":
            (
                "For downstream seed s, use "
                "profile_zp_l2 from canonical "
                "persona-bank seed s."
            ),

        "cross_seed_mixing":
            "PROHIBITED",

        "SOURCE_TEST_profile_vectors":
            (
                "May be used as inference conditioning. "
                "SOURCE_TEST responses remain prohibited "
                "from training/model selection."
            ),
    }


    atomic_write_json(
        LOCK_JSON,
        lock,
    )


    lock_lines = []

    lock_lines.append(
        "C2.01 SOURCE PERSONA BANK LOCK"
    )

    lock_lines.append(
        "VERSION=V001"
    )

    lock_lines.append("=" * 100)

    lock_lines.append(
        "FINAL_STATUS=LOCKED_PASS"
    )

    lock_lines.append("")

    lock_lines.append(
        f"bank_directory={BANK_FINAL}"
    )

    lock_lines.append(
        f"bank_manifest_sha256={bank_manifest_sha}"
    )

    lock_lines.append(
        "seeds=42,43,44"
    )

    lock_lines.append(
        "profiles=4743"
    )

    lock_lines.append(
        "sentences=20237"
    )

    lock_lines.append("")

    lock_lines.append(
        "sentence_representation="
        "canonical FULL forward z_p"
    )

    lock_lines.append(
        "profile_representation="
        "L2Norm(mean(sentence_zp_raw))"
    )

    lock_lines.append(
        "persona_dim=128"
    )

    lock_lines.append("")

    lock_lines.append(
        "MATCHED-SEED RULE:"
    )

    lock_lines.append(
        "Downstream model seed 42 -> persona bank seed42"
    )

    lock_lines.append(
        "Downstream model seed 43 -> persona bank seed43"
    )

    lock_lines.append(
        "Downstream model seed 44 -> persona bank seed44"
    )

    lock_lines.append(
        "Cross-seed persona-bank mixing is prohibited."
    )

    lock_lines.append("")

    lock_lines.append(
        "SOURCE_TEST profile vectors may be used "
        "as inference conditions; SOURCE_TEST "
        "responses remain excluded from training "
        "and model selection."
    )


    atomic_write_text(
        LOCK_TXT,
        "\n".join(
            lock_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 15. Decision
    # --------------------------------------------------------

    decision_lines = []

    decision_lines.append(
        "C2.01 SOURCE PERSONA BANK DECISION V001"
    )

    decision_lines.append("=" * 100)

    decision_lines.append(
        "FINAL=PASS"
    )

    decision_lines.append(
        "Canonical source persona banks for seeds "
        "42/43/44 were generated successfully."
    )

    decision_lines.append(
        "Each of 20237 exact PersonaChat profile "
        "sentences was encoded independently."
    )

    decision_lines.append(
        "All 4743 profile vectors were formed by "
        "arithmetic mean followed by L2 normalization."
    )

    decision_lines.append(
        "Sentence-level raw z_p, profile raw means, "
        "and normalized profile z_p were all preserved."
    )

    decision_lines.append(
        "All extraction used matched canonical FULL "
        "checkpoint provenance and strict loading."
    )

    decision_lines.append(
        "No training, dialogue history, target response, "
        "or DailyDialog data was used."
    )

    decision_lines.append("")

    decision_lines.append(
        "NEXT=C2_02_PERSONA_BANK_INTEGRITY_AND_SEED_AUDIT"
    )


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        + "\n",
    )


    # --------------------------------------------------------
    # 16. Console
    # --------------------------------------------------------

    print("")

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "PERSONA BANK SUMMARY"
    )

    print("-" * 100)

    print(
        f"bank_directory={BANK_FINAL}"
    )

    print(
        f"profiles={EXPECTED_PROFILE_COUNT}"
    )

    print(
        f"sentences={EXPECTED_SENTENCE_COUNT}"
    )

    print(
        f"model_name={common_model_name}"
    )

    print(
        f"max_length={common_max_length}"
    )


    for result in seed_results:

        seed = result[
            "seed"
        ]

        metadata = result[
            "metadata"
        ]


        print(
            f"seed={seed} "
            "sentence_shape="
            f"{metadata['representations']['sentence_zp_raw']['shape']} "
            "profile_shape="
            f"{metadata['representations']['profile_zp_l2']['shape']} "
            "truncated_sentences="
            f"{metadata['token_length_audit']['sentences_exceeding_max_length']} "
            "max_unit_error="
            f"{metadata['aggregation']['normalized_max_unit_norm_error']}"
        )


    print("")

    print(
        "bank_manifest_sha256="
        + bank_manifest_sha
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


# ============================================================
# Fail closed
# ============================================================

try:

    main()


except Exception as exc:

    print(
        "C2.01 SOURCE PERSONA BANK EXTRACTION FAILED"
    )

    print(
        f"{type(exc).__name__}: "
        f"{exc}"
    )

    print(
        traceback.format_exc()
    )

    print("")
    print(
        "No final bank lock should be treated "
        "as valid unless FINAL=PASS is produced."
    )

    sys.exit(2)
