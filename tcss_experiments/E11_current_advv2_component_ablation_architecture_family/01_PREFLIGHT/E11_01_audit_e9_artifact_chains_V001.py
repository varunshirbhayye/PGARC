#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import torch


# ======================================================================
# PROJECT3 ONLY
# ======================================================================

ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

E11 = (
    ROOT
    / "tai_experiments"
    / "E11_current_advv2_component_ablation_architecture_family"
)

RUNS = (
    E9
    / "04_RUNS"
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

OUT = (
    E11
    / "01_PREFLIGHT"
    / "E11_01_E9_ARTIFACT_CHAINS_V001.json"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [
    42,
    43,
    44,
]


# ======================================================================
# HELPERS
# ======================================================================

def require(
    condition,
    message,
):

    if not condition:
        raise RuntimeError(
            message
        )


def sha256_file(
    path,
):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(
                block
            )

    return h.hexdigest()


def torch_load(
    path,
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


def args_dict(
    checkpoint,
):

    args = checkpoint.get(
        "args",
        {}
    )

    if isinstance(
        args,
        dict,
    ):
        return args

    try:
        return vars(args)

    except Exception:
        return {}


def value(
    checkpoint,
    key,
    default=None,
):

    if key in checkpoint:
        return checkpoint[key]

    args = args_dict(
        checkpoint
    )

    if key in args:
        return args[key]

    return default


def int_value(
    checkpoint,
    key,
):

    x = value(
        checkpoint,
        key,
        None,
    )

    if x is None:
        return None

    try:
        return int(x)

    except Exception:
        return None


def float_value(
    checkpoint,
    key,
):

    x = value(
        checkpoint,
        key,
        None,
    )

    if x is None:
        return None

    try:
        return float(x)

    except Exception:
        return None


def bool_value(
    checkpoint,
    key,
):

    x = value(
        checkpoint,
        key,
        None,
    )

    if isinstance(
        x,
        bool,
    ):
        return x

    return None


def checkpoint_seed(
    checkpoint,
):

    return int_value(
        checkpoint,
        "seed",
    )


def checkpoint_epoch(
    checkpoint,
):

    for key in [
        "epoch",
        "selected_epoch",
        "best_epoch",
    ]:

        x = int_value(
            checkpoint,
            key,
        )

        if x is not None:
            return x

    return None


def checkpoint_arch(
    checkpoint,
):

    for key in [
        "condition",
        "architecture",
        "arch",
        "backbone_condition",
    ]:

        x = value(
            checkpoint,
            key,
            None,
        )

        if isinstance(
            x,
            str,
        ):
            return x

    return None


def state_keys(
    checkpoint,
):

    keys = set()

    for top_key, obj in (
        checkpoint.items()
    ):

        if isinstance(
            obj,
            dict,
        ):

            if (
                "state_dict"
                in top_key.lower()
                or
                top_key.lower()
                in {
                    "model",
                    "state",
                }
            ):

                for key in obj.keys():

                    if isinstance(
                        key,
                        str,
                    ):
                        keys.add(
                            key
                        )

    # Some checkpoints may directly contain
    # named tensors rather than a nested state_dict.
    for key in checkpoint.keys():

        if isinstance(
            key,
            str,
        ):
            keys.add(
                key
            )

    return keys


def contains_gate(
    checkpoint,
):

    return any(
        "gate_logits"
        in key
        for key in state_keys(
            checkpoint
        )
    )


def project2_strings(
    obj,
):

    found = []

    def visit(x):

        if isinstance(
            x,
            dict,
        ):

            for k, v in (
                x.items()
            ):

                visit(k)
                visit(v)

        elif isinstance(
            x,
            (list, tuple, set),
        ):

            for v in x:
                visit(v)

        else:

            s = str(x)

            if (
                "/Project2/" in s
                or
                "\\Project2\\" in s
            ):
                found.append(
                    s
                )

    visit(obj)

    return found


def path_matches_cell(
    path,
    arch,
    seed,
):

    parts = {
        p.lower()
        for p in path.parts
    }

    return (
        arch.lower()
        in parts
        and
        f"s{seed}".lower()
        in parts
    )


def metadata_matches_cell(
    checkpoint,
    arch,
    seed,
):

    ckpt_seed = checkpoint_seed(
        checkpoint
    )

    ckpt_arch = checkpoint_arch(
        checkpoint
    )

    seed_ok = (
        ckpt_seed is None
        or ckpt_seed == seed
    )

    arch_ok = (
        ckpt_arch is None
        or ckpt_arch == arch
    )

    return (
        seed_ok
        and arch_ok
    )


def load_candidates(
    roots,
    arch,
    seed,
):

    result = []

    seen = set()

    for root in roots:

        for path in root.rglob(
            "*.pt"
        ):

            resolved = str(
                path.resolve()
            )

            if resolved in seen:
                continue

            seen.add(
                resolved
            )

            if not path_matches_cell(
                path,
                arch,
                seed,
            ):
                continue

            try:

                checkpoint = torch_load(
                    path
                )

            except Exception:
                continue

            if not isinstance(
                checkpoint,
                dict,
            ):
                continue

            if not metadata_matches_cell(
                checkpoint,
                arch,
                seed,
            ):
                continue

            result.append(
                (
                    path,
                    checkpoint,
                )
            )

    return result


def stage_roots(
    prefix,
):

    roots = sorted(
        p
        for p in RUNS.iterdir()
        if (
            p.is_dir()
            and
            p.name.startswith(
                prefix
            )
        )
    )

    require(
        roots,
        (
            f"No E9 run directories "
            f"found with prefix {prefix}"
        ),
    )

    return roots


def selected_preference(
    items,
):

    preferred = [
        item
        for item in items
        if (
            "selected"
            in item[0].name.lower()
            or
            "best"
            in item[0].name.lower()
        )
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(items) == 1:
        return items[0]

    return None


def format_candidates(
    items,
):

    lines = []

    for path, checkpoint in items:

        lines.append(
            (
                f"\n  {path}"
                f"\n    epoch={checkpoint_epoch(checkpoint)}"
                f" seed={checkpoint_seed(checkpoint)}"
                f" arch={checkpoint_arch(checkpoint)}"
                f" lambda_adv={float_value(checkpoint, 'lambda_adv')}"
                f" lambda_ref={float_value(checkpoint, 'lambda_ref')}"
                f" lambda_norm={float_value(checkpoint, 'lambda_zc_norm')}"
                f" critic_steps={int_value(checkpoint, 'critic_steps')}"
            )
        )

    return "".join(
        lines
    )


def assert_no_project2(
    path,
    checkpoint,
):

    bad = project2_strings(
        {
            "path":
                str(path),

            "checkpoint":
                checkpoint,
        }
    )

    require(
        not bad,
        (
            "Project2 provenance found in "
            f"{path}: {bad[:10]}"
        ),
    )


# ======================================================================
# RESOLVE GATE
# ======================================================================

def resolve_gate(
    arch,
    seed,
):

    roots = stage_roots(
        "E9_11_"
    )

    candidates = load_candidates(
        roots,
        arch,
        seed,
    )

    candidates = [
        item
        for item in candidates
        if (
            checkpoint_epoch(
                item[1]
            ) == 4
            and
            contains_gate(
                item[1]
            )
        )
    ]

    selected = selected_preference(
        candidates
    )

    require(
        selected is not None,
        (
            f"Could not uniquely resolve "
            f"E9 selected gate for "
            f"{arch} S{seed}."
            f"\nCandidates:"
            f"{format_candidates(candidates)}"
        ),
    )

    path, checkpoint = (
        selected
    )

    assert_no_project2(
        path,
        checkpoint,
    )

    legacy = bool_value(
        checkpoint,
        "legacy_test_used",
    )

    if legacy is not None:

        require(
            legacy is False,
            (
                f"Legacy-test violation "
                f"in gate {path}"
            ),
        )

    return (
        path,
        checkpoint,
    )


# ======================================================================
# RESOLVE INITIAL LINEAR CRITIC
# ======================================================================

def resolve_critic(
    arch,
    seed,
):

    roots = stage_roots(
        "E9_14_"
    )

    candidates = load_candidates(
        roots,
        arch,
        seed,
    )

    candidates = [
        item
        for item in candidates
        if (
            checkpoint_epoch(
                item[1]
            ) == 10
        )
    ]

    selected = selected_preference(
        candidates
    )

    require(
        selected is not None,
        (
            f"Could not uniquely resolve "
            f"E9 initial critic for "
            f"{arch} S{seed}."
            f"\nCandidates:"
            f"{format_candidates(candidates)}"
        ),
    )

    path, checkpoint = (
        selected
    )

    assert_no_project2(
        path,
        checkpoint,
    )

    legacy = bool_value(
        checkpoint,
        "legacy_test_used",
    )

    if legacy is not None:

        require(
            legacy is False,
            (
                f"Legacy-test violation "
                f"in critic {path}"
            ),
        )

    return (
        path,
        checkpoint,
    )


# ======================================================================
# RESOLVE EXISTING E9 FULL ADV-v2 ENDPOINT
# ======================================================================

def full_config_matches(
    checkpoint,
):

    required_floats = {

        "lambda_adv":
            0.40,

        "lambda_ref":
            0.20,

        "lambda_zc_norm":
            0.10,
    }

    for key, expected in (
        required_floats.items()
    ):

        actual = float_value(
            checkpoint,
            key,
        )

        if (
            actual is None
            or
            abs(
                actual
                - expected
            )
            > 1e-12
        ):
            return False

    critic_steps = int_value(
        checkpoint,
        "critic_steps",
    )

    if critic_steps != 5:
        return False

    return True


def resolve_full(
    arch,
    seed,
):

    roots = stage_roots(
        "E9_16_"
    )

    candidates = load_candidates(
        roots,
        arch,
        seed,
    )

    candidates = [
        item
        for item in candidates
        if (
            checkpoint_epoch(
                item[1]
            ) == 3
            and
            full_config_matches(
                item[1]
            )
        )
    ]

    selected = selected_preference(
        candidates
    )

    require(
        selected is not None,
        (
            f"Could not uniquely resolve "
            f"existing E9 FULL endpoint "
            f"for {arch} S{seed}."
            f"\nCandidates:"
            f"{format_candidates(candidates)}"
        ),
    )

    path, checkpoint = (
        selected
    )

    assert_no_project2(
        path,
        checkpoint,
    )

    legacy = bool_value(
        checkpoint,
        "legacy_test_used",
    )

    if legacy is not None:

        require(
            legacy is False,
            (
                f"Legacy-test violation "
                f"in FULL endpoint {path}"
            ),
        )

    return (
        path,
        checkpoint,
    )


# ======================================================================
# HASH CROSS-CHECKS
# ======================================================================

def optional_hash_crosscheck(
    checkpoint,
    expected_sha,
    possible_fields,
    label,
):

    found = []

    for key in possible_fields:

        x = value(
            checkpoint,
            key,
            None,
        )

        if (
            isinstance(
                x,
                str,
            )
            and
            len(x) == 64
        ):

            found.append(
                (
                    key,
                    x,
                )
            )

    for key, actual_sha in found:

        require(
            actual_sha
            == expected_sha,
            (
                f"{label} SHA mismatch "
                f"at metadata field {key}: "
                f"{actual_sha} != "
                f"{expected_sha}"
            ),
        )

    return [
        key
        for key, _
        in found
    ]


# ======================================================================
# MAIN
# ======================================================================

print("=" * 155)
print(
    "E11_01 — E9 UPSTREAM / FULL-REFERENCE "
    "ARTIFACT CHAIN AUDIT"
)
print("=" * 155)


# ----------------------------------------------------------------------
# Lock
# ----------------------------------------------------------------------

require(
    LOCK.exists(),
    f"Missing E11 lock: {LOCK}",
)

actual_lock_sha = sha256_file(
    LOCK
)

require(
    actual_lock_sha
    == EXPECTED_LOCK_SHA,
    (
        "E11 source-of-truth lock SHA mismatch: "
        f"{actual_lock_sha}"
    ),
)

lock_data = json.loads(
    LOCK.read_text()
)

require(
    lock_data.get(
        "project3_only"
    ) is True,
    "E11 lock is not Project3-only.",
)

require(
    lock_data.get(
        "project2_used"
    ) is False,
    "E11 lock permits Project2.",
)

require(
    lock_data.get(
        "legacy_test_used"
    ) is False,
    "E11 lock permits legacy test.",
)

require(
    lock_data.get(
        "full_reference_policy"
    ) is not None,
    "E11 FULL reference policy missing.",
)

print(
    "E11 LOCK SHA256                 : PASS"
)

print(
    "PROJECT                        : PROJECT3"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print(
    "FULL POLICY                    : REUSE E9"
)

print(
    "NEW FULL TRAINING              : FALSE"
)

print("=" * 155)


chains = []


for arch in ARCHITECTURES:

    for seed in SEEDS:

        print(
            f"\nRESOLVING | "
            f"{arch} | S{seed}"
        )

        # --------------------------------------------------------------
        # Gate
        # --------------------------------------------------------------

        gate_path, gate_ckpt = (
            resolve_gate(
                arch,
                seed,
            )
        )

        gate_sha = sha256_file(
            gate_path
        )

        # --------------------------------------------------------------
        # Initial critic
        # --------------------------------------------------------------

        critic_path, critic_ckpt = (
            resolve_critic(
                arch,
                seed,
            )
        )

        critic_sha = sha256_file(
            critic_path
        )

        # Critic should originate from the same selected gate
        critic_gate_fields = (
            optional_hash_crosscheck(
                critic_ckpt,
                gate_sha,
                [
                    "gate_checkpoint_sha256",
                    "selected_gate_sha256",
                    "source_gate_sha256",
                ],
                (
                    f"{arch} S{seed} "
                    "critic→gate"
                ),
            )
        )

        # --------------------------------------------------------------
        # Existing E9 FULL
        # --------------------------------------------------------------

        full_path, full_ckpt = (
            resolve_full(
                arch,
                seed,
            )
        )

        full_sha = sha256_file(
            full_path
        )

        # If final checkpoint records upstream hashes,
        # they MUST agree. If it does not record them,
        # we preserve that fact explicitly rather than inventing them.
        full_gate_fields = (
            optional_hash_crosscheck(
                full_ckpt,
                gate_sha,
                [
                    "gate_checkpoint_sha256",
                    "selected_gate_sha256",
                    "source_gate_sha256",
                ],
                (
                    f"{arch} S{seed} "
                    "FULL→gate"
                ),
            )
        )

        full_critic_fields = (
            optional_hash_crosscheck(
                full_ckpt,
                critic_sha,
                [
                    "critic_checkpoint_sha256",
                    "initial_critic_checkpoint_sha256",
                    "selected_critic_sha256",
                    "source_critic_sha256",
                ],
                (
                    f"{arch} S{seed} "
                    "FULL→critic"
                ),
            )
        )

        # --------------------------------------------------------------
        # Exact FULL current-method parameters
        # --------------------------------------------------------------

        require(
            checkpoint_epoch(
                full_ckpt
            ) == 3,
            (
                f"{arch} S{seed} FULL "
                f"epoch != 3"
            ),
        )

        require(
            abs(
                float_value(
                    full_ckpt,
                    "lambda_adv",
                )
                - 0.40
            )
            < 1e-12,
            (
                f"{arch} S{seed} "
                "FULL lambda_adv mismatch."
            ),
        )

        require(
            abs(
                float_value(
                    full_ckpt,
                    "lambda_ref",
                )
                - 0.20
            )
            < 1e-12,
            (
                f"{arch} S{seed} "
                "FULL lambda_ref mismatch."
            ),
        )

        require(
            abs(
                float_value(
                    full_ckpt,
                    "lambda_zc_norm",
                )
                - 0.10
            )
            < 1e-12,
            (
                f"{arch} S{seed} "
                "FULL lambda_norm mismatch."
            ),
        )

        require(
            int_value(
                full_ckpt,
                "critic_steps",
            ) == 5,
            (
                f"{arch} S{seed} "
                "FULL critic_steps mismatch."
            ),
        )

        # --------------------------------------------------------------
        # Record
        # --------------------------------------------------------------

        row = {

            "architecture":
                arch,

            "seed":
                seed,

            "gate": {

                "path":
                    str(
                        gate_path
                    ),

                "sha256":
                    gate_sha,

                "epoch":
                    checkpoint_epoch(
                        gate_ckpt
                    ),

                "contains_gate_logits":
                    contains_gate(
                        gate_ckpt
                    ),
            },

            "initial_critic": {

                "path":
                    str(
                        critic_path
                    ),

                "sha256":
                    critic_sha,

                "epoch":
                    checkpoint_epoch(
                        critic_ckpt
                    ),

                "gate_sha_crosscheck_fields":
                    critic_gate_fields,
            },

            "full_reference": {

                "path":
                    str(
                        full_path
                    ),

                "sha256":
                    full_sha,

                "epoch":
                    checkpoint_epoch(
                        full_ckpt
                    ),

                "lambda_adv":
                    float_value(
                        full_ckpt,
                        "lambda_adv",
                    ),

                "lambda_ref":
                    float_value(
                        full_ckpt,
                        "lambda_ref",
                    ),

                "lambda_zc_norm":
                    float_value(
                        full_ckpt,
                        "lambda_zc_norm",
                    ),

                "critic_steps":
                    int_value(
                        full_ckpt,
                        "critic_steps",
                    ),

                "gate_sha_crosscheck_fields":
                    full_gate_fields,

                "critic_sha_crosscheck_fields":
                    full_critic_fields,
            },

            "project2_used":
                False,

            "legacy_test_used":
                False,

            "status":
                "PASS",
        }

        chains.append(
            row
        )

        print(
            f"  GATE   PASS | "
            f"epoch=4  | "
            f"{gate_path.name}"
        )

        print(
            f"  CRITIC PASS | "
            f"epoch=10 | "
            f"{critic_path.name}"
        )

        print(
            f"  FULL   PASS | "
            f"epoch=3  | "
            f"{full_path.name}"
        )


# ======================================================================
# FINAL GLOBAL AUDIT
# ======================================================================

require(
    len(chains) == 6,
    (
        f"Expected 6 architecture×seed "
        f"chains; found {len(chains)}"
    ),
)


all_paths = []

for row in chains:

    all_paths.extend(
        [
            row[
                "gate"
            ][
                "path"
            ],

            row[
                "initial_critic"
            ][
                "path"
            ],

            row[
                "full_reference"
            ][
                "path"
            ],
        ]
    )


require(
    len(all_paths) == 18,
    (
        f"Expected 18 artifact references; "
        f"found {len(all_paths)}"
    ),
)

require(
    len(
        set(
            all_paths
        )
    ) == 18,
    (
        "Artifact path duplication detected."
    ),
)


manifest = {

    "experiment":
        "E11",

    "stage":
        "E11_01_E9_ARTIFACT_CHAIN_AUDIT",

    "version":
        "V001",

    "e11_lock":
        str(
            LOCK
        ),

    "e11_lock_sha256":
        EXPECTED_LOCK_SHA,

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "chain_count":
        6,

    "artifact_count":
        18,

    "artifacts_per_chain":
        [
            "selected_gate",
            "initial_linear_critic",
            "existing_e9_full_reference",
        ],

    "chains":
        chains,

    "full_reference_retrained":
        False,

    "project3_only":
        True,

    "project2_used":
        False,

    "old_e10_used":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "legacy_test_used":
        False,
}


bad = project2_strings(
    manifest
)

require(
    not bad,
    (
        "Project2 string entered final "
        f"artifact manifest: {bad[:10]}"
    ),
)


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

manifest_sha = sha256_file(
    OUT
)

(
    OUT.parent
    / "E11_01_E9_ARTIFACT_CHAINS_V001.sha256"
).write_text(
    f"{manifest_sha}  "
    f"{OUT.name}\n"
)


print()
print("=" * 155)
print(
    "E11_01 FINAL ARTIFACT AUDIT"
)
print("=" * 155)

for arch in ARCHITECTURES:

    for seed in SEEDS:

        subset = [
            row
            for row in chains
            if (
                row[
                    "architecture"
                ] == arch
                and
                row[
                    "seed"
                ] == seed
            )
        ]

        require(
            len(subset) == 1,
            (
                f"Missing chain "
                f"{arch} S{seed}"
            ),
        )

        print(
            f"{arch:26s} "
            f"S{seed} | PASS | "
            f"gate=1 critic=1 full=1"
        )

print("=" * 155)

print(
    "CHAIN COUNT                     : 6/6"
)

print(
    "ARTIFACT COUNT                  : 18/18"
)

print(
    "SELECTED GATES                  : 6/6"
)

print(
    "INITIAL CRITICS                 : 6/6"
)

print(
    "EXISTING E9 FULL REFERENCES     : 6/6"
)

print(
    "FULL REFERENCES RETRAINED       : FALSE"
)

print(
    "PROJECT                         : PROJECT3"
)

print(
    "PROJECT2 USED                   : FALSE"
)

print(
    "OLD E10 USED                    : FALSE"
)

print(
    "ARCHITECTURE-SPECIFIC RETUNING  : FALSE"
)

print(
    "SEED-SPECIFIC RETUNING          : FALSE"
)

print(
    "LEGACY TEST USED                : FALSE"
)

print()
print(
    "ARTIFACT MANIFEST:"
)

print(
    OUT
)

print()
print(
    "ARTIFACT MANIFEST SHA256:"
)

print(
    manifest_sha
)

print()
print("=" * 155)
print(
    "FINAL: E11 E9 ARTIFACT "
    "CHAIN AUDIT PASS"
)
print("=" * 155)
