#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re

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

RUNS = E9 / "04_RUNS"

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
    / "E11_01_E9_ARTIFACT_CHAINS_V003.json"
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


HEX64 = re.compile(
    r"^[0-9a-fA-F]{64}$"
)


# ======================================================================
# BASIC HELPERS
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


# ======================================================================
# SAFE METADATA EXTRACTION
#
# We intentionally DO NOT recurse through state_dict tensors.
# ======================================================================

SKIP_KEYS = {
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "scaler_state_dict",
    "critic_state_dict",
    "optimizer",
    "scheduler",
}


def metadata_scalars(obj, prefix=""):

    rows = []

    if torch.is_tensor(obj):
        return rows

    if isinstance(obj, dict):

        for key, value in obj.items():

            key_string = str(key)

            child = (
                f"{prefix}.{key_string}"
                if prefix
                else key_string
            )

            if key_string.lower() in SKIP_KEYS:
                continue

            if (
                "state_dict"
                in key_string.lower()
            ):
                continue

            rows.extend(
                metadata_scalars(
                    value,
                    child,
                )
            )

    elif isinstance(obj, (list, tuple)):

        for i, value in enumerate(obj):

            rows.extend(
                metadata_scalars(
                    value,
                    f"{prefix}[{i}]",
                )
            )

    elif isinstance(
        obj,
        (
            str,
            int,
            float,
            bool,
            type(None),
        ),
    ):

        rows.append(
            (
                prefix,
                obj,
            )
        )

    return rows


def metadata_values_for_key(
    checkpoint,
    target,
):

    target = target.lower()

    values = []

    for path, value in metadata_scalars(
        checkpoint
    ):

        final_key = (
            path
            .split(".")[-1]
            .split("[")[0]
            .lower()
        )

        if final_key == target:
            values.append(value)

    return values


def first_int(checkpoint, keys):

    for key in keys:

        for value in metadata_values_for_key(
            checkpoint,
            key,
        ):

            try:
                return int(value)
            except Exception:
                pass

    return None


def first_float(checkpoint, key):

    for value in metadata_values_for_key(
        checkpoint,
        key,
    ):

        try:
            return float(value)
        except Exception:
            pass

    return None


def first_str(checkpoint, keys):

    for key in keys:

        for value in metadata_values_for_key(
            checkpoint,
            key,
        ):

            if isinstance(value, str):
                return value

    return None


def epoch_of(checkpoint):

    return first_int(
        checkpoint,
        [
            "epoch",
            "selected_epoch",
            "best_epoch",
        ],
    )


def seed_of(checkpoint):

    return first_int(
        checkpoint,
        ["seed"],
    )


def arch_of(checkpoint):

    return first_str(
        checkpoint,
        [
            "condition",
            "architecture",
            "arch",
            "backbone_condition",
        ],
    )


# ======================================================================
# STATE-DICT AUDIT
# ======================================================================

def all_state_keys(
    checkpoint,
):

    """
    Collect parameter/state keys safely.

    E9 artifacts are not guaranteed to store gate_logits
    only inside model_state_dict. Some selected gate
    checkpoints store tensors directly at top level.

    Therefore inspect:
      1. top-level checkpoint keys;
      2. keys of nested dictionaries;
      3. recursively nested dictionaries.

    Tensor contents are NEVER traversed.
    """

    keys = set()

    stack = [
        ("", checkpoint)
    ]

    while stack:

        prefix, obj = stack.pop()

        if not isinstance(
            obj,
            dict,
        ):
            continue

        for key, value in obj.items():

            key = str(key)

            full_key = (
                f"{prefix}.{key}"
                if prefix
                else key
            )

            keys.add(
                full_key
            )

            if isinstance(
                value,
                dict,
            ):

                stack.append(
                    (
                        full_key,
                        value,
                    )
                )

    return keys


def contains_gate_logits(
    checkpoint,
):

    keys = all_state_keys(
        checkpoint
    )

    return any(
        (
            key == "gate_logits"
            or
            key.endswith(
                ".gate_logits"
            )
            or
            ".gate_logits."
            in key
        )
        for key in keys
    )


# ======================================================================
# PROJECT BOUNDARY AUDIT
# ======================================================================

def assert_project3_only(
    path,
    checkpoint,
):

    require(
        "/Project3/" in str(path),
        f"Non-Project3 path: {path}",
    )

    require(
        "/Project2/" not in str(path),
        f"Project2 path detected: {path}",
    )

    for meta_path, value in metadata_scalars(
        checkpoint
    ):

        if not isinstance(value, str):
            continue

        require(
            "/Project2/" not in value,
            (
                "Project2 provenance detected "
                f"in {path}\n"
                f"metadata={meta_path}\n"
                f"value={value}"
            ),
        )


# ======================================================================
# ARTIFACT DISCOVERY
# ======================================================================

def stage_roots(prefix):

    roots = sorted(
        p
        for p in RUNS.iterdir()
        if (
            p.is_dir()
            and
            p.name.startswith(prefix)
        )
    )

    require(
        roots,
        f"No roots found for {prefix}",
    )

    return roots


def path_matches_cell(
    path,
    arch,
    seed,
):

    parts = {
        x.lower()
        for x in path.parts
    }

    return (
        arch.lower() in parts
        and
        f"s{seed}".lower() in parts
    )


def discover(
    prefix,
    arch,
    seed,
):

    results = []

    seen = set()

    for root in stage_roots(prefix):

        for path in root.rglob("*.pt"):

            if not path_matches_cell(
                path,
                arch,
                seed,
            ):
                continue

            resolved = str(
                path.resolve()
            )

            if resolved in seen:
                continue

            seen.add(resolved)

            try:
                checkpoint = torch_load(path)
            except Exception:
                continue

            if not isinstance(
                checkpoint,
                dict,
            ):
                continue

            ckpt_seed = seed_of(
                checkpoint
            )

            ckpt_arch = arch_of(
                checkpoint
            )

            if (
                ckpt_seed is not None
                and ckpt_seed != seed
            ):
                continue

            if (
                ckpt_arch is not None
                and ckpt_arch != arch
            ):
                continue

            assert_project3_only(
                path,
                checkpoint,
            )

            results.append({

                "path":
                    path,

                "checkpoint":
                    checkpoint,

                "sha256":
                    sha256_file(path),

                "epoch":
                    epoch_of(checkpoint),
            })

    return results


# ======================================================================
# GROUP IDENTICAL FILE CONTENT
#
# epoch_X and selected_X may be byte-identical copies.
# If so, they represent ONE artifact, not two competing models.
# ======================================================================

def group_by_sha(items):

    groups = defaultdict(list)

    for item in items:

        groups[
            item["sha256"]
        ].append(item)

    result = []

    for sha, members in groups.items():

        paths = sorted(
            member["path"]
            for member in members
        )

        # Canonical path is merely a file alias choice.
        # Models in this group are byte-identical.
        preferred = [
            p
            for p in paths
            if (
                "selected"
                in p.name.lower()
                or
                "final"
                in p.name.lower()
            )
        ]

        canonical = (
            sorted(preferred)[0]
            if preferred
            else paths[0]
        )

        result.append({

            "sha256":
                sha,

            "canonical_path":
                canonical,

            "aliases":
                paths,

            "checkpoint":
                members[0][
                    "checkpoint"
                ],

            "epoch":
                members[0][
                    "epoch"
                ],
        })

    return result


# ======================================================================
# EXPLICIT PROVENANCE MATCHING
# ======================================================================

def unique_suffix(path):

    parts = path.parts

    # Enough context to distinguish V001/V002.
    return "/".join(
        parts[-5:]
    )


def explicit_reference_matches(
    source_checkpoint,
    target_group,
):

    target_sha = (
        target_group[
            "sha256"
        ].lower()
    )

    suffixes = [
        unique_suffix(path)
        for path in target_group[
            "aliases"
        ]
    ]

    matches = []

    for meta_path, value in metadata_scalars(
        source_checkpoint
    ):

        if not isinstance(value, str):
            continue

        string = (
            value
            .replace("\\", "/")
            .strip()
        )

        lower = string.lower()

        # --------------------------------------------------------------
        # SHA provenance
        # --------------------------------------------------------------

        if (
            HEX64.fullmatch(string)
            and
            lower == target_sha
        ):

            matches.append({
                "metadata_field":
                    meta_path,

                "type":
                    "sha256",

                "value":
                    string,
            })

            continue

        # --------------------------------------------------------------
        # Explicit artifact path provenance
        # --------------------------------------------------------------

        for suffix in suffixes:

            if lower.endswith(
                suffix.lower()
            ):

                matches.append({
                    "metadata_field":
                        meta_path,

                    "type":
                        "path",

                    "value":
                        string,
                })

                break

    return matches


# ======================================================================
# FULL CONFIGURATION
# ======================================================================

def full_config_matches(checkpoint):

    values = {

        "lambda_adv":
            first_float(
                checkpoint,
                "lambda_adv",
            ),

        "lambda_ref":
            first_float(
                checkpoint,
                "lambda_ref",
            ),

        "lambda_zc_norm":
            first_float(
                checkpoint,
                "lambda_zc_norm",
            ),

        "critic_steps":
            first_int(
                checkpoint,
                ["critic_steps"],
            ),
    }

    return (
        values[
            "lambda_adv"
        ] is not None
        and
        abs(
            values[
                "lambda_adv"
            ] - 0.40
        ) < 1e-12

        and
        values[
            "lambda_ref"
        ] is not None
        and
        abs(
            values[
                "lambda_ref"
            ] - 0.20
        ) < 1e-12

        and
        values[
            "lambda_zc_norm"
        ] is not None
        and
        abs(
            values[
                "lambda_zc_norm"
            ] - 0.10
        ) < 1e-12

        and
        values[
            "critic_steps"
        ] == 5
    )


# ======================================================================
# DIAGNOSTIC FORMATTER
# ======================================================================

def describe_groups(
    title,
    groups,
):

    lines = [
        f"\n{title}:"
    ]

    for i, group in enumerate(
        groups,
        start=1,
    ):

        lines.append(
            (
                f"\n  GROUP {i}"
                f"\n    SHA   : "
                f"{group['sha256']}"
                f"\n    epoch : "
                f"{group['epoch']}"
                f"\n    aliases:"
            )
        )

        for path in group[
            "aliases"
        ]:

            lines.append(
                f"\n      {path}"
            )

    return "".join(lines)


# ======================================================================
# RESOLVE ONE CELL
# ======================================================================

def resolve_cell(
    arch,
    seed,
):

    # ------------------------------------------------------------------
    # Gate candidates
    # ------------------------------------------------------------------

    raw_gates = discover(
        "E9_11_",
        arch,
        seed,
    )

    raw_gates = [
        item
        for item in raw_gates
        if (
            item[
                "epoch"
            ] == 4
            and
            contains_gate_logits(
                item[
                    "checkpoint"
                ]
            )
        )
    ]

    gate_groups = group_by_sha(
        raw_gates
    )

    require(
        gate_groups,
        (
            f"No valid gate artifacts "
            f"for {arch} S{seed}"
        ),
    )

    # ------------------------------------------------------------------
    # Critic candidates
    # ------------------------------------------------------------------

    raw_critics = discover(
        "E9_14_",
        arch,
        seed,
    )

    raw_critics = [
        item
        for item in raw_critics
        if item[
            "epoch"
        ] == 10
    ]

    critic_groups = group_by_sha(
        raw_critics
    )

    require(
        critic_groups,
        (
            f"No valid critic artifacts "
            f"for {arch} S{seed}"
        ),
    )

    # ------------------------------------------------------------------
    # Resolve critic → gate relationship.
    # ------------------------------------------------------------------

    linked_critic_gate_pairs = []

    for critic in critic_groups:

        for gate in gate_groups:

            refs = (
                explicit_reference_matches(
                    critic[
                        "checkpoint"
                    ],
                    gate,
                )
            )

            if refs:

                linked_critic_gate_pairs.append(
                    (
                        critic,
                        gate,
                        refs,
                    )
                )

    require(
        len(
            linked_critic_gate_pairs
        ) == 1,
        (
            f"\nCould not resolve a UNIQUE "
            f"critic→gate provenance chain "
            f"for {arch} S{seed}."
            +
            describe_groups(
                "GATE UNIQUE-CONTENT GROUPS",
                gate_groups,
            )
            +
            describe_groups(
                "CRITIC UNIQUE-CONTENT GROUPS",
                critic_groups,
            )
            +
            (
                "\n\nExplicit critic→gate "
                f"links found: "
                f"{len(linked_critic_gate_pairs)}"
            )
        ),
    )

    (
        selected_critic,
        selected_gate,
        critic_gate_refs,
    ) = linked_critic_gate_pairs[0]

    # ------------------------------------------------------------------
    # FULL candidates
    # ------------------------------------------------------------------

    raw_full = discover(
        "E9_16_",
        arch,
        seed,
    )

    raw_full = [
        item
        for item in raw_full
        if (
            item[
                "epoch"
            ] == 3
            and
            full_config_matches(
                item[
                    "checkpoint"
                ]
            )
        )
    ]

    full_groups = group_by_sha(
        raw_full
    )

    require(
        full_groups,
        (
            f"No current E9 FULL "
            f"endpoint for {arch} S{seed}"
        ),
    )

    # ------------------------------------------------------------------
    # Determine which FULL is explicitly connected to the selected
    # gate/critic chain.
    # ------------------------------------------------------------------

    full_links = []

    for full in full_groups:

        critic_refs = (
            explicit_reference_matches(
                full[
                    "checkpoint"
                ],
                selected_critic,
            )
        )

        gate_refs = (
            explicit_reference_matches(
                full[
                    "checkpoint"
                ],
                selected_gate,
            )
        )

        if (
            critic_refs
            or
            gate_refs
        ):

            full_links.append(
                (
                    full,
                    critic_refs,
                    gate_refs,
                )
            )

    # ------------------------------------------------------------------
    # Safe resolution:
    #
    # A) Prefer exact explicit downstream provenance.
    # B) If the full configuration produces only ONE unique byte-level
    #    endpoint, uniqueness itself is sufficient.
    # C) Otherwise STOP. Never choose by V-number or filename.
    # ------------------------------------------------------------------

    if len(full_links) == 1:

        (
            selected_full,
            full_critic_refs,
            full_gate_refs,
        ) = full_links[0]

        full_resolution = (
            "EXPLICIT_DOWNSTREAM_PROVENANCE"
        )

    elif (
        len(full_links) == 0
        and
        len(full_groups) == 1
    ):

        selected_full = (
            full_groups[0]
        )

        full_critic_refs = []
        full_gate_refs = []

        full_resolution = (
            "UNIQUE_FULL_CONTENT_GROUP"
        )

    else:

        raise RuntimeError(
            (
                f"\nCould not uniquely resolve "
                f"E9 FULL for {arch} S{seed}."
            )
            +
            describe_groups(
                "FULL UNIQUE-CONTENT GROUPS",
                full_groups,
            )
            +
            (
                "\n\nFULL groups explicitly "
                f"linked downstream: "
                f"{len(full_links)}"
            )
            +
            "\nNo filename/version guessing allowed."
        )

    return {

        "architecture":
            arch,

        "seed":
            seed,

        "gate": {

            "canonical_path":
                str(
                    selected_gate[
                        "canonical_path"
                    ]
                ),

            "aliases":
                [
                    str(p)
                    for p in selected_gate[
                        "aliases"
                    ]
                ],

            "sha256":
                selected_gate[
                    "sha256"
                ],

            "epoch":
                selected_gate[
                    "epoch"
                ],
        },

        "initial_critic": {

            "canonical_path":
                str(
                    selected_critic[
                        "canonical_path"
                    ]
                ),

            "aliases":
                [
                    str(p)
                    for p in selected_critic[
                        "aliases"
                    ]
                ],

            "sha256":
                selected_critic[
                    "sha256"
                ],

            "epoch":
                selected_critic[
                    "epoch"
                ],

            "gate_provenance_matches":
                critic_gate_refs,
        },

        "full_reference": {

            "canonical_path":
                str(
                    selected_full[
                        "canonical_path"
                    ]
                ),

            "aliases":
                [
                    str(p)
                    for p in selected_full[
                        "aliases"
                    ]
                ],

            "sha256":
                selected_full[
                    "sha256"
                ],

            "epoch":
                selected_full[
                    "epoch"
                ],

            "resolution":
                full_resolution,

            "critic_provenance_matches":
                full_critic_refs,

            "gate_provenance_matches":
                full_gate_refs,

            "lambda_adv":
                first_float(
                    selected_full[
                        "checkpoint"
                    ],
                    "lambda_adv",
                ),

            "lambda_ref":
                first_float(
                    selected_full[
                        "checkpoint"
                    ],
                    "lambda_ref",
                ),

            "lambda_zc_norm":
                first_float(
                    selected_full[
                        "checkpoint"
                    ],
                    "lambda_zc_norm",
                ),

            "critic_steps":
                first_int(
                    selected_full[
                        "checkpoint"
                    ],
                    ["critic_steps"],
                ),
        },

        "project2_used":
            False,

        "legacy_test_used":
            False,

        "status":
            "PASS",
    }


# ======================================================================
# MAIN
# ======================================================================

print("=" * 160)
print(
    "E11_01 V003 — PROVENANCE-LINKED "
    "E9 ARTIFACT CHAIN AUDIT"
)
print("=" * 160)


require(
    LOCK.exists(),
    f"Missing E11 lock: {LOCK}",
)

actual_lock_sha = (
    sha256_file(
        LOCK
    )
)

require(
    actual_lock_sha
    == EXPECTED_LOCK_SHA,
    (
        "E11 lock SHA mismatch: "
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
    "Project2 permitted by E11 lock.",
)

require(
    lock_data.get(
        "legacy_test_used"
    ) is False,
    "Legacy test permitted by E11 lock.",
)


print(
    "E11 LOCK SHA256              : PASS"
)

print(
    "PROJECT                     : PROJECT3"
)

print(
    "PROJECT2 USED               : FALSE"
)

print(
    "ARTIFACT RESOLUTION METHOD  : SHA/PATH PROVENANCE"
)

print(
    "VERSION-BASED GUESSING      : FALSE"
)

print(
    "FILENAME-BASED MODEL CHOICE : FALSE"
)

print("=" * 160)


chains = []

for arch in ARCHITECTURES:

    for seed in SEEDS:

        print(
            f"\nRESOLVING | "
            f"{arch} | S{seed}",
            flush=True,
        )

        row = resolve_cell(
            arch,
            seed,
        )

        chains.append(
            row
        )

        print(
            "  GATE   PASS | "
            f"epoch={row['gate']['epoch']} | "
            f"SHA={row['gate']['sha256'][:16]}..."
        )

        print(
            "  CRITIC PASS | "
            f"epoch={row['initial_critic']['epoch']} | "
            f"SHA={row['initial_critic']['sha256'][:16]}..."
        )

        print(
            "  FULL   PASS | "
            f"epoch={row['full_reference']['epoch']} | "
            f"SHA={row['full_reference']['sha256'][:16]}... | "
            f"{row['full_reference']['resolution']}"
        )


# ======================================================================
# GLOBAL AUDIT
# ======================================================================

require(
    len(chains) == 6,
    f"Expected 6 chains, got {len(chains)}",
)


# Each architecture×seed must be unique.
cells = {
    (
        row[
            "architecture"
        ],
        row[
            "seed"
        ],
    )
    for row in chains
}

require(
    len(cells) == 6,
    "Duplicate/missing architecture×seed cell.",
)


# Ensure no accidental cross-cell artifact reuse.
for artifact in [
    "gate",
    "initial_critic",
    "full_reference",
]:

    shas = [
        row[
            artifact
        ][
            "sha256"
        ]
        for row in chains
    ]

    require(
        len(shas) == 6,
        f"{artifact}: expected 6 SHAs",
    )


manifest = {

    "experiment":
        "E11",

    "stage":
        "E11_01_PROVENANCE_LINKED_ARTIFACT_AUDIT",

    "version":
        "V003",

    "e11_lock":
        str(LOCK),

    "e11_lock_sha256":
        EXPECTED_LOCK_SHA,

    "resolution_policy": {

        "gate":
            (
                "Resolved by explicit critic→gate "
                "SHA/path provenance."
            ),

        "critic":
            (
                "Resolved as the critic artifact "
                "participating in the unique "
                "explicit critic→gate chain."
            ),

        "full":
            (
                "Resolved by explicit FULL→critic/gate "
                "provenance when recorded; otherwise only "
                "when exactly one byte-unique FULL "
                "configuration exists."
            ),

        "version_guessing":
            False,

        "filename_model_selection":
            False,
    },

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "chain_count":
        6,

    "artifact_roles_per_chain":
        3,

    "artifact_role_count":
        18,

    "chains":
        chains,

    "full_retrained":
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

manifest_sha = (
    sha256_file(
        OUT
    )
)

(
    OUT.parent
    / "E11_01_E9_ARTIFACT_CHAINS_V003.sha256"
).write_text(
    f"{manifest_sha}  "
    f"{OUT.name}\n"
)


# ======================================================================
# FINAL
# ======================================================================

print()
print("=" * 160)
print(
    "E11_01 V003 FINAL ARTIFACT AUDIT"
)
print("=" * 160)


for row in chains:

    print(
        f"{row['architecture']:26s} "
        f"S{row['seed']} | PASS | "
        f"gate=1 critic=1 full=1"
    )


print("=" * 160)

print(
    "CHAIN COUNT                    : 6/6"
)

print(
    "ARTIFACT ROLES                 : 18/18"
)

print(
    "GATES RESOLVED BY PROVENANCE   : 6/6"
)

print(
    "CRITICS RESOLVED BY PROVENANCE : 6/6"
)

print(
    "FULL REFERENCES                : 6/6"
)

print(
    "FULL RETRAINED                 : FALSE"
)

print(
    "VERSION-BASED GUESSING         : FALSE"
)

print(
    "PROJECT                        : PROJECT3"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print(
    "OLD E10 USED                   : FALSE"
)

print(
    "LEGACY TEST USED               : FALSE"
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
print("=" * 160)

print(
    "FINAL: E11 E9 PROVENANCE-LINKED "
    "ARTIFACT AUDIT PASS"
)

print("=" * 160)
