#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9_SOURCE = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
    / "03_CODE"
    / "E9_16_train_adaptive_adv_from_frozen_rep_V001.py"
)

E11 = (
    ROOT
    / "tai_experiments"
    / "E11_current_advv2_component_ablation_architecture_family"
)

SEMANTIC_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_04_SEMANTIC_RECONCILIATION_LOCK_V002.json"
)

ARTIFACT_MANIFEST = (
    E11
    / "01_PREFLIGHT"
    / "E11_01_E9_ARTIFACT_CHAINS_V003.json"
)

OUT = (
    E11
    / "03_CODE"
    / "E11_05_train_current_advv2_ablation_from_E9_V001.py"
)


EXPECTED = {

    "e9":
        (
            "8d3ff3d1b4ba2dff08bae84cec89e95e"
            "6ebf48a327832f4f887d1cde6e243fe3"
        ),

    "semantic_lock":
        (
            "bb8b355b84b93cc0271d17e10044c7e6"
            "1fbc88f9c2e700edf3d3c87a0dff8b42"
        ),

    "artifact_manifest":
        (
            "5c40a2698d92aafc88a3c36d02cdd32a"
            "a293a010f14fba1df24f7eb67a64fe10"
        ),
}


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


def require_sha(path, expected, name):

    require(
        path.exists(),
        f"{name} missing: {path}",
    )

    actual = sha256_file(path)

    require(
        actual == expected,
        (
            f"{name} SHA mismatch\n"
            f"actual   = {actual}\n"
            f"expected = {expected}"
        ),
    )


print("=" * 150)
print(
    "E11_05 — BUILD MINIMAL CURRENT "
    "ADV-v2 ABLATION TRAINER FROM E9"
)
print("=" * 150)


# ======================================================================
# 1. Immutable source verification
# ======================================================================

require_sha(
    E9_SOURCE,
    EXPECTED["e9"],
    "canonical E9 trainer",
)

require_sha(
    SEMANTIC_LOCK,
    EXPECTED["semantic_lock"],
    "E11 semantic lock",
)

require_sha(
    ARTIFACT_MANIFEST,
    EXPECTED["artifact_manifest"],
    "E11 artifact manifest",
)

print("E9 SOURCE SHA             : PASS")
print("SEMANTIC LOCK SHA         : PASS")
print("ARTIFACT MANIFEST SHA     : PASS")


# ======================================================================
# 2. Parse exact E9 source
# ======================================================================

source = E9_SOURCE.read_text()

tree = ast.parse(
    source,
    filename=str(E9_SOURCE),
)

lines = source.splitlines(
    keepends=True
)


# ======================================================================
# Helpers for AST-based insertion
# ======================================================================

def assignment_name(node):

    if not isinstance(
        node,
        (
            ast.Assign,
            ast.AnnAssign,
        ),
    ):
        return None

    targets = (
        node.targets
        if isinstance(node, ast.Assign)
        else [node.target]
    )

    for target in targets:

        if isinstance(target, ast.Name):
            return target.id

    return None


def find_top_assignment(name):

    matches = []

    for node in tree.body:

        if assignment_name(node) == name:
            matches.append(node)

    require(
        len(matches) == 1,
        (
            f"Expected one top-level assignment "
            f"for {name}; found {len(matches)}"
        ),
    )

    return matches[0]


def functions_named(name):

    return [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == name
        )
    ]


main_nodes = functions_named(
    "main"
)

require(
    len(main_nodes) == 1,
    "Expected exactly one main().",
)

main_node = main_nodes[0]


# ======================================================================
# 3. Add os import safely
# ======================================================================

has_os = False

for node in tree.body:

    if isinstance(node, ast.Import):

        for alias in node.names:

            if alias.name == "os":
                has_os = True

    if isinstance(node, ast.ImportFrom):

        if node.module == "os":
            has_os = True


insertions = []


if not has_os:

    # Insert after shebang, before ordinary imports.
    insertions.append(
        (
            1,
            "import os\n",
        )
    )


# ======================================================================
# 4. Inject locked ablation semantics after canonical constants
#
# E9 values remain the starting FULL values.
# We modify only the effective values for the selected current component
# ablation.
# ======================================================================

lambda_node = find_top_assignment(
    "LAMBDA_ZC_NORM"
)

constant_injection = '''

# ======================================================================
# E11 CURRENT ADV-v2 COMPONENT ABLATION
# Generated mechanically from canonical E9 source.
#
# Component semantics authority:
#   Project3 E3 canonical component ablation.
#
# Architecture substrate:
#   Project3 E9 frozen-representation architecture trainer.
#
# This is intentionally controlled by one environment variable so the
# original E9 argparse/model-loading interface remains otherwise intact.
# ======================================================================

E11_ABLATION = os.environ.get(
    "E11_ABLATION",
    "",
).strip().upper()

E11_ALLOWED_ABLATIONS = {
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
}

if E11_ABLATION not in E11_ALLOWED_ABLATIONS:

    raise RuntimeError(
        "E11_ABLATION must be exactly one of "
        f"{sorted(E11_ALLOWED_ABLATIONS)}; "
        f"received {E11_ABLATION!r}"
    )


# Preserve canonical E9 FULL values before applying one component switch.
E11_FULL_CRITIC_STEPS = CRITIC_STEPS
E11_FULL_LAMBDA_ADV = LAMBDA_ADV
E11_FULL_LAMBDA_REF = LAMBDA_REF
E11_FULL_LAMBDA_ZC_NORM = LAMBDA_ZC_NORM


if E11_ABLATION == "NOADV":

    # Canonical E3 semantics:
    #   - no adaptive critic update
    #   - no adversarial representation objective
    CRITIC_STEPS = 0
    LAMBDA_ADV = 0.0


elif E11_ABLATION == "FIXEDCRITIC":

    # Canonical E3 semantics:
    #   - critic remains fixed
    #   - adversarial objective remains active
    CRITIC_STEPS = 0


elif E11_ABLATION == "NOREF":

    LAMBDA_REF = 0.0


elif E11_ABLATION == "FROZENGATE":

    # gate_logits itself is frozen after loading below.
    pass


elif E11_ABLATION == "NONORM":

    LAMBDA_ZC_NORM = 0.0


E11_SEMANTIC_LOCK_SHA256 = (
    "bb8b355b84b93cc0271d17e10044c7e61fbc88f9c2e700edf3d3c87a0dff8b42"
)

E11_ARTIFACT_MANIFEST_SHA256 = (
    "5c40a2698d92aafc88a3c36d02cdd32aa293a010f14fba1df24f7eb67a64fe10"
)

E11_PARENT_E9_SHA256 = (
    "8d3ff3d1b4ba2dff08bae84cec89e95e6ebf48a327832f4f887d1cde6e243fe3"
)

'''

insertions.append(
    (
        lambda_node.end_lineno,
        constant_injection,
    )
)


# ======================================================================
# 5. Find the actual gate_logits assignment in main()
#
# We do not guess its line number or formatting.
# ======================================================================

gate_assignments = []

for node in ast.walk(
    main_node
):

    if not isinstance(
        node,
        (
            ast.Assign,
            ast.AnnAssign,
        ),
    ):
        continue

    targets = (
        node.targets
        if isinstance(node, ast.Assign)
        else [node.target]
    )

    for target in targets:

        if (
            isinstance(target, ast.Name)
            and
            target.id == "gate_logits"
        ):

            gate_assignments.append(
                node
            )


require(
    gate_assignments,
    "Could not locate gate_logits assignment.",
)

# Use the final construction/loading assignment before training.
gate_node = sorted(
    gate_assignments,
    key=lambda x: x.lineno,
)[-1]


freeze_injection = '''

    # ----------------------------------------------------------
    # E11 FROZENGATE component switch.
    #
    # Keeping the parameter in an optimizer parameter group is
    # harmless when requires_grad=False; it receives no gradient
    # and therefore no optimizer update.
    # ----------------------------------------------------------

    if E11_ABLATION == "FROZENGATE":

        gate_logits.requires_grad_(
            False
        )

    else:

        gate_logits.requires_grad_(
            True
        )

'''

insertions.append(
    (
        gate_node.end_lineno,
        freeze_injection,
    )
)


# ======================================================================
# 6. Locate checkpoint_payload assignment and add explicit provenance
# ======================================================================

payload_nodes = []

for node in ast.walk(
    main_node
):

    if assignment_name(node) == "checkpoint_payload":
        payload_nodes.append(node)


require(
    len(payload_nodes) == 1,
    (
        "Expected exactly one checkpoint_payload "
        f"assignment; found {len(payload_nodes)}"
    ),
)


payload_node = payload_nodes[0]


checkpoint_injection = '''

        # ------------------------------------------------------
        # E11 explicit provenance / semantic metadata
        # ------------------------------------------------------

        checkpoint_payload[
            "experiment"
        ] = (
            "E11_CURRENT_ADVV2_COMPONENT_ABLATION"
        )

        checkpoint_payload[
            "e11_ablation"
        ] = E11_ABLATION

        checkpoint_payload[
            "e11_semantic_lock_sha256"
        ] = E11_SEMANTIC_LOCK_SHA256

        checkpoint_payload[
            "e11_artifact_manifest_sha256"
        ] = E11_ARTIFACT_MANIFEST_SHA256

        checkpoint_payload[
            "e11_parent_e9_trainer_sha256"
        ] = E11_PARENT_E9_SHA256

        checkpoint_payload[
            "e11_full_reference_retrained"
        ] = False

        checkpoint_payload[
            "e11_project2_used"
        ] = False

        checkpoint_payload[
            "e11_old_e10_used"
        ] = False

        checkpoint_payload[
            "e11_effective_semantics"
        ] = {
            "critic_steps":
                CRITIC_STEPS,

            "lambda_adv":
                LAMBDA_ADV,

            "lambda_ref":
                LAMBDA_REF,

            "lambda_zc_norm":
                LAMBDA_ZC_NORM,

            "gate_trainable":
                bool(
                    gate_logits.requires_grad
                ),
        }

'''

insertions.append(
    (
        payload_node.end_lineno,
        checkpoint_injection,
    )
)


# ======================================================================
# 7. Locate summary assignment and add E11 provenance
# ======================================================================

summary_nodes = []

for node in ast.walk(
    main_node
):

    if assignment_name(node) == "summary":
        summary_nodes.append(node)


require(
    summary_nodes,
    "Could not locate final summary assignment.",
)

# Final summary is the last summary assignment in main.
summary_node = sorted(
    summary_nodes,
    key=lambda x: x.lineno,
)[-1]


summary_injection = '''

    summary[
        "experiment"
    ] = (
        "E11_CURRENT_ADVV2_COMPONENT_ABLATION"
    )

    summary[
        "e11_ablation"
    ] = E11_ABLATION

    summary[
        "e11_semantic_lock_sha256"
    ] = E11_SEMANTIC_LOCK_SHA256

    summary[
        "e11_artifact_manifest_sha256"
    ] = E11_ARTIFACT_MANIFEST_SHA256

    summary[
        "e11_parent_e9_trainer_sha256"
    ] = E11_PARENT_E9_SHA256

    summary[
        "e11_effective_critic_steps"
    ] = CRITIC_STEPS

    summary[
        "e11_effective_lambda_adv"
    ] = LAMBDA_ADV

    summary[
        "e11_effective_lambda_ref"
    ] = LAMBDA_REF

    summary[
        "e11_effective_lambda_zc_norm"
    ] = LAMBDA_ZC_NORM

    summary[
        "e11_gate_trainable"
    ] = bool(
        gate_logits.requires_grad
    )

    summary[
        "project2_used"
    ] = False

    summary[
        "old_e10_used"
    ] = False

'''

insertions.append(
    (
        summary_node.end_lineno,
        summary_injection,
    )
)


# ======================================================================
# 8. Add explicit runtime banner after args parse
# ======================================================================

parse_nodes = []

for node in ast.walk(
    main_node
):

    if not isinstance(
        node,
        ast.Assign,
    ):
        continue

    if not any(
        isinstance(t, ast.Name)
        and t.id == "args"
        for t in node.targets
    ):
        continue

    if not isinstance(
        node.value,
        ast.Call,
    ):
        continue

    func = node.value.func

    if (
        isinstance(func, ast.Attribute)
        and
        func.attr == "parse_args"
    ):
        parse_nodes.append(node)


require(
    len(parse_nodes) == 1,
    (
        "Expected exactly one args=parse_args(); "
        f"found {len(parse_nodes)}"
    ),
)


parse_node = parse_nodes[0]


banner_injection = '''

    print(
        "=" * 110
    )

    print(
        "E11 current Adv-v2 component ablation"
    )

    print(
        "Ablation:",
        E11_ABLATION,
    )

    print(
        "Effective critic steps:",
        CRITIC_STEPS,
    )

    print(
        "Effective lambda_adv:",
        LAMBDA_ADV,
    )

    print(
        "Effective lambda_ref:",
        LAMBDA_REF,
    )

    print(
        "Effective lambda_zc_norm:",
        LAMBDA_ZC_NORM,
    )

    print(
        "Semantic authority: E3"
    )

    print(
        "Architecture substrate: E9"
    )

    print(
        "Project2 used: FALSE"
    )

    print(
        "=" * 110
    )

'''

insertions.append(
    (
        parse_node.end_lineno,
        banner_injection,
    )
)


# ======================================================================
# 9. Apply insertions from bottom to top so line indices remain stable
# ======================================================================

for after_line, text in sorted(
    insertions,
    key=lambda x: x[0],
    reverse=True,
):

    lines.insert(
        after_line,
        text,
    )


patched = "".join(lines)


# ======================================================================
# 10. Static safety checks BEFORE writing
# ======================================================================

require(
    patched.count(
        'E11_ABLATION == "NOADV"'
    ) == 1,
    "NOADV injection count mismatch.",
)

require(
    patched.count(
        'E11_ABLATION == "FIXEDCRITIC"'
    ) == 1,
    "FIXEDCRITIC injection count mismatch.",
)

require(
    patched.count(
        'E11_ABLATION == "NOREF"'
    ) == 1,
    "NOREF injection count mismatch.",
)

require(
    patched.count(
        'E11_ABLATION == "FROZENGATE"'
    ) == 2,
    (
        "Expected one semantic branch plus "
        "one runtime gate-freeze branch."
    ),
)

require(
    patched.count(
        'E11_ABLATION == "NONORM"'
    ) == 1,
    "NONORM injection count mismatch.",
)


# Canonical current objective must remain exactly present.
compact = "".join(
    patched.split()
)

require(
    (
        "main_loss=("
        "content_ce"
        "+LAMBDA_ZC_NORM*norm_loss"
        "+LAMBDA_REF*ref_loss"
        "-LAMBDA_ADV*adv_ce"
        ")"
    )
    in compact,
    (
        "Canonical E9 main objective was "
        "unexpectedly altered."
    ),
)


# Critic loop itself remains E9's exact logic.
require(
    "CRITIC_STEPS"
    in patched,
    "CRITIC_STEPS missing after patch.",
)


# Historical components must never enter trainer.
for forbidden in [
    "NO_ORTH",
    "NO_HSIC",
    "NO_CONTENT",
]:

    require(
        forbidden not in patched,
        (
            "Historical invalid component "
            f"entered trainer: {forbidden}"
        ),
    )


# No Project2 path.
require(
    "/Project2/"
    not in patched,
    "Project2 path entered E11 trainer.",
)


# Parse final generated Python before writing.
ast.parse(
    patched,
    filename=str(OUT),
)


# ======================================================================
# 11. Write generated trainer
# ======================================================================

OUT.write_text(
    patched
)

OUT_SHA = sha256_file(
    OUT
)

(
    OUT.parent
    / "E11_05_train_current_advv2_ablation_from_E9_V001.sha256"
).write_text(
    f"{OUT_SHA}  {OUT.name}\n"
)


print()
print("=" * 150)
print("E11_05 GENERATED TRAINER AUDIT")
print("=" * 150)

print(
    "PARENT E9 SHA                  : PASS"
)

print(
    "SEMANTIC LOCK                  : PASS"
)

print(
    "ARTIFACT MANIFEST              : PASS"
)

print(
    "SOURCE REIMPLEMENTED           : FALSE"
)

print(
    "E9 SOURCE COPIED               : TRUE"
)

print(
    "E9 OBJECTIVE PRESERVED         : TRUE"
)

print(
    "NOADV                          : INSERTED"
)

print(
    "FIXEDCRITIC                    : INSERTED"
)

print(
    "NOREF                          : INSERTED"
)

print(
    "FROZENGATE                     : INSERTED"
)

print(
    "NONORM                         : INSERTED"
)

print(
    "OLD NO_ORTH                    : FALSE"
)

print(
    "OLD NO_HSIC                    : FALSE"
)

print(
    "OLD NO_CONTENT                 : FALSE"
)

print(
    "PROJECT2 USED                  : FALSE"
)

print()
print(
    "GENERATED TRAINER:"
)

print(
    OUT
)

print()
print(
    "GENERATED TRAINER SHA256:"
)

print(
    OUT_SHA
)

print()
print("=" * 150)
print(
    "FINAL: E11 MINIMAL E9-DERIVED "
    "TRAINER BUILD PASS"
)
print("=" * 150)
