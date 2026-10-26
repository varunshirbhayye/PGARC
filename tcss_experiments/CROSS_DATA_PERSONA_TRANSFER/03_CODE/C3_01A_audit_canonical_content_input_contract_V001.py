#!/usr/bin/env python3

from pathlib import Path
import ast
import hashlib
import json
import os
import re
import sys
import traceback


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
SUMMARY = CDPT / "07_SUMMARY"


# ============================================================
# Canonical sources
# ============================================================

STAGE1 = (
    TRAINING
    / "train_stage1_persona_subspace.py"
)

EXPECTED_STAGE1_SHA = (
    "54978e23cb24f1e336a1282d7e2f1d83213bd10db9652e799867a0bc999c1120"
)


STAGE2 = (
    TRAINING
    / "train_stage2_gated_teacher.py"
)

EXPECTED_STAGE2_SHA = (
    "662e446eed6759f68a39fb2e80b6fc616bcbbf0c1fe12b6d216bc20eda09e222"
)


# ============================================================
# Frozen C3.00R authority
# ============================================================

C300R_LOCK = (
    CDPT
    / "00_PROTOCOL"
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

EXPECTED_C300R_LOCK_SHA = (
    "b61d101ff796969acf94aeb5dd8fd8b52c483349697651e214dafa62555bbc70"
)


C300R_DECISION = (
    SUMMARY
    / "C3_00R_EXACT_EXAMPLE_OVERLAP_RESOLUTION_DECISION_V001.txt"
)

EXPECTED_C300R_DECISION_SHA = (
    "5cf71a3a4233bf15cd47e2d95c101e31f3569a02e67a6672e87b44c2e2aa08c5"
)


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    AUDIT
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_AUDIT_V001.json"
)

TXT_OUT = (
    AUDIT
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_AUDIT_V001.txt"
)

SOURCE_EXCERPT = (
    AUDIT
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_EXCERPTS_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_DECISION_V001.txt"
)

FINAL_OUTPUTS = [
    JSON_OUT,
    TXT_OUT,
    SOURCE_EXCERPT,
    DECISION,
]


# ============================================================
# Helpers
# ============================================================

def sha256_path(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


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
            f"Temporary output already exists: {temp}"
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
        )
        + "\n",
    )


def numbered_context(
    lines,
    line_numbers,
    radius=5,
):

    wanted = set()

    for number in line_numbers:

        start = max(
            1,
            number - radius,
        )

        end = min(
            len(lines),
            number + radius,
        )

        for n in range(
            start,
            end + 1,
        ):

            wanted.add(n)

    output = []

    previous = None

    for n in sorted(wanted):

        if (
            previous is not None
            and
            n != previous + 1
        ):

            output.append(
                "..."
            )

        output.append(
            f"{n:05d}: "
            f"{lines[n - 1]}"
        )

        previous = n

    return "\n".join(output)


def function_name(node):

    if isinstance(
        node,
        ast.Name,
    ):

        return node.id

    if isinstance(
        node,
        ast.Attribute,
    ):

        parent = function_name(
            node.value
        )

        if parent:

            return (
                parent
                +
                "."
                +
                node.attr
            )

        return node.attr

    return None


def literal_or_source(
    node,
    source,
):

    try:

        return ast.literal_eval(
            node
        )

    except Exception:

        segment = ast.get_source_segment(
            source,
            node,
        )

        return segment


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Immutability
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]

    if existing:

        raise RuntimeError(
            "Refusing to overwrite existing "
            "C3.01A V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # Verify authorities
    # --------------------------------------------------------

    stage1_sha = verify_file(
        STAGE1,
        EXPECTED_STAGE1_SHA,
        "canonical Stage1 source",
    )

    stage2_sha = verify_file(
        STAGE2,
        EXPECTED_STAGE2_SHA,
        "canonical Stage2 source",
    )

    c300r_lock_sha = verify_file(
        C300R_LOCK,
        EXPECTED_C300R_LOCK_SHA,
        "C3.00R lock",
    )

    c300r_decision_sha = verify_file(
        C300R_DECISION,
        EXPECTED_C300R_DECISION_SHA,
        "C3.00R decision",
    )


    if (
        "FINAL=PASS"
        not in
        C300R_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C3.00R is not PASS"
        )


    # --------------------------------------------------------
    # Read exact verified source
    # --------------------------------------------------------

    source = STAGE2.read_text(
        encoding="utf-8",
        errors="strict",
    )

    lines = source.splitlines()


    tree = ast.parse(
        source,
        filename=str(STAGE2),
    )


    # --------------------------------------------------------
    # Inventory definitions
    # --------------------------------------------------------

    classes = []

    functions = []

    imports = []


    for node in ast.walk(tree):

        if isinstance(
            node,
            ast.ClassDef,
        ):

            classes.append(
                {
                    "name":
                        node.name,

                    "lineno":
                        node.lineno,

                    "end_lineno":
                        getattr(
                            node,
                            "end_lineno",
                            None,
                        ),
                }
            )


        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):

            functions.append(
                {
                    "name":
                        node.name,

                    "lineno":
                        node.lineno,

                    "end_lineno":
                        getattr(
                            node,
                            "end_lineno",
                            None,
                        ),
                }
            )


        elif isinstance(
            node,
            ast.Import,
        ):

            imports.append(
                {
                    "lineno":
                        node.lineno,

                    "source":
                        ast.get_source_segment(
                            source,
                            node,
                        ),
                }
            )


        elif isinstance(
            node,
            ast.ImportFrom,
        ):

            imports.append(
                {
                    "lineno":
                        node.lineno,

                    "source":
                        ast.get_source_segment(
                            source,
                            node,
                        ),
                }
            )


    classes.sort(
        key=lambda x: x[
            "lineno"
        ]
    )

    functions.sort(
        key=lambda x: x[
            "lineno"
        ]
    )

    imports.sort(
        key=lambda x: x[
            "lineno"
        ]
    )


    # --------------------------------------------------------
    # CLI argument audit
    # --------------------------------------------------------

    cli_arguments = []


    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):

            continue


        name = function_name(
            node.func
        )


        if (
            name is None
            or
            not name.endswith(
                ".add_argument"
            )
        ):

            continue


        positional = [
            literal_or_source(
                arg,
                source,
            )
            for arg in node.args
        ]


        keywords = {
            kw.arg:
                literal_or_source(
                    kw.value,
                    source,
                )
            for kw in node.keywords
            if kw.arg is not None
        }


        cli_arguments.append(
            {
                "lineno":
                    node.lineno,

                "positional":
                    positional,

                "keywords":
                    keywords,

                "source":
                    ast.get_source_segment(
                        source,
                        node,
                    ),
            }
        )


    cli_arguments.sort(
        key=lambda x: x[
            "lineno"
        ]
    )


    # --------------------------------------------------------
    # Relevant tokenizer/data-input calls
    # --------------------------------------------------------

    call_keywords = (
        "tokenizer",
        "from_pretrained",
        "input_ids",
        "attention_mask",
        "encode",
        "extract_representations",
        "Dataset",
        "DataLoader",
    )


    relevant_calls = []


    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):

            continue


        name = function_name(
            node.func
        )


        segment = (
            ast.get_source_segment(
                source,
                node,
            )
            or
            ""
        )


        haystack = (
            (
                name
                or
                ""
            )
            +
            " "
            +
            segment
        ).lower()


        if any(
            keyword.lower()
            in
            haystack
            for keyword
            in call_keywords
        ):

            relevant_calls.append(
                {
                    "lineno":
                        node.lineno,

                    "function":
                        name,

                    "source":
                        segment,
                }
            )


    relevant_calls.sort(
        key=lambda x: x[
            "lineno"
        ]
    )


    # --------------------------------------------------------
    # Keyword source-line audit
    # --------------------------------------------------------

    patterns = {
        "tokenizer":
            r"\btokenizer\b",

        "max_length":
            r"\bmax_length\b",

        "input_ids":
            r"\binput_ids\b",

        "attention_mask":
            r"\battention_mask\b",

        "dataset":
            r"\bdataset\b|\bDataset\b",

        "text":
            r"\btext\b|\btexts\b",

        "utterance":
            r"\butterance\b|\butterances\b",

        "content":
            r"\bcontent\b",

        "history_context":
            r"\bhistory\b|\bcontext\b",

        "join":
            r"\.join\s*\(",

        "sep_token":
            r"sep_token|\[SEP\]",

        "cls_pooling":
            (
                r"last_hidden_state"
                r"\s*\[\s*:\s*,\s*0\s*\]"
            ),

        "padding":
            r"\bpadding\b",

        "truncation":
            r"\btruncation\b",

        "speaker":
            r"\bspeaker\b",
    }


    keyword_matches = {}


    all_relevant_lines = set()


    for label, pattern in (
        patterns.items()
    ):

        regex = re.compile(
            pattern,
            flags=re.IGNORECASE,
        )


        matches = []


        for line_number, line in enumerate(
            lines,
            start=1,
        ):

            if regex.search(
                line
            ):

                matches.append(
                    {
                        "lineno":
                            line_number,

                        "text":
                            line,
                    }
                )

                all_relevant_lines.add(
                    line_number
                )


        keyword_matches[
            label
        ] = matches


    # --------------------------------------------------------
    # Relevant function/class excerpts
    # --------------------------------------------------------

    semantic_function_names = []

    semantic_keywords = (
        "dataset",
        "load",
        "token",
        "extract",
        "represent",
        "train",
        "eval",
        "forward",
        "encode",
        "content",
    )


    for item in (
        classes
        +
        functions
    ):

        lower_name = (
            item[
                "name"
            ]
            .lower()
        )


        if any(
            keyword
            in
            lower_name
            for keyword
            in semantic_keywords
        ):

            semantic_function_names.append(
                item
            )


    # --------------------------------------------------------
    # Detect local Python imports under project root
    # --------------------------------------------------------

    local_import_candidates = []


    for item in imports:

        statement = (
            item[
                "source"
            ]
            or
            ""
        )


        modules = []


        if statement.startswith(
            "from "
        ):

            module = (
                statement
                .split()[1]
            )

            modules.append(
                module
            )


        elif statement.startswith(
            "import "
        ):

            body = (
                statement[
                    len("import "):
                ]
            )


            for part in body.split(
                ","
            ):

                modules.append(
                    part.strip()
                    .split()[0]
                )


        for module in modules:

            top_name = (
                module.split(
                    "."
                )[0]
            )


            candidates = [
                ROOT
                /
                (
                    top_name
                    +
                    ".py"
                ),

                TRAINING
                /
                (
                    top_name
                    +
                    ".py"
                ),
            ]


            existing = [
                path
                for path in candidates
                if path.exists()
            ]


            if existing:

                local_import_candidates.append(
                    {
                        "module":
                            module,

                        "import_line":
                            item[
                                "lineno"
                            ],

                        "paths":
                            [
                                {
                                    "path":
                                        str(
                                            path
                                        ),

                                    "sha256":
                                        sha256_path(
                                            path
                                        ),
                                }
                                for path
                                in existing
                            ],
                    }
                )


    # --------------------------------------------------------
    # Save exact excerpt
    # --------------------------------------------------------

    excerpt_lines = []

    excerpt_lines.append(
        "C3.01A CANONICAL STAGE2 INPUT-CONTRACT SOURCE EXCERPTS"
    )

    excerpt_lines.append(
        "=" * 100
    )

    excerpt_lines.append(
        f"source={STAGE2}"
    )

    excerpt_lines.append(
        f"sha256={stage2_sha}"
    )

    excerpt_lines.append("")


    excerpt_lines.append(
        "RELEVANT SOURCE CONTEXT"
    )

    excerpt_lines.append(
        "-" * 100
    )


    excerpt_lines.append(
        numbered_context(
            lines,
            sorted(
                all_relevant_lines
            ),
            radius=4,
        )
    )


    excerpt_lines.append("")

    excerpt_lines.append(
        "DEFINITIONS"
    )

    excerpt_lines.append(
        "-" * 100
    )


    for item in semantic_function_names:

        start = item[
            "lineno"
        ]

        end = item[
            "end_lineno"
        ]


        if end is None:

            end = start


        excerpt_lines.append(
            f"{item['name']} "
            f"lines={start}-{end}"
        )


    atomic_write_text(
        SOURCE_EXCERPT,
        "\n".join(
            excerpt_lines
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # Machine report
    # --------------------------------------------------------

    result = {
        "status":
            "DIAGNOSTIC_COMPLETE",

        "version":
            "C3.01A_V001",

        "stage1": {
            "path":
                str(
                    STAGE1
                ),

            "sha256":
                stage1_sha,
        },

        "stage2": {
            "path":
                str(
                    STAGE2
                ),

            "sha256":
                stage2_sha,
        },

        "C3_00R": {
            "lock_path":
                str(
                    C300R_LOCK
                ),

            "lock_sha256":
                c300r_lock_sha,

            "decision_path":
                str(
                    C300R_DECISION
                ),

            "decision_sha256":
                c300r_decision_sha,
        },

        "classes":
            classes,

        "functions":
            functions,

        "imports":
            imports,

        "local_import_candidates":
            local_import_candidates,

        "cli_arguments":
            cli_arguments,

        "relevant_calls":
            relevant_calls,

        "keyword_matches":
            keyword_matches,

        "source_excerpt": {
            "path":
                str(
                    SOURCE_EXCERPT
                ),

            "sha256":
                sha256_path(
                    SOURCE_EXCERPT
                ),
        },

        "safety": {
            "model_loaded":
                False,

            "tokenizer_loaded":
                False,

            "dataset_loaded":
                False,

            "embedding_generated":
                False,

            "training_performed":
                False,

            "C3_examples_modified":
                False,
        },
    }


    atomic_write_json(
        JSON_OUT,
        result,
    )


    # --------------------------------------------------------
    # Human report
    # --------------------------------------------------------

    report = []

    report.append(
        "C3.01A CANONICAL CONTENT INPUT SOURCE AUDIT"
    )

    report.append(
        "=" * 100
    )

    report.append(
        "STATUS=DIAGNOSTIC_COMPLETE"
    )

    report.append("")

    report.append(
        f"stage1_sha256={stage1_sha}"
    )

    report.append(
        f"stage2_sha256={stage2_sha}"
    )

    report.append("")


    report.append(
        "CLASSES"
    )

    report.append(
        "-" * 100
    )


    for item in classes:

        report.append(
            f"{item['lineno']}: "
            f"{item['name']}"
        )


    report.append("")

    report.append(
        "RELEVANT FUNCTIONS"
    )

    report.append(
        "-" * 100
    )


    for item in semantic_function_names:

        report.append(
            f"{item['lineno']}: "
            f"{item['name']}"
        )


    report.append("")

    report.append(
        "INPUT-RELATED CLI ARGUMENTS"
    )

    report.append(
        "-" * 100
    )


    for item in cli_arguments:

        text = (
            item[
                "source"
            ]
            or
            ""
        )


        lower = text.lower()


        if any(
            keyword
            in
            lower
            for keyword
            in [
                "max_length",
                "batch",
                "data",
                "dataset",
                "train",
                "validation",
                "token",
                "text",
                "utterance",
                "content",
            ]
        ):

            report.append(
                f"{item['lineno']}: "
                f"{text}"
            )


    report.append("")

    report.append(
        "KEYWORD COUNTS"
    )

    report.append(
        "-" * 100
    )


    for label in sorted(
        keyword_matches
    ):

        report.append(
            f"{label}_matches="
            f"{len(keyword_matches[label])}"
        )


    report.append("")

    report.append(
        "LOCAL IMPORT CANDIDATES"
    )

    report.append(
        "-" * 100
    )


    if local_import_candidates:

        for item in (
            local_import_candidates
        ):

            report.append(
                f"module={item['module']} "
                f"paths={item['paths']}"
            )

    else:

        report.append(
            "NONE"
        )


    report.append("")

    report.append(
        f"source_excerpt={SOURCE_EXCERPT}"
    )

    report.append(
        f"source_excerpt_sha256="
        f"{sha256_path(SOURCE_EXCERPT)}"
    )

    report.append("")

    report.append(
        "model_loaded=False"
    )

    report.append(
        "tokenizer_loaded=False"
    )

    report.append(
        "dataset_loaded=False"
    )

    report.append(
        "C3_examples_modified=False"
    )


    atomic_write_text(
        TXT_OUT,
        "\n".join(
            report
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.01A CANONICAL CONTENT INPUT SOURCE DECISION V001",
        "=" * 100,
        "FINAL=DIAGNOSTIC_COMPLETE",
        "The exact canonical Stage2 source has been statically audited before defining target-context serialization.",
        "No serialization rule has been guessed or locked.",
        "No model, tokenizer, dataset, embedding, or training operation was performed.",
        "The resolved C3.00R example topology remains unchanged.",
        "",
        "NEXT=C3_01B_INTERPRET_AND_LOCK_TARGET_CONTENT_SERIALIZATION",
    ]


    atomic_write_text(
        DECISION,
        "\n".join(
            decision_lines
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C3.01A SOURCE AUDIT SUMMARY"
    )

    print(
        "-" * 100
    )

    print(
        f"stage1_sha256={stage1_sha}"
    )

    print(
        f"stage2_sha256={stage2_sha}"
    )

    print(
        f"class_count={len(classes)}"
    )

    print(
        f"function_count={len(functions)}"
    )

    print(
        f"tokenizer_matches="
        f"{len(keyword_matches['tokenizer'])}"
    )

    print(
        f"max_length_matches="
        f"{len(keyword_matches['max_length'])}"
    )

    print(
        f"utterance_matches="
        f"{len(keyword_matches['utterance'])}"
    )

    print(
        f"history_context_matches="
        f"{len(keyword_matches['history_context'])}"
    )

    print(
        f"sep_token_matches="
        f"{len(keyword_matches['sep_token'])}"
    )

    print(
        f"join_matches="
        f"{len(keyword_matches['join'])}"
    )

    print("")

    print(
        "----- SOURCE EXCERPT BEGIN -----"
    )

    print(
        SOURCE_EXCERPT.read_text(
            encoding="utf-8",
        )
    )

    print(
        "----- SOURCE EXCERPT END -----"
    )


try:

    main()


except Exception as exc:

    print(
        "C3.01A CONTENT INPUT "
        "SOURCE AUDIT FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
