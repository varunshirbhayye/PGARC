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
# Exact verified canonical sources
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
# C3.01A authority
# ============================================================

C301A_JSON = (
    AUDIT
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_AUDIT_V001.json"
)

EXPECTED_C301A_JSON_SHA = (
    "7e5cdef837805feb5c52a57cb4b1bbe63f0c9c925057d3a9b53ce5e9802d06fa"
)

C301A_DECISION = (
    SUMMARY
    / "C3_01A_CANONICAL_CONTENT_INPUT_SOURCE_DECISION_V001.txt"
)

EXPECTED_C301A_DECISION_SHA = (
    "f7c3ba5b2e5b35c055e3ac6091524a7a74bba5595f4cf91cd50c0406cf998d25"
)


# ============================================================
# Frozen C3.00R topology authority
# ============================================================

C300R_LOCK = (
    CDPT
    / "00_PROTOCOL"
    / "C3_00R_RESOLVED_TARGET_CONTEXT_RESPONSE_REGISTRY_LOCK_V001.json"
)

EXPECTED_C300R_LOCK_SHA = (
    "b61d101ff796969acf94aeb5dd8fd8b52c483349697651e214dafa62555bbc70"
)


# ============================================================
# Outputs
# ============================================================

JSON_OUT = (
    AUDIT
    / "C3_01A2_STAGE1_DATA_PIPELINE_SOURCE_AUDIT_V001.json"
)

TXT_OUT = (
    AUDIT
    / "C3_01A2_STAGE1_DATA_PIPELINE_SOURCE_AUDIT_V001.txt"
)

EXCERPT_OUT = (
    AUDIT
    / "C3_01A2_STAGE1_DATA_PIPELINE_SOURCE_EXCERPTS_V001.txt"
)

DECISION = (
    SUMMARY
    / "C3_01A2_STAGE1_DATA_PIPELINE_SOURCE_DECISION_V001.txt"
)

FINAL_OUTPUTS = [
    JSON_OUT,
    TXT_OUT,
    EXCERPT_OUT,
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
        )
        + "\n",
    )


def dotted_name(node):

    if isinstance(
        node,
        ast.Name,
    ):
        return node.id

    if isinstance(
        node,
        ast.Attribute,
    ):

        parent = dotted_name(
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


def definition_source(
    source,
    node,
):

    segment = ast.get_source_segment(
        source,
        node,
    )

    if segment is None:

        return ""

    return segment


def numbered_source(
    source,
    start,
    end,
):

    lines = source.splitlines()

    start = max(
        1,
        int(start),
    )

    end = min(
        len(lines),
        int(end),
    )

    return "\n".join(
        f"{i:05d}: {lines[i - 1]}"
        for i in range(
            start,
            end + 1,
        )
    )


def class_method_names(node):

    return [
        item.name
        for item in node.body
        if isinstance(
            item,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        )
    ]


def base_names(node):

    result = []

    for base in node.bases:

        name = dotted_name(base)

        if name is None:

            name = ast.unparse(base)

        result.append(name)

    return result


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Immutability
    # --------------------------------------------------------

    existing = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]

    if existing:

        raise RuntimeError(
            "Refusing to overwrite existing "
            "C3.01A2 V001 artifact(s):\n"
            +
            "\n".join(existing)
        )


    # --------------------------------------------------------
    # 2. Verify provenance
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

    c301a_json_sha = verify_file(
        C301A_JSON,
        EXPECTED_C301A_JSON_SHA,
        "C3.01A audit JSON",
    )

    c301a_decision_sha = verify_file(
        C301A_DECISION,
        EXPECTED_C301A_DECISION_SHA,
        "C3.01A decision",
    )

    c300r_lock_sha = verify_file(
        C300R_LOCK,
        EXPECTED_C300R_LOCK_SHA,
        "C3.00R resolved registry lock",
    )


    if (
        "FINAL=DIAGNOSTIC_COMPLETE"
        not in
        C301A_DECISION.read_text(
            encoding="utf-8",
        )
    ):

        raise RuntimeError(
            "C3.01A is not DIAGNOSTIC_COMPLETE"
        )


    c300r_lock = json.loads(
        C300R_LOCK.read_text(
            encoding="utf-8",
        )
    )


    if (
        c300r_lock.get(
            "status"
        )
        !=
        "LOCKED_PASS"
    ):

        raise RuntimeError(
            "C3.00R topology is not LOCKED_PASS"
        )


    # --------------------------------------------------------
    # 3. Parse exact Stage1 source
    # --------------------------------------------------------

    source = STAGE1.read_text(
        encoding="utf-8",
        errors="strict",
    )

    tree = ast.parse(
        source,
        filename=str(STAGE1),
    )


    # --------------------------------------------------------
    # 4. Inventory classes/functions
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
                        node.end_lineno,

                    "bases":
                        base_names(node),

                    "methods":
                        class_method_names(node),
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
                        node.end_lineno,
                }
            )


        elif isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
            ),
        ):

            imports.append(
                {
                    "lineno":
                        node.lineno,

                    "source":
                        definition_source(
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
    # 5. Identify dataset/collator-like classes structurally
    # --------------------------------------------------------

    relevant_classes = []


    for node in tree.body:

        if not isinstance(
            node,
            ast.ClassDef,
        ):

            continue


        methods = set(
            class_method_names(
                node
            )
        )

        bases = set(
            base_names(
                node
            )
        )

        lower_name = (
            node.name.lower()
        )


        reasons = []


        if "__getitem__" in methods:

            reasons.append(
                "HAS___GETITEM__"
            )


        if "__len__" in methods:

            reasons.append(
                "HAS___LEN__"
            )


        if "__call__" in methods:

            reasons.append(
                "HAS___CALL__"
            )


        if any(
            "dataset"
            in base.lower()
            for base
            in bases
        ):

            reasons.append(
                "DATASET_BASE"
            )


        if (
            "collat"
            in lower_name
        ):

            reasons.append(
                "COLLATOR_NAME"
            )


        if (
            "dataset"
            in lower_name
        ):

            reasons.append(
                "DATASET_NAME"
            )


        if reasons:

            relevant_classes.append(
                {
                    "name":
                        node.name,

                    "lineno":
                        node.lineno,

                    "end_lineno":
                        node.end_lineno,

                    "bases":
                        base_names(node),

                    "methods":
                        class_method_names(node),

                    "reasons":
                        reasons,

                    "source":
                        definition_source(
                            source,
                            node,
                        ),
                }
            )


    # --------------------------------------------------------
    # 6. Identify input/data-related functions
    # --------------------------------------------------------

    relevant_functions = []


    semantic_terms = (
        "data",
        "dataset",
        "load",
        "parse",
        "collat",
        "token",
        "text",
        "utter",
        "speaker",
        "content",
        "persona",
        "split",
    )


    for node in tree.body:

        if not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):

            continue


        lower_name = (
            node.name.lower()
        )


        body_source = (
            definition_source(
                source,
                node,
            )
        )


        if (
            any(
                term in lower_name
                for term
                in semantic_terms
            )
            or
            any(
                term
                in body_source.lower()
                for term
                in [
                    "tokenizer",
                    "input_ids",
                    "attention_mask",
                    "max_length",
                    "dataset",
                    "text",
                    "utterance",
                    "join(",
                    "sep_token",
                ]
            )
        ):

            relevant_functions.append(
                {
                    "name":
                        node.name,

                    "lineno":
                        node.lineno,

                    "end_lineno":
                        node.end_lineno,

                    "source":
                        body_source,
                }
            )


    # --------------------------------------------------------
    # 7. Exact tokenizer calls
    # --------------------------------------------------------

    tokenizer_calls = []


    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):

            continue


        function = dotted_name(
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


        lower = (
            (
                function
                or
                ""
            )
            +
            " "
            +
            segment
        ).lower()


        if (
            "tokenizer"
            in lower
            or
            "encode_plus"
            in lower
            or
            "batch_encode_plus"
            in lower
            or
            "from_pretrained"
            in lower
        ):

            tokenizer_calls.append(
                {
                    "lineno":
                        node.lineno,

                    "end_lineno":
                        node.end_lineno,

                    "function":
                        function,

                    "source":
                        segment,
                }
            )


    tokenizer_calls.sort(
        key=lambda x: x[
            "lineno"
        ]
    )


    # --------------------------------------------------------
    # 8. DataLoader / Collator / Dataset construction calls
    # --------------------------------------------------------

    data_calls = []


    for node in ast.walk(tree):

        if not isinstance(
            node,
            ast.Call,
        ):

            continue


        function = dotted_name(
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


        lower = (
            (
                function
                or
                ""
            )
            +
            " "
            +
            segment
        ).lower()


        if any(
            marker
            in
            lower
            for marker
            in [
                "dataloader",
                "collator",
                "dataset",
                "tensordataset",
                "random_split",
                "subset",
            ]
        ):

            data_calls.append(
                {
                    "lineno":
                        node.lineno,

                    "end_lineno":
                        node.end_lineno,

                    "function":
                        function,

                    "source":
                        segment,
                }
            )


    data_calls.sort(
        key=lambda x: x[
            "lineno"
        ]
    )


    # --------------------------------------------------------
    # 9. Keyword line inventory
    # --------------------------------------------------------

    patterns = {
        "input_ids":
            r"\binput_ids\b",

        "attention_mask":
            r"\battention_mask\b",

        "tokenizer":
            r"\btokenizer\b",

        "max_length":
            r"\bmax_length\b",

        "padding":
            r"\bpadding\b",

        "truncation":
            r"\btruncation\b",

        "text":
            r"\btext\b|\btexts\b",

        "utterance":
            r"\butterance\b|\butterances\b|\butter\b",

        "history_context":
            r"\bhistory\b|\bcontext\b",

        "speaker":
            r"\bspeaker\b",

        "persona":
            r"\bpersona\b",

        "content":
            r"\bcontent\b",

        "join":
            r"\.join\s*\(",

        "sep":
            r"sep_token|\[SEP\]|</s>|<sep>",

        "getitem":
            r"__getitem__",

        "call":
            r"__call__",

        "dataset":
            r"\bDataset\b|\bdataset\b",

        "collator":
            r"\bCollator\b|\bcollator\b",
    }


    source_lines = (
        source.splitlines()
    )


    keyword_matches = {}


    for label, pattern in (
        patterns.items()
    ):

        regex = re.compile(
            pattern,
            flags=re.IGNORECASE,
        )


        matches = []


        for lineno, line in enumerate(
            source_lines,
            start=1,
        ):

            if regex.search(line):

                matches.append(
                    {
                        "lineno":
                            lineno,

                        "text":
                            line,
                    }
                )


        keyword_matches[
            label
        ] = matches


    # --------------------------------------------------------
    # 10. Resolve project-local imports
    # --------------------------------------------------------

    local_imports = []


    for item in imports:

        statement = (
            item[
                "source"
            ]
            or
            ""
        )


        candidate_modules = []


        if statement.startswith(
            "from "
        ):

            pieces = statement.split()

            if len(pieces) >= 2:

                candidate_modules.append(
                    pieces[1]
                )


        elif statement.startswith(
            "import "
        ):

            body = statement[
                len(
                    "import "
                ):
            ]


            for part in body.split(","):

                candidate_modules.append(
                    part.strip()
                    .split()[0]
                )


        for module in candidate_modules:

            top = (
                module.split(".")[0]
            )


            candidates = [
                ROOT
                / f"{top}.py",

                TRAINING
                / f"{top}.py",

                ROOT
                / top
                / "__init__.py",

                TRAINING
                / top
                / "__init__.py",
            ]


            existing = [
                path
                for path in candidates
                if path.exists()
            ]


            if existing:

                local_imports.append(
                    {
                        "module":
                            module,

                        "import_lineno":
                            item[
                                "lineno"
                            ],

                        "resolved":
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
                                for path in existing
                            ],
                    }
                )


    # --------------------------------------------------------
    # 11. Write exact relevant definitions
    # --------------------------------------------------------

    excerpt = []

    excerpt.append(
        "C3.01A2 CANONICAL STAGE1 DATA-PIPELINE SOURCE EXCERPTS"
    )

    excerpt.append(
        "=" * 100
    )

    excerpt.append(
        f"source={STAGE1}"
    )

    excerpt.append(
        f"sha256={stage1_sha}"
    )

    excerpt.append("")


    excerpt.append(
        "STRUCTURALLY RELEVANT CLASSES"
    )

    excerpt.append(
        "=" * 100
    )


    if not relevant_classes:

        excerpt.append(
            "NONE"
        )


    for item in relevant_classes:

        excerpt.append("")

        excerpt.append(
            "#" * 100
        )

        excerpt.append(
            f"CLASS={item['name']}"
        )

        excerpt.append(
            f"LINES={item['lineno']}-{item['end_lineno']}"
        )

        excerpt.append(
            f"BASES={item['bases']}"
        )

        excerpt.append(
            f"METHODS={item['methods']}"
        )

        excerpt.append(
            f"REASONS={item['reasons']}"
        )

        excerpt.append(
            "#" * 100
        )

        excerpt.append(
            numbered_source(
                source,
                item[
                    "lineno"
                ],
                item[
                    "end_lineno"
                ],
            )
        )


    excerpt.append("")

    excerpt.append(
        "INPUT/DATA-RELATED TOP-LEVEL FUNCTIONS"
    )

    excerpt.append(
        "=" * 100
    )


    if not relevant_functions:

        excerpt.append(
            "NONE"
        )


    for item in relevant_functions:

        excerpt.append("")

        excerpt.append(
            "#" * 100
        )

        excerpt.append(
            f"FUNCTION={item['name']}"
        )

        excerpt.append(
            f"LINES={item['lineno']}-{item['end_lineno']}"
        )

        excerpt.append(
            "#" * 100
        )

        excerpt.append(
            numbered_source(
                source,
                item[
                    "lineno"
                ],
                item[
                    "end_lineno"
                ],
            )
        )


    excerpt.append("")

    excerpt.append(
        "TOKENIZER CALLS"
    )

    excerpt.append(
        "=" * 100
    )


    if not tokenizer_calls:

        excerpt.append(
            "NONE"
        )


    for item in tokenizer_calls:

        excerpt.append("")

        excerpt.append(
            f"LINES={item['lineno']}-{item['end_lineno']}"
        )

        excerpt.append(
            item[
                "source"
            ]
        )


    excerpt.append("")

    excerpt.append(
        "DATASET/COLLATOR/DATALOADER CALLS"
    )

    excerpt.append(
        "=" * 100
    )


    if not data_calls:

        excerpt.append(
            "NONE"
        )


    for item in data_calls:

        excerpt.append("")

        excerpt.append(
            f"LINES={item['lineno']}-{item['end_lineno']}"
        )

        excerpt.append(
            item[
                "source"
            ]
        )


    excerpt.append("")

    excerpt.append(
        "LOCAL IMPORTS"
    )

    excerpt.append(
        "=" * 100
    )


    if not local_imports:

        excerpt.append(
            "NONE"
        )


    for item in local_imports:

        excerpt.append(
            json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
            )
        )


    atomic_write_text(
        EXCERPT_OUT,
        "\n".join(
            excerpt
        )
        +
        "\n",
    )


    # --------------------------------------------------------
    # 12. Machine audit
    # --------------------------------------------------------

    result = {
        "status":
            "DIAGNOSTIC_COMPLETE",

        "version":
            "C3.01A2_V001",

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

        "upstream": {
            "C3_01A_json": {
                "path":
                    str(
                        C301A_JSON
                    ),

                "sha256":
                    c301a_json_sha,
            },

            "C3_01A_decision": {
                "path":
                    str(
                        C301A_DECISION
                    ),

                "sha256":
                    c301a_decision_sha,
            },

            "C3_00R_lock": {
                "path":
                    str(
                        C300R_LOCK
                    ),

                "sha256":
                    c300r_lock_sha,
            },
        },

        "classes":
            classes,

        "functions":
            functions,

        "relevant_classes":
            relevant_classes,

        "relevant_functions":
            [
                {
                    "name":
                        item[
                            "name"
                        ],

                    "lineno":
                        item[
                            "lineno"
                        ],

                    "end_lineno":
                        item[
                            "end_lineno"
                        ],
                }
                for item in relevant_functions
            ],

        "tokenizer_calls":
            tokenizer_calls,

        "data_calls":
            data_calls,

        "keyword_matches":
            keyword_matches,

        "local_imports":
            local_imports,

        "source_excerpt": {
            "path":
                str(
                    EXCERPT_OUT
                ),

            "sha256":
                sha256_path(
                    EXCERPT_OUT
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

            "C3_example_topology_modified":
                False,
        },
    }


    atomic_write_json(
        JSON_OUT,
        result,
    )


    # --------------------------------------------------------
    # 13. Human report
    # --------------------------------------------------------

    report = []

    report.append(
        "C3.01A2 STAGE1 DATA-PIPELINE SOURCE AUDIT"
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

    report.append(
        f"relevant_class_count="
        f"{len(relevant_classes)}"
    )

    report.append(
        f"relevant_function_count="
        f"{len(relevant_functions)}"
    )

    report.append(
        f"tokenizer_call_count="
        f"{len(tokenizer_calls)}"
    )

    report.append(
        f"data_call_count="
        f"{len(data_calls)}"
    )

    report.append("")


    report.append(
        "RELEVANT CLASSES"
    )

    report.append(
        "-" * 100
    )


    for item in relevant_classes:

        report.append(
            f"{item['name']} "
            f"lines={item['lineno']}-{item['end_lineno']} "
            f"bases={item['bases']} "
            f"methods={item['methods']} "
            f"reasons={item['reasons']}"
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
        f"source_excerpt={EXCERPT_OUT}"
    )

    report.append(
        f"source_excerpt_sha256="
        f"{sha256_path(EXCERPT_OUT)}"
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
        "C3_example_topology_modified=False"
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
    # 14. Decision
    # --------------------------------------------------------

    decision_lines = [
        "C3.01A2 STAGE1 DATA-PIPELINE SOURCE DECISION V001",
        "=" * 100,
        "FINAL=DIAGNOSTIC_COMPLETE",
        "The exact canonical Stage1 dataset/collator/tokenizer source contract has been statically audited.",
        "No target serialization rule has yet been locked.",
        "No model, tokenizer, dataset, embedding, or training operation was performed.",
        "The resolved C3.00R target example topology remains unchanged.",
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
    # 15. Console
    # --------------------------------------------------------

    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "C3.01A2 SUMMARY"
    )

    print(
        "-" * 100
    )

    print(
        f"relevant_class_count="
        f"{len(relevant_classes)}"
    )

    print(
        f"relevant_function_count="
        f"{len(relevant_functions)}"
    )

    print(
        f"tokenizer_call_count="
        f"{len(tokenizer_calls)}"
    )

    print(
        f"data_call_count="
        f"{len(data_calls)}"
    )

    print("")

    print(
        "----- STAGE1 DATA PIPELINE EXCERPT BEGIN -----"
    )

    print(
        EXCERPT_OUT.read_text(
            encoding="utf-8",
        )
    )

    print(
        "----- STAGE1 DATA PIPELINE EXCERPT END -----"
    )


try:

    main()


except Exception as exc:

    print(
        "C3.01A2 STAGE1 DATA-PIPELINE "
        "SOURCE AUDIT FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
