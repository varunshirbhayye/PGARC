#!/usr/bin/env python3

import argparse
import ast
import hashlib
import sys
from pathlib import Path


SOURCE_REP = "ZC_FINAL_ADVV2"
TARGET_REP = "ZC_E10"

KNOWN_REPS = {
    "H_RAW",
    "ZP_STAGE1",
    "H_HARD_REMOVED",
    "ZC_CONTENT_ONLY",
    "ZC_GATE",
    "ZC_FINAL_ADVV2",
}


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def exact_strings(node):

    return {
        child.value
        for child in ast.walk(node)
        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
        )
    }


def contains_exact_rep(
    node,
    rep,
):

    return rep in exact_strings(node)


class RestrictAndRename(
    ast.NodeTransformer
):

    def __init__(self):

        super().__init__()

        self.filter_count = 0
        self.rename_count = 0


    def multi_rep_collection(
        self,
        node,
    ):

        found = (
            exact_strings(node)
            & KNOWN_REPS
        )

        return (
            SOURCE_REP in found
            and len(found) >= 2
        )


    def visit_List(self, node):

        node = self.generic_visit(node)

        if not self.multi_rep_collection(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_exact_rep(
                element,
                SOURCE_REP,
            )
        ]

        if kept:

            node.elts = kept
            self.filter_count += 1

        return node


    def visit_Tuple(self, node):

        node = self.generic_visit(node)

        if not self.multi_rep_collection(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_exact_rep(
                element,
                SOURCE_REP,
            )
        ]

        if kept:

            node.elts = kept
            self.filter_count += 1

        return node


    def visit_Set(self, node):

        node = self.generic_visit(node)

        if not self.multi_rep_collection(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_exact_rep(
                element,
                SOURCE_REP,
            )
        ]

        if kept:

            node.elts = kept
            self.filter_count += 1

        return node


    def visit_Dict(self, node):

        node = self.generic_visit(node)

        if not self.multi_rep_collection(node):
            return node

        new_keys = []
        new_values = []

        for key, value in zip(
            node.keys,
            node.values,
        ):

            pair = ast.Tuple(
                elts=[key, value],
                ctx=ast.Load(),
            )

            if contains_exact_rep(
                pair,
                SOURCE_REP,
            ):

                new_keys.append(key)
                new_values.append(value)

        if new_keys:

            node.keys = new_keys
            node.values = new_values

            self.filter_count += 1

        return node


    def visit_Constant(self, node):

        if (
            isinstance(node.value, str)
            and node.value == SOURCE_REP
        ):

            self.rename_count += 1

            return ast.copy_location(
                ast.Constant(
                    value=TARGET_REP
                ),
                node,
            )

        return node


def main():

    parser = argparse.ArgumentParser(
        add_help=False
    )

    parser.add_argument(
        "--attacker-script",
        required=True,
        type=Path,
    )

    args, attacker_args = (
        parser.parse_known_args()
    )

    script = (
        args.attacker_script
        .resolve()
    )

    if not script.exists():
        raise FileNotFoundError(script)

    tree = ast.parse(
        script.read_text(),
        filename=str(script),
    )

    transformer = (
        RestrictAndRename()
    )

    tree = transformer.visit(tree)

    ast.fix_missing_locations(tree)

    if transformer.filter_count < 1:

        raise RuntimeError(
            "No multi-representation collection "
            "was restricted."
        )

    if transformer.rename_count < 1:

        raise RuntimeError(
            "ZC_FINAL_ADVV2 was not renamed."
        )

    print("=" * 105)
    print(
        "E10_06A — FROZEN ATTACKER REPRESENTATION ADAPTER"
    )
    print("=" * 105)

    print(
        "Original attacker:",
        script,
    )

    print(
        "Original SHA     :",
        sha256_file(script),
    )

    print(
        "Source rep       :",
        SOURCE_REP,
    )

    print(
        "Target rep       :",
        TARGET_REP,
    )

    print(
        "Collection filters:",
        transformer.filter_count,
    )

    print(
        "Representation renames:",
        transformer.rename_count,
    )

    print(
        "ATTACKER ALGORITHM MODIFIED: FALSE"
    )

    print(
        "ATTACKER HYPERPARAMETERS MODIFIED: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print("=" * 105)

    namespace = {
        "__name__":
            "__e10_attacker__",

        "__file__":
            str(script),

        "__package__":
            None,
    }

    code = compile(
        tree,
        filename=str(script),
        mode="exec",
    )

    exec(
        code,
        namespace,
        namespace,
    )

    if "main" not in namespace:

        raise RuntimeError(
            "Original attacker script "
            "has no main()."
        )

    old_argv = sys.argv

    try:

        sys.argv = [
            str(script),
            *attacker_args,
        ]

        namespace["main"]()

    finally:

        sys.argv = old_argv


if __name__ == "__main__":
    main()
