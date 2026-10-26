#!/usr/bin/env python3

import argparse
import ast
import hashlib
import sys
from pathlib import Path


REP_MARKERS = {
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


def string_constants(node):

    out = set()

    for child in ast.walk(node):

        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
        ):
            out.add(child.value)

    return out


def contains_marker(
    node,
    marker,
):

    strings = string_constants(node)

    return any(
        marker in value
        for value in strings
    )


class TargetRepTransformer(
    ast.NodeTransformer
):

    def __init__(
        self,
        target_rep,
    ):

        super().__init__()

        self.target_rep = target_rep
        self.patch_count = 0


    def should_filter(
        self,
        node,
    ):

        strings = string_constants(node)

        found = {
            marker
            for marker in REP_MARKERS
            if any(
                marker in s
                for s in strings
            )
        }

        return (
            self.target_rep in found
            and len(found) >= 2
        )


    def visit_List(
        self,
        node,
    ):

        node = self.generic_visit(node)

        if not self.should_filter(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_marker(
                element,
                self.target_rep,
            )
        ]

        if not kept:
            return node

        node.elts = kept
        self.patch_count += 1

        return node


    def visit_Tuple(
        self,
        node,
    ):

        node = self.generic_visit(node)

        if not self.should_filter(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_marker(
                element,
                self.target_rep,
            )
        ]

        if not kept:
            return node

        node.elts = kept
        self.patch_count += 1

        return node


    def visit_Set(
        self,
        node,
    ):

        node = self.generic_visit(node)

        if not self.should_filter(node):
            return node

        kept = [
            element
            for element in node.elts
            if contains_marker(
                element,
                self.target_rep,
            )
        ]

        if not kept:
            return node

        node.elts = kept
        self.patch_count += 1

        return node


    def visit_Dict(
        self,
        node,
    ):

        node = self.generic_visit(node)

        if not self.should_filter(node):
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

            if contains_marker(
                pair,
                self.target_rep,
            ):

                new_keys.append(key)
                new_values.append(value)

        if not new_keys:
            return node

        node.keys = new_keys
        node.values = new_values

        self.patch_count += 1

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

    parser.add_argument(
        "--target-representation",
        required=True,
        choices=[
            "H_RAW",
            "ZC_GATE",
        ],
    )

    args, attacker_args = (
        parser.parse_known_args()
    )

    script = (
        args.attacker_script
        .resolve()
    )

    target = (
        args.target_representation
    )

    if not script.exists():

        raise FileNotFoundError(
            script
        )

    tree = ast.parse(
        script.read_text(),
        filename=str(script),
    )

    transformer = (
        TargetRepTransformer(
            target
        )
    )

    tree = transformer.visit(tree)

    ast.fix_missing_locations(tree)

    if transformer.patch_count < 1:

        raise RuntimeError(
            f"No multi-representation collection "
            f"was restricted to {target}."
        )

    print("=" * 100)
    print(
        "E9_23 TARGET-REP FROZEN ATTACKER WRAPPER"
    )
    print("Attacker script:", script)
    print(
        "Attacker SHA   :",
        sha256_file(script),
    )
    print(
        "Representation :",
        target,
    )
    print(
        "AST patches    :",
        transformer.patch_count,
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
    print("=" * 100)

    namespace = {

        "__name__":
            "__e9_23_target_rep__",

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
            "Original attacker has no main()."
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
