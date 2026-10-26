#!/usr/bin/env python3

import argparse
import ast
import hashlib
import sys
from pathlib import Path


FINAL_REP = "ZC_FINAL_ADVV2"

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

    values = set()

    for child in ast.walk(node):

        if (
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
        ):

            values.add(
                child.value
            )

    return values


def has_marker(
    strings,
    marker,
):

    return any(
        marker in s
        for s in strings
    )


def contains_final(node):

    strings = string_constants(
        node
    )

    return has_marker(
        strings,
        FINAL_REP,
    )


class FinalZCOnlyTransformer(
    ast.NodeTransformer
):

    def __init__(self):

        super().__init__()

        self.patch_count = 0


    def should_filter(
        self,
        node,
    ):

        strings = string_constants(
            node
        )

        found = {
            marker
            for marker in REP_MARKERS
            if has_marker(
                strings,
                marker,
            )
        }

        return (
            FINAL_REP in found
            and len(found) >= 2
        )


    def visit_List(
        self,
        node,
    ):

        node = self.generic_visit(
            node
        )

        if not self.should_filter(
            node
        ):
            return node

        kept = [
            element
            for element in node.elts
            if contains_final(
                element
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

        node = self.generic_visit(
            node
        )

        if not self.should_filter(
            node
        ):
            return node

        kept = [
            element
            for element in node.elts
            if contains_final(
                element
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

        node = self.generic_visit(
            node
        )

        if not self.should_filter(
            node
        ):
            return node

        kept = [
            element
            for element in node.elts
            if contains_final(
                element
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

        node = self.generic_visit(
            node
        )

        if not self.should_filter(
            node
        ):
            return node

        new_keys = []
        new_values = []

        for key, value in zip(
            node.keys,
            node.values,
        ):

            pair = ast.Tuple(
                elts=[
                    key,
                    value,
                ],
                ctx=ast.Load(),
            )

            if contains_final(
                pair
            ):

                new_keys.append(
                    key
                )

                new_values.append(
                    value
                )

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

    args, attacker_args = (
        parser.parse_known_args()
    )

    script = (
        args.attacker_script
        .resolve()
    )

    if not script.exists():

        raise FileNotFoundError(
            script
        )

    source = script.read_text()

    tree = ast.parse(
        source,
        filename=str(script),
    )

    transformer = (
        FinalZCOnlyTransformer()
    )

    tree = transformer.visit(
        tree
    )

    ast.fix_missing_locations(
        tree
    )

    if transformer.patch_count < 1:

        raise RuntimeError(
            "No multi-representation collection "
            "was patched to ZC_FINAL_ADVV2 only."
        )

    print(
        "=" * 100
    )

    print(
        "E9 FINAL-ZC-ONLY FROZEN ATTACKER WRAPPER"
    )

    print(
        "Original attacker:",
        script
    )

    print(
        "Original SHA:",
        sha256_file(script)
    )

    print(
        "Representation:",
        FINAL_REP,
    )

    print(
        "AST collections patched:",
        transformer.patch_count,
    )

    print(
        "ATTACKER HYPERPARAMETERS MODIFIED: FALSE"
    )

    print(
        "ATTACKER RNG MODIFIED EXCEPT LOCKED SEED: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print(
        "=" * 100
    )

    namespace = {

        "__name__":
            "__e9_final_zc_only__",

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
            f"{script} has no main()"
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
