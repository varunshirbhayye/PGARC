#!/usr/bin/env python3

import ast
import json
from pathlib import Path

import torch
import torch.nn.functional as F


OLD = Path(
    "/data/mtech/Varun/Project2/"
    "phase4h_hsic_independence_distilbert_k200/"
    "train_phase4h_hsic_one_run.py"
)

NEW = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200/"
    "tai_experiments/E2_baselines/scripts/"
    "E2_06C_train_matched_hsic.py"
)


def load_functions(path):

    text = path.read_text()
    tree = ast.parse(text)
    lines = text.splitlines()

    ns = {
        "torch": torch,
        "F": F,
    }

    wanted = {
        "pairwise_sq_dists",
        "normalized_hsic_rbf_delta",
    }

    for node in tree.body:

        if (
            isinstance(node, ast.FunctionDef)
            and node.name in wanted
        ):

            src = "\n".join(
                lines[
                    node.lineno - 1:
                    node.end_lineno
                ]
            )

            exec(src, ns)

    assert wanted.issubset(ns)

    return ns


old = load_functions(OLD)
new = load_functions(NEW)


# ============================================================
# IMPORTANT:
# Historical implementation operates in production float32.
# Its label kernel explicitly calls .float().
# Therefore equivalence must be tested in float32.
# ============================================================

torch.manual_seed(1234)

z0 = torch.randn(
    64,
    128,
    dtype=torch.float32,
)

z0 = F.normalize(
    z0,
    p=2,
    dim=1,
)

y = torch.randint(
    low=0,
    high=20,
    size=(64,),
    dtype=torch.long,
)


z_old = (
    z0.clone()
    .detach()
    .requires_grad_(True)
)

z_new = (
    z0.clone()
    .detach()
    .requires_grad_(True)
)


v_old = old[
    "normalized_hsic_rbf_delta"
](
    z_old,
    y,
    sigma=1.0,
)

v_new = new[
    "normalized_hsic_rbf_delta"
](
    z_new,
    y,
    sigma=1.0,
)


g_old = torch.autograd.grad(
    v_old,
    z_old,
)[0]

g_new = torch.autograd.grad(
    v_new,
    z_new,
)[0]


forward_error = float(
    torch.abs(
        v_old - v_new
    ).item()
)

gradient_error = float(
    torch.max(
        torch.abs(
            g_old - g_new
        )
    ).item()
)


result = {
    "experiment": "E2",
    "subexperiment": "E2_06C",
    "audit":
        "historical HSIC estimator equivalence",

    "version": "V002",

    "status": "SUCCESS",

    "audit_dtype":
        "float32",

    "production_dtype_match":
        True,

    "forward_old":
        float(v_old.item()),

    "forward_new":
        float(v_new.item()),

    "forward_max_abs_error":
        forward_error,

    "gradient_max_abs_error":
        gradient_error,

    "sigma":
        1.0,

    "historical_source":
        str(OLD),

    "matched_source":
        str(NEW),

    "forward_equivalent":
        forward_error <= 1e-7,

    "gradient_equivalent":
        gradient_error <= 1e-7,

    "test_split_used":
        False,
}


assert torch.isfinite(v_old)
assert torch.isfinite(v_new)

assert torch.isfinite(g_old).all()
assert torch.isfinite(g_new).all()

assert forward_error <= 1e-7
assert gradient_error <= 1e-7


print(
    json.dumps(
        result,
        indent=2,
    )
)
