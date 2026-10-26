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

torch.manual_seed(1234)

z0 = torch.randn(
    64,
    128,
    dtype=torch.float64,
)

z0 = F.normalize(
    z0,
    p=2,
    dim=1,
)

y = torch.randint(
    0,
    20,
    (64,),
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
    abs(v_old - v_new)
)

gradient_error = float(
    torch.max(
        torch.abs(
            g_old - g_new
        )
    )
)

result = {
    "experiment": "E2",
    "subexperiment": "E2_06C",
    "audit":
        "historical HSIC estimator equivalence",
    "status": "SUCCESS",
    "forward_max_abs_error":
        forward_error,
    "gradient_max_abs_error":
        gradient_error,
    "sigma": 1.0,
    "historical_source":
        str(OLD),
    "matched_source":
        str(NEW),
}

assert forward_error < 1e-12
assert gradient_error < 1e-12

print(json.dumps(result, indent=2))
