#!/usr/bin/env python3

import json

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return (
            -ctx.lambda_ * grad_output,
            None,
        )


def grad_reverse(x, lambda_):
    return GradientReversal.apply(
        x,
        lambda_,
    )


def max_abs(x):
    return float(x.detach().abs().max().item())


def main():
    torch.manual_seed(20260818)
    dtype = torch.float64
    lambda_adv = 0.40

    x_normal = torch.randn(
        7,
        5,
        dtype=dtype,
        requires_grad=True,
    )
    labels = torch.tensor(
        [0, 1, 2, 3, 1, 0, 2],
        dtype=torch.long,
    )

    normal_critic = nn.Linear(
        5,
        4,
        bias=True,
        dtype=dtype,
    )

    grl_critic = nn.Linear(
        5,
        4,
        bias=True,
        dtype=dtype,
    )
    grl_critic.load_state_dict(
        normal_critic.state_dict()
    )

    normal_logits = normal_critic(
        x_normal
    )
    normal_loss = F.cross_entropy(
        normal_logits,
        labels,
    )

    normal_grads = torch.autograd.grad(
        normal_loss,
        [
            x_normal,
            normal_critic.weight,
            normal_critic.bias,
        ],
    )

    x_grl = (
        x_normal.detach()
        .clone()
        .requires_grad_(True)
    )

    reversed_x = grad_reverse(
        x_grl,
        lambda_adv,
    )

    forward_identity_error = max_abs(
        reversed_x - x_grl
    )

    grl_logits = grl_critic(
        reversed_x
    )
    grl_loss = F.cross_entropy(
        grl_logits,
        labels,
    )

    grl_grads = torch.autograd.grad(
        grl_loss,
        [
            x_grl,
            grl_critic.weight,
            grl_critic.bias,
        ],
    )

    x_grad_error = max_abs(
        grl_grads[0]
        + lambda_adv * normal_grads[0]
    )

    weight_grad_error = max_abs(
        grl_grads[1]
        - normal_grads[1]
    )

    bias_grad_error = max_abs(
        grl_grads[2]
        - normal_grads[2]
    )

    denom = (
        normal_grads[0]
        .norm()
        .clamp_min(1e-30)
    )

    observed_representation_scale = float(
        grl_grads[0].norm().item()
        / denom.item()
    )

    cosine = float(
        F.cosine_similarity(
            grl_grads[0].reshape(1, -1),
            normal_grads[0].reshape(1, -1),
        ).item()
    )

    tolerance = 1e-12

    checks = {
        "forward_identity":
            forward_identity_error <= tolerance,
        "representation_gradient_is_negative_lambda_times_normal":
            x_grad_error <= tolerance,
        "critic_weight_gradient_is_ordinary_ce_gradient":
            weight_grad_error <= tolerance,
        "critic_bias_gradient_is_ordinary_ce_gradient":
            bias_grad_error <= tolerance,
        "representation_gradient_scale_matches_lambda":
            abs(
                observed_representation_scale
                - lambda_adv
            ) <= tolerance,
        "representation_gradient_direction_reversed":
            abs(cosine + 1.0) <= tolerance,
    }

    result = {
        "experiment": "E2",
        "subexperiment": "E2_05C",
        "audit": "GRL gradient semantics",
        "status": (
            "SUCCESS"
            if all(checks.values())
            else "FAILED"
        ),
        "lambda_adv": lambda_adv,
        "forward_identity_max_abs_error":
            forward_identity_error,
        "representation_gradient_max_abs_error":
            x_grad_error,
        "critic_weight_gradient_max_abs_error":
            weight_grad_error,
        "critic_bias_gradient_max_abs_error":
            bias_grad_error,
        "observed_representation_gradient_scale":
            observed_representation_scale,
        "representation_gradient_cosine_vs_normal":
            cosine,
        "tolerance": tolerance,
        "checks": checks,
    }

    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    if result["status"] != "SUCCESS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
