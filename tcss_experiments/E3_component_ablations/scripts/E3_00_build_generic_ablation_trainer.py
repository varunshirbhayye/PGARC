#!/usr/bin/env python3

from pathlib import Path


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

SRC = ROOT / "training" / "train_stage2_linear_adv.py"

DST = (
    ROOT
    / "tai_experiments"
    / "E3_component_ablations"
    / "scripts"
    / "E3_generic_ablation_trainer.py"
)


text = SRC.read_text()


# ============================================================
# 1. Add explicit ablation-mode argument
# ============================================================

needle = "    args = parser.parse_args()\n"

assert text.count(needle) == 1

replacement = '''    parser.add_argument(
        "--ablation-mode",
        type=str,
        default="full",
        choices=[
            "full",
            "no_adv",
            "fixed_critic",
            "no_ref",
            "frozen_gate",
            "no_norm",
        ],
    )

    args = parser.parse_args()

    # ========================================================
    # E3 component-ablation semantics
    # ========================================================

    ablation_mode = args.ablation_mode

    adaptive_critic = (
        ablation_mode
        not in {"no_adv", "fixed_critic"}
    )

    adversarial_objective_active = (
        ablation_mode != "no_adv"
    )

    gate_trainable = (
        ablation_mode != "frozen_gate"
    )

    effective_lambda_adv = (
        args.lambda_adv
        if adversarial_objective_active
        else 0.0
    )

    effective_lambda_ref = (
        0.0
        if ablation_mode == "no_ref"
        else args.lambda_ref
    )

    effective_lambda_norm = (
        0.0
        if ablation_mode == "no_norm"
        else args.lambda_zc_norm
    )
'''

text = text.replace(
    needle,
    replacement,
    1,
)


# ============================================================
# 2. Gate trainability
# ============================================================

needle = "    model.gate_logits.requires_grad = True\n"

assert text.count(needle) == 1

text = text.replace(
    needle,
    "    model.gate_logits.requires_grad = gate_trainable\n",
    1,
)


# ============================================================
# 3. Initial/per-epoch evaluation uses effective E3 losses
# ============================================================

text = text.replace(
    """        args.lambda_zc_norm,
        args.lambda_ref,
        args.lambda_adv,
""",
    """        effective_lambda_norm,
        effective_lambda_ref,
        effective_lambda_adv,
"""
)


# ============================================================
# 4. Replace adaptive critic Step A with mode-aware logic
# ============================================================

start_marker = '''            # =================================================
            # STEP A: adaptive critic update
            # =================================================
'''

end_marker = '''            # =================================================
            # STEP B: representation/main update
            # =================================================
'''

assert text.count(start_marker) == 1
assert text.count(end_marker) == 1

start = text.index(start_marker)
end = text.index(end_marker)

new_step_a = '''            # =================================================
            # STEP A: critic handling
            # =================================================

            model.train()
            model.frozen_eval()

            critic_ce = None
            critic_logits = None

            if adaptive_critic:

                # Full Adv-v2 behavior:
                # update critic on detached normalized z_c.
                critic.train()

                for p in critic.parameters():
                    p.requires_grad = True

                for _ in range(
                    args.critic_steps
                ):

                    critic_optimizer.zero_grad(
                        set_to_none=True
                    )

                    with torch.no_grad():

                        critic_out = model(
                            batch["input_ids"],
                            batch["attention_mask"],
                        )

                        z_detached = (
                            critic_out[
                                "z_c_normalized"
                            ].detach()
                        )

                    critic_logits = critic(
                        z_detached
                    )

                    critic_ce = F.cross_entropy(
                        critic_logits,
                        batch["persona_label"],
                    )

                    critic_ce.backward()

                    torch.nn.utils.clip_grad_norm_(
                        critic.parameters(),
                        args.grad_clip,
                    )

                    critic_optimizer.step()

            else:

                # E3 no_adv / fixed_critic:
                # critic is frozen. This forward pass exists
                # only for diagnostics/logging.
                critic.eval()

                for p in critic.parameters():
                    p.requires_grad = False

                with torch.no_grad():

                    critic_out = model(
                        batch["input_ids"],
                        batch["attention_mask"],
                    )

                    z_detached = (
                        critic_out[
                            "z_c_normalized"
                        ].detach()
                    )

                    critic_logits = critic(
                        z_detached
                    )

                    critic_ce = F.cross_entropy(
                        critic_logits,
                        batch["persona_label"],
                    )

'''

text = (
    text[:start]
    + new_step_a
    + text[end:]
)


# ============================================================
# 5. Replace main objective coefficients
# ============================================================

old_loss = '''            main_loss = (
                content_ce
                + args.lambda_zc_norm
                * norm_loss
                + args.lambda_ref
                * ref_loss
                - args.lambda_adv
                * adv_ce
            )
'''

new_loss = '''            main_loss = (
                content_ce
                + effective_lambda_norm
                * norm_loss
                + effective_lambda_ref
                * ref_loss
                - effective_lambda_adv
                * adv_ce
            )
'''

assert text.count(old_loss) == 1

text = text.replace(
    old_loss,
    new_loss,
    1,
)


# ============================================================
# 6. Critic remains frozen for fixed/no-adv modes
# ============================================================

old_restore = '''            # Restore critic trainability for next batch.
            for p in critic.parameters():
                p.requires_grad = True
'''

new_restore = '''            # Restore critic trainability only when the
            # critic is actually adaptive in this E3 mode.
            for p in critic.parameters():
                p.requires_grad = adaptive_critic
'''

assert text.count(old_restore) == 1

text = text.replace(
    old_restore,
    new_restore,
    1,
)


# ============================================================
# 7. Add explicit E3 audit prints
# ============================================================

needle = '''    print(
        "Device:",
        device,
    )
'''

assert text.count(needle) == 1

replacement = needle + '''
    print("\\nE3 ABLATION AUDIT")

    print(
        "Ablation mode:",
        ablation_mode,
    )

    print(
        "Adaptive critic:",
        adaptive_critic,
    )

    print(
        "Adversarial objective active:",
        adversarial_objective_active,
    )

    print(
        "Effective lambda_adv:",
        effective_lambda_adv,
    )

    print(
        "Effective lambda_ref:",
        effective_lambda_ref,
    )

    print(
        "Effective lambda_norm:",
        effective_lambda_norm,
    )

    print(
        "Gate trainable:",
        gate_trainable,
    )
'''

text = text.replace(
    needle,
    replacement,
    1,
)


# ============================================================
# 8. Add audit metadata into every checkpoint
# ============================================================

needle = '''                "epoch": epoch,
'''

# This should be the checkpoint dictionary occurrence.
assert text.count(needle) >= 1

replacement = '''                "epoch": epoch,
                "ablation_mode": ablation_mode,
                "adaptive_critic": adaptive_critic,
                "adversarial_objective_active":
                    adversarial_objective_active,
                "gate_trainable": gate_trainable,
                "effective_lambda_adv":
                    effective_lambda_adv,
                "effective_lambda_ref":
                    effective_lambda_ref,
                "effective_lambda_norm":
                    effective_lambda_norm,
'''

text = text.replace(
    needle,
    replacement,
    1,
)


DST.write_text(text)

print("SOURCE :", SRC)
print("OUTPUT :", DST)
print("STATUS : CREATED")
