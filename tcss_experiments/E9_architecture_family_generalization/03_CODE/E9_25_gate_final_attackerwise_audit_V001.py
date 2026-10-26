#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import statistics


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E9 = (
    ROOT
    / "tai_experiments"
    / "E9_architecture_family_generalization"
)

GATE_ROOT = (
    E9
    / "04_RUNS"
    / "E9_23_RAW_GATE_EXTERNAL_ATTACKERS_V001"
    / "ZC_GATE"
)

FINAL_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

OUT = (
    E9
    / "06_RESULTS"
    / "E9_25_GATE_FINAL_ATTACKERWISE_AUDIT_V001"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


CONDITIONS = [
    "DISTILBERT_ENCODER_ONLY",
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]


def mean_sd(values):

    return (
        statistics.mean(values),
        statistics.stdev(values)
        if len(values) > 1
        else 0.0,
    )


def read_row(
    path,
    representation,
):

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    matches = [
        r
        for r in rows
        if r.get(
            "representation"
        ) == representation
    ]

    if len(matches) != 1:

        raise RuntimeError(
            f"{path}: expected one "
            f"{representation} row, "
            f"found {len(matches)}"
        )

    row = matches[0]

    if int(row["seed"]) != 42:
        raise RuntimeError(
            f"{path}: attacker seed != 42"
        )

    if int(row["train_samples"]) != 30000:
        raise RuntimeError(
            f"{path}: train n != 30000"
        )

    if int(row["val_samples"]) != 10000:
        raise RuntimeError(
            f"{path}: val n != 10000"
        )

    return row


def write_csv(
    path,
    rows,
):

    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 175)
    print(
        "E9_25 — GATE -> FINAL ATTACKER-WISE AUDIT"
    )
    print("=" * 175)

    print(
        "No training / no new attackers / no retuning"
    )

    print(
        "Attacker RNG seed : 42 FIXED"
    )

    print(
        "Probe population  : "
        "30000 TRAIN / 10000 VAL FIXED"
    )

    print(
        "Legacy test       : FALSE"
    )

    print("=" * 175)

    rows = []

    # ==============================================================
    # PER-SEED RESULTS
    # ==============================================================

    for condition in CONDITIONS:

        print()
        print("#" * 175)
        print(condition)
        print("#" * 175)

        for seed in SEEDS:

            print()
            print(f"S{seed}")

            for attacker in ATTACKERS:

                gate_path = (
                    GATE_ROOT
                    / condition
                    / f"S{seed}"
                    / attacker
                    / "metrics.csv"
                )

                final_path = (
                    FINAL_ROOT
                    / condition
                    / f"S{seed}"
                    / attacker
                    / "metrics.csv"
                )

                gate = read_row(
                    gate_path,
                    "ZC_GATE",
                )

                final = read_row(
                    final_path,
                    "ZC_FINAL_ADVV2",
                )

                p_gate = (
                    100.0
                    * float(
                        gate[
                            "persona_accuracy"
                        ]
                    )
                )

                p_final = (
                    100.0
                    * float(
                        final[
                            "persona_accuracy"
                        ]
                    )
                )

                c_gate = (
                    100.0
                    * float(
                        gate[
                            "content_accuracy"
                        ]
                    )
                )

                c_final = (
                    100.0
                    * float(
                        final[
                            "content_accuracy"
                        ]
                    )
                )

                # Positive privacy delta = improvement.
                p_reduction = (
                    p_gate
                    - p_final
                )

                # Positive content delta = utility gain.
                c_change = (
                    c_final
                    - c_gate
                )

                if p_reduction > 1e-12:
                    privacy_direction = "IMPROVED"
                elif p_reduction < -1e-12:
                    privacy_direction = "WORSENED"
                else:
                    privacy_direction = "UNCHANGED"

                row = {

                    "condition":
                        condition,

                    "model_seed":
                        seed,

                    "attacker":
                        attacker,

                    "P_gate_pct":
                        p_gate,

                    "P_final_pct":
                        p_final,

                    "P_reduction_gate_to_final_pp":
                        p_reduction,

                    "privacy_direction":
                        privacy_direction,

                    "C_gate_pct":
                        c_gate,

                    "C_final_pct":
                        c_final,

                    "C_change_gate_to_final_pp":
                        c_change,
                }

                rows.append(row)

                print(
                    f"  {attacker:6s} | "
                    f"P {p_gate:7.4f}% "
                    f"-> {p_final:7.4f}% "
                    f"| Δprivacy={p_reduction:+7.4f} pp "
                    f"| {privacy_direction:9s} "
                    f"| C {c_gate:7.4f}% "
                    f"-> {c_final:7.4f}% "
                    f"| Δcontent={c_change:+7.4f} pp"
                )

    # ==============================================================
    # ARCHITECTURE × ATTACKER SUMMARY
    # ==============================================================

    arch_attacker_rows = []

    print()
    print("=" * 175)
    print(
        "ARCHITECTURE × ATTACKER SUMMARY"
    )
    print("=" * 175)

    for condition in CONDITIONS:

        print()
        print(condition)

        for attacker in ATTACKERS:

            subset = [
                r
                for r in rows
                if (
                    r["condition"]
                    == condition
                    and
                    r["attacker"]
                    == attacker
                )
            ]

            p_delta = [
                r[
                    "P_reduction_gate_to_final_pp"
                ]
                for r in subset
            ]

            c_delta = [
                r[
                    "C_change_gate_to_final_pp"
                ]
                for r in subset
            ]

            p_mean, p_sd = (
                mean_sd(
                    p_delta
                )
            )

            c_mean, c_sd = (
                mean_sd(
                    c_delta
                )
            )

            improved = sum(
                x > 1e-12
                for x in p_delta
            )

            worsened = sum(
                x < -1e-12
                for x in p_delta
            )

            unchanged = (
                len(p_delta)
                - improved
                - worsened
            )

            arch_attacker_rows.append({

                "condition":
                    condition,

                "attacker":
                    attacker,

                "privacy_delta_mean_pp":
                    p_mean,

                "privacy_delta_sd_pp":
                    p_sd,

                "privacy_improved_seeds":
                    improved,

                "privacy_worsened_seeds":
                    worsened,

                "privacy_unchanged_seeds":
                    unchanged,

                "content_delta_mean_pp":
                    c_mean,

                "content_delta_sd_pp":
                    c_sd,
            })

            print(
                f"  {attacker:6s} | "
                f"Δprivacy="
                f"{p_mean:+.4f} ± {p_sd:.4f} pp "
                f"| improve/worsen="
                f"{improved}/{worsened} "
                f"| Δcontent="
                f"{c_mean:+.4f} ± {c_sd:.4f} pp"
            )

    # ==============================================================
    # ATTACKER-WISE OVERALL SUMMARY
    # ==============================================================

    attacker_summary = []

    print()
    print("=" * 175)
    print(
        "ATTACKER-WISE SUMMARY ACROSS ALL 9 MODEL INSTANCES"
    )
    print("=" * 175)

    for attacker in ATTACKERS:

        subset = [
            r
            for r in rows
            if r[
                "attacker"
            ] == attacker
        ]

        p_delta = [
            r[
                "P_reduction_gate_to_final_pp"
            ]
            for r in subset
        ]

        c_delta = [
            r[
                "C_change_gate_to_final_pp"
            ]
            for r in subset
        ]

        p_mean, p_sd = (
            mean_sd(
                p_delta
            )
        )

        c_mean, c_sd = (
            mean_sd(
                c_delta
            )
        )

        improved = sum(
            x > 1e-12
            for x in p_delta
        )

        worsened = sum(
            x < -1e-12
            for x in p_delta
        )

        unchanged = (
            len(p_delta)
            - improved
            - worsened
        )

        attacker_summary.append({

            "attacker":
                attacker,

            "privacy_delta_mean_pp":
                p_mean,

            "privacy_delta_sd_pp":
                p_sd,

            "privacy_improved_instances":
                improved,

            "privacy_worsened_instances":
                worsened,

            "privacy_unchanged_instances":
                unchanged,

            "content_delta_mean_pp":
                c_mean,

            "content_delta_sd_pp":
                c_sd,
        })

        print(
            f"{attacker:6s} | "
            f"Δprivacy="
            f"{p_mean:+.4f} ± {p_sd:.4f} pp "
            f"| improved={improved}/9 "
            f"| worsened={worsened}/9 "
            f"| Δcontent="
            f"{c_mean:+.4f} ± {c_sd:.4f} pp"
        )

    # ==============================================================
    # SIMPLE DIAGNOSTIC CLASSIFICATION
    # ==============================================================

    distilbart = [
        r
        for r in rows
        if r["condition"]
        in {
            "DISTILBERT_ENCODER_ONLY",
            "BART_ENCODER_SIDE",
        }
    ]

    nonridge_worsen_count = sum(
        (
            r["attacker"] != "RIDGE"
            and
            r[
                "P_reduction_gate_to_final_pp"
            ] < 0
        )
        for r in distilbart
    )

    ridge_worsen_count = sum(
        (
            r["attacker"] == "RIDGE"
            and
            r[
                "P_reduction_gate_to_final_pp"
            ] < 0
        )
        for r in distilbart
    )

    if (
        ridge_worsen_count == 6
        and
        nonridge_worsen_count == 0
    ):

        diagnostic = (
            "RIDGE_SPECIFIC_LINEAR_ACCESSIBILITY_EFFECT"
        )

    elif (
        nonridge_worsen_count > 0
    ):

        diagnostic = (
            "MULTI_ATTACKER_PRIVACY_REGRESSION"
        )

    else:

        diagnostic = (
            "MIXED_OR_INCONCLUSIVE_PATTERN"
        )

    # ==============================================================
    # SAVE
    # ==============================================================

    write_csv(
        OUT
        / "per_seed_attackerwise.csv",
        rows,
    )

    write_csv(
        OUT
        / "architecture_attacker_summary.csv",
        arch_attacker_rows,
    )

    write_csv(
        OUT
        / "attacker_overall_summary.csv",
        attacker_summary,
    )

    summary = {

        "experiment":
            "E9_25_GATE_FINAL_ATTACKERWISE_AUDIT",

        "version":
            "V001",

        "diagnostic":
            diagnostic,

        "ridge_worsened_distilbert_bart_instances":
            ridge_worsen_count,

        "nonridge_worsened_distilbert_bart_instances":
            nonridge_worsen_count,

        "attacker_summary":
            attacker_summary,

        "architecture_attacker_summary":
            arch_attacker_rows,

        "no_new_training":
            True,

        "no_new_attackers":
            True,

        "attacker_seed":
            42,

        "probe_train_size":
            30000,

        "probe_val_size":
            10000,

        "attacker_retuning":
            False,

        "architecture_specific_retuning":
            False,

        "model_seed_specific_retuning":
            False,

        "legacy_test_used":
            False,
    }

    (
        OUT
        / "E9_25_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n"
    )

    print()
    print("=" * 175)
    print(
        "E9_25 FINAL DIAGNOSTIC"
    )
    print("=" * 175)

    print(
        "DistilBERT+BART Ridge "
        f"privacy regressions : "
        f"{ridge_worsen_count}/6"
    )

    print(
        "DistilBERT+BART non-Ridge "
        f"privacy regressions : "
        f"{nonridge_worsen_count}/24"
    )

    print(
        "DIAGNOSTIC:",
        diagnostic,
    )

    print()
    print(
        "NO NEW TRAINING: TRUE"
    )

    print(
        "NO NEW ATTACKER FITS: TRUE"
    )

    print(
        "ATTACKER RNG SEED: 42 FIXED"
    )

    print(
        "ATTACKER RETUNING: FALSE"
    )

    print(
        "LEGACY TEST USED: FALSE"
    )

    print()
    print(
        "RESULT DIRECTORY:"
    )

    print(OUT)

    print("=" * 175)


if __name__ == "__main__":
    main()
