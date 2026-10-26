#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shlex

import numpy as np
import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E8 = TAI / "E8_efficiency_reproducibility"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)

LOCK_05 = (
    E12
    / "00_PROTOCOL"
    / "E12_05_TRUE_E3_FULL_CORRECTED_E8_AUDIT_V001.json"
)

LOCK_09 = (
    E12
    / "00_PROTOCOL"
    / "E12_09_ALL15_ABLATION_CACHE_INTEGRITY_LOCK_V001.json"
)

E8_RUNNER = (
    E8
    / "scripts"
    / "E8_05_run_fixed_probe_attackers_V002.py"
)

OUT = (
    E12
    / "00_PROTOCOL"
    / "E12_10B_FULL15_ATTACK_REUSE_LOCK_V001.json"
)


EXPECTED_05_SHA = (
    "293621842a7ef9cdc706707da641c90a5d4a2a52d131a4d34839470f14105531"
)

EXPECTED_09_SHA = (
    "9f909cfc97f73598ffba9251a6b83f8dd5c687ba95656b1b3606c2131bc02e66"
)

EXPECTED_E8_RUNNER_SHA = (
    "b6f49a22a909e1fcb2e483dc8c62f59b37be549a624e7136713f70708d4cba48"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


FULL_CHECKPOINTS = {
    42: {
        "path":
            ROOT
            / "results/stage2_linear_adv"
            / "selected_linear_adv_seed42.pt",

        "sha256":
            "aeeb7515ca007cc811b60ab922d39d728a54b0779b88bae95399bdb1736fcec7",
    },

    43: {
        "path":
            ROOT
            / "results/stage2_linear_adv"
            / "selected_linear_adv_seed43.pt",

        "sha256":
            "d0936dec25aba8e237300d00cb342f5e8dd2e1f779e1897c739d8a15965eb515",
    },

    44: {
        "path":
            ROOT
            / "results/stage2_linear_adv"
            / "selected_linear_adv_seed44.pt",

        "sha256":
            "a05b315befe792aa20df58e1d0a7a87e1472447f4b0c17b0d32e55e5d2ac8975",
    },
}


ATTACKERS = {

    "RIDGE": {
        "reference_run":
            "RUN_E1_01_S42_RIDGE_V001",

        "reference_command_sha":
            "616c65559bb45413ab6352e1ce6a964e9b752851d58eb6e63e037d85182a44f7",
    },

    "LOGREG": {
        "reference_run":
            "RUN_E1_02_S42_LOGREG_V001",

        "reference_command_sha":
            "f9517830638f6a63e4158432a39822764819a8aa799b1f878b827fe380364ad4",
    },

    "MLP2": {
        "reference_run":
            "RUN_E1_03_S42_MLP2_V001",

        "reference_command_sha":
            "96d71ff0fd9e5d05459cfb0a57c49936dcb65e8f232cb2fede1357b17b8d6300",
    },

    "MLP3": {
        "reference_run":
            "RUN_E1_04_S42_MLP3_V001",

        "reference_command_sha":
            "8bd98cbf9f87c0765680cdf531e7eea0c1218a6410f3ef8b983223c84eeae259",
    },

    "KNN5": {
        "reference_run":
            "RUN_E1_05_S42_KNN5_V001",

        "reference_command_sha":
            "912564cfd6427056a7c3bdd140a395d7ea858fbb728446ef663cd8a4d0b39cf2",
    },
}

SEEDS = [42, 43, 44]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def option(tokens, names):

    found = []

    for name in names:

        if name in tokens:

            i = tokens.index(name)

            require(
                i + 1 < len(tokens),
                f"No value following {name}",
            )

            found.append(
                (
                    name,
                    tokens[i + 1],
                )
            )

    require(
        len(found) == 1,
        (
            f"Expected exactly one of {names}; "
            f"found {found}"
        ),
    )

    return found[0][1]


def corrected_cache(seed):

    if seed == 42:
        return (
            E1
            / "cache"
            / "seed42"
        )

    return (
        E8
        / "cache"
        / "E8_05_FIXED_S42_V002"
        / f"seed{seed}"
    )


def full_run(seed, attacker):

    if seed == 42:

        return (
            E1
            / "runs"
            / ATTACKERS[attacker][
                "reference_run"
            ]
        )

    return (
        E8
        / "runs"
        / (
            f"RUN_E8_05_MODEL_S{seed}_"
            f"ATTACKER_S42_{attacker}_V002"
        )
    )


print("=" * 120)
print("E12_10B — FULL 15 ATTACK-CELL REUSE AUDIT")
print("=" * 120)


# =====================================================================
# Locks
# =====================================================================

require(
    LOCK_05.exists(),
    "E12_05 audit missing.",
)

require(
    sha(LOCK_05)
    == EXPECTED_05_SHA,
    "E12_05 SHA mismatch.",
)

require(
    LOCK_09.exists(),
    "E12_09 lock missing.",
)

require(
    sha(LOCK_09)
    == EXPECTED_09_SHA,
    "E12_09 SHA mismatch.",
)

require(
    E8_RUNNER.exists(),
    "Canonical E8 runner missing.",
)

require(
    sha(E8_RUNNER)
    == EXPECTED_E8_RUNNER_SHA,
    "Canonical E8 runner SHA mismatch.",
)


print("E12_05 FULL CACHE IDENTITY   : PASS")
print("E12_09 ABLATION CACHE LOCK   : PASS")
print("CANONICAL E8 RUNNER SHA      : PASS")


# =====================================================================
# Reference command audit
# =====================================================================

reference_scripts = {}


for attacker, cfg in ATTACKERS.items():

    cmd_path = (
        E1
        / "runs"
        / cfg["reference_run"]
        / "command.txt"
    )

    require(
        cmd_path.exists(),
        f"{attacker}: reference command missing.",
    )

    require(
        sha(cmd_path)
        == cfg["reference_command_sha"],
        f"{attacker}: reference command SHA mismatch.",
    )

    tokens = shlex.split(
        cmd_path.read_text().strip()
    )

    require(
        len(tokens) >= 2,
        f"{attacker}: malformed command.",
    )

    require(
        option(
            tokens,
            ["--seed"],
        )
        == "42",
        f"{attacker}: reference attacker seed != 42.",
    )

    script = Path(
        tokens[1]
    ).resolve()

    require(
        script.exists(),
        f"{attacker}: attacker script missing.",
    )

    reference_scripts[
        attacker
    ] = {
        "path":
            str(script),

        "sha256":
            sha(script),
    }


print("REFERENCE COMMANDS           : 5/5 PASS")
print("ATTACKER RNG                 : 42 LOCKED")


# =====================================================================
# Fixed cache reference
# =====================================================================

ref_cache = corrected_cache(
    42
)

require(
    sha(ref_cache / "train_indices.npy")
    == TRAIN_INDEX_SHA,
    "Reference train-index SHA mismatch.",
)

require(
    sha(ref_cache / "val_indices.npy")
    == VAL_INDEX_SHA,
    "Reference val-index SHA mismatch.",
)


fixed_files = [
    "train_indices.npy",
    "val_indices.npy",
    "train_persona_labels.npy",
    "val_persona_labels.npy",
    "train_content_labels.npy",
    "val_content_labels.npy",
]


# =====================================================================
# Audit 3 × 5 FULL cells
# =====================================================================

rows = []


for seed in SEEDS:

    cache = corrected_cache(
        seed
    )

    require(
        cache.exists(),
        f"S{seed}: cache missing.",
    )


    # -------------------------------------------------------------
    # Exact fixed population
    # -------------------------------------------------------------

    for filename in fixed_files:

        require(
            (cache / filename).exists(),
            (
                f"S{seed}: missing fixed "
                f"file {filename}"
            ),
        )

        require(
            np.array_equal(
                np.load(
                    ref_cache / filename
                ),
                np.load(
                    cache / filename
                ),
            ),
            (
                f"S{seed}: fixed population "
                f"differs: {filename}"
            ),
        )


    require(
        sha(cache / "train_indices.npy")
        == TRAIN_INDEX_SHA,
        f"S{seed}: train-index SHA mismatch.",
    )

    require(
        sha(cache / "val_indices.npy")
        == VAL_INDEX_SHA,
        f"S{seed}: val-index SHA mismatch.",
    )


    # -------------------------------------------------------------
    # FULL cache checkpoint provenance
    # -------------------------------------------------------------

    cache_manifest_path = (
        cache
        / "cache_manifest.json"
    )

    require(
        cache_manifest_path.exists(),
        f"S{seed}: cache manifest missing.",
    )

    cache_manifest = json.loads(
        cache_manifest_path.read_text()
    )

    final_prov = (
        cache_manifest[
            "checkpoint_provenance"
        ][
            "final_advv2"
        ]
    )

    expected_ckpt = (
        FULL_CHECKPOINTS[
            seed
        ]
    )

    actual_ckpt_path = Path(
        final_prov[
            "path"
        ]
    ).resolve()

    require(
        actual_ckpt_path
        == expected_ckpt[
            "path"
        ].resolve(),
        f"S{seed}: FULL checkpoint path mismatch.",
    )

    require(
        final_prov[
            "sha256"
        ]
        == expected_ckpt[
            "sha256"
        ],
        f"S{seed}: FULL cache checkpoint SHA mismatch.",
    )

    require(
        expected_ckpt[
            "path"
        ].exists(),
        f"S{seed}: FULL checkpoint missing.",
    )

    require(
        sha(
            expected_ckpt[
                "path"
            ]
        )
        == expected_ckpt[
            "sha256"
        ],
        f"S{seed}: actual FULL checkpoint SHA mismatch.",
    )


    # -------------------------------------------------------------
    # Representation cache
    # -------------------------------------------------------------

    ztrain = np.load(
        cache
        / "ZC_FINAL_ADVV2_train.npy",
        mmap_mode="r",
    )

    zval = np.load(
        cache
        / "ZC_FINAL_ADVV2_val.npy",
        mmap_mode="r",
    )

    require(
        ztrain.shape
        == (30000, 128),
        f"S{seed}: FULL train shape mismatch.",
    )

    require(
        zval.shape
        == (10000, 128),
        f"S{seed}: FULL val shape mismatch.",
    )


    # -------------------------------------------------------------
    # Five attacker cells
    # -------------------------------------------------------------

    for attacker in ATTACKERS:

        run_dir = full_run(
            seed,
            attacker,
        )

        require(
            run_dir.exists(),
            (
                f"S{seed} {attacker}: "
                "run directory missing."
            ),
        )


        command_path = (
            run_dir
            / "command.txt"
        )

        metrics_path = (
            run_dir
            / "metrics.csv"
        )

        require(
            command_path.exists(),
            (
                f"S{seed} {attacker}: "
                "command.txt missing."
            ),
        )

        require(
            metrics_path.exists(),
            (
                f"S{seed} {attacker}: "
                "metrics.csv missing."
            ),
        )


        command_tokens = shlex.split(
            command_path
            .read_text()
            .strip()
        )

        require(
            len(command_tokens) >= 2,
            (
                f"S{seed} {attacker}: "
                "malformed command."
            ),
        )


        # Exact attacker source
        actual_script = Path(
            command_tokens[1]
        ).resolve()

        expected_script = Path(
            reference_scripts[
                attacker
            ][
                "path"
            ]
        ).resolve()

        require(
            actual_script
            == expected_script,
            (
                f"S{seed} {attacker}: "
                "attacker script path changed."
            ),
        )

        require(
            sha(actual_script)
            == reference_scripts[
                attacker
            ][
                "sha256"
            ],
            (
                f"S{seed} {attacker}: "
                "attacker script SHA changed."
            ),
        )


        # Attacker RNG must remain 42.
        command_seed = option(
            command_tokens,
            ["--seed"],
        )

        require(
            command_seed == "42",
            (
                f"S{seed} {attacker}: "
                f"attacker seed={command_seed}"
            ),
        )


        # Exact cache path.
        command_cache = Path(
            option(
                command_tokens,
                [
                    "--cache-dir",
                    "--cache_dir",
                ],
            )
        ).resolve()

        require(
            command_cache
            == cache.resolve(),
            (
                f"S{seed} {attacker}: "
                "command cache mismatch."
            ),
        )


        # Exact run output path.
        command_run = Path(
            option(
                command_tokens,
                [
                    "--run-dir",
                    "--run_dir",
                    "--output-dir",
                    "--output_dir",
                ],
            )
        ).resolve()

        require(
            command_run
            == run_dir.resolve(),
            (
                f"S{seed} {attacker}: "
                "command run-dir mismatch."
            ),
        )


        # ---------------------------------------------------------
        # E8-specific provenance for S43/S44
        # ---------------------------------------------------------

        provenance_path = None
        provenance_sha = None

        if seed in [43, 44]:

            provenance_path = (
                run_dir
                / "E8_05_provenance.json"
            )

            require(
                provenance_path.exists(),
                (
                    f"S{seed} {attacker}: "
                    "E8 provenance missing."
                ),
            )

            prov = json.loads(
                provenance_path.read_text()
            )

            require(
                prov["experiment"] == "E8",
                (
                    f"S{seed} {attacker}: "
                    "wrong provenance experiment."
                ),
            )

            require(
                prov["subexperiment"]
                == "E8_05",
                (
                    f"S{seed} {attacker}: "
                    "wrong subexperiment."
                ),
            )

            require(
                prov["version"] == "V002",
                (
                    f"S{seed} {attacker}: "
                    "wrong E8 version."
                ),
            )

            require(
                int(prov["model_seed"])
                == seed,
                (
                    f"S{seed} {attacker}: "
                    "provenance model seed mismatch."
                ),
            )

            require(
                int(prov["attacker_seed"])
                == 42,
                (
                    f"S{seed} {attacker}: "
                    "provenance attacker seed mismatch."
                ),
            )

            require(
                prov["attacker"]
                == attacker,
                (
                    f"S{seed} {attacker}: "
                    "provenance attacker mismatch."
                ),
            )

            require(
                int(
                    prov[
                        "fixed_probe_reference_seed"
                    ]
                )
                == 42,
                (
                    f"S{seed} {attacker}: "
                    "reference seed mismatch."
                ),
            )

            require(
                Path(
                    prov["cache_dir"]
                ).resolve()
                == cache.resolve(),
                (
                    f"S{seed} {attacker}: "
                    "provenance cache mismatch."
                ),
            )

            require(
                prov[
                    "model_retrained"
                ]
                is False,
                (
                    f"S{seed} {attacker}: "
                    "model_retrained != false."
                ),
            )

            require(
                prov[
                    "test_split_used"
                ]
                is False,
                (
                    f"S{seed} {attacker}: "
                    "test_split_used != false."
                ),
            )

            provenance_sha = sha(
                provenance_path
            )


        # ---------------------------------------------------------
        # Metrics
        # ---------------------------------------------------------

        df = pd.read_csv(
            metrics_path
        )

        require(
            "representation"
            in df.columns,
            (
                f"S{seed} {attacker}: "
                "no representation column."
            ),
        )

        selected = df[
            df[
                "representation"
            ]
            == "ZC_FINAL_ADVV2"
        ]

        require(
            len(selected) == 1,
            (
                f"S{seed} {attacker}: "
                "expected exactly one "
                "ZC_FINAL_ADVV2 row, "
                f"found {len(selected)}."
            ),
        )

        row = selected.iloc[0]


        for col in [
            "train_samples",
            "val_samples",
            "dimension",
            "persona_accuracy",
            "content_accuracy",
        ]:
            require(
                col in df.columns,
                (
                    f"S{seed} {attacker}: "
                    f"missing metrics column {col}"
                ),
            )


        require(
            int(row["train_samples"])
            == 30000,
            (
                f"S{seed} {attacker}: "
                "train_samples mismatch."
            ),
        )

        require(
            int(row["val_samples"])
            == 10000,
            (
                f"S{seed} {attacker}: "
                "val_samples mismatch."
            ),
        )

        require(
            int(row["dimension"])
            == 128,
            (
                f"S{seed} {attacker}: "
                "dimension mismatch."
            ),
        )


        p_acc = float(
            row[
                "persona_accuracy"
            ]
        )

        c_acc = float(
            row[
                "content_accuracy"
            ]
        )

        require(
            np.isfinite(p_acc)
            and 0.0 <= p_acc <= 1.0,
            (
                f"S{seed} {attacker}: "
                "invalid persona accuracy."
            ),
        )

        require(
            np.isfinite(c_acc)
            and 0.0 <= c_acc <= 1.0,
            (
                f"S{seed} {attacker}: "
                "invalid content accuracy."
            ),
        )


        rows.append({

            "model_seed":
                seed,

            "attacker":
                attacker,

            "attacker_seed":
                42,

            "representation":
                "ZC_FINAL_ADVV2",

            "cache":
                str(cache),

            "full_checkpoint":
                str(
                    expected_ckpt[
                        "path"
                    ]
                ),

            "full_checkpoint_sha256":
                expected_ckpt[
                    "sha256"
                ],

            "run_dir":
                str(run_dir),

            "command":
                str(command_path),

            "command_sha256":
                sha(command_path),

            "attacker_script":
                str(actual_script),

            "attacker_script_sha256":
                sha(actual_script),

            "metrics":
                str(metrics_path),

            "metrics_sha256":
                sha(metrics_path),

            "provenance":
                (
                    str(
                        provenance_path
                    )
                    if provenance_path
                    else None
                ),

            "provenance_sha256":
                provenance_sha,

            "train_samples":
                30000,

            "val_samples":
                10000,

            "dimension":
                128,

            "persona_accuracy":
                p_acc,

            "content_accuracy":
                c_acc,

            "status":
                "PASS",
        })


        print(
            f"FULL S{seed} {attacker:6s} : PASS "
            f"| P={100*p_acc:.4f}% "
            f"| C={100*c_acc:.4f}%"
        )


# =====================================================================
# Matrix audit
# =====================================================================

require(
    len(rows) == 15,
    f"Expected 15 rows, found {len(rows)}.",
)

cells = {
    (
        int(r["model_seed"]),
        r["attacker"],
    )
    for r in rows
}

expected_cells = {
    (
        seed,
        attacker,
    )
    for seed in SEEDS
    for attacker in ATTACKERS
}

require(
    cells == expected_cells,
    (
        "FULL attack-cell matrix mismatch.\n"
        f"Missing: {sorted(expected_cells-cells)}\n"
        f"Extra: {sorted(cells-expected_cells)}"
    ),
)


# =====================================================================
# Reusable FULL endpoint summary
# =====================================================================

full_seed_summary = []


for seed in SEEDS:

    seed_rows = [
        r
        for r in rows
        if r[
            "model_seed"
        ]
        == seed
    ]

    require(
        len(seed_rows) == 5,
        f"S{seed}: expected 5 attackers.",
    )

    p_worst = max(
        r["persona_accuracy"]
        for r in seed_rows
    )

    c_best = max(
        r["content_accuracy"]
        for r in seed_rows
    )

    p_attacker = [
        r["attacker"]
        for r in seed_rows
        if r["persona_accuracy"]
        == p_worst
    ]

    c_attacker = [
        r["attacker"]
        for r in seed_rows
        if r["content_accuracy"]
        == c_best
    ]

    full_seed_summary.append({

        "model_seed":
            seed,

        "p_worst":
            p_worst,

        "p_worst_attacker":
            p_attacker,

        "c_best":
            c_best,

        "c_best_attacker":
            c_attacker,
    })


# =====================================================================
# Write lock
# =====================================================================

lock = {

    "experiment":
        "E12",

    "stage":
        "E12_10B",

    "status":
        "PASS",

    "decision":
        "FULL_15_CORRECTED_ATTACK_CELLS_REUSABLE",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "variant":
        "FULL",

    "model_seeds":
        SEEDS,

    "attacker_seed":
        42,

    "attackers":
        list(
            ATTACKERS.keys()
        ),

    "representation":
        "ZC_FINAL_ADVV2",

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "fixed_train_indices_sha256":
        TRAIN_INDEX_SHA,

    "fixed_val_indices_sha256":
        VAL_INDEX_SHA,

    "full_cells_reused":
        15,

    "new_ablation_endpoints":
        15,

    "new_attack_cells_required":
        75,

    "e12_05_audit":
        str(LOCK_05),

    "e12_05_audit_sha256":
        EXPECTED_05_SHA,

    "e12_09_lock":
        str(LOCK_09),

    "e12_09_lock_sha256":
        EXPECTED_09_SHA,

    "canonical_e8_runner":
        str(E8_RUNNER),

    "canonical_e8_runner_sha256":
        EXPECTED_E8_RUNNER_SHA,

    "reference_attackers":
        reference_scripts,

    "model_training":
        False,

    "hyperparameter_retuning":
        False,

    "validation_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "e10_used":
        False,

    "rows":
        rows,

    "full_seed_summary":
        full_seed_summary,
}


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        lock,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


lock_sha = sha(
    OUT
)

OUT.with_suffix(
    ".sha256"
).write_text(
    f"{lock_sha}  {OUT.name}\n"
)


print()
print("=" * 120)
print("E12_10B FINAL")
print("=" * 120)

print("FULL ATTACK MATRIX           : 15/15 PASS")
print("FULL CACHE CHECKPOINT ID     : 3/3 PASS")
print("FIXED POPULATION             : 3/3 PASS")
print("ATTACKER SCRIPT IDENTITY     : 15/15 PASS")
print("ATTACKER RNG=42              : 15/15 PASS")
print("COMMAND CACHE IDENTITY       : 15/15 PASS")
print("METRICS ZC_FINAL_ADVV2       : 15/15 PASS")
print("TRAIN/VAL/DIM CONTRACT       : 15/15 PASS")
print("E8 PROVENANCE S43/S44        : 10/10 PASS")
print("FULL CELLS REUSABLE          : 15")
print("NEW ABLATION ATTACKS NEEDED  : 75")
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("VALIDATION SELECTION         : FALSE")
print("LEGACY TEST                  : FALSE")
print("PROJECT2 / E10               : FALSE")

print()
print("FULL PER-SEED SUMMARY:")

for r in full_seed_summary:

    print(
        f"S{r['model_seed']} | "
        f"P_worst={100*r['p_worst']:.4f}% "
        f"({','.join(r['p_worst_attacker'])}) | "
        f"C_best={100*r['c_best']:.4f}% "
        f"({','.join(r['c_best_attacker'])})"
    )

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 120)
print(
    "FINAL: E12_10B FULL15 ATTACK "
    "REUSE LOCK PASS"
)
print("=" * 120)
