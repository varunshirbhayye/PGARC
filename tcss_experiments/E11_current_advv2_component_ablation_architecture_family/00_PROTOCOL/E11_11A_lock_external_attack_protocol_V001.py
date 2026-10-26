#!/usr/bin/env python3

from pathlib import Path
import hashlib
import importlib.util
import json


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E9 = TAI / "E9_architecture_family_generalization"

E11 = (
    TAI
    / "E11_current_advv2_component_ablation_architecture_family"
)

CACHE_MANIFEST = (
    E11
    / "05_CACHE"
    / "E11_10B_ALL36_FIXED_PROBE_CACHE_MANIFEST_V001.json"
)

EXPORT_LOCK = (
    E11
    / "00_PROTOCOL"
    / "E11_10A_FIXED_PROBE_EXPORT_LOCK_V001.json"
)

E9_ATTACKER = (
    E9
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

E9_RUN_ROOT = (
    E9
    / "04_RUNS"
    / "E9_20_FIXED_EXTERNAL_ATTACKERS_V002"
)

OUT = (
    E11
    / "00_PROTOCOL"
    / "E11_11A_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)


EXPECTED_CACHE_MANIFEST_SHA = (
    "f23072004baf1648ccd2271a00b88062"
    "8efedd88b10a7a97e8a9008216cbe017"
)

EXPECTED_EXPORT_LOCK_SHA = (
    "96b86d6831e082ea835643c6b0761d91"
    "aa83aba52d6f798bd24104be0d4dd8d1"
)

EXPECTED_E9_ATTACKER_SHA = (
    "79ea0a5fd714d9cc49cad9b09ad521cd"
    "f5fe35b52381dd78c81ee5e9d94b5e69"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


ARCHITECTURES = [
    "GPT2_DECODER_ONLY",
    "BART_ENCODER_SIDE",
]

SEEDS = [42, 43, 44]

ATTACKERS = {
    "RIDGE":
        "RUN_E1_01_S42_RIDGE_V001",

    "LOGREG":
        "RUN_E1_02_S42_LOGREG_V001",

    "MLP2":
        "RUN_E1_03_S42_MLP2_V001",

    "MLP3":
        "RUN_E1_04_S42_MLP3_V001",

    "KNN5":
        "RUN_E1_05_S42_KNN5_V001",
}


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    require(
        spec is not None
        and spec.loader is not None,
        f"Cannot import {path}",
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# ==============================================================
# Frozen sources
# ==============================================================

require(
    sha256_file(CACHE_MANIFEST)
    == EXPECTED_CACHE_MANIFEST_SHA,
    "E11_10B cache manifest SHA mismatch.",
)

require(
    sha256_file(EXPORT_LOCK)
    == EXPECTED_EXPORT_LOCK_SHA,
    "E11_10A lock SHA mismatch.",
)

require(
    sha256_file(E9_ATTACKER)
    == EXPECTED_E9_ATTACKER_SHA,
    "E9 attacker launcher SHA mismatch.",
)


cache_manifest = json.loads(
    CACHE_MANIFEST.read_text()
)

export_lock = json.loads(
    EXPORT_LOCK.read_text()
)


require(
    int(
        cache_manifest[
            "total_cache_endpoints"
        ]
    ) == 36,
    "Expected 36 caches.",
)

require(
    cache_manifest[
        "legacy_test_used"
    ] is False,
    "Cache manifest legacy-test violation.",
)


# ==============================================================
# Import canonical E9 attacker implementation
# ==============================================================

e9_attack = import_module(
    "e11_canonical_e9_20",
    E9_ATTACKER,
)


require(
    e9_attack.ATTACKER_SEED == 42,
    "Canonical attacker seed != 42.",
)

require(
    e9_attack.TRAIN_INDEX_SHA
    == TRAIN_INDEX_SHA,
    "Canonical train-index SHA mismatch.",
)

require(
    e9_attack.VAL_INDEX_SHA
    == VAL_INDEX_SHA,
    "Canonical val-index SHA mismatch.",
)


wrapper = Path(
    e9_attack.WRAPPER
)

require(
    wrapper.exists(),
    f"Wrapper missing: {wrapper}",
)

require(
    sha256_file(wrapper)
    == export_lock[
        "e9_final_zc_wrapper_sha256"
    ],
    "E9 final-ZC wrapper SHA mismatch.",
)


# ==============================================================
# Locate six FULL cache endpoints
# ==============================================================

full_cache_rows = [
    row
    for row in cache_manifest["endpoints"]
    if row["variant"] == "FULL"
]

require(
    len(full_cache_rows) == 6,
    f"Expected six FULL caches, found {len(full_cache_rows)}",
)


full_cache_lookup = {
    (
        row["architecture"],
        int(row["seed"]),
    ): row
    for row in full_cache_rows
}

require(
    len(full_cache_lookup) == 6,
    "Duplicate FULL cache keys.",
)


# ==============================================================
# Freeze five E1 reference commands
# ==============================================================

attacker_refs = {}


for attacker, run_name in ATTACKERS.items():

    command_path = (
        E1
        / "runs"
        / run_name
        / "command.txt"
    )

    require(
        command_path.exists(),
        f"Reference command missing: {command_path}",
    )

    command_text = command_path.read_text().strip()

    require(
        command_text,
        f"Reference command empty: {command_path}",
    )

    # Use canonical E9 parser/resolver rather than our own.
    original_cmd, resolved_command_path = (
        e9_attack.reference_command(
            attacker
        )
    )

    require(
        resolved_command_path.resolve()
        == command_path.resolve(),
        "Reference command path mismatch.",
    )

    script_positions = [
        i
        for i, token in enumerate(original_cmd)
        if token.endswith(".py")
    ]

    require(
        len(script_positions) == 1,
        (
            f"{attacker}: expected one attacker "
            f"script, found {script_positions}"
        ),
    )

    attacker_script = Path(
        original_cmd[
            script_positions[0]
        ]
    )

    require(
        attacker_script.exists(),
        f"Attacker script missing: {attacker_script}",
    )

    attacker_refs[attacker] = {

        "reference_run":
            run_name,

        "reference_command":
            str(command_path),

        "reference_command_sha256":
            sha256_file(command_path),

        "attacker_script":
            str(attacker_script),

        "attacker_script_sha256":
            sha256_file(attacker_script),
    }


# ==============================================================
# Audit 30 existing E9 FULL attacker results
# ==============================================================

full_attack_rows = []


for architecture in ARCHITECTURES:

    for seed in SEEDS:

        cache_row = full_cache_lookup[
            (
                architecture,
                seed,
            )
        ]

        expected_cache = Path(
            cache_row["cache_dir"]
        ).resolve()


        for attacker in ATTACKERS:

            run_dir = (
                E9_RUN_ROOT
                / architecture
                / f"S{seed}"
                / attacker
            )

            metrics = (
                run_dir
                / "metrics.csv"
            )

            provenance_path = (
                run_dir
                / "E9_20_provenance.json"
            )


            require(
                run_dir.exists(),
                f"Missing FULL attack run: {run_dir}",
            )

            # Canonical E9 metric validator.
            e9_attack.validate_metrics(
                metrics
            )


            require(
                provenance_path.exists(),
                (
                    "Missing E9 attack provenance: "
                    f"{provenance_path}"
                ),
            )


            p = json.loads(
                provenance_path.read_text()
            )


            require(
                p["condition"]
                == architecture,
                "FULL attack architecture mismatch.",
            )

            require(
                int(p["model_seed"])
                == seed,
                "FULL attack seed mismatch.",
            )

            require(
                p["attacker"]
                == attacker,
                "FULL attack attacker mismatch.",
            )

            require(
                int(p["attacker_seed"])
                == 42,
                "FULL attacker RNG != 42.",
            )

            require(
                p["representation"]
                == "ZC_FINAL_ADVV2",
                "Wrong FULL representation.",
            )

            require(
                Path(
                    p["cache_dir"]
                ).resolve()
                == expected_cache,
                (
                    "FULL attacker cache differs from "
                    "the audited E11_10B FULL cache."
                ),
            )

            require(
                p["train_indices_sha256"]
                == TRAIN_INDEX_SHA,
                "FULL train-index SHA mismatch.",
            )

            require(
                p["val_indices_sha256"]
                == VAL_INDEX_SHA,
                "FULL val-index SHA mismatch.",
            )

            require(
                p[
                    "attacker_algorithm_changed"
                ] is False,
                "Attacker algorithm changed.",
            )

            require(
                p[
                    "attacker_hyperparameters_changed"
                ] is False,
                "Attacker hyperparameters changed.",
            )

            require(
                p[
                    "architecture_specific_retuning"
                ] is False,
                "Architecture retuning violation.",
            )

            require(
                p[
                    "model_seed_specific_retuning"
                ] is False,
                "Seed retuning violation.",
            )

            require(
                p[
                    "validation_used_for_model_selection"
                ] is False,
                "Validation-selection violation.",
            )

            require(
                p["legacy_test_used"]
                is False,
                "Legacy-test violation.",
            )

            require(
                p["wrapper_sha256"]
                == sha256_file(wrapper),
                "Wrapper SHA mismatch.",
            )


            full_attack_rows.append({

                "architecture":
                    architecture,

                "seed":
                    seed,

                "variant":
                    "FULL",

                "attacker":
                    attacker,

                "cache_dir":
                    str(expected_cache),

                "run_dir":
                    str(run_dir),

                "metrics":
                    str(metrics),

                "metrics_sha256":
                    sha256_file(metrics),

                "provenance":
                    str(provenance_path),

                "provenance_sha256":
                    sha256_file(
                        provenance_path
                    ),
            })


require(
    len(full_attack_rows) == 30,
    (
        "Expected 30 reusable FULL "
        f"attacker results; got {len(full_attack_rows)}"
    ),
)


# ==============================================================
# Freeze E11 external-attack protocol
# ==============================================================

lock = {

    "experiment":
        "E11",

    "stage":
        "E11_11_EXTERNAL_FIXED_PROBE_ATTACKS",

    "version":
        "V001",

    "status":
        "LOCKED",

    "e11_10b_cache_manifest":
        str(CACHE_MANIFEST),

    "e11_10b_cache_manifest_sha256":
        EXPECTED_CACHE_MANIFEST_SHA,

    "e11_10a_export_lock_sha256":
        EXPECTED_EXPORT_LOCK_SHA,

    "canonical_e9_attacker_launcher":
        str(E9_ATTACKER),

    "canonical_e9_attacker_launcher_sha256":
        EXPECTED_E9_ATTACKER_SHA,

    "canonical_final_zc_wrapper":
        str(wrapper),

    "canonical_final_zc_wrapper_sha256":
        sha256_file(wrapper),

    "architectures":
        ARCHITECTURES,

    "seeds":
        SEEDS,

    "variants": [
        "FULL",
        "NOADV",
        "FIXEDCRITIC",
        "NOREF",
        "FROZENGATE",
        "NONORM",
    ],

    "attackers":
        list(ATTACKERS.keys()),

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "train_indices_sha256":
        TRAIN_INDEX_SHA,

    "val_indices_sha256":
        VAL_INDEX_SHA,

    "total_representation_endpoints":
        36,

    "total_final_attacker_results":
        180,

    "existing_full_attacker_results_reused":
        30,

    "new_ablation_attacker_runs":
        150,

    "max_parallel_processes":
        3,

    "scheduling_policy":
        "batch_of_3_fail_closed",

    "attacker_algorithm_changed":
        False,

    "attacker_hyperparameters_changed":
        False,

    "architecture_specific_retuning":
        False,

    "seed_specific_retuning":
        False,

    "validation_used_for_model_selection":
        False,

    "legacy_test_used":
        False,

    "project2_used":
        False,

    "old_e10_used":
        False,

    "attacker_references":
        attacker_refs,

    "reused_full_results":
        full_attack_rows,
}


OUT.write_text(
    json.dumps(
        lock,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)


out_sha = sha256_file(
    OUT
)

OUT.with_suffix(
    ".sha256"
).write_text(
    f"{out_sha}  {OUT.name}\n"
)


print("=" * 145)
print(
    "E11_11A — EXTERNAL ATTACK "
    "PROTOCOL LOCK"
)
print("=" * 145)

print(
    "E11_10B CACHE MANIFEST       : PASS"
)

print(
    "CANONICAL E9 ATTACKER SHA    : PASS"
)

print(
    "FINAL-ZC WRAPPER SHA         : PASS"
)

print(
    "FIXED TRAIN INDEX SHA        : PASS"
)

print(
    "FIXED VAL INDEX SHA          : PASS"
)

print(
    "ATTACKER RNG                 : 42"
)

print(
    "ATTACKER REFERENCES          : 5/5 PASS"
)

print(
    "REUSABLE FULL RESULTS        : 30/30 PASS"
)

print(
    "NEW ABLATION ATTACKS         : 150"
)

print(
    "FINAL RESULTS TARGET         : 180"
)

print(
    "MAX PARALLEL                 : 3"
)

print(
    "SCHEDULER                    : BATCH-OF-3 FAIL-CLOSED"
)

print(
    "ATTACKER RETUNING            : FALSE"
)

print(
    "LEGACY TEST                  : FALSE"
)

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(out_sha)

print()
print("=" * 145)
print(
    "FINAL: E11_11A EXTERNAL "
    "ATTACK PROTOCOL LOCK PASS"
)
print("=" * 145)
