#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shlex


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"

E1 = TAI / "E1_external_leakage"
E8 = TAI / "E8_efficiency_reproducibility"
E9 = TAI / "E9_architecture_family_generalization"

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)


LOCK_09 = (
    E12
    / "00_PROTOCOL"
    / "E12_09_ALL15_ABLATION_CACHE_INTEGRITY_LOCK_V001.json"
)

LOCK_10B = (
    E12
    / "00_PROTOCOL"
    / "E12_10B_FULL15_ATTACK_REUSE_LOCK_V001.json"
)

E8_RUNNER = (
    E8
    / "scripts"
    / "E8_05_run_fixed_probe_attackers_V002.py"
)

E9_WRAPPER = (
    E9
    / "03_CODE"
    / "E9_20A_final_zc_only_attacker_wrapper_V002.py"
)

E9_RUNNER = (
    E9
    / "03_CODE"
    / "E9_20_run_fixed_external_attackers_V002.py"
)

OUT = (
    E12
    / "00_PROTOCOL"
    / "E12_11A_NEW75_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)


# =====================================================================
# Frozen upstream identities
# =====================================================================

EXPECTED_09_SHA = (
    "9f909cfc97f73598ffba9251a6b83f8dd5c687ba95656b1b3606c2131bc02e66"
)

EXPECTED_10B_SHA = (
    "b327c0d78e7049cd2d382644f81959211cc7ef4cfbf09cbbe645fcc9efd8976c"
)

EXPECTED_E8_RUNNER_SHA = (
    "b6f49a22a909e1fcb2e483dc8c62f59b37be549a624e7136713f70708d4cba48"
)

EXPECTED_E9_WRAPPER_SHA = (
    "e094e40a15a35cb7973ccce3caea19e206f33121d9dbc8ff7b3039d4dca5e478"
)

EXPECTED_E9_RUNNER_SHA = (
    "79ea0a5fd714d9cc49cad9b09ad521cdf5fe35b52381dd78c81ee5e9d94b5e69"
)


TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


VARIANTS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

SEEDS = [
    42,
    43,
    44,
]


ATTACKERS = {

    "RIDGE": {
        "reference_run":
            "RUN_E1_01_S42_RIDGE_V001",

        "reference_command_sha256":
            "616c65559bb45413ab6352e1ce6a964e9b752851d58eb6e63e037d85182a44f7",
    },

    "LOGREG": {
        "reference_run":
            "RUN_E1_02_S42_LOGREG_V001",

        "reference_command_sha256":
            "f9517830638f6a63e4158432a39822764819a8aa799b1f878b827fe380364ad4",
    },

    "MLP2": {
        "reference_run":
            "RUN_E1_03_S42_MLP2_V001",

        "reference_command_sha256":
            "96d71ff0fd9e5d05459cfb0a57c49936dcb65e8f232cb2fede1357b17b8d6300",
    },

    "MLP3": {
        "reference_run":
            "RUN_E1_04_S42_MLP3_V001",

        "reference_command_sha256":
            "8bd98cbf9f87c0765680cdf531e7eea0c1218a6410f3ef8b983223c84eeae259",
    },

    "KNN5": {
        "reference_run":
            "RUN_E1_05_S42_KNN5_V001",

        "reference_command_sha256":
            "912564cfd6427056a7c3bdd140a395d7ea858fbb728446ef663cd8a4d0b39cf2",
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def command_option(tokens, name):

    require(
        name in tokens,
        f"Missing command option: {name}",
    )

    i = tokens.index(name)

    require(
        i + 1 < len(tokens),
        f"No value following {name}",
    )

    return tokens[i + 1]


print("=" * 120)
print("E12_11A — NEW 75 EXTERNAL ATTACK PROTOCOL LOCK")
print("=" * 120)


# =====================================================================
# Upstream lock identity
# =====================================================================

for path, expected, label in [

    (
        LOCK_09,
        EXPECTED_09_SHA,
        "E12_09",
    ),

    (
        LOCK_10B,
        EXPECTED_10B_SHA,
        "E12_10B",
    ),

    (
        E8_RUNNER,
        EXPECTED_E8_RUNNER_SHA,
        "E8 RUNNER",
    ),

    (
        E9_WRAPPER,
        EXPECTED_E9_WRAPPER_SHA,
        "E9 WRAPPER",
    ),

    (
        E9_RUNNER,
        EXPECTED_E9_RUNNER_SHA,
        "E9 RUNNER",
    ),
]:

    require(
        path.exists(),
        f"{label}: missing {path}",
    )

    require(
        sha256_file(path)
        == expected,
        f"{label}: SHA mismatch.",
    )

    print(
        f"{label:28s}: PASS"
    )


# =====================================================================
# Read authoritative upstream locks
# =====================================================================

lock09 = json.loads(
    LOCK_09.read_text()
)

lock10b = json.loads(
    LOCK_10B.read_text()
)


require(
    lock09["status"] == "PASS",
    "E12_09 status != PASS.",
)

require(
    lock09["cache_cells"] == 15,
    "E12_09 cache count != 15.",
)

require(
    lock10b["status"] == "PASS",
    "E12_10B status != PASS.",
)

require(
    lock10b["full_cells_reused"] == 15,
    "E12_10B FULL reuse count != 15.",
)

require(
    lock10b["new_attack_cells_required"] == 75,
    "E12_10B new attack count != 75.",
)

require(
    lock10b["attacker_seed"] == 42,
    "E12_10B attacker seed != 42.",
)

require(
    lock10b["representation"]
    == "ZC_FINAL_ADVV2",
    "Wrong representation.",
)

require(
    lock10b["fixed_train_samples"] == 30000,
    "Wrong fixed train size.",
)

require(
    lock10b["fixed_val_samples"] == 10000,
    "Wrong fixed val size.",
)

require(
    lock10b["fixed_train_indices_sha256"]
    == TRAIN_INDEX_SHA,
    "Train index SHA mismatch.",
)

require(
    lock10b["fixed_val_indices_sha256"]
    == VAL_INDEX_SHA,
    "Val index SHA mismatch.",
)


print("UPSTREAM PROTOCOL CONTRACT   : PASS")


# =====================================================================
# Audit the five unchanged E1 attacker commands and scripts
# =====================================================================

attacker_records = {}


for attacker, cfg in ATTACKERS.items():

    command_path = (
        E1
        / "runs"
        / cfg["reference_run"]
        / "command.txt"
    )

    require(
        command_path.exists(),
        f"{attacker}: command.txt missing.",
    )

    require(
        sha256_file(command_path)
        == cfg["reference_command_sha256"],
        f"{attacker}: command SHA mismatch.",
    )


    tokens = shlex.split(
        command_path
        .read_text()
        .strip()
    )


    require(
        len(tokens) >= 2,
        f"{attacker}: invalid reference command.",
    )


    script_path = Path(
        tokens[1]
    ).resolve()


    require(
        script_path.exists(),
        f"{attacker}: attacker script missing.",
    )


    require(
        command_option(
            tokens,
            "--seed",
        )
        == "42",
        f"{attacker}: reference seed != 42.",
    )


    # Confirm against the already-locked E12_10B attacker source.
    locked_attacker = (
        lock10b[
            "reference_attackers"
        ][
            attacker
        ]
    )


    require(
        Path(
            locked_attacker["path"]
        ).resolve()
        == script_path,
        f"{attacker}: script path differs from E12_10B.",
    )

    require(
        locked_attacker["sha256"]
        == sha256_file(script_path),
        f"{attacker}: script SHA differs from E12_10B.",
    )


    attacker_records[
        attacker
    ] = {

        "reference_run":
            cfg["reference_run"],

        "reference_command":
            str(
                command_path
            ),

        "reference_command_sha256":
            sha256_file(
                command_path
            ),

        "attacker_script":
            str(
                script_path
            ),

        "attacker_script_sha256":
            sha256_file(
                script_path
            ),

        "attacker_seed":
            42,
    }


    print(
        f"{attacker:28s}: REFERENCE PASS"
    )


# =====================================================================
# Resolve exactly the 15 locked ablation caches
# =====================================================================

cache_rows = lock09[
    "rows"
]

require(
    len(cache_rows) == 15,
    "E12_09 does not contain 15 rows.",
)


cache_map = {}


for row in cache_rows:

    key = (
        row["variant"],
        int(row["seed"]),
    )

    require(
        key not in cache_map,
        f"Duplicate cache row: {key}",
    )

    require(
        key[0] in VARIANTS,
        f"Unexpected variant: {key}",
    )

    require(
        key[1] in SEEDS,
        f"Unexpected seed: {key}",
    )


    cache = Path(
        row["cache"]
    ).resolve()


    require(
        cache.exists(),
        f"Cache missing: {cache}",
    )


    manifest = (
        cache
        / "cache_manifest.json"
    )

    ztrain = (
        cache
        / "ZC_FINAL_ADVV2_train.npy"
    )

    zval = (
        cache
        / "ZC_FINAL_ADVV2_val.npy"
    )


    for p in [
        manifest,
        ztrain,
        zval,
    ]:

        require(
            p.exists(),
            f"Required cache artifact missing: {p}",
        )


    require(
        sha256_file(manifest)
        == row["manifest_sha256"],
        f"{key}: cache manifest SHA changed.",
    )

    require(
        sha256_file(ztrain)
        == row["zc_train_sha256"],
        f"{key}: train ZC SHA changed.",
    )

    require(
        sha256_file(zval)
        == row["zc_val_sha256"],
        f"{key}: val ZC SHA changed.",
    )


    cache_map[key] = {

        "variant":
            key[0],

        "model_seed":
            key[1],

        "cache":
            str(cache),

        "cache_manifest":
            str(manifest),

        "cache_manifest_sha256":
            row["manifest_sha256"],

        "selected_checkpoint":
            row["checkpoint"],

        "selected_checkpoint_sha256":
            row["checkpoint_sha256"],

        "zc_train_sha256":
            row["zc_train_sha256"],

        "zc_val_sha256":
            row["zc_val_sha256"],
    }


expected_cache_keys = {
    (variant, seed)
    for variant in VARIANTS
    for seed in SEEDS
}

require(
    set(cache_map.keys())
    == expected_cache_keys,
    "15-cell ablation cache matrix mismatch.",
)


print("ABLATION CACHE MATRIX        : 15/15 PASS")


# =====================================================================
# Construct the exact 75-cell attack matrix
# =====================================================================

run_root = (
    E12
    / "04_RUNS"
    / "E12_11B_NEW75_FIXED_EXTERNAL_ATTACKS_V001"
)


cells = []


for variant in VARIANTS:

    for seed in SEEDS:

        cache_record = (
            cache_map[
                (
                    variant,
                    seed,
                )
            ]
        )


        for attacker in ATTACKERS:

            run_dir = (
                run_root
                / (
                    f"RUN_E12_11B_{variant}_"
                    f"S{seed}_ATTACKER_S42_"
                    f"{attacker}_V001"
                )
            )


            cells.append({

                "cell_id":
                    (
                        f"{variant}:"
                        f"S{seed}:"
                        f"{attacker}"
                    ),

                "variant":
                    variant,

                "model_seed":
                    seed,

                "attacker":
                    attacker,

                "attacker_seed":
                    42,

                "representation":
                    "ZC_FINAL_ADVV2",

                "train_samples":
                    30000,

                "val_samples":
                    10000,

                "dimension":
                    128,

                "cache":
                    cache_record[
                        "cache"
                    ],

                "cache_manifest_sha256":
                    cache_record[
                        "cache_manifest_sha256"
                    ],

                "model_checkpoint":
                    cache_record[
                        "selected_checkpoint"
                    ],

                "model_checkpoint_sha256":
                    cache_record[
                        "selected_checkpoint_sha256"
                    ],

                "attacker_script":
                    attacker_records[
                        attacker
                    ][
                        "attacker_script"
                    ],

                "attacker_script_sha256":
                    attacker_records[
                        attacker
                    ][
                        "attacker_script_sha256"
                    ],

                "reference_command":
                    attacker_records[
                        attacker
                    ][
                        "reference_command"
                    ],

                "reference_command_sha256":
                    attacker_records[
                        attacker
                    ][
                        "reference_command_sha256"
                    ],

                "run_dir":
                    str(
                        run_dir
                    ),
            })


require(
    len(cells) == 75,
    f"Expected 75 cells, found {len(cells)}.",
)


cell_ids = [
    c["cell_id"]
    for c in cells
]

require(
    len(set(cell_ids)) == 75,
    "Duplicate attack cell IDs detected.",
)


# Exact per-variant / per-seed cardinality.
for variant in VARIANTS:

    count = sum(
        c["variant"] == variant
        for c in cells
    )

    require(
        count == 15,
        (
            f"{variant}: expected "
            f"15 attack cells, got {count}"
        ),
    )


for seed in SEEDS:

    count = sum(
        c["model_seed"] == seed
        for c in cells
    )

    require(
        count == 25,
        (
            f"S{seed}: expected "
            f"25 attack cells, got {count}"
        ),
    )


for attacker in ATTACKERS:

    count = sum(
        c["attacker"] == attacker
        for c in cells
    )

    require(
        count == 15,
        (
            f"{attacker}: expected "
            f"15 attack cells, got {count}"
        ),
    )


print("NEW ATTACK MATRIX            : 75/75 PASS")
print("PER VARIANT                  : 15 EACH PASS")
print("PER MODEL SEED               : 25 EACH PASS")
print("PER ATTACKER                 : 15 EACH PASS")


# =====================================================================
# Freeze protocol
# =====================================================================

lock = {

    "experiment":
        "E12",

    "stage":
        "E12_11A",

    "status":
        "PASS",

    "decision":
        "NEW_75_FIXED_EXTERNAL_ATTACK_PROTOCOL_LOCKED",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "evaluation_target":
        (
            "already-trained canonical E3 current "
            "Adv-v2 component ablation endpoints"
        ),

    "variants":
        VARIANTS,

    "model_seeds":
        SEEDS,

    "attackers":
        list(
            ATTACKERS.keys()
        ),

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "representation_definition":
        "L2-normalized z_c",

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "dimension":
        128,

    "fixed_train_indices_sha256":
        TRAIN_INDEX_SHA,

    "fixed_val_indices_sha256":
        VAL_INDEX_SHA,

    "full_attack_cells_reused":
        15,

    "new_ablation_endpoints":
        15,

    "new_attack_cells":
        75,

    "total_final_evaluation_cells":
        90,

    "maximum_concurrent_attacker_subprocesses":
        3,

    "batch_execution_policy":
        "FAIL_CLOSED_MAXIMUM_THREE_CONCURRENT",

    "canonical_e8_runner": {
        "path":
            str(E8_RUNNER),

        "sha256":
            EXPECTED_E8_RUNNER_SHA,
    },

    "canonical_final_zc_wrapper": {
        "path":
            str(E9_WRAPPER),

        "sha256":
            EXPECTED_E9_WRAPPER_SHA,
    },

    "canonical_e9_attack_runner": {
        "path":
            str(E9_RUNNER),

        "sha256":
            EXPECTED_E9_RUNNER_SHA,
    },

    "e12_09_lock": {
        "path":
            str(LOCK_09),

        "sha256":
            EXPECTED_09_SHA,
    },

    "e12_10b_lock": {
        "path":
            str(LOCK_10B),

        "sha256":
            EXPECTED_10B_SHA,
    },

    "attacker_reference_records":
        attacker_records,

    "run_root":
        str(run_root),

    "model_training":
        False,

    "model_retraining":
        False,

    "architecture_specific_retuning":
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

    "cells":
        cells,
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


lock_sha = sha256_file(
    OUT
)


OUT.with_suffix(
    ".sha256"
).write_text(
    f"{lock_sha}  {OUT.name}\n"
)


print()
print("=" * 120)
print("E12_11A FINAL")
print("=" * 120)

print("FULL CELLS REUSED            : 15")
print("NEW ABLATION ENDPOINTS       : 15")
print("NEW ATTACK CELLS             : 75")
print("TOTAL FINAL CELLS            : 90")
print("ATTACKER RNG                 : 42")
print("FIXED TRAIN                  : 30000")
print("FIXED VAL                    : 10000")
print("REPRESENTATION               : ZC_FINAL_ADVV2")
print("MAX CONCURRENT ATTACKERS     : 3")
print("MODEL TRAINING               : FALSE")
print("RETUNING                     : FALSE")
print("VALIDATION SELECTION         : FALSE")
print("LEGACY TEST                  : FALSE")
print("PROJECT2 / E10               : FALSE")

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 120)
print(
    "FINAL: E12_11A NEW75 EXTERNAL "
    "ATTACK PROTOCOL LOCK PASS"
)
print("=" * 120)
