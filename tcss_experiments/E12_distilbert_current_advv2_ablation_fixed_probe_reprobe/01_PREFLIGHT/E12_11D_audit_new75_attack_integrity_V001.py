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

E12 = (
    TAI
    / "E12_distilbert_current_advv2_ablation_fixed_probe_reprobe"
)


LOCK_10B = (
    E12
    / "00_PROTOCOL"
    / "E12_10B_FULL15_ATTACK_REUSE_LOCK_V001.json"
)

LOCK_11A = (
    E12
    / "00_PROTOCOL"
    / "E12_11A_NEW75_EXTERNAL_ATTACK_PROTOCOL_LOCK_V001.json"
)

RUNNER_11B = (
    E12
    / "03_CODE"
    / "E12_11B_run_new75_fixed_external_attackers_V001.py"
)

ORCH_11C = (
    E12
    / "03_CODE"
    / "E12_11C_run_remaining72_batch3_failclosed_V001.py"
)

PILOT_STATUS = (
    E12
    / "07_SUMMARY"
    / "E12_11B_PILOT3_STATUS_V001.json"
)

REMAINING_STATUS = (
    E12
    / "07_SUMMARY"
    / "E12_11C_REMAINING72_BATCH3_STATUS_V001.json"
)

OUT = (
    E12
    / "00_PROTOCOL"
    / "E12_11D_NEW75_ATTACK_INTEGRITY_LOCK_V001.json"
)

TABLE = (
    E12
    / "06_TABLES"
    / "E12_11D_NEW75_CELL_METRICS_V001.csv"
)


EXPECTED_10B_SHA = (
    "b327c0d78e7049cd2d382644f81959211cc7ef4cfbf09cbbe645fcc9efd8976c"
)

EXPECTED_11A_SHA = (
    "914f4ee45606652d1ad72a36137393bd5f73fd668bebbabbecac285172b1ec4d"
)

EXPECTED_RUNNER_SHA = (
    "d0f6f293a6bbe6dcb78ecc8a57bdc969d372dd284e24cfa56e91e80c0901b54f"
)

EXPECTED_ORCH_SHA = (
    "c808ab6a21879a5f81e2cc38cb6c0b7d1466081ebee34cddcb11ffea7ce39623"
)

EXPECTED_PILOT_SHA = (
    "3679e2be73810eeb73d59480e6993dcb440034138de4a4fce1d8b7f8c7cedca5"
)

EXPECTED_REMAINING_SHA = (
    "b63f2e7d7942e44a4e928878e2da9adab1fbb2bcaceeaac25a652e829a5c1351"
)

TRAIN_INDEX_SHA = (
    "4c7ff5d68e98d83d889cdd6acf13da61"
    "eaadeffafe7035a4545c3f06eadcd249"
)

VAL_INDEX_SHA = (
    "dfd0dc775c6ca4c2016a90d503e48a43"
    "2c5c6c96c76365c360513d8d4e567f5d"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def option(tokens, candidates):

    found = []

    for candidate in candidates:

        if candidate in tokens:

            i = tokens.index(candidate)

            require(
                i + 1 < len(tokens),
                f"No value after {candidate}",
            )

            found.append(
                tokens[i + 1]
            )

    require(
        len(found) == 1,
        (
            f"Expected exactly one of "
            f"{candidates}; found {found}"
        ),
    )

    return found[0]


print("=" * 130)
print(
    "E12_11D — COMPLETE NEW75 "
    "ATTACK INTEGRITY AUDIT"
)
print("=" * 130)


# =====================================================================
# Global artifact identity
# =====================================================================

locks = [
    (
        LOCK_10B,
        EXPECTED_10B_SHA,
        "E12_10B FULL REUSE LOCK",
    ),
    (
        LOCK_11A,
        EXPECTED_11A_SHA,
        "E12_11A ATTACK PROTOCOL",
    ),
    (
        RUNNER_11B,
        EXPECTED_RUNNER_SHA,
        "E12_11B RUNNER",
    ),
    (
        ORCH_11C,
        EXPECTED_ORCH_SHA,
        "E12_11C ORCHESTRATOR",
    ),
    (
        PILOT_STATUS,
        EXPECTED_PILOT_SHA,
        "E12_11B PILOT STATUS",
    ),
    (
        REMAINING_STATUS,
        EXPECTED_REMAINING_SHA,
        "E12_11C REMAINING STATUS",
    ),
]


for path, expected, label in locks:

    require(
        path.exists(),
        f"{label} missing: {path}",
    )

    require(
        sha(path) == expected,
        f"{label} SHA mismatch.",
    )

    print(
        f"{label:32s}: PASS"
    )


# =====================================================================
# Read protocol/results
# =====================================================================

full_lock = json.loads(
    LOCK_10B.read_text()
)

protocol = json.loads(
    LOCK_11A.read_text()
)

pilot = json.loads(
    PILOT_STATUS.read_text()
)

remaining = json.loads(
    REMAINING_STATUS.read_text()
)


require(
    full_lock["status"] == "PASS",
    "E12_10B status != PASS.",
)

require(
    full_lock["full_cells_reused"] == 15,
    "FULL reusable-cell count != 15.",
)

require(
    protocol["status"] == "PASS",
    "E12_11A status != PASS.",
)

require(
    protocol["new_attack_cells"] == 75,
    "Protocol new attack cells != 75.",
)

require(
    protocol["attacker_seed"] == 42,
    "Protocol attacker RNG != 42.",
)

require(
    protocol[
        "maximum_concurrent_attacker_subprocesses"
    ] == 3,
    "Protocol max concurrency != 3.",
)

require(
    protocol["representation"]
    == "ZC_FINAL_ADVV2",
    "Protocol representation mismatch.",
)


require(
    pilot["mode"] == "pilot",
    "Pilot mode mismatch.",
)

require(
    pilot["requested_cells"] == 3,
    "Pilot requested cells != 3.",
)

require(
    pilot["completed_cells"] == 3,
    "Pilot completed cells != 3.",
)

require(
    pilot["failed_cells"] == 0,
    "Pilot contains failure.",
)


require(
    remaining["status"] == "PASS",
    "Remaining status != PASS.",
)

require(
    remaining["validated_pilot_cells"] == 3,
    "Remaining status pilot count != 3.",
)

require(
    remaining["remaining_cells"] == 72,
    "Remaining requested cells != 72.",
)

require(
    remaining["completed_remaining_cells"] == 72,
    "Remaining completed cells != 72.",
)

require(
    remaining[
        "total_new_ablation_attack_cells_complete"
    ] == 75,
    "Total new attack completion != 75.",
)

require(
    remaining["full_cells_reused"] == 15,
    "FULL reuse count != 15.",
)

require(
    remaining[
        "total_final_evaluation_cells"
    ] == 90,
    "Final total cell count != 90.",
)

require(
    remaining[
        "maximum_concurrent_attackers"
    ] == 3,
    "Actual max concurrency != 3.",
)


print("UPSTREAM EXECUTION STATUS       : PASS")


# =====================================================================
# Build exact expected 75-cell matrix
# =====================================================================

protocol_cells = {
    c["cell_id"]: c
    for c in protocol["cells"]
}

require(
    len(protocol_cells) == 75,
    (
        "Protocol cell IDs are not "
        "75 unique entries."
    ),
)


all_results = (
    list(pilot["results"])
    +
    list(remaining["results"])
)


require(
    len(all_results) == 75,
    (
        "Pilot + remaining result "
        f"count = {len(all_results)}, not 75."
    ),
)


result_map = {}


for result in all_results:

    cid = result["cell_id"]

    require(
        cid not in result_map,
        f"Duplicate result cell: {cid}",
    )

    result_map[cid] = result


require(
    set(result_map)
    == set(protocol_cells),
    (
        "Executed cell matrix differs "
        "from E12_11A protocol."
    ),
)


print("EXECUTED CELL MATRIX           : 75/75 PASS")


# =====================================================================
# Per-cell on-disk integrity audit
# =====================================================================

rows = []


for cid in sorted(protocol_cells):

    cell = protocol_cells[cid]

    result = result_map[cid]


    require(
        result["status"]
        in {
            "DONE",
            "DONE_REUSED",
        },
        (
            f"{cid}: unexpected execution "
            f"status {result['status']}"
        ),
    )


    run_dir = Path(
        cell["run_dir"]
    ).resolve()


    require(
        Path(
            result["run_dir"]
        ).resolve()
        == run_dir,
        f"{cid}: result run_dir mismatch.",
    )


    command_path = (
        run_dir
        / "command.txt"
    )

    provenance_path = (
        run_dir
        / "E12_11B_provenance.json"
    )

    metrics_path = (
        run_dir
        / "metrics.csv"
    )

    run_log = (
        run_dir
        / "run.log"
    )


    for artifact in [
        command_path,
        provenance_path,
        metrics_path,
        run_log,
    ]:

        require(
            artifact.exists(),
            (
                f"{cid}: missing "
                f"{artifact.name}"
            ),
        )


    # -------------------------------------------------------------
    # Cache/checkpoint still match locked protocol
    # -------------------------------------------------------------

    cache = Path(
        cell["cache"]
    ).resolve()

    require(
        cache.exists(),
        f"{cid}: cache missing.",
    )


    cache_manifest_path = (
        cache
        / "cache_manifest.json"
    )

    require(
        sha(cache_manifest_path)
        == cell[
            "cache_manifest_sha256"
        ],
        f"{cid}: cache manifest changed.",
    )


    cache_manifest = json.loads(
        cache_manifest_path.read_text()
    )


    # All fixed files frozen by manifest.
    for filename, expected_sha in (
        cache_manifest[
            "fixed_file_sha256"
        ].items()
    ):

        p = cache / filename

        require(
            p.exists(),
            f"{cid}: fixed file missing: {filename}",
        )

        require(
            sha(p) == expected_sha,
            f"{cid}: fixed file changed: {filename}",
        )


    require(
        sha(
            cache
            / "train_indices.npy"
        )
        == TRAIN_INDEX_SHA,
        f"{cid}: train index SHA mismatch.",
    )

    require(
        sha(
            cache
            / "val_indices.npy"
        )
        == VAL_INDEX_SHA,
        f"{cid}: val index SHA mismatch.",
    )


    for split in [
        "train",
        "val",
    ]:

        zpath = (
            cache
            / f"ZC_FINAL_ADVV2_{split}.npy"
        )

        require(
            zpath.exists(),
            f"{cid}: missing {zpath.name}",
        )

        require(
            sha(zpath)
            == cache_manifest[
                "representation_sha256"
            ][split],
            (
                f"{cid}: representation "
                f"SHA changed for {split}."
            ),
        )


    checkpoint = Path(
        cell[
            "model_checkpoint"
        ]
    )

    require(
        checkpoint.exists(),
        f"{cid}: checkpoint missing.",
    )

    require(
        sha(checkpoint)
        == cell[
            "model_checkpoint_sha256"
        ],
        f"{cid}: checkpoint SHA changed.",
    )


    # -------------------------------------------------------------
    # Provenance
    # -------------------------------------------------------------

    prov = json.loads(
        provenance_path.read_text()
    )


    require(
        prov["cell_id"] == cid,
        f"{cid}: provenance cell_id mismatch.",
    )

    require(
        prov["variant"]
        == cell["variant"],
        f"{cid}: provenance variant mismatch.",
    )

    require(
        int(prov["model_seed"])
        == int(cell["model_seed"]),
        f"{cid}: provenance model seed mismatch.",
    )

    require(
        prov["attacker"]
        == cell["attacker"],
        f"{cid}: provenance attacker mismatch.",
    )

    require(
        int(prov["attacker_seed"]) == 42,
        f"{cid}: attacker RNG != 42.",
    )

    require(
        prov["representation"]
        == "ZC_FINAL_ADVV2",
        f"{cid}: wrong representation.",
    )

    require(
        Path(
            prov["cache_dir"]
        ).resolve()
        == cache,
        f"{cid}: provenance cache mismatch.",
    )

    require(
        prov["cache_manifest_sha256"]
        == cell[
            "cache_manifest_sha256"
        ],
        f"{cid}: cache SHA provenance mismatch.",
    )

    require(
        prov["model_checkpoint_sha256"]
        == cell[
            "model_checkpoint_sha256"
        ],
        f"{cid}: checkpoint provenance mismatch.",
    )

    require(
        prov["e12_11a_lock_sha256"]
        == EXPECTED_11A_SHA,
        f"{cid}: E12_11A SHA mismatch.",
    )


    for flag in [
        "attacker_algorithm_changed",
        "attacker_hyperparameters_changed",
        "model_training",
        "model_retraining",
        "architecture_specific_retuning",
        "model_seed_specific_retuning",
        "attacker_retuning",
        "validation_used_for_model_selection",
        "legacy_test_used",
        "project2_used",
        "e10_used",
    ]:

        require(
            prov[flag] is False,
            (
                f"{cid}: {flag} "
                "unexpectedly TRUE."
            ),
        )


    # -------------------------------------------------------------
    # Command
    # -------------------------------------------------------------

    command_text = (
        command_path
        .read_text()
        .strip()
    )

    require(
        command_text
        == prov[
            "executed_wrapped_command"
        ],
        f"{cid}: command/provenance mismatch.",
    )


    tokens = shlex.split(
        command_text
    )


    wrapper = Path(
        protocol[
            "canonical_final_zc_wrapper"
        ][
            "path"
        ]
    ).resolve()

    require(
        str(wrapper) in tokens,
        f"{cid}: canonical wrapper absent.",
    )

    require(
        sha(wrapper)
        == protocol[
            "canonical_final_zc_wrapper"
        ][
            "sha256"
        ],
        f"{cid}: wrapper SHA changed.",
    )


    attacker_script = Path(
        option(
            tokens,
            ["--attacker-script"],
        )
    ).resolve()

    require(
        attacker_script
        == Path(
            cell[
                "attacker_script"
            ]
        ).resolve(),
        f"{cid}: attacker script path mismatch.",
    )

    require(
        sha(attacker_script)
        == cell[
            "attacker_script_sha256"
        ],
        f"{cid}: attacker script SHA changed.",
    )


    require(
        option(
            tokens,
            ["--seed"],
        )
        == "42",
        f"{cid}: command attacker seed != 42.",
    )


    require(
        Path(
            option(
                tokens,
                [
                    "--cache-dir",
                    "--cache_dir",
                ],
            )
        ).resolve()
        == cache,
        f"{cid}: command cache mismatch.",
    )


    require(
        Path(
            option(
                tokens,
                [
                    "--run-dir",
                    "--run_dir",
                    "--output-dir",
                    "--output_dir",
                ],
            )
        ).resolve()
        == run_dir,
        f"{cid}: command run-dir mismatch.",
    )


    # -------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------

    df = pd.read_csv(
        metrics_path
    )


    require(
        "representation"
        in df.columns,
        f"{cid}: no representation column.",
    )


    selected = df[
        df["representation"]
        == "ZC_FINAL_ADVV2"
    ]


    require(
        len(selected) == 1,
        (
            f"{cid}: expected exactly one "
            "ZC_FINAL_ADVV2 row; "
            f"found {len(selected)}."
        ),
    )


    r = selected.iloc[0]


    require(
        int(r["train_samples"])
        == 30000,
        f"{cid}: train_samples != 30000.",
    )

    require(
        int(r["val_samples"])
        == 10000,
        f"{cid}: val_samples != 10000.",
    )

    require(
        int(r["dimension"])
        == 128,
        f"{cid}: dimension != 128.",
    )


    if "seed" in selected.columns:

        require(
            int(r["seed"]) == 42,
            f"{cid}: metrics attacker seed != 42.",
        )


    p_acc = float(
        r["persona_accuracy"]
    )

    c_acc = float(
        r["content_accuracy"]
    )


    require(
        np.isfinite(p_acc)
        and 0.0 <= p_acc <= 1.0,
        f"{cid}: invalid persona accuracy.",
    )

    require(
        np.isfinite(c_acc)
        and 0.0 <= c_acc <= 1.0,
        f"{cid}: invalid content accuracy.",
    )


    metrics_sha = sha(
        metrics_path
    )


    require(
        result[
            "metrics_sha256"
        ]
        == metrics_sha,
        f"{cid}: status metrics SHA mismatch.",
    )


    require(
        abs(
            float(
                result[
                    "persona_accuracy"
                ]
            )
            - p_acc
        )
        <= 1e-15,
        f"{cid}: status persona accuracy mismatch.",
    )

    require(
        abs(
            float(
                result[
                    "content_accuracy"
                ]
            )
            - c_acc
        )
        <= 1e-15,
        f"{cid}: status content accuracy mismatch.",
    )


    rows.append({

        "cell_id":
            cid,

        "variant":
            cell["variant"],

        "model_seed":
            int(
                cell["model_seed"]
            ),

        "attacker":
            cell["attacker"],

        "attacker_seed":
            42,

        "persona_accuracy":
            p_acc,

        "content_accuracy":
            c_acc,

        "train_samples":
            30000,

        "val_samples":
            10000,

        "dimension":
            128,

        "cache":
            str(cache),

        "checkpoint_sha256":
            cell[
                "model_checkpoint_sha256"
            ],

        "metrics":
            str(metrics_path),

        "metrics_sha256":
            metrics_sha,

        "command_sha256":
            sha(command_path),

        "provenance_sha256":
            sha(provenance_path),

        "execution_status":
            result["status"],
    })


require(
    len(rows) == 75,
    "Final audited row count != 75.",
)


print("RUN-DIRECTORY ARTIFACTS        : 75/75 PASS")
print("CACHE INTEGRITY                : 75/75 PASS")
print("CHECKPOINT IDENTITY            : 75/75 PASS")
print("COMMAND CONTRACT               : 75/75 PASS")
print("PROVENANCE                     : 75/75 PASS")
print("ATTACKER RNG=42                : 75/75 PASS")
print("ZC_FINAL_ADVV2 METRICS         : 75/75 PASS")
print("TRAIN/VAL/DIM                  : 75/75 PASS")
print("STATUS ↔ METRICS IDENTITY      : 75/75 PASS")


# =====================================================================
# Cardinality audit
# =====================================================================

for variant in protocol[
    "variants"
]:

    n = sum(
        row["variant"] == variant
        for row in rows
    )

    require(
        n == 15,
        (
            f"{variant}: expected 15 "
            f"cells, found {n}."
        ),
    )


for seed in protocol[
    "model_seeds"
]:

    n = sum(
        row["model_seed"] == seed
        for row in rows
    )

    require(
        n == 25,
        (
            f"S{seed}: expected 25 "
            f"cells, found {n}."
        ),
    )


for attacker in protocol[
    "attackers"
]:

    n = sum(
        row["attacker"] == attacker
        for row in rows
    )

    require(
        n == 15,
        (
            f"{attacker}: expected 15 "
            f"cells, found {n}."
        ),
    )


print("PER VARIANT                    : 15 EACH PASS")
print("PER MODEL SEED                 : 25 EACH PASS")
print("PER ATTACKER                   : 15 EACH PASS")


# =====================================================================
# Persist machine-readable cell table
# =====================================================================

TABLE.parent.mkdir(
    parents=True,
    exist_ok=True,
)


df_table = pd.DataFrame(
    rows
).sort_values(
    [
        "variant",
        "model_seed",
        "attacker",
    ]
)


df_table.to_csv(
    TABLE,
    index=False,
)


table_sha = sha(
    TABLE
)


# =====================================================================
# Final lock
# =====================================================================

lock = {

    "experiment":
        "E12",

    "stage":
        "E12_11D",

    "version":
        "V001",

    "status":
        "PASS",

    "decision":
        "NEW75_ATTACK_MATRIX_INTEGRITY_LOCKED",

    "architecture":
        "DISTILBERT_ENCODER_ONLY",

    "new_attack_cells":
        75,

    "full_attack_cells_reused":
        15,

    "total_final_evaluation_cells":
        90,

    "variants":
        protocol["variants"],

    "model_seeds":
        protocol["model_seeds"],

    "attackers":
        protocol["attackers"],

    "attacker_seed":
        42,

    "representation":
        "ZC_FINAL_ADVV2",

    "fixed_train_samples":
        30000,

    "fixed_val_samples":
        10000,

    "dimension":
        128,

    "maximum_concurrent_attackers":
        3,

    "execution_policy":
        "STRICT_BATCH_OF_3_FAIL_CLOSED",

    "e12_10b_full_reuse_lock": {
        "path":
            str(LOCK_10B),

        "sha256":
            EXPECTED_10B_SHA,
    },

    "e12_11a_protocol_lock": {
        "path":
            str(LOCK_11A),

        "sha256":
            EXPECTED_11A_SHA,
    },

    "e12_11b_runner": {
        "path":
            str(RUNNER_11B),

        "sha256":
            EXPECTED_RUNNER_SHA,
    },

    "e12_11c_orchestrator": {
        "path":
            str(ORCH_11C),

        "sha256":
            EXPECTED_ORCH_SHA,
    },

    "pilot_status": {
        "path":
            str(PILOT_STATUS),

        "sha256":
            EXPECTED_PILOT_SHA,
    },

    "remaining72_status": {
        "path":
            str(REMAINING_STATUS),

        "sha256":
            EXPECTED_REMAINING_SHA,
    },

    "cell_metrics_table": {
        "path":
            str(TABLE),

        "sha256":
            table_sha,
    },

    "model_training":
        False,

    "model_retraining":
        False,

    "hyperparameter_retuning":
        False,

    "architecture_specific_retuning":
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
print("=" * 130)
print("E12_11D FINAL")
print("=" * 130)

print("NEW ATTACK MATRIX             : 75/75 PASS")
print("FULL REUSABLE MATRIX          : 15/15 LOCKED")
print("TOTAL FINAL EVALUATION CELLS  : 90/90")
print("RUN ARTIFACTS                 : 75/75 PASS")
print("CACHE / CHECKPOINT IDENTITY   : 75/75 PASS")
print("COMMAND / PROVENANCE          : 75/75 PASS")
print("ATTACKER RNG                  : 42")
print("REPRESENTATION                : ZC_FINAL_ADVV2")
print("MAX CONCURRENT ATTACKERS      : 3")
print("FAILED NEW CELLS              : 0")
print("MODEL TRAINING                : FALSE")
print("RETUNING                      : FALSE")
print("VALIDATION SELECTION          : FALSE")
print("LEGACY TEST                   : FALSE")
print("PROJECT2 / E10                : FALSE")

print()
print("CELL TABLE:")
print(TABLE)

print()
print("CELL TABLE SHA256:")
print(table_sha)

print()
print("LOCK:")
print(OUT)

print()
print("LOCK SHA256:")
print(lock_sha)

print()
print("=" * 130)
print(
    "FINAL: E12_11D NEW75 ATTACK "
    "INTEGRITY LOCK PASS"
)
print("=" * 130)
