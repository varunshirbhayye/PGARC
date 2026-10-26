#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"
PT = MASTER / "pretest_audit"

FP = MASTER / "final_protocol"

OUT = (
    FP
    / "ADV_V2_EXPERIMENTAL_CLOSURE_MANIFEST_V001.json"
)

OUT_SHA = (
    FP
    / "ADV_V2_EXPERIMENTAL_CLOSURE_MANIFEST_V001.sha256"
)


def sha256_file(path, block=16 * 1024 * 1024):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def verify_digest(json_path, digest_path):

    json_path = Path(json_path)
    digest_path = Path(digest_path)

    expected = (
        digest_path
        .read_text()
        .strip()
        .split()[0]
    )

    actual = sha256_file(
        json_path
    )

    if actual != expected:
        raise RuntimeError(
            f"SHA256 verification failed: "
            f"{json_path}"
        )

    return actual


# =====================================================================
# Immutable experimental artifacts
# =====================================================================

artifacts = {

    "final_protocol_lock": (
        FP
        / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json",

        FP
        / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256",
    ),

    "test_provenance_addendum": (
        FP
        / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json",

        FP
        / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.sha256",
    ),

    "fixed_attacker_train_lock": (
        FP
        / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json",

        FP
        / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256",
    ),

    "legacy_test_representation_lock": (
        FP
        / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.json",

        FP
        / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.sha256",
    ),

    "frozen_attacker_runs_lock": (
        FP
        / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.json",

        FP
        / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.sha256",
    ),

    "final_legacy_test_results_lock": (
        FP
        / "PT_06B_FINAL_LEGACY_TEST_RESULTS_LOCK_V001.json",

        FP
        / "PT_06B_FINAL_LEGACY_TEST_RESULTS_LOCK_V001.sha256",
    ),

    "dialogue_structure_audit": (
        PT
        / "summary"
        / "PT_07_DIALOGUE_STRUCTURE_AUDIT_V001.json",

        PT
        / "summary"
        / "PT_07_DIALOGUE_STRUCTURE_AUDIT_V001.sha256",
    ),
}


records = {}


print()
print("=" * 116)
print("PT_08 — ADV-v2 EXPERIMENTAL CLOSURE")
print("=" * 116)


for name, (
    json_path,
    digest_path,
) in artifacts.items():

    digest = verify_digest(
        json_path,
        digest_path,
    )

    records[name] = {
        "path":
            str(
                json_path.resolve()
            ),

        "sha256":
            digest,

        "digest_path":
            str(
                digest_path.resolve()
            ),
    }

    print(
        f"{name:38s}: PASS"
    )


# =====================================================================
# Read final scientific result
# =====================================================================

result_lock = json.loads(
    artifacts[
        "final_legacy_test_results_lock"
    ][0].read_text()
)


if result_lock.get(
    "status"
) != "FROZEN":
    raise RuntimeError(
        "Final result lock is not FROZEN."
    )


primary = result_lock[
    "primary_final_results"
]


# =====================================================================
# Read dataset-structure limitation
# =====================================================================

structure = json.loads(
    artifacts[
        "dialogue_structure_audit"
    ][0].read_text()
)


if structure.get(
    "status"
) != "FINAL":
    raise RuntimeError(
        "PT_07 structure audit is not FINAL."
    )


if (
    structure[
        "speaker_id_overlap"
    ][
        "interpretation"
    ]
    != "speaker-disjoint"
):
    raise RuntimeError(
        "Unexpected speaker-overlap interpretation."
    )


# =====================================================================
# Closure manifest
# =====================================================================

closure = {

    "artifact":
        "ADV_V2_EXPERIMENTAL_CLOSURE_MANIFEST",

    "version":
        "V001",

    "status":
        "EXPERIMENTALLY_CLOSED",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "project":
        "Adv-v2 Persona–Content Disentanglement",

    "primary_backbone":
        "distilbert-base-uncased",

    "frozen_model_seeds":
        [42, 43, 44],

    "primary_representation":
        "ZC_FINAL_ADVV2",

    "external_attackers": [
        "RIDGE",
        "LOGREG",
        "MLP2",
        "MLP3",
        "KNN5",
    ],

    "attacker_seed":
        42,

    "attacker_train_examples":
        30000,

    "legacy_benchmark_test_examples":
        14633,

    "legacy_benchmark_test_subsampling":
        False,

    "final_primary_results": {

        "Pworst_mean_percent":
            float(
                primary[
                    "Pworst_mean_percent"
                ]
            ),

        "Pworst_sd_percentage_points":
            float(
                primary[
                    "Pworst_sd_percentage_points"
                ]
            ),

        "Cbest_mean_percent":
            float(
                primary[
                    "Cbest_mean_percent"
                ]
            ),

        "Cbest_sd_percentage_points":
            float(
                primary[
                    "Cbest_sd_percentage_points"
                ]
            ),

        "sd_definition":
            primary[
                "sd_definition"
            ],
    },

    "dataset_structure": {

        "speaker_disjoint":
            True,

        "dialogue_group_independent":
            False,

        "train_test_shared_dialogues":
            int(
                structure[
                    "dialogue_id_overlap"
                ][
                    "train_test"
                ]
            ),

        "publication_interpretation":
            (
                "speaker-disjoint benchmark performance; "
                "not dialogue-independent generalization"
            ),
    },

    "test_provenance_classification":
        "LEGACY_BENCHMARK_TEST",

    "scientific_constraints_after_closure": {

        "benchmark_driven_hyperparameter_tuning":
            False,

        "benchmark_driven_model_selection":
            False,

        "benchmark_driven_seed_selection":
            False,

        "benchmark_driven_attacker_selection":
            False,

        "retraining_based_on_final_test":
            False,

        "modification_of_frozen_results":
            False,
    },

    "allowed_post_closure_work": [
        "reporting",
        "tables",
        "figures",
        "statistical description",
        "manuscript writing",
        "limitations discussion",
        "reproducibility documentation"
    ],

    "immutable_artifacts":
        records,
}


OUT.write_text(
    json.dumps(
        closure,
        indent=2
    ) + "\n"
)


out_hash = sha256_file(
    OUT
)


OUT_SHA.write_text(
    f"{out_hash}  {OUT.name}\n"
)


print()
print("-" * 116)

print(
    "FINAL PWORST                 : "
    f"{primary['Pworst_mean_percent']:.4f}% "
    f"± "
    f"{primary['Pworst_sd_percentage_points']:.4f} pp"
)

print(
    "FINAL CBEST                  : "
    f"{primary['Cbest_mean_percent']:.4f}% "
    f"± "
    f"{primary['Cbest_sd_percentage_points']:.4f} pp"
)

print(
    "TEST CLASSIFICATION          : LEGACY_BENCHMARK_TEST"
)

print(
    "SPEAKER-DISJOINT             : TRUE"
)

print(
    "DIALOGUE-GROUP INDEPENDENT   : FALSE"
)

print(
    "FURTHER TEST-DRIVEN TUNING   : PROHIBITED"
)

print(
    "EXPERIMENTAL PHASE           : CLOSED"
)

print(
    "PT_08 MANIFEST SHA256        :",
    out_hash
)

print(
    "PT_08 STATUS                 : EXPERIMENTALLY_CLOSED"
)

print("=" * 116)

print()
print("MANIFEST:", OUT)
print("DIGEST  :", OUT_SHA)
