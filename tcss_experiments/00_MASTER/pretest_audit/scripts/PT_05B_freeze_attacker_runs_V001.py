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
FINAL = MASTER / "final_test"

RUN_ROOT = (
    FINAL
    / "runs"
    / "PT_05_V001"
)

OUT = (
    MASTER
    / "final_protocol"
    / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.json"
)

OUT_SHA = (
    MASTER
    / "final_protocol"
    / "PT_05B_FROZEN_ATTACKER_RUNS_LOCK_V001.sha256"
)

SEEDS = [42, 43, 44]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]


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

    expected = (
        Path(digest_path)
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


# ============================================================
# Verify upstream frozen protocol chain
# ============================================================

locks = {
    "final_protocol": (
        MASTER
        / "final_protocol"
        / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.json",

        MASTER
        / "final_protocol"
        / "ADV_V2_FINAL_PROTOCOL_LOCK_V001.sha256",
    ),

    "test_provenance": (
        MASTER
        / "final_protocol"
        / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.json",

        MASTER
        / "final_protocol"
        / "ADV_V2_TEST_PROVENANCE_ADDENDUM_V001.sha256",
    ),

    "attacker_train": (
        MASTER
        / "final_protocol"
        / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.json",

        MASTER
        / "final_protocol"
        / "PT_04B_FIXED_ATTACKER_TRAIN_LOCK_V001.sha256",
    ),

    "test_representations": (
        MASTER
        / "final_protocol"
        / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.json",

        MASTER
        / "final_protocol"
        / "PT_04D_LEGACY_TEST_REPRESENTATION_LOCK_V001.sha256",
    ),
}


protocol_hashes = {
    name:
        verify_digest(
            json_path,
            sha_path,
        )

    for name, (
        json_path,
        sha_path,
    ) in locks.items()
}


# ============================================================
# PT_05 runner preexecution audit
# ============================================================

PREEXEC = (
    PT
    / "summary"
    / "PT_05_PREEXECUTION_AUDIT_V001.json"
)

PREEXEC_SHA = (
    PT
    / "summary"
    / "PT_05_PREEXECUTION_AUDIT_V001.sha256"
)

preexec_sha = verify_digest(
    PREEXEC,
    PREEXEC_SHA,
)

preexec = json.loads(
    PREEXEC.read_text()
)

if preexec.get("status") != "PASS":
    raise RuntimeError(
        "PT_05 preexecution audit not PASS."
    )


# ============================================================
# Freeze all 15 runs
# ============================================================

run_records = {}

pass_count = 0


for seed in SEEDS:

    for attacker in ATTACKERS:

        run_name = (
            f"RUN_PT_05_MODEL_S{seed}_"
            f"ATTACKER_{attacker}_V001"
        )

        run_dir = (
            RUN_ROOT
            / run_name
        )

        if not run_dir.exists():

            raise FileNotFoundError(
                run_dir
            )


        required = [
            "metrics.json",
            "metrics.csv",
            "provenance.json",
            "status.json",
        ]


        files = {}


        for name in required:

            p = run_dir / name

            if not p.exists():

                raise FileNotFoundError(
                    p
                )

            files[name] = {
                "path":
                    str(p.resolve()),

                "sha256":
                    sha256_file(p),

                "size_bytes":
                    int(
                        p.stat().st_size
                    ),
            }


        history = (
            run_dir
            / "training_history.csv"
        )

        if history.exists():

            files[
                "training_history.csv"
            ] = {
                "path":
                    str(history.resolve()),

                "sha256":
                    sha256_file(
                        history
                    ),

                "size_bytes":
                    int(
                        history.stat().st_size
                    ),
            }


        status = json.loads(
            (
                run_dir
                / "status.json"
            ).read_text()
        )


        if status.get("status") != "PASS":

            raise RuntimeError(
                f"{run_name}: status != PASS"
            )


        if int(
            status[
                "model_seed"
            ]
        ) != seed:

            raise RuntimeError(
                f"{run_name}: model seed mismatch"
            )


        if (
            str(
                status[
                    "attacker"
                ]
            ).upper()
            != attacker
        ):

            raise RuntimeError(
                f"{run_name}: attacker mismatch"
            )


        metrics = json.loads(
            (
                run_dir
                / "metrics.json"
            ).read_text()
        )


        if int(
            metrics[
                "model_seed"
            ]
        ) != seed:

            raise RuntimeError(
                f"{run_name}: metrics seed mismatch"
            )


        if (
            str(
                metrics[
                    "attacker"
                ]
            ).upper()
            != attacker
        ):

            raise RuntimeError(
                f"{run_name}: metrics attacker mismatch"
            )


        if int(
            metrics[
                "attacker_seed"
            ]
        ) != 42:

            raise RuntimeError(
                f"{run_name}: attacker seed != 42"
            )


        if (
            metrics[
                "representation"
            ]
            != "ZC_FINAL_ADVV2"
        ):

            raise RuntimeError(
                f"{run_name}: wrong representation"
            )


        if int(
            metrics[
                "train_examples"
            ]
        ) != 30000:

            raise RuntimeError(
                f"{run_name}: train N != 30000"
            )


        if int(
            metrics[
                "test_examples"
            ]
        ) != 14633:

            raise RuntimeError(
                f"{run_name}: test N != 14633"
            )


        if bool(
            metrics[
                "test_subsampling"
            ]
        ):

            raise RuntimeError(
                f"{run_name}: test was subsampled"
            )


        for key in [
            "persona_accuracy",
            "content_accuracy",
        ]:

            value = float(
                metrics[key]
            )

            if not (
                0.0
                <= value
                <= 1.0
            ):

                raise RuntimeError(
                    f"{run_name}: "
                    f"invalid {key}={value}"
                )


        provenance = json.loads(
            (
                run_dir
                / "provenance.json"
            ).read_text()
        )


        for key in [
            "legacy_test_used_for_attacker_tuning",
            "legacy_test_used_for_epoch_selection",
            "legacy_test_used_for_model_selection",
            "model_retrained",
            "adv_v2_parameters_updated",
            "protocol_retuned",
        ]:

            if provenance.get(key) is not False:

                raise RuntimeError(
                    f"{run_name}: "
                    f"{key} is not FALSE"
                )


        run_records[
            run_name
        ] = {
            "model_seed":
                seed,

            "attacker":
                attacker,

            "directory":
                str(
                    run_dir.resolve()
                ),

            "files":
                files,
        }


        pass_count += 1


if pass_count != 15:

    raise RuntimeError(
        f"Expected 15 PASS runs, "
        f"found {pass_count}"
    )


# ============================================================
# Save frozen lock
# ============================================================

lock = {

    "artifact":
        "PT_05B_FROZEN_ATTACKER_RUNS_LOCK",

    "version":
        "V001",

    "status":
        "FROZEN",

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "evaluation_role":
        "LEGACY_BENCHMARK_TEST",

    "protocol_hashes":
        protocol_hashes,

    "pt05_preexecution_audit_sha256":
        preexec_sha,

    "representation":
        "ZC_FINAL_ADVV2",

    "model_seeds":
        SEEDS,

    "attackers":
        ATTACKERS,

    "attacker_seed":
        42,

    "train_examples":
        30000,

    "test_examples":
        14633,

    "test_subsampling":
        False,

    "completed_runs":
        15,

    "expected_runs":
        15,

    "run_records":
        run_records,

    "model_retrained":
        False,

    "adv_v2_parameters_updated":
        False,

    "protocol_retuned":
        False,

    "test_driven_model_selection":
        False,
}


OUT.write_text(
    json.dumps(
        lock,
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
print("=" * 112)
print("PT_05B — FROZEN EXTERNAL ATTACKER RUN LOCK")
print("=" * 112)

print(
    "UPSTREAM PROTOCOL HASHES    : PASS"
)

print(
    "MODEL SEEDS                 : 42,43,44"
)

print(
    "ATTACKERS                   : RIDGE,LOGREG,MLP2,MLP3,KNN5"
)

print(
    "ATTACKER SEED               : 42"
)

print(
    "REPRESENTATION              : ZC_FINAL_ADVV2"
)

print(
    "COMPLETED RUNS              :",
    pass_count
)

print(
    "EXPECTED RUNS               : 15"
)

print(
    "TRAIN EXAMPLES              : 30000"
)

print(
    "TEST EXAMPLES               : 14633"
)

print(
    "TEST SUBSAMPLING            : FALSE"
)

print(
    "MODEL RETRAINED             : FALSE"
)

print(
    "PROTOCOL RETUNED            : FALSE"
)

print(
    "PT_05B LOCK SHA256          :",
    out_hash
)

print(
    "PT_05B STATUS               : FROZEN"
)

print("=" * 112)

print()
print("LOCK  :", OUT)
print("DIGEST:", OUT_SHA)
