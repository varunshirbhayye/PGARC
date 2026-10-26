#!/usr/bin/env python3

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import shlex
import json
import os
import sys
import traceback

import pandas as pd
import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E6 = (
    ROOT / "tai_experiments"
    / "E6_generalization_robustness"
)

RUNS = E6 / "runs"
SUMMARY = E6 / "summary"

CACHE_ROOT = (
    E6 / "cache"
    / "E6_05_V003"
)

BACKBONES = [
    "BERT",
    "DEBERTA",
]

SEEDS = [
    42,
    43,
    44,
]

ABLATIONS = [
    "NOADV",
    "FIXEDCRITIC",
    "NOREF",
    "FROZENGATE",
    "NONORM",
]

ATTACKERS = [
    "RIDGE",
    "LOGREG",
    "MLP2",
    "MLP3",
    "KNN5",
]

MAX_PARALLEL = int(
    os.environ.get(
        "MAX_PARALLEL",
        "3",
    )
)

SMOKE_ONLY = (
    os.environ.get(
        "SMOKE_ONLY",
        "0",
    )
    == "1"
)

if not 1 <= MAX_PARALLEL <= 3:
    raise RuntimeError(
        "MAX_PARALLEL must be 1, 2, or 3."
    )


# ============================================================
# Helpers
# ============================================================

def parse_shell_command(text):

    tokens = shlex.split(
        text.strip()
    )

    env_vars = {}

    while tokens:

        token = tokens[0]

        if "=" not in token:
            break

        key, value = token.split(
            "=",
            1,
        )

        valid_key = (
            bool(key)
            and not key[0].isdigit()
            and all(
                c.isalnum()
                or c == "_"
                for c in key
            )
        )

        if not valid_key:
            break

        env_vars[key] = value
        tokens = tokens[1:]

    if not tokens:
        raise RuntimeError(
            "No executable remains after "
            "environment parsing."
        )

    return env_vars, tokens


def find_option(
    cmd,
    candidates,
    description,
):

    matches = [
        x
        for x in candidates
        if x in cmd
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely identify "
            f"{description}. Matches={matches}"
        )

    option = matches[0]
    i = cmd.index(option)

    if i + 1 >= len(cmd):
        raise RuntimeError(
            f"No value for {option}"
        )

    return option, cmd[i + 1]


def replace_option(
    cmd,
    option,
    value,
):

    cmd = list(cmd)

    i = cmd.index(
        option
    )

    cmd[i + 1] = str(
        value
    )

    return cmd


CACHE_OPTIONS = [
    "--cache-dir",
    "--cache_dir",
]

OUTPUT_OPTIONS = [
    "--output-dir",
    "--output_dir",
    "--run-dir",
    "--run_dir",
]


def audit_metrics(
    new_run,
    reference_run,
):

    new_metrics = (
        new_run
        / "metrics.csv"
    )

    ref_metrics = (
        reference_run
        / "metrics.csv"
    )

    if not new_metrics.exists():
        raise FileNotFoundError(
            new_metrics
        )

    if not ref_metrics.exists():
        raise FileNotFoundError(
            ref_metrics
        )

    df = pd.read_csv(
        new_metrics
    )

    ref = pd.read_csv(
        ref_metrics
    )

    if "representation" not in df.columns:
        raise RuntimeError(
            "metrics.csv has no representation column."
        )

    if set(df.columns) != set(ref.columns):
        raise RuntimeError(
            "Metrics schema differs from validated "
            "E6_01 reference."
        )

    final = df[
        df["representation"]
        == "ZC_FINAL_ADVV2"
    ]

    if len(final) != 1:
        raise RuntimeError(
            "Expected exactly one "
            "ZC_FINAL_ADVV2 metrics row; "
            f"found {len(final)}."
        )

    # Numeric results must be finite.
    numeric = final.select_dtypes(
        include=[
            np.number
        ]
    )

    if numeric.size:

        if not np.isfinite(
            numeric.to_numpy()
        ).all():

            raise RuntimeError(
                "Non-finite final metrics."
            )

    return {
        "metrics_file":
            str(new_metrics),

        "rows":
            int(len(df)),

        "final_representation_rows":
            1,

        "schema_identical_to_E6_01":
            True,

        "finite_final_metrics":
            True,
    }


# ============================================================
# Verify cache phase before ANY external probe is launched
# ============================================================

cache_status_path = (
    SUMMARY
    / "E6_05_REPCACHE_PHASE_STATUS_V003.json"
)

if not cache_status_path.exists():

    raise FileNotFoundError(
        cache_status_path
    )

cache_status = json.loads(
    cache_status_path.read_text()
)

assert (
    cache_status[
        "status"
    ] == "DONE"
)

assert (
    cache_status[
        "completed_caches"
    ] == 30
)

assert (
    cache_status[
        "failed_caches"
    ] == 0
)

assert (
    cache_status[
        "test_split_used"
    ] is False
)


# ============================================================
# Build all job specifications
# ============================================================

def build_job(
    backbone,
    seed,
    ablation,
    attacker,
):

    reference_run = (
        RUNS
        / (
            f"RUN_E6_01_{backbone}_"
            f"S{seed}_{attacker}_V001"
        )
    )

    reference_command = (
        reference_run
        / "command.txt"
    )

    if not reference_command.exists():
        raise FileNotFoundError(
            reference_command
        )

    if not (
        reference_run
        / "metrics.csv"
    ).exists():

        raise FileNotFoundError(
            reference_run
            / "metrics.csv"
        )

    env_vars, cmd = (
        parse_shell_command(
            reference_command
            .read_text()
        )
    )

    cache_option, reference_cache = (
        find_option(
            cmd,
            CACHE_OPTIONS,
            "cache option",
        )
    )

    output_option, reference_output = (
        find_option(
            cmd,
            OUTPUT_OPTIONS,
            "output/run option",
        )
    )

    new_cache = (
        CACHE_ROOT
        / backbone
        / f"S{seed}"
        / ablation
    )

    if not (
        new_cache
        / "cache_manifest.json"
    ).exists():

        raise FileNotFoundError(
            new_cache
            / "cache_manifest.json"
        )

    new_run = (
        RUNS
        / (
            f"RUN_E6_05_{backbone}_"
            f"S{seed}_{ablation}_"
            f"{attacker}_V001"
        )
    )

    cmd = replace_option(
        cmd,
        cache_option,
        new_cache,
    )

    cmd = replace_option(
        cmd,
        output_option,
        new_run,
    )

    # Seed must remain exactly the same as E6_01.
    if "--seed" in cmd:

        i = cmd.index(
            "--seed"
        )

        assert int(
            cmd[i + 1]
        ) == seed

    command_string = (
        " ".join(
            [
                *[
                    shlex.quote(
                        f"{k}={v}"
                    )
                    for k, v
                    in env_vars.items()
                ],
                shlex.join(cmd),
            ]
        )
    )

    if "test" in command_string.lower():

        # We intentionally use a strict check only for
        # explicit test split arguments below, because words
        # containing "test" could theoretically appear in paths.
        for token in cmd:

            if token.lower() in {
                "--test",
                "--test-file",
                "--test_file",
                "--test-split",
                "--test_split",
            }:

                raise RuntimeError(
                    "Test argument detected."
                )

    return {
        "backbone":
            backbone,

        "seed":
            seed,

        "ablation":
            ablation,

        "attacker":
            attacker,

        "reference_run":
            reference_run,

        "reference_command":
            reference_command,

        "reference_cache":
            reference_cache,

        "reference_output":
            reference_output,

        "new_cache":
            new_cache,

        "new_run":
            new_run,

        "env_vars":
            env_vars,

        "cmd":
            cmd,

        "command_string":
            command_string,
    }


jobs = []

for backbone in BACKBONES:

    for ablation in ABLATIONS:

        for attacker in ATTACKERS:

            for seed in SEEDS:

                jobs.append(
                    build_job(
                        backbone,
                        seed,
                        ablation,
                        attacker,
                    )
                )


assert len(jobs) == 150


# ============================================================
# Complete preflight before executing anything
# ============================================================

print("=" * 96)
print("E6_05 EXTERNAL ATTACKER PREFLIGHT")
print("=" * 96)
print("REFERENCE PROTOCOL : E6_01 validated attacker commands")
print("CACHE SOURCE       : E6_05 V003")
print("BACKBONES          : 2")
print("ABLATIONS          : 5")
print("SEEDS              : 3")
print("ATTACKERS          : 5")
print("TOTAL JOBS         : 150")
print("MAX PARALLEL       :", MAX_PARALLEL)
print("SMOKE ONLY         :", SMOKE_ONLY)
print("TEST USED          : FALSE")

sample = jobs[0]

print()
print("SAMPLE JOB")
print("Backbone           :", sample["backbone"])
print("Seed               :", sample["seed"])
print("Ablation           :", sample["ablation"])
print("Attacker           :", sample["attacker"])
print("Reference command  :", sample["reference_command"])
print("New cache          :", sample["new_cache"])
print("New run            :", sample["new_run"])
print("Recovered env      :", sample["env_vars"])
print()

print("ALL 150 JOB SPECIFICATIONS: PREFLIGHT PASS")
print("=" * 96)


# ============================================================
# Execute one job
# ============================================================

def run_one(job):

    backbone = job[
        "backbone"
    ]

    seed = job[
        "seed"
    ]

    ablation = job[
        "ablation"
    ]

    attacker = job[
        "attacker"
    ]

    new_run = job[
        "new_run"
    ]

    reference_run = job[
        "reference_run"
    ]

    new_run.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        new_run
        / "E6_05_ATTACK_STATUS_V001.json"
    )

    # --------------------------------------------------------
    # Resume only fully audited runs
    # --------------------------------------------------------

    if status_path.exists():

        try:

            old = json.loads(
                status_path.read_text()
            )

            if (
                old.get(
                    "status"
                ) == "DONE"
                and old.get(
                    "audit_passed"
                ) is True
            ):

                audit_metrics(
                    new_run,
                    reference_run,
                )

                print(
                    f"[RESUME SKIP] "
                    f"{backbone} S{seed} "
                    f"{ablation} {attacker}",
                    flush=True,
                )

                return True

        except Exception:
            pass

    running = {
        "experiment":
            "E6",

        "subexperiment":
            "E6_05",

        "phase":
            "external_attack",

        "version":
            "V001",

        "backbone":
            backbone,

        "seed":
            seed,

        "ablation":
            ablation,

        "attacker":
            attacker,

        "status":
            "RUNNING",

        "cache":
            str(
                job[
                    "new_cache"
                ]
            ),

        "reference_command":
            str(
                job[
                    "reference_command"
                ]
            ),

        "test_split_used":
            False,
    }

    status_path.write_text(
        json.dumps(
            running,
            indent=2,
        )
        + "\n"
    )

    (
        new_run
        / "command.txt"
    ).write_text(
        job[
            "command_string"
        ]
        + "\n"
    )

    log_path = (
        new_run
        / "run.log"
    )

    env = (
        os.environ.copy()
    )

    env.update(
        job[
            "env_vars"
        ]
    )

    env[
        "TOKENIZERS_PARALLELISM"
    ] = "false"

    print(
        f"[START] {backbone} "
        f"S{seed} {ablation} "
        f"{attacker}",
        flush=True,
    )

    with log_path.open(
        "w"
    ) as log:

        proc = subprocess.run(
            job["cmd"],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )

    if proc.returncode != 0:

        failed = dict(
            running
        )

        failed[
            "status"
        ] = "FAILED"

        failed[
            "returncode"
        ] = proc.returncode

        failed[
            "log"
        ] = str(log_path)

        status_path.write_text(
            json.dumps(
                failed,
                indent=2,
            )
            + "\n"
        )

        raise RuntimeError(
            f"{backbone} S{seed} "
            f"{ablation} {attacker} "
            f"failed, RC={proc.returncode}"
        )

    audit = audit_metrics(
        new_run,
        reference_run,
    )

    done = dict(
        running
    )

    done.update(
        {
            "status":
                "DONE",

            "returncode":
                0,

            "audit_passed":
                True,

            "audit":
                audit,

            "test_split_used":
                False,
        }
    )

    status_path.write_text(
        json.dumps(
            done,
            indent=2,
        )
        + "\n"
    )

    print(
        f"[DONE]  {backbone} "
        f"S{seed} {ablation} "
        f"{attacker}",
        flush=True,
    )

    return True


# ============================================================
# Smoke-test mode
# ============================================================

if SMOKE_ONLY:

    smoke = build_job(
        "BERT",
        42,
        "NOADV",
        "RIDGE",
    )

    run_one(
        smoke
    )

    print()
    print("=" * 96)
    print("E6_05 EXTERNAL ATTACKER SMOKE TEST")
    print("=" * 96)
    print("BERT S42 NOADV RIDGE : PASS")
    print("METRICS AUDIT        : PASS")
    print("TEST USED            : FALSE")
    print("=" * 96)

    sys.exit(0)


# ============================================================
# Full evaluation
#
# We execute three seeds of one
# backbone/ablation/attacker at a time.
# ============================================================

completed = 0
errors = []


for backbone in BACKBONES:

    for ablation in ABLATIONS:

        for attacker in ATTACKERS:

            group = [
                build_job(
                    backbone,
                    seed,
                    ablation,
                    attacker,
                )
                for seed in SEEDS
            ]

            print()
            print(
                "#" * 96
            )
            print(
                f"{backbone} | "
                f"{ablation} | "
                f"{attacker} | "
                f"S42/S43/S44"
            )
            print(
                "#" * 96
            )

            group_errors = []

            with ThreadPoolExecutor(
                max_workers=MAX_PARALLEL
            ) as executor:

                future_map = {
                    executor.submit(
                        run_one,
                        job,
                    ): job
                    for job in group
                }

                for future in as_completed(
                    future_map
                ):

                    job = future_map[
                        future
                    ]

                    try:

                        future.result()
                        completed += 1

                    except Exception as exc:

                        err = {
                            "backbone":
                                job[
                                    "backbone"
                                ],

                            "seed":
                                job[
                                    "seed"
                                ],

                            "ablation":
                                job[
                                    "ablation"
                                ],

                            "attacker":
                                job[
                                    "attacker"
                                ],

                            "error":
                                repr(exc),

                            "traceback":
                                traceback
                                .format_exc(),
                        }

                        errors.append(
                            err
                        )

                        group_errors.append(
                            err
                        )

                        print(
                            "[FAILED]",
                            err[
                                "backbone"
                            ],
                            err[
                                "seed"
                            ],
                            err[
                                "ablation"
                            ],
                            err[
                                "attacker"
                            ],
                            repr(exc),
                            flush=True,
                        )

            # Do not continue through 150 jobs if a common
            # error occurs in a three-seed group.
            if group_errors:

                print()
                print(
                    "ABORTING AFTER FAILED GROUP."
                )
                print(
                    "No later attacker groups launched."
                )

                break

        if errors:
            break

    if errors:
        break


# ============================================================
# Independent final count from status artifacts
# ============================================================

verified_done = 0

for backbone in BACKBONES:

    for ablation in ABLATIONS:

        for attacker in ATTACKERS:

            for seed in SEEDS:

                run = (
                    RUNS
                    / (
                        f"RUN_E6_05_"
                        f"{backbone}_"
                        f"S{seed}_"
                        f"{ablation}_"
                        f"{attacker}_V001"
                    )
                )

                status = (
                    run
                    / "E6_05_ATTACK_STATUS_V001.json"
                )

                if not status.exists():
                    continue

                try:

                    x = json.loads(
                        status.read_text()
                    )

                    if (
                        x.get(
                            "status"
                        ) == "DONE"
                        and x.get(
                            "audit_passed"
                        ) is True
                        and x.get(
                            "test_split_used"
                        ) is False
                    ):

                        audit_metrics(
                            run,
                            (
                                RUNS
                                / (
                                    f"RUN_E6_01_"
                                    f"{backbone}_"
                                    f"S{seed}_"
                                    f"{attacker}_V001"
                                )
                            ),
                        )

                        verified_done += 1

                except Exception:
                    continue


status_obj = {
    "experiment":
        "E6",

    "subexperiment":
        "E6_05",

    "phase":
        "external_attack",

    "version":
        "V001",

    "status":
        (
            "DONE"
            if verified_done == 150
            and not errors
            else "FAILED"
        ),

    "expected_runs":
        150,

    "completed_verified_runs":
        verified_done,

    "failed_runs":
        len(errors),

    "backbones":
        BACKBONES,

    "ablations":
        ABLATIONS,

    "seeds":
        SEEDS,

    "attackers":
        ATTACKERS,

    "attacker_train_samples":
        30000,

    "attacker_val_samples":
        10000,

    "cache_version":
        "E6_05_V003",

    "reference_protocol":
        "E6_01 validated external attacker commands",

    "max_parallel_processes":
        MAX_PARALLEL,

    "model_retrained":
        False,

    "test_split_used":
        False,

    "errors":
        errors,
}

(
    SUMMARY
    / "E6_05_EXTERNAL_ATTACK_PHASE_STATUS_V001.json"
).write_text(
    json.dumps(
        status_obj,
        indent=2,
    )
    + "\n"
)


print()
print("=" * 96)
print("E6_05 EXTERNAL ATTACK FINAL STATUS")
print("=" * 96)
print(
    "DONE             :",
    verified_done,
    "/ 150",
)
print(
    "FAILED           :",
    len(errors),
)
print(
    "MAX PARALLEL     :",
    MAX_PARALLEL,
)
print(
    "CACHE VERSION    : E6_05 V003"
)
print(
    "MODEL RETRAINED  : FALSE"
)
print(
    "TEST USED        : FALSE"
)
print("=" * 96)


if errors:
    sys.exit(1)

if verified_done != 150:
    sys.exit(1)
