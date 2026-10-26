#!/usr/bin/env python3

from pathlib import Path
import json
import hashlib
import re

import pandas as pd


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

TAI = ROOT / "tai_experiments"
MASTER = TAI / "00_MASTER"

TABLES = MASTER / "tables"
SUMMARY = MASTER / "summary"
MANIFESTS = MASTER / "manifests"

for p in [
    TABLES,
    SUMMARY,
    MANIFESTS,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


# =====================================================================
# Corrected canonical experiment map
# =====================================================================

EXPERIMENTS = {
    "E1": TAI / "E1_external_leakage",
    "E2": TAI / "E2_baselines",
    "E3": TAI / "E3_component_ablations",
    "E4": TAI / "E4_hparam_sensitivity",
    "E5": TAI / "E5_seed_robustness",
    "E6": TAI / "E6_generalization_robustness",
    "E7": TAI / "E7_geometry_orthogonality",
    "E8": TAI / "E8_efficiency_reproducibility",
}


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            block = f.read(
                16 * 1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def safe_json(path):

    try:
        return json.loads(
            Path(path).read_text()
        )
    except Exception:
        return None


def version(path):

    m = re.search(
        r"_V(\d+)",
        path.name
    )

    return (
        int(m.group(1))
        if m
        else -1
    )


def canonical_final_status(
    experiment,
    root,
):

    # First preference:
    # E1_FINAL_STATUS_V001.json,
    # E6_FINAL_STATUS_V002.json, etc.
    preferred = list(
        root.rglob(
            f"{experiment}_FINAL_STATUS_V*.json"
        )
    )

    if preferred:

        return sorted(
            preferred,
            key=lambda p: (
                version(p),
                str(p)
            )
        )[-1]


    fallback = list(
        root.rglob(
            "*FINAL_STATUS*.json"
        )
    )

    if fallback:

        return sorted(
            fallback,
            key=lambda p: (
                version(p),
                str(p)
            )
        )[-1]

    return None


# =====================================================================
# Experiment inventory
# =====================================================================

rows = []
manifest = {}


for exp, root in EXPERIMENTS.items():

    status_path = (
        canonical_final_status(
            exp,
            root,
        )
        if root.exists()
        else None
    )

    obj = (
        safe_json(
            status_path
        )
        if status_path
        else None
    )

    status = (
        obj.get(
            "status"
        )
        if obj
        else None
    )


    protocol_locks = (
        list(
            root.rglob(
                "*PROTOCOL_LOCK*.json"
            )
        )
        if root.exists()
        else []
    )

    tables = (
        list(
            root.rglob(
                "*.csv"
            )
        )
        if root.exists()
        else []
    )

    figures = []

    if root.exists():

        for pattern in [
            "*.png",
            "*.svg",
            "*.jpg",
            "*.jpeg",
        ]:

            figures.extend(
                root.rglob(
                    pattern
                )
            )


    scripts = []

    if root.exists():

        scripts.extend(
            root.rglob(
                "*.py"
            )
        )

        scripts.extend(
            root.rglob(
                "*.sh"
            )
        )


    row = {
        "experiment":
            exp,

        "canonical_directory":
            str(root),

        "directory_exists":
            root.exists(),

        "canonical_status_path":
            (
                str(status_path)
                if status_path
                else None
            ),

        "canonical_status":
            status,

        "protocol_locks":
            len(
                protocol_locks
            ),

        "csv_tables":
            len(
                tables
            ),

        "figures":
            len(
                figures
            ),

        "scripts":
            len(
                scripts
            ),
    }

    rows.append(
        row
    )


    manifest[
        exp
    ] = {
        **row,

        "canonical_status_sha256":
            (
                sha256_file(
                    status_path
                )
                if status_path
                else None
            )
    }


df = pd.DataFrame(
    rows
)

df.to_csv(
    TABLES
    / "MASTER_E1_E8_EXPERIMENT_INVENTORY_V003.csv",
    index=False,
)


# =====================================================================
# Strict explicit test-use provenance audit
#
# We do NOT grep source code or general logs.
#
# We inspect:
#   1. JSON status/protocol/manifest files for test*=true
#   2. command.txt files for explicit test split arguments/files
# =====================================================================

test_findings = []


def inspect_json(
    obj,
    path,
    json_path="",
):

    if isinstance(
        obj,
        dict
    ):

        for k, v in obj.items():

            here = (
                f"{json_path}.{k}"
                if json_path
                else k
            )

            kl = str(k).lower()


            if "test" in kl:

                if v is True:

                    test_findings.append(
                        {
                            "type":
                                "JSON_TRUE",

                            "file":
                                str(path),

                            "location":
                                here,

                            "value":
                                repr(v),
                        }
                    )


                elif isinstance(
                    v,
                    str
                ):

                    vl = v.lower()

                    if (
                        vl.endswith(
                            "/test.json"
                        )
                        or
                        vl.endswith(
                            "test.json"
                        )
                    ):

                        test_findings.append(
                            {
                                "type":
                                    "JSON_TEST_FILE",

                                "file":
                                    str(path),

                                "location":
                                    here,

                                "value":
                                    v,
                            }
                        )


            inspect_json(
                v,
                path,
                here,
            )


    elif isinstance(
        obj,
        list
    ):

        for i, v in enumerate(
            obj
        ):

            inspect_json(
                v,
                path,
                f"{json_path}[{i}]",
            )


for exp, root in EXPERIMENTS.items():

    if not root.exists():
        continue


    json_files = []

    for pattern in [
        "*STATUS*.json",
        "*PROTOCOL*.json",
        "*MANIFEST*.json",
    ]:

        json_files.extend(
            root.rglob(
                pattern
            )
        )


    for p in set(
        json_files
    ):

        obj = safe_json(
            p
        )

        if obj is not None:

            inspect_json(
                obj,
                p,
            )


    for command in root.rglob(
        "command.txt"
    ):

        try:

            text = (
                command.read_text(
                    errors="ignore"
                )
                .strip()
            )

        except Exception:
            continue


        explicit_patterns = [
            r"(?:--split|--data-split|--dataset-split)"
            r"(?:=|\s+)test(?:\s|$)",

            r"(?:--test-file|--test_file)"
            r"(?:=|\s+)\S+",

            r"(?:^|\s)\S*/test\.json(?:\s|$)",
        ]


        for pattern in explicit_patterns:

            if re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):

                test_findings.append(
                    {
                        "type":
                            "COMMAND_EXPLICIT_TEST",

                        "file":
                            str(command),

                        "location":
                            "command",

                        "value":
                            text[:1000],
                    }
                )

                break


test_df = pd.DataFrame(
    test_findings,
    columns=[
        "type",
        "file",
        "location",
        "value",
    ],
)

test_df.to_csv(
    TABLES
    / "MASTER_EXPLICIT_TEST_USE_AUDIT_V003.csv",
    index=False,
)


# =====================================================================
# E8_05 corrected units
# =====================================================================

E8 = EXPERIMENTS[
    "E8"
]

e8_05_path = (
    E8 / "summary"
    / "E8_05_FINAL_STATUS_V002.json"
)

if not e8_05_path.exists():
    raise FileNotFoundError(
        e8_05_path
    )

e8_05 = json.loads(
    e8_05_path.read_text()
)


p_mean_raw = float(
    e8_05[
        "P_worst_mean"
    ]
)

p_sd_raw = float(
    e8_05[
        "P_worst_sd"
    ]
)

c_mean_raw = float(
    e8_05[
        "C_best_mean"
    ]
)

c_sd_raw = float(
    e8_05[
        "C_best_sd"
    ]
)


# Stored as fractions.
P_MEAN_PERCENT = (
    p_mean_raw * 100
)

P_SD_PP = (
    p_sd_raw * 100
)

C_MEAN_PERCENT = (
    c_mean_raw * 100
)

C_SD_PP = (
    c_sd_raw * 100
)


e8_05_display = {
    "P_worst_mean_percent":
        P_MEAN_PERCENT,

    "P_worst_sd_percentage_points":
        P_SD_PP,

    "C_best_mean_percent":
        C_MEAN_PERCENT,

    "C_best_sd_percentage_points":
        C_SD_PP,

    "source":
        str(e8_05_path),

    "protocol":
        (
            "fixed probe indices + fixed attacker RNG; "
            "model seeds 42/43/44"
        ),
}


# =====================================================================
# Readiness
# =====================================================================

directories_pass = bool(
    df[
        "directory_exists"
    ].all()
)


statuses_present = bool(
    df[
        "canonical_status_path"
    ].notna().all()
)


allowed_done = {
    "DONE",
    "COMPLETE",
    "COMPLETED",
    "PASS",
    "SUCCESS",
}


statuses_done = bool(
    df[
        "canonical_status"
    ].fillna(
        ""
    ).astype(
        str
    ).str.upper().isin(
        allowed_done
    ).all()
)


explicit_test_findings = len(
    test_findings
)


test_provenance_pass = (
    explicit_test_findings
    == 0
)


ready = bool(
    directories_pass
    and
    statuses_present
    and
    statuses_done
    and
    test_provenance_pass
)


audit = {
    "audit":
        "MASTER_E1_E8_CONSISTENCY",

    "version":
        "V003",

    "canonical_directory_corrections": {
        "E3":
            "E3_component_ablations",

        "E4":
            "E4_hparam_sensitivity",
    },

    "all_canonical_directories_exist":
        directories_pass,

    "all_canonical_statuses_present":
        statuses_present,

    "all_canonical_statuses_done":
        statuses_done,

    "explicit_test_use_findings":
        explicit_test_findings,

    "explicit_test_provenance_pass":
        test_provenance_pass,

    "E8_05_fixed_probe_result":
        e8_05_display,

    "ready_for_final_protocol_freeze":
        ready,

    "model_retrained_by_master_audit":
        False,

    "test_opened_by_master_audit":
        False,
}


audit_path = (
    SUMMARY
    / "MASTER_CONSISTENCY_AUDIT_V003.json"
)

audit_path.write_text(
    json.dumps(
        audit,
        indent=2
    ) + "\n"
)


manifest_path = (
    MANIFESTS
    / "MASTER_CANONICAL_MANIFEST_V003.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2
    ) + "\n"
)


print()
print("=" * 118)
print("MASTER CONSISTENCY AUDIT V003 — E1 TO E8")
print("=" * 118)

print(
    df[
        [
            "experiment",
            "directory_exists",
            "canonical_status",
            "protocol_locks",
            "csv_tables",
            "figures",
            "scripts",
        ]
    ].to_string(
        index=False
    )
)


print()
print("=" * 118)
print("E8_05 CORRECTED DISPLAY UNITS")
print("=" * 118)

print(
    f"P_worst = "
    f"{P_MEAN_PERCENT:.4f}% "
    f"+/- {P_SD_PP:.4f} pp"
)

print(
    f"C_best  = "
    f"{C_MEAN_PERCENT:.4f}% "
    f"+/- {C_SD_PP:.4f} pp"
)


print()
print("=" * 118)
print("STRICT TEST PROVENANCE AUDIT")
print("=" * 118)

print(
    "EXPLICIT TEST-USE FINDINGS :",
    explicit_test_findings
)

print(
    "TEST PROVENANCE PASS       :",
    test_provenance_pass
)


if explicit_test_findings:

    print()
    print(
        test_df.to_string(
            index=False
        )
    )


print()
print("=" * 118)
print("MASTER READINESS V003")
print("=" * 118)

print(
    "ALL CANONICAL DIRECTORIES EXIST :",
    directories_pass
)

print(
    "ALL CANONICAL STATUSES PRESENT  :",
    statuses_present
)

print(
    "ALL CANONICAL STATUSES DONE     :",
    statuses_done
)

print(
    "EXPLICIT TEST PROVENANCE PASS   :",
    test_provenance_pass
)

print(
    "MODEL RETRAINED                 : FALSE"
)

print(
    "TEST OPENED BY THIS AUDIT       : FALSE"
)

print(
    "READY FOR FINAL PROTOCOL FREEZE :",
    ready
)

print("=" * 118)

print()
print("SAVED:")
print(audit_path)
print(manifest_path)
