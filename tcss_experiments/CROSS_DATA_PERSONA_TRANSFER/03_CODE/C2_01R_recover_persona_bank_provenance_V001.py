#!/usr/bin/env python3

from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import traceback

import numpy as np


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

BANK = (
    CDPT
    / "05_CACHE"
    / "C2_SOURCE_PERSONA_BANK_V001"
)

AUDIT = CDPT / "02_DATA_AUDIT"
SUMMARY = CDPT / "07_SUMMARY"
PROTOCOL = CDPT / "00_PROTOCOL"
LOGS = CDPT / "logs"
PREFLIGHT = CDPT / "01_PREFLIGHT"


# ============================================================
# Existing C2.01 artifacts
# ============================================================

C2_SCRIPT = (
    CDPT
    / "03_CODE"
    / "C2_01_extract_source_persona_bank_V001.py"
)

C2_AUDIT_JSON = (
    AUDIT
    / "C2_01_SOURCE_PERSONA_BANK_AUDIT_V001.json"
)

C2_AUDIT_TXT = (
    AUDIT
    / "C2_01_SOURCE_PERSONA_BANK_AUDIT_V001.txt"
)

C2_LOCK_JSON = (
    PROTOCOL
    / "C2_01_SOURCE_PERSONA_BANK_LOCK_V001.json"
)

C2_LOCK_TXT = (
    PROTOCOL
    / "C2_01_SOURCE_PERSONA_BANK_LOCK_V001.txt"
)

C2_DECISION = (
    SUMMARY
    / "C2_01_SOURCE_PERSONA_BANK_DECISION_V001.txt"
)

CURRENT_C2_LOG = (
    LOGS
    / "C2_01_extract_source_persona_bank_V001.log"
)

CURRENT_C2_MANIFEST = (
    PREFLIGHT
    / "C2_01_OUTPUT_MANIFEST_V001.txt"
)


# ============================================================
# Successful first-run hashes captured before the duplicate
# invocation. These are the immutable authorities we verify.
# ============================================================

EXPECTED = {
    C2_SCRIPT:
        "ae25b9a399021bdf363ae9e593285267a7cae5ee8764600b2992bd0f3e6df2ab",

    BANK / "BANK_MANIFEST_V001.json":
        "77aacfca000b42e5ca9f3ef9105df2d21ab589793fbeae724eb9567e706854fa",

    BANK / "profile_index.tsv":
        "efb2f73b4e3cc7372d7a23a75c4b29e9c02bfdcbb5a67e7f1f84c382021fe7f5",

    BANK / "sentence_index.tsv":
        "2bb36115d55afbe3b4f24691c832d00f68f5dca3234044735d937fc307f93f41",

    BANK / "seed42/sentence_zp_raw.npy":
        "b6301ba346717403774964228d419a4b93637d9f44592e63de4ba1e199a31eec",

    BANK / "seed42/profile_zp_mean_raw.npy":
        "36f6dce093025b1f9f7a9df31075ff511372b6daf2036987d6799120f73abb27",

    BANK / "seed42/profile_zp_l2.npy":
        "1c6b90b2c5619968731f6e7e4ed4299b5b9efd7eddcb241ff62134a3f9f785d0",

    BANK / "seed42/metadata.json":
        "f85a80f319e02b1d6f3a3f52e6d6b5f04474823fc3b1d21f021f3b709d6514ed",

    BANK / "seed43/sentence_zp_raw.npy":
        "be89e691334fe81c043afd4f02925a7c210275b59a2a1f5f8cab02fa7d24df52",

    BANK / "seed43/profile_zp_mean_raw.npy":
        "33250f763457d74956fb0aff6ce4c75093140e8488c41617e10b678a5091b5dc",

    BANK / "seed43/profile_zp_l2.npy":
        "75b0560df20cc7538c9c3528fb1b7dd318a0bee0424283faf33685f76fe45c00",

    BANK / "seed43/metadata.json":
        "e17db4e8cac23f93468f2bb70b89cb6ea83e415b91f180a59b67bac1dbc2ea29",

    BANK / "seed44/sentence_zp_raw.npy":
        "dc50f32595d64e2167f4360d72770b659875f134dc43427b72527b11b140738d",

    BANK / "seed44/profile_zp_mean_raw.npy":
        "2c7ef80c4cc081c159490d25bd5f8eba451faafad4ba957c44d456d375c0dd1d",

    BANK / "seed44/profile_zp_l2.npy":
        "13bcd968a8dd11d28f77c4a199e1aebf24841b8de0940f18adbd6560543f6e23",

    BANK / "seed44/metadata.json":
        "a31513d421449dfae96da431d413d701040da3c012067f0ff9ab5b2cd394d6a0",

    C2_AUDIT_JSON:
        "25ceddbeb738a0f6e14f8ad01e8b400b34a92c27865b36261937838debe868db",

    C2_AUDIT_TXT:
        "9f6ca6198026d65cb0ec4673277063b52cced1ae0d3a39eb5acd73989977d839",

    C2_LOCK_JSON:
        "28a0ab70dfdf66a46fe3ec7b3e46b350135b86a3c6679e11829181f06aedd32a",

    C2_LOCK_TXT:
        "6ac03a2f04359a142e60c04a70de733de317c70d59a119513ee99bfe27d9e7db",

    C2_DECISION:
        "1b0a0ad082749b648d33cf59241e5445947d6fd9ceeba05fc6ee5d8cbcf17aa5",
}


# ============================================================
# Recovery outputs
# ============================================================

RECOVERY_JSON = (
    AUDIT
    / "C2_01R_PERSONA_BANK_PROVENANCE_RECOVERY_V001.json"
)

RECOVERY_TXT = (
    AUDIT
    / "C2_01R_PERSONA_BANK_PROVENANCE_RECOVERY_V001.txt"
)

RECOVERY_DECISION = (
    SUMMARY
    / "C2_01R_PERSONA_BANK_PROVENANCE_RECOVERY_DECISION_V001.txt"
)


# ============================================================
# Helpers
# ============================================================

def sha256(path: Path) -> str:

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def atomic_write_text(
    path: Path,
    text: str,
):

    temp = Path(
        str(path) + ".tmp"
    )

    if temp.exists():

        raise RuntimeError(
            f"Temporary output already exists: {temp}"
        )

    with temp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        f.write(text)
        f.flush()
        os.fsync(f.fileno())

    temp.replace(path)


def atomic_write_json(
    path: Path,
    obj,
):

    atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Never overwrite recovery evidence
    # --------------------------------------------------------

    for path in [
        RECOVERY_JSON,
        RECOVERY_TXT,
        RECOVERY_DECISION,
    ]:

        if path.exists():

            raise RuntimeError(
                "Refusing to overwrite existing "
                f"recovery artifact: {path}"
            )


    if not BANK.exists():

        raise RuntimeError(
            f"Persona bank is missing: {BANK}"
        )


    staging = Path(
        str(BANK) + ".staging"
    )

    if staging.exists():

        raise RuntimeError(
            "Unexpected leftover staging directory: "
            f"{staging}"
        )


    # --------------------------------------------------------
    # Verify every immutable successful-run artifact
    # --------------------------------------------------------

    verified = {}

    for path, expected_sha in EXPECTED.items():

        if not path.exists():

            raise RuntimeError(
                f"Missing successful-run artifact: {path}"
            )

        actual_sha = sha256(path)

        if actual_sha != expected_sha:

            raise RuntimeError(
                "Successful-run artifact SHA changed\n"
                f"path={path}\n"
                f"expected={expected_sha}\n"
                f"actual={actual_sha}"
            )

        verified[
            str(path)
        ] = {
            "sha256":
                actual_sha,

            "matches_successful_run":
                True,
        }


    # --------------------------------------------------------
    # Verify C2.01 decision
    # --------------------------------------------------------

    decision_text = C2_DECISION.read_text(
        encoding="utf-8",
        errors="strict",
    )

    required_decision_markers = [
        "FINAL=PASS",
        "NEXT=C2_02_PERSONA_BANK_INTEGRITY_AND_SEED_AUDIT",
        "Canonical source persona banks for seeds 42/43/44 were generated successfully.",
    ]

    for marker in required_decision_markers:

        if marker not in decision_text:

            raise RuntimeError(
                "Successful C2.01 decision marker "
                f"is missing: {marker}"
            )


    # --------------------------------------------------------
    # Verify machine-readable bank manifest
    # --------------------------------------------------------

    bank_manifest_path = (
        BANK
        / "BANK_MANIFEST_V001.json"
    )

    manifest = json.loads(
        bank_manifest_path.read_text(
            encoding="utf-8",
        )
    )

    if manifest.get("status") != "PASS":

        raise RuntimeError(
            "Bank manifest is not PASS"
        )


    if (
        manifest.get("model_name")
        !=
        "distilbert-base-uncased"
    ):

        raise RuntimeError(
            "Unexpected persona-bank model name"
        )


    if int(
        manifest.get("max_length")
    ) != 128:

        raise RuntimeError(
            "Unexpected persona-bank max_length"
        )


    counts = manifest.get(
        "counts",
        {},
    )

    expected_counts = {
        "profiles": 4743,
        "sentences": 20237,
        "SOURCE_TRAIN_profiles": 3901,
        "SOURCE_DEV_profiles": 433,
        "SOURCE_TEST_profiles": 409,
    }

    for key, expected_value in (
        expected_counts.items()
    ):

        if (
            int(
                counts.get(
                    key,
                    -1,
                )
            )
            !=
            expected_value
        ):

            raise RuntimeError(
                f"Bank manifest count mismatch "
                f"for {key}"
            )


    if set(
        manifest.get(
            "seeds",
            {},
        )
    ) != {
        "42",
        "43",
        "44",
    }:

        raise RuntimeError(
            "Bank manifest seed set changed"
        )


    # --------------------------------------------------------
    # Verify all three bank arrays directly
    # --------------------------------------------------------

    seed_checks = {}

    for seed in [
        42,
        43,
        44,
    ]:

        seed_dir = (
            BANK
            / f"seed{seed}"
        )

        sentence = np.load(
            seed_dir
            / "sentence_zp_raw.npy",
            allow_pickle=False,
            mmap_mode="r",
        )

        mean = np.load(
            seed_dir
            / "profile_zp_mean_raw.npy",
            allow_pickle=False,
            mmap_mode="r",
        )

        normalized = np.load(
            seed_dir
            / "profile_zp_l2.npy",
            allow_pickle=False,
            mmap_mode="r",
        )


        if sentence.shape != (
            20237,
            128,
        ):

            raise RuntimeError(
                f"Seed {seed}: sentence shape changed"
            )


        if mean.shape != (
            4743,
            128,
        ):

            raise RuntimeError(
                f"Seed {seed}: mean shape changed"
            )


        if normalized.shape != (
            4743,
            128,
        ):

            raise RuntimeError(
                f"Seed {seed}: normalized shape changed"
            )


        if (
            sentence.dtype
            !=
            np.float32
            or
            mean.dtype
            !=
            np.float32
            or
            normalized.dtype
            !=
            np.float32
        ):

            raise RuntimeError(
                f"Seed {seed}: unexpected dtype"
            )


        if not np.isfinite(
            sentence
        ).all():

            raise RuntimeError(
                f"Seed {seed}: non-finite sentence z_p"
            )


        if not np.isfinite(
            mean
        ).all():

            raise RuntimeError(
                f"Seed {seed}: non-finite mean z_p"
            )


        if not np.isfinite(
            normalized
        ).all():

            raise RuntimeError(
                f"Seed {seed}: non-finite normalized z_p"
            )


        norms = np.linalg.norm(
            np.asarray(
                normalized,
                dtype=np.float64,
            ),
            axis=1,
        )


        max_norm_error = float(
            np.max(
                np.abs(
                    norms - 1.0
                )
            )
        )


        if max_norm_error > 1e-5:

            raise RuntimeError(
                f"Seed {seed}: profile normalization "
                f"error too large: {max_norm_error}"
            )


        metadata_path = (
            seed_dir
            / "metadata.json"
        )

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8",
            )
        )


        if metadata.get(
            "status"
        ) != "PASS":

            raise RuntimeError(
                f"Seed {seed}: metadata is not PASS"
            )


        token_audit = metadata[
            "token_length_audit"
        ]


        if int(
            token_audit[
                "sentences"
            ]
        ) != 20237:

            raise RuntimeError(
                f"Seed {seed}: token audit count changed"
            )


        if int(
            token_audit[
                "sentences_exceeding_max_length"
            ]
        ) != 0:

            raise RuntimeError(
                f"Seed {seed}: unexpected truncation"
            )


        runtime_check = metadata[
            "runtime_check"
        ]


        if (
            runtime_check[
                "forward_zp_equals_teacher_path_exact"
            ]
            is not True
        ):

            raise RuntimeError(
                f"Seed {seed}: z_p path check failed"
            )


        if (
            runtime_check[
                "repeated_first_batch_zp_exact"
            ]
            is not True
        ):

            raise RuntimeError(
                f"Seed {seed}: deterministic repeat failed"
            )


        seed_checks[
            str(seed)
        ] = {
            "sentence_shape":
                list(
                    sentence.shape
                ),

            "profile_mean_shape":
                list(
                    mean.shape
                ),

            "profile_l2_shape":
                list(
                    normalized.shape
                ),

            "dtype":
                "float32",

            "finite":
                True,

            "truncated_sentences":
                0,

            "max_unit_norm_error":
                max_norm_error,

            "forward_zp_equals_teacher_path_exact":
                True,

            "repeated_first_batch_zp_exact":
                True,
        }


    # --------------------------------------------------------
    # Document duplicate invocation
    # --------------------------------------------------------

    if not CURRENT_C2_LOG.exists():

        raise RuntimeError(
            "Current C2.01 log is missing"
        )


    current_log_text = (
        CURRENT_C2_LOG
        .read_text(
            encoding="utf-8",
            errors="replace",
        )
    )


    duplicate_failure_markers = [
        "C2.01 SOURCE PERSONA BANK EXTRACTION FAILED",
        "Final C2 persona bank already exists:",
    ]


    for marker in duplicate_failure_markers:

        if marker not in current_log_text:

            raise RuntimeError(
                "Current log does not contain "
                "the expected duplicate-invocation "
                f"failure marker: {marker}"
            )


    current_manifest_return_code = None

    current_manifest_sha = None


    if CURRENT_C2_MANIFEST.exists():

        manifest_text = (
            CURRENT_C2_MANIFEST
            .read_text(
                encoding="utf-8",
                errors="replace",
            )
        )

        current_manifest_sha = (
            sha256(
                CURRENT_C2_MANIFEST
            )
        )

        for line in manifest_text.splitlines():

            if line.startswith(
                "RUN_RETURN_CODE="
            ):

                current_manifest_return_code = (
                    line.split(
                        "=",
                        1,
                    )[1]
                    .strip()
                )

                break


    if current_manifest_return_code != "2":

        raise RuntimeError(
            "Current overwritten C2.01 manifest "
            "does not document the expected "
            "duplicate-run return code 2."
        )


    # --------------------------------------------------------
    # Recovery conclusion
    # --------------------------------------------------------

    result = {
        "status":
            "PASS",

        "version":
            "C2.01R_V001",

        "generated_at":
            datetime.datetime.now(
                datetime.timezone.utc
            )
            .astimezone()
            .isoformat(),

        "conclusion":
            (
                "The original C2.01 extraction completed "
                "successfully and its final persona-bank "
                "artifacts remain byte-identical to the "
                "successful-run hashes. A subsequent duplicate "
                "invocation failed closed before modifying the "
                "bank because the final bank directory already "
                "existed."
            ),

        "successful_run_artifacts_verified":
            len(
                verified
            ),

        "successful_run_artifacts":
            verified,

        "bank_manifest": {
            "path":
                str(
                    bank_manifest_path
                ),

            "sha256":
                sha256(
                    bank_manifest_path
                ),

            "status":
                manifest[
                    "status"
                ],

            "model_name":
                manifest[
                    "model_name"
                ],

            "max_length":
                manifest[
                    "max_length"
                ],
        },

        "seed_checks":
            seed_checks,

        "duplicate_invocation": {
            "occurred":
                True,

            "behavior":
                "FAIL_CLOSED",

            "reason":
                "Final C2 persona bank already existed.",

            "bank_regenerated":
                False,

            "final_bank_overwritten":
                False,

            "current_overwritten_log_path":
                str(
                    CURRENT_C2_LOG
                ),

            "current_overwritten_log_sha256":
                sha256(
                    CURRENT_C2_LOG
                ),

            "current_manifest_path":
                str(
                    CURRENT_C2_MANIFEST
                ),

            "current_manifest_sha256":
                current_manifest_sha,

            "current_manifest_return_code":
                2,

            "historical_successful_log_note":
                (
                    "The shell-side log/manifest from the "
                    "successful invocation was later overwritten "
                    "by the duplicate invocation. Final bank, "
                    "audit, lock, and decision artifacts were "
                    "not overwritten."
                ),
        },

        "provenance_status":
            "RECOVERED_AND_VERIFIED",

        "scientific_status":
            "C2.01_VALID_PASS",

        "safety": {
            "model_loaded":
                False,

            "embedding_regenerated":
                False,

            "training_performed":
                False,

            "existing_C2_01_artifact_modified":
                False,

            "DailyDialog_used":
                False,
        },
    }


    atomic_write_json(
        RECOVERY_JSON,
        result,
    )


    lines = []

    lines.append(
        "C2.01R PERSONA BANK PROVENANCE RECOVERY AUDIT"
    )

    lines.append("=" * 100)

    lines.append(
        "STATUS=PASS"
    )

    lines.append(
        "C2_01_SCIENTIFIC_STATUS=VALID_PASS"
    )

    lines.append(
        "PROVENANCE_STATUS=RECOVERED_AND_VERIFIED"
    )

    lines.append("")

    lines.append(
        "Original C2.01 final bank artifacts match "
        "the successful-run SHA-256 values exactly."
    )

    lines.append(
        "The later duplicate invocation failed closed "
        "because the final bank already existed."
    )

    lines.append(
        "No final bank array, bank manifest, audit, lock, "
        "or decision artifact was changed by the duplicate run."
    )

    lines.append(
        "Only the shell-side C2.01 log/output manifest "
        "was replaced by the duplicate invocation."
    )

    lines.append("")

    lines.append(
        "profiles=4743"
    )

    lines.append(
        "sentences=20237"
    )

    lines.append(
        "model_name=distilbert-base-uncased"
    )

    lines.append(
        "max_length=128"
    )

    lines.append("")


    for seed in [
        "42",
        "43",
        "44",
    ]:

        x = seed_checks[
            seed
        ]

        lines.append(
            f"seed={seed} "
            f"sentence_shape={x['sentence_shape']} "
            f"profile_shape={x['profile_l2_shape']} "
            f"truncated_sentences={x['truncated_sentences']} "
            f"max_unit_error={x['max_unit_norm_error']}"
        )


    lines.append("")

    lines.append(
        "embedding_regenerated=False"
    )

    lines.append(
        "training_performed=False"
    )

    lines.append(
        "existing_C2_01_artifact_modified=False"
    )


    atomic_write_text(
        RECOVERY_TXT,
        "\n".join(
            lines
        )
        + "\n",
    )


    decision_lines = []

    decision_lines.append(
        "C2.01R PERSONA BANK PROVENANCE RECOVERY DECISION V001"
    )

    decision_lines.append("=" * 100)

    decision_lines.append(
        "FINAL=PASS"
    )

    decision_lines.append(
        "C2.01 remains scientifically valid."
    )

    decision_lines.append(
        "All successful C2.01 persona-bank artifacts "
        "remain byte-identical to their original "
        "successful-run hashes."
    )

    decision_lines.append(
        "The second C2.01 invocation was an intentional "
        "fail-closed duplicate-run rejection and did not "
        "modify the persona bank."
    )

    decision_lines.append(
        "The overwritten shell log/manifest is now "
        "explicitly documented by this recovery audit."
    )

    decision_lines.append(
        "No persona embeddings were regenerated."
    )

    decision_lines.append("")

    decision_lines.append(
        "NEXT=C2_02_PERSONA_BANK_INTEGRITY_AND_SEED_AUDIT"
    )


    atomic_write_text(
        RECOVERY_DECISION,
        "\n".join(
            decision_lines
        )
        + "\n",
    )


    print(
        "\n".join(
            decision_lines
        )
    )

    print("")

    print(
        "RECOVERY VERIFICATION"
    )

    print("-" * 100)

    print(
        f"successful_run_artifacts_verified="
        f"{len(verified)}"
    )

    print(
        "duplicate_invocation_fail_closed=True"
    )

    print(
        "final_bank_overwritten=False"
    )

    print(
        "C2_01_SCIENTIFIC_STATUS=VALID_PASS"
    )


    for seed in [
        "42",
        "43",
        "44",
    ]:

        x = seed_checks[
            seed
        ]

        print(
            f"seed={seed} "
            f"sentence_shape={x['sentence_shape']} "
            f"profile_shape={x['profile_l2_shape']} "
            f"truncated_sentences={x['truncated_sentences']} "
            f"max_unit_error={x['max_unit_norm_error']}"
        )


try:

    main()


except Exception as exc:

    print(
        "C2.01R PROVENANCE RECOVERY FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
