#!/usr/bin/env python3

from pathlib import Path
import csv
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import traceback
import zipfile


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

CDPT = (
    ROOT
    / "tai_experiments"
    / "CROSS_DATA_PERSONA_TRANSFER"
)

PROTOCOL = CDPT / "00_PROTOCOL"
AUDIT = CDPT / "02_DATA_AUDIT"
CACHE = CDPT / "05_CACHE"
SUMMARY = CDPT / "07_SUMMARY"
LOGS = CDPT / "logs"


# ============================================================
# UPSTREAM LOCK AUTHORITIES
# ============================================================

SOURCE_SPLIT_LOCK = (
    PROTOCOL
    / "C1_04B_SOURCE_PERSONA_SPLIT_LOCK_V001.txt"
)

EXPECTED_SOURCE_SPLIT_LOCK_SHA = (
    "1424ede4b1d07b5283f0bb4b0de8c1d540e6c900afa872b5854b1c4581406ecd"
)

SOURCE_SPLIT_DECISION = (
    SUMMARY
    / "C1_04B_SOURCE_PERSONA_SPLIT_DECISION_V001.txt"
)

EXPECTED_SOURCE_SPLIT_DECISION_SHA = (
    "adff8fe49bbd9c5cedb6a07fd1dbaf060d0b32f4d5f82c5cc8b62ed2903b0670"
)

CHECKPOINT_LOCK = (
    PROTOCOL
    / "C1_04A_CANONICAL_FULL_CHECKPOINT_LOCK_V002.txt"
)

EXPECTED_CHECKPOINT_LOCK_SHA = (
    "abf59c0966990eb7aa8a458c4a59b461f86e80e59bbe16e319ee5f9da4bc3bdf"
)


# ============================================================
# AUTHORITATIVE DAILYDIALOG SOURCE
# ============================================================

PAPER_PAGE = (
    "https://aclanthology.org/I17-1099/"
)

DATASET_URL = (
    "https://aclanthology.org/attachments/"
    "I17-1099.Datasets.zip"
)

ANTHOLOGY_ID = "I17-1099"

DATASET_NAME = "DailyDialog"

PAPER_CITATION = (
    "Li, Yanran; Su, Hui; Shen, Xiaoyu; Li, Wenjie; "
    "Cao, Ziqiang; Niu, Shuzi. 2017. "
    "DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset. "
    "IJCNLP 2017, pp. 986-995."
)


# ============================================================
# RAW STORAGE
# ============================================================

RAW_DIR = (
    CACHE
    / "DAILYDIALOG_RAW_V001"
)

ARCHIVE = (
    RAW_DIR
    / "I17-1099.Datasets.zip"
)

PART_ARCHIVE = (
    RAW_DIR
    / "I17-1099.Datasets.zip.part"
)

HEADERS = (
    RAW_DIR
    / "I17-1099.Datasets.http_headers.txt"
)

CURL_META = (
    RAW_DIR
    / "I17-1099.Datasets.curl_metadata.txt"
)


# ============================================================
# AUDIT OUTPUTS
# ============================================================

PROVENANCE_JSON = (
    AUDIT
    / "C1_05A_DAILYDIALOG_ACQUISITION_PROVENANCE_V001.json"
)

PROVENANCE_TXT = (
    AUDIT
    / "C1_05A_DAILYDIALOG_ACQUISITION_PROVENANCE_V001.txt"
)

MEMBER_TSV = (
    AUDIT
    / "C1_05A_DAILYDIALOG_ARCHIVE_MEMBERS_V001.tsv"
)

DECISION = (
    SUMMARY
    / "C1_05A_DAILYDIALOG_ACQUISITION_DECISION_V001.txt"
)


FINAL_OUTPUTS = [
    ARCHIVE,
    PROVENANCE_JSON,
    PROVENANCE_TXT,
    MEMBER_TSV,
    DECISION,
]


# ============================================================
# HELPERS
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


def verify_locked_file(
    path: Path,
    expected_sha: str,
    label: str,
):
    if not path.exists():
        raise RuntimeError(
            f"Missing upstream authority: "
            f"{label}: {path}"
        )

    actual = sha256(path)

    if actual != expected_sha:
        raise RuntimeError(
            f"{label} SHA mismatch\n"
            f"expected={expected_sha}\n"
            f"actual={actual}"
        )

    return actual


def safe_zip_member(name: str) -> bool:
    """
    Reject absolute paths and path traversal.
    """

    normalized = name.replace(
        "\\",
        "/",
    )

    if normalized.startswith("/"):
        return False

    parts = [
        part
        for part in normalized.split("/")
        if part not in ("", ".")
    ]

    if ".." in parts:
        return False

    return True


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Do not overwrite a completed acquisition.
    # --------------------------------------------------------

    existing_final = [
        str(path)
        for path in FINAL_OUTPUTS
        if path.exists()
    ]

    if existing_final:
        raise RuntimeError(
            "Refusing to overwrite existing "
            "C1.05A V001 artifact(s):\n"
            + "\n".join(
                existing_final
            )
        )


    # --------------------------------------------------------
    # 2. Verify upstream experiment locks.
    # --------------------------------------------------------

    source_split_lock_sha = (
        verify_locked_file(
            SOURCE_SPLIT_LOCK,
            EXPECTED_SOURCE_SPLIT_LOCK_SHA,
            "C1.04B source split lock",
        )
    )

    source_split_decision_sha = (
        verify_locked_file(
            SOURCE_SPLIT_DECISION,
            EXPECTED_SOURCE_SPLIT_DECISION_SHA,
            "C1.04B source split decision",
        )
    )

    checkpoint_lock_sha = (
        verify_locked_file(
            CHECKPOINT_LOCK,
            EXPECTED_CHECKPOINT_LOCK_SHA,
            "C1.04A checkpoint lock",
        )
    )


    source_decision_text = (
        SOURCE_SPLIT_DECISION
        .read_text(
            encoding="utf-8",
            errors="strict",
        )
    )

    if "FINAL=PASS" not in source_decision_text:
        raise RuntimeError(
            "C1.04B decision is not FINAL=PASS"
        )


    # --------------------------------------------------------
    # 3. Prepare immutable raw-data location.
    # --------------------------------------------------------

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    if PART_ARCHIVE.exists():
        raise RuntimeError(
            "A partial DailyDialog download already exists: "
            f"{PART_ARCHIVE}\n"
            "Inspect/remove it manually before retrying."
        )


    # --------------------------------------------------------
    # 4. Require curl explicitly.
    # --------------------------------------------------------

    curl = shutil.which(
        "curl"
    )

    if curl is None:
        raise RuntimeError(
            "curl is not available on this machine."
        )


    # --------------------------------------------------------
    # 5. Download to .part first.
    #
    # No archive is promoted to canonical raw data until:
    #   - HTTP succeeds
    #   - ZIP structure is valid
    #   - CRC test passes
    #   - no unsafe member path exists
    # --------------------------------------------------------

    command = [
        curl,

        "--fail",
        "--location",
        "--silent",
        "--show-error",

        "--retry",
        "3",

        "--retry-delay",
        "2",

        "--connect-timeout",
        "30",

        "--max-time",
        "300",

        "--proto",
        "=https",

        "--tlsv1.2",

        "--dump-header",
        str(
            HEADERS
        ),

        "--output",
        str(
            PART_ARCHIVE
        ),

        "--write-out",
        (
            "http_code=%{http_code}\n"
            "url_effective=%{url_effective}\n"
            "content_type=%{content_type}\n"
            "size_download=%{size_download}\n"
            "num_redirects=%{num_redirects}\n"
        ),

        DATASET_URL,
    ]


    proc = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
    )


    CURL_META.write_text(
        proc.stdout
        + (
            "\nSTDERR:\n"
            + proc.stderr
            if proc.stderr
            else ""
        ),
        encoding="utf-8",
    )


    if proc.returncode != 0:
        raise RuntimeError(
            "DailyDialog ACL download failed.\n"
            f"curl_return_code={proc.returncode}\n"
            f"stderr={proc.stderr}"
        )


    if not PART_ARCHIVE.exists():
        raise RuntimeError(
            "curl returned success but no "
            "downloaded archive exists."
        )


    if PART_ARCHIVE.stat().st_size <= 0:
        raise RuntimeError(
            "Downloaded archive is empty."
        )


    # --------------------------------------------------------
    # 6. ZIP integrity and schema inspection.
    #
    # We intentionally DO NOT assume exact member names here.
    # Exact schema is frozen only in C1.05B after inspection.
    # --------------------------------------------------------

    if not zipfile.is_zipfile(
        PART_ARCHIVE
    ):
        raise RuntimeError(
            "Downloaded ACL attachment is not "
            "a valid ZIP archive."
        )


    member_rows = []


    with zipfile.ZipFile(
        PART_ARCHIVE,
        mode="r",
    ) as zf:

        infos = zf.infolist()

        if len(infos) == 0:
            raise RuntimeError(
                "DailyDialog archive contains "
                "zero members."
            )


        unsafe_members = [
            info.filename
            for info in infos
            if not safe_zip_member(
                info.filename
            )
        ]


        if unsafe_members:
            raise RuntimeError(
                "Unsafe ZIP member path(s) detected: "
                + repr(
                    unsafe_members[:20]
                )
            )


        bad_crc_member = (
            zf.testzip()
        )


        if bad_crc_member is not None:
            raise RuntimeError(
                "ZIP CRC validation failed for member: "
                f"{bad_crc_member}"
            )


        for info in infos:

            member_rows.append(
                {
                    "member":
                        info.filename,

                    "is_directory":
                        info.is_dir(),

                    "uncompressed_bytes":
                        info.file_size,

                    "compressed_bytes":
                        info.compress_size,

                    "crc32":
                        f"{info.CRC:08x}",
                }
            )


    # Require at least some recognisable dialogue-oriented
    # content, but do not assume the exact archive schema.
    recognisable_members = [
        row["member"]
        for row in member_rows
        if (
            "dialog" in
            row["member"].lower()
        )
    ]


    if not recognisable_members:
        raise RuntimeError(
            "Valid ZIP downloaded, but no member "
            "name contains 'dialog'. "
            "Refusing to treat it as DailyDialog."
        )


    # --------------------------------------------------------
    # 7. Promote validated .part to immutable raw archive.
    # --------------------------------------------------------

    PART_ARCHIVE.replace(
        ARCHIVE
    )


    archive_sha = sha256(
        ARCHIVE
    )

    archive_bytes = (
        ARCHIVE
        .stat()
        .st_size
    )


    # --------------------------------------------------------
    # 8. Save exact member inventory.
    # --------------------------------------------------------

    with MEMBER_TSV.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            delimiter="\t",
            fieldnames=[
                "member",
                "is_directory",
                "uncompressed_bytes",
                "compressed_bytes",
                "crc32",
            ],
        )

        writer.writeheader()

        for row in member_rows:
            writer.writerow(
                row
            )


    member_tsv_sha = (
        sha256(
            MEMBER_TSV
        )
    )


    # --------------------------------------------------------
    # 9. Machine-readable acquisition provenance.
    # --------------------------------------------------------

    provenance = {
        "status":
            "PASS",

        "stage":
            "C1.05A",

        "version":
            "V001",

        "generated_at":
            datetime.datetime.now(
                datetime.timezone.utc
            )
            .astimezone()
            .isoformat(),

        "dataset": {
            "name":
                DATASET_NAME,

            "paper":
                PAPER_CITATION,

            "anthology_id":
                ANTHOLOGY_ID,

            "paper_page":
                PAPER_PAGE,

            "download_url":
                DATASET_URL,

            "source_authority":
                (
                    "ACL Anthology dataset attachment "
                    "associated with the DailyDialog "
                    "IJCNLP 2017 paper."
                ),

            "transformed_third_party_copy_used":
                False,
        },

        "upstream_experiment_locks": {
            "C1_04A_checkpoint_lock": {
                "path":
                    str(
                        CHECKPOINT_LOCK
                    ),

                "sha256":
                    checkpoint_lock_sha,
            },

            "C1_04B_source_split_lock": {
                "path":
                    str(
                        SOURCE_SPLIT_LOCK
                    ),

                "sha256":
                    source_split_lock_sha,
            },

            "C1_04B_source_split_decision": {
                "path":
                    str(
                        SOURCE_SPLIT_DECISION
                    ),

                "sha256":
                    source_split_decision_sha,
            },
        },

        "download": {
            "archive_path":
                str(
                    ARCHIVE
                ),

            "archive_sha256":
                archive_sha,

            "archive_bytes":
                archive_bytes,

            "http_headers_path":
                str(
                    HEADERS
                ),

            "curl_metadata_path":
                str(
                    CURL_META
                ),

            "curl_return_code":
                proc.returncode,
        },

        "archive_validation": {
            "is_zip":
                True,

            "member_count":
                len(
                    member_rows
                ),

            "unsafe_member_count":
                0,

            "crc_test":
                "PASS",

            "recognisable_dialog_member_count":
                len(
                    recognisable_members
                ),

            "archive_extracted":
                False,

            "nested_archives_extracted":
                False,

            "archive_schema_locked":
                False,

            "member_inventory_path":
                str(
                    MEMBER_TSV
                ),

            "member_inventory_sha256":
                member_tsv_sha,
        },

        "next_required_step":
            (
                "C1.05B exact archive/schema/"
                "official-split audit"
            ),

        "safety": {
            "model_training_performed":
                False,

            "model_checkpoint_modified":
                False,

            "PersonaChat_modified":
                False,

            "DailyDialog_transformed":
                False,

            "DailyDialog_examples_used":
                False,

            "DailyDialog_test_used_for_selection":
                False,

            "persona_bank_constructed":
                False,
        },
    }


    PROVENANCE_JSON.write_text(
        json.dumps(
            provenance,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 10. Human-readable acquisition report.
    # --------------------------------------------------------

    lines = []

    lines.append(
        "C1.05A DAILYDIALOG RAW ACQUISITION PROVENANCE"
    )

    lines.append("=" * 96)

    lines.append(
        "STATUS=PASS"
    )

    lines.append("")

    lines.append(
        f"dataset={DATASET_NAME}"
    )

    lines.append(
        f"anthology_id={ANTHOLOGY_ID}"
    )

    lines.append(
        f"paper_page={PAPER_PAGE}"
    )

    lines.append(
        f"dataset_url={DATASET_URL}"
    )

    lines.append(
        "source_authority=ACL Anthology "
        "paper-associated dataset attachment"
    )

    lines.append(
        "third_party_transformed_copy_used=False"
    )

    lines.append("")

    lines.append(
        f"archive_path={ARCHIVE}"
    )

    lines.append(
        f"archive_bytes={archive_bytes}"
    )

    lines.append(
        f"archive_sha256={archive_sha}"
    )

    lines.append("")

    lines.append(
        f"archive_member_count={len(member_rows)}"
    )

    lines.append(
        "zip_crc_test=PASS"
    )

    lines.append(
        "unsafe_member_count=0"
    )

    lines.append(
        "archive_extracted=False"
    )

    lines.append(
        "archive_schema_locked=False"
    )

    lines.append("")

    lines.append(
        f"member_inventory={MEMBER_TSV}"
    )

    lines.append(
        f"member_inventory_sha256={member_tsv_sha}"
    )

    lines.append("")

    lines.append(
        "No DailyDialog text was transformed."
    )

    lines.append(
        "No DailyDialog split semantics were assumed."
    )

    lines.append(
        "No DailyDialog example was used for training "
        "or model selection."
    )

    lines.append("")

    lines.append(
        "NEXT=C1.05B_DAILYDIALOG_ARCHIVE_SCHEMA_AND_SPLIT_AUDIT"
    )


    PROVENANCE_TXT.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 11. Decision.
    # --------------------------------------------------------

    decision = []

    decision.append(
        "C1.05A DAILYDIALOG ACQUISITION DECISION V001"
    )

    decision.append("=" * 96)

    decision.append(
        "FINAL=PASS"
    )

    decision.append(
        "The raw DailyDialog archive was acquired from "
        "the ACL Anthology paper-associated dataset attachment."
    )

    decision.append(
        "The downloaded archive passed ZIP and CRC validation."
    )

    decision.append(
        "The raw archive SHA-256 is now recorded and must "
        "remain unchanged in all downstream work."
    )

    decision.append(
        "No archive member has yet been treated as an "
        "official train/validation/test split."
    )

    decision.append(
        "No DailyDialog transformation or model training "
        "was performed."
    )

    decision.append("")

    decision.append(
        "NEXT=C1.05B_DAILYDIALOG_ARCHIVE_SCHEMA_AND_SPLIT_AUDIT"
    )


    DECISION.write_text(
        "\n".join(
            decision
        )
        + "\n",
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # 12. Console.
    # --------------------------------------------------------

    print(
        "\n".join(
            decision
        )
    )

    print("")

    print(
        f"archive_path={ARCHIVE}"
    )

    print(
        f"archive_bytes={archive_bytes}"
    )

    print(
        f"archive_sha256={archive_sha}"
    )

    print(
        f"archive_member_count={len(member_rows)}"
    )

    print(
        f"member_inventory_sha256={member_tsv_sha}"
    )

    print("")

    print(
        "ARCHIVE MEMBERS"
    )

    print(
        "-" * 96
    )

    for row in member_rows:
        print(
            f"{row['uncompressed_bytes']:>12}  "
            f"{row['compressed_bytes']:>12}  "
            f"{row['member']}"
        )


# ============================================================
# FAIL-CLOSED WRAPPER
# ============================================================

try:
    main()

except Exception as exc:

    print(
        "C1.05A FAILED"
    )

    print(
        f"{type(exc).__name__}: {exc}"
    )

    print(
        traceback.format_exc()
    )

    sys.exit(2)
