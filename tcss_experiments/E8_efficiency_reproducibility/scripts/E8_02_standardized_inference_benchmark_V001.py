#!/usr/bin/env python3

from pathlib import Path
import gc
import json
import platform

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

E8 = (
    ROOT
    / "tai_experiments"
    / "E8_efficiency_reproducibility"
)

TABLES = E8 / "tables"
SUMMARY = E8 / "summary"

TABLES.mkdir(parents=True, exist_ok=True)
SUMMARY.mkdir(parents=True, exist_ok=True)


BACKBONES = {
    "DISTILBERT": "distilbert-base-uncased",
    "BERT": "bert-base-uncased",
    "DEBERTA": "microsoft/deberta-base",
}

BATCH_SIZE = 64
SEQ_LEN = 128

WARMUP = 10
REPEATS = 30

H = 768
ZP = 128
ZC = 128
CONTENT_HIDDEN = 256
CONTENT_CLASSES = 50


if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is required for the locked E8_02 benchmark."
    )


DEVICE = torch.device("cuda:0")

torch.manual_seed(80802)
torch.cuda.manual_seed_all(80802)


# ============================================================
# Adv-v2 inference architecture
# ============================================================

class AdvV2RepresentationHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.Wp = nn.Linear(
            H,
            ZP,
            bias=False,
        )

        self.gate_logits = nn.Parameter(
            torch.full(
                (ZP,),
                -4.0,
            )
        )

        self.content_extractor = nn.Sequential(
            nn.Linear(
                H,
                CONTENT_HIDDEN,
            ),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                CONTENT_HIDDEN,
                ZC,
            ),
        )

    def forward(self, h):

        zp = self.Wp(h)

        alpha = torch.sigmoid(
            self.gate_logits
        )

        hc = (
            h
            - (
                alpha * zp
            )
            @ self.Wp.weight
        )

        zc_raw = self.content_extractor(
            hc
        )

        return F.normalize(
            zc_raw,
            p=2,
            dim=-1,
        )


class AdvV2ContentHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.rep = AdvV2RepresentationHead()

        self.content_classifier = nn.Linear(
            ZC,
            CONTENT_CLASSES,
        )

    def forward(self, h):

        zc = self.rep(h)

        return self.content_classifier(
            zc
        )


# ============================================================
# GPU benchmark utility
# ============================================================

def benchmark_cuda(fn):

    with torch.inference_mode():

        for _ in range(WARMUP):
            fn()

        torch.cuda.synchronize()

        timings = []

        for _ in range(REPEATS):

            start = torch.cuda.Event(
                enable_timing=True
            )

            end = torch.cuda.Event(
                enable_timing=True
            )

            start.record()

            fn()

            end.record()

            torch.cuda.synchronize()

            timings.append(
                start.elapsed_time(end)
            )

    return np.asarray(
        timings,
        dtype=np.float64,
    )


def summarize(times_ms):

    mean_ms = float(
        times_ms.mean()
    )

    return {
        "mean_ms_per_batch":
            mean_ms,

        "median_ms_per_batch":
            float(
                np.median(
                    times_ms
                )
            ),

        "sd_ms_per_batch":
            float(
                times_ms.std(
                    ddof=1
                )
            ),

        "p95_ms_per_batch":
            float(
                np.percentile(
                    times_ms,
                    95
                )
            ),

        "samples_per_second":
            float(
                BATCH_SIZE
                / (
                    mean_ms
                    / 1000.0
                )
            ),

        "ms_per_sample":
            float(
                mean_ms
                / BATCH_SIZE
            ),
    }


# ============================================================
# Hardware
# ============================================================

props = torch.cuda.get_device_properties(
    DEVICE
)

hardware = {
    "gpu_name":
        props.name,

    "gpu_total_memory_bytes":
        int(
            props.total_memory
        ),

    "compute_capability":
        f"{props.major}.{props.minor}",

    "cuda_version":
        torch.version.cuda,

    "torch_version":
        torch.__version__,

    "platform":
        platform.platform(),
}


print("=" * 112)
print("E8_02 — STANDARDIZED INFERENCE BENCHMARK")
print("=" * 112)
print("GPU             :", hardware["gpu_name"])
print(
    "GPU MEMORY      :",
    f"{props.total_memory / 1024**3:.2f} GB"
)
print("CUDA            :", hardware["cuda_version"])
print("PyTorch         :", hardware["torch_version"])
print("BATCH SIZE      :", BATCH_SIZE)
print("SEQUENCE LENGTH :", SEQ_LEN)
print("WARMUP          :", WARMUP)
print("TIMED ITERATIONS:", REPEATS)
print("PRECISION       : FLOAT32")
print("TEST USED       : FALSE")


rows = []


# ============================================================
# Run each backbone sequentially
# ============================================================

for backbone, model_name in BACKBONES.items():

    print()
    print("=" * 112)
    print(f"{backbone} / {model_name}")
    print("=" * 112)

    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModel.from_pretrained(
        model_name,
        local_files_only=True,
    )

    model = (
        model
        .to(DEVICE)
        .eval()
    )

    for p in model.parameters():
        p.requires_grad_(False)

    vocab_size = int(
        model.config.vocab_size
    )

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(
            BATCH_SIZE,
            SEQ_LEN,
        ),
        dtype=torch.long,
        device=DEVICE,
    )

    attention_mask = torch.ones(
        (
            BATCH_SIZE,
            SEQ_LEN,
        ),
        dtype=torch.long,
        device=DEVICE,
    )


    def backbone_forward():

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        return output.last_hidden_state[
            :,
            0,
            :
        ]


    # --------------------------------------------------------
    # Backbone only
    # --------------------------------------------------------

    backbone_times = benchmark_cuda(
        backbone_forward
    )

    backbone_result = summarize(
        backbone_times
    )


    # --------------------------------------------------------
    # Cached h for isolated Adv-v2 head
    # --------------------------------------------------------

    with torch.inference_mode():
        h = backbone_forward().detach()

    if tuple(h.shape) != (
        BATCH_SIZE,
        H,
    ):
        raise RuntimeError(
            f"{backbone}: unexpected hidden shape {h.shape}"
        )


    rep_head = (
        AdvV2RepresentationHead()
        .to(DEVICE)
        .eval()
    )

    content_head = (
        AdvV2ContentHead()
        .to(DEVICE)
        .eval()
    )


    def rep_head_forward():
        return rep_head(h)


    rep_times = benchmark_cuda(
        rep_head_forward
    )

    rep_result = summarize(
        rep_times
    )


    def content_head_forward():
        return content_head(h)


    content_head_times = benchmark_cuda(
        content_head_forward
    )

    content_head_result = summarize(
        content_head_times
    )


    # --------------------------------------------------------
    # End-to-end final z_c
    # --------------------------------------------------------

    def end_to_end_final_zc():

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        h_local = output.last_hidden_state[
            :,
            0,
            :
        ]

        return rep_head(
            h_local
        )


    e2e_zc_times = benchmark_cuda(
        end_to_end_final_zc
    )

    e2e_zc_result = summarize(
        e2e_zc_times
    )


    # --------------------------------------------------------
    # End-to-end content prediction
    # --------------------------------------------------------

    def end_to_end_content():

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        h_local = output.last_hidden_state[
            :,
            0,
            :
        ]

        return content_head(
            h_local
        )


    e2e_content_times = benchmark_cuda(
        end_to_end_content
    )

    e2e_content_result = summarize(
        e2e_content_times
    )


    results = {
        "BACKBONE_ONLY":
            backbone_result,

        "ADVV2_REP_HEAD_ONLY":
            rep_result,

        "ADVV2_CONTENT_HEAD_ONLY":
            content_head_result,

        "END_TO_END_FINAL_ZC":
            e2e_zc_result,

        "END_TO_END_CONTENT":
            e2e_content_result,
    }


    for benchmark_name, result in results.items():

        rows.append(
            {
                "backbone":
                    backbone,

                "model_name":
                    model_name,

                "benchmark":
                    benchmark_name,

                **result,

                "batch_size":
                    BATCH_SIZE,

                "sequence_length":
                    SEQ_LEN,

                "warmup_iterations":
                    WARMUP,

                "timed_iterations":
                    REPEATS,

                "dtype":
                    "float32",

                "gpu":
                    hardware["gpu_name"],

                "synthetic_inputs":
                    True,

                "historical_runtime":
                    False,

                "critic_included":
                    False,

                "test_split_used":
                    False,
            }
        )


    print(
        "Backbone only       : "
        f"{backbone_result['mean_ms_per_batch']:.3f} ms/batch | "
        f"{backbone_result['samples_per_second']:.2f} samples/s"
    )

    print(
        "Adv-v2 rep head     : "
        f"{rep_result['mean_ms_per_batch']:.3f} ms/batch | "
        f"{rep_result['samples_per_second']:.2f} samples/s"
    )

    print(
        "End-to-end final zc : "
        f"{e2e_zc_result['mean_ms_per_batch']:.3f} ms/batch | "
        f"{e2e_zc_result['samples_per_second']:.2f} samples/s"
    )

    print(
        "End-to-end content  : "
        f"{e2e_content_result['mean_ms_per_batch']:.3f} ms/batch | "
        f"{e2e_content_result['samples_per_second']:.2f} samples/s"
    )


    del rep_head
    del content_head
    del h
    del input_ids
    del attention_mask
    del model

    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# Detailed benchmark table
# ============================================================

df = pd.DataFrame(
    rows
)

assert len(df) == 15


detail_path = (
    TABLES
    / "E8_02_STANDARDIZED_INFERENCE_BENCHMARK_ALL15_V001.csv"
)

df.to_csv(
    detail_path,
    index=False,
)


# ============================================================
# Overhead table
# ============================================================

overhead_rows = []


for backbone in BACKBONES:

    g = df[
        df["backbone"]
        == backbone
    ]


    def metric(
        benchmark,
        column,
    ):

        r = g[
            g["benchmark"]
            == benchmark
        ]

        if len(r) != 1:
            raise RuntimeError(
                f"{backbone}: missing {benchmark}"
            )

        return float(
            r.iloc[0][column]
        )


    backbone_ms = metric(
        "BACKBONE_ONLY",
        "mean_ms_per_batch",
    )

    rep_ms = metric(
        "ADVV2_REP_HEAD_ONLY",
        "mean_ms_per_batch",
    )

    final_ms = metric(
        "END_TO_END_FINAL_ZC",
        "mean_ms_per_batch",
    )

    content_ms = metric(
        "END_TO_END_CONTENT",
        "mean_ms_per_batch",
    )


    overhead_rows.append(
        {
            "backbone":
                backbone,

            "backbone_ms_per_batch":
                backbone_ms,

            "advv2_rep_head_ms_per_batch":
                rep_ms,

            "end_to_end_final_zc_ms_per_batch":
                final_ms,

            "end_to_end_content_ms_per_batch":
                content_ms,

            "isolated_rep_head_vs_backbone_percent":
                (
                    rep_ms
                    / backbone_ms
                    * 100.0
                ),

            "measured_final_zc_overhead_ms":
                (
                    final_ms
                    - backbone_ms
                ),

            "measured_final_zc_overhead_percent":
                (
                    (
                        final_ms
                        - backbone_ms
                    )
                    / backbone_ms
                    * 100.0
                ),

            "final_zc_samples_per_second":
                metric(
                    "END_TO_END_FINAL_ZC",
                    "samples_per_second",
                ),

            "content_samples_per_second":
                metric(
                    "END_TO_END_CONTENT",
                    "samples_per_second",
                ),
        }
    )


overhead_df = pd.DataFrame(
    overhead_rows
)


overhead_path = (
    TABLES
    / "E8_02_INFERENCE_OVERHEAD_SUMMARY_V001.csv"
)

overhead_df.to_csv(
    overhead_path,
    index=False,
)


# ============================================================
# Final status
# ============================================================

status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_02",

    "status":
        "BENCHMARK_DONE",

    "historical_training_runtime_available":
        False,

    "historical_runtime_reconstructed":
        False,

    "benchmark_type":
        "controlled synthetic-input CUDA inference benchmark",

    "batch_size":
        BATCH_SIZE,

    "sequence_length":
        SEQ_LEN,

    "warmup_iterations":
        WARMUP,

    "timed_iterations":
        REPEATS,

    "dtype":
        "float32",

    "hardware":
        hardware,

    "critic_at_inference":
        False,

    "model_retrained":
        False,

    "test_split_used":
        False,

    "detailed_table":
        str(detail_path),

    "overhead_table":
        str(overhead_path),
}


(
    SUMMARY
    / "E8_02_BENCHMARK_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2
    )
    + "\n"
)


print()
print("=" * 122)
print("E8_02 — INFERENCE OVERHEAD SUMMARY")
print("=" * 122)

print(
    overhead_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 122)
print("BENCHMARK AUDIT")
print("=" * 122)
print("HISTORICAL TRAINING RUNTIME : UNAVAILABLE")
print("HISTORICAL RUNTIME REBUILT  : FALSE")
print("BENCHMARK TYPE               : CONTROLLED / SYNTHETIC")
print("BATCH SIZE                   : 64")
print("SEQUENCE LENGTH              : 128")
print("PRECISION                    : FLOAT32")
print("CRITIC AT INFERENCE          : FALSE")
print("MODEL RETRAINED              : FALSE")
print("TEST USED                    : FALSE")
print("=" * 122)
