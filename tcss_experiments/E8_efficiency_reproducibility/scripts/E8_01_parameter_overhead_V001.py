#!/usr/bin/env python3

from pathlib import Path
import gc
import json

import pandas as pd
from transformers import (
    AutoConfig,
    AutoModel,
)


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

TABLES.mkdir(
    parents=True,
    exist_ok=True,
)

SUMMARY.mkdir(
    parents=True,
    exist_ok=True,
)


BACKBONES = {
    "DISTILBERT":
        "distilbert-base-uncased",

    "BERT":
        "bert-base-uncased",

    "DEBERTA":
        "microsoft/deberta-base",
}


# ============================================================
# Locked Adv-v2 architecture
# ============================================================

H = 768
ZP = 128
ZC = 128

PERSONA_HIDDEN = 256
PERSONA_CLASSES = 200

CONTENT_HIDDEN = 256
CONTENT_CLASSES = 50


# Wp: Linear(768,128,bias=False)
WP = (
    H * ZP
)


# Persona classifier:
# Linear(128,256)
# Linear(256,200)
PERSONA_CLASSIFIER = (
    ZP * PERSONA_HIDDEN
    + PERSONA_HIDDEN
    + PERSONA_HIDDEN * PERSONA_CLASSES
    + PERSONA_CLASSES
)


STAGE1_TRAINABLE = (
    WP
    + PERSONA_CLASSIFIER
)


# Content extractor:
# Linear(768,256)
# Linear(256,128)
CONTENT_EXTRACTOR = (
    H * CONTENT_HIDDEN
    + CONTENT_HIDDEN
    + CONTENT_HIDDEN * ZC
    + ZC
)


# Content classifier:
# Linear(128,50)
CONTENT_CLASSIFIER = (
    ZC * CONTENT_CLASSES
    + CONTENT_CLASSES
)


CONTENT_BASELINE_TRAINABLE = (
    CONTENT_EXTRACTOR
    + CONTENT_CLASSIFIER
)


# Gate:
# one learnable logit per persona coordinate
GATE = ZP


# Adaptive critic:
# Linear(128,200)
ADAPTIVE_CRITIC = (
    ZC * PERSONA_CLASSES
    + PERSONA_CLASSES
)


# Main optimizer in final Adv-v2:
# gate + content extractor + content classifier
FINAL_MAIN_TRAINABLE = (
    GATE
    + CONTENT_EXTRACTOR
    + CONTENT_CLASSIFIER
)


# Alternating optimization includes separate critic.
FINAL_TOTAL_TRAINABLE = (
    FINAL_MAIN_TRAINABLE
    + ADAPTIVE_CRITIC
)


# All non-backbone parameterized modules present across
# the complete Stage-2 training graph:
#
# Wp + persona classifier
# + content extractor/classifier
# + gate
# + adaptive critic
ALL_AUXILIARY_TRAINING_GRAPH = (
    STAGE1_TRAINABLE
    + CONTENT_BASELINE_TRAINABLE
    + GATE
    + ADAPTIVE_CRITIC
)


# Minimal final representation generation requires:
#
# Wp -> gate removal -> content extractor
#
# The persona classifier, content classifier, and critic are
# not required merely to generate final z_c.
REPRESENTATION_INFERENCE_OVERHEAD = (
    WP
    + GATE
    + CONTENT_EXTRACTOR
)


# If final content prediction is also required:
CONTENT_PREDICTION_INFERENCE_OVERHEAD = (
    REPRESENTATION_INFERENCE_OVERHEAD
    + CONTENT_CLASSIFIER
)


expected = {
    "Wp": 98304,
    "persona_classifier": 84424,
    "stage1_trainable": 182728,
    "content_extractor": 229760,
    "content_classifier": 6450,
    "content_baseline_trainable": 236210,
    "gate": 128,
    "adaptive_critic": 25800,
    "final_main_trainable": 236338,
    "final_total_trainable": 262138,
    "all_auxiliary_training_graph": 444866,
    "representation_inference_overhead": 328192,
    "content_prediction_inference_overhead": 334642,
}


actual = {
    "Wp":
        WP,

    "persona_classifier":
        PERSONA_CLASSIFIER,

    "stage1_trainable":
        STAGE1_TRAINABLE,

    "content_extractor":
        CONTENT_EXTRACTOR,

    "content_classifier":
        CONTENT_CLASSIFIER,

    "content_baseline_trainable":
        CONTENT_BASELINE_TRAINABLE,

    "gate":
        GATE,

    "adaptive_critic":
        ADAPTIVE_CRITIC,

    "final_main_trainable":
        FINAL_MAIN_TRAINABLE,

    "final_total_trainable":
        FINAL_TOTAL_TRAINABLE,

    "all_auxiliary_training_graph":
        ALL_AUXILIARY_TRAINING_GRAPH,

    "representation_inference_overhead":
        REPRESENTATION_INFERENCE_OVERHEAD,

    "content_prediction_inference_overhead":
        CONTENT_PREDICTION_INFERENCE_OVERHEAD,
}


assert actual == expected, (
    actual,
    expected,
)


# ============================================================
# Load backbone architectures from LOCAL config only.
# ============================================================

rows = []


for backbone, model_name in (
    BACKBONES.items()
):

    print()
    print(
        f"Loading architecture: "
        f"{backbone} / {model_name}"
    )

    config = AutoConfig.from_pretrained(
        model_name,
        local_files_only=True,
    )

    model = AutoModel.from_config(
        config
    )

    backbone_params = sum(
        p.numel()
        for p in model.parameters()
    )

    full_training_graph = (
        backbone_params
        + ALL_AUXILIARY_TRAINING_GRAPH
    )

    representation_inference_total = (
        backbone_params
        + REPRESENTATION_INFERENCE_OVERHEAD
    )

    content_inference_total = (
        backbone_params
        + CONTENT_PREDICTION_INFERENCE_OVERHEAD
    )

    rows.append(
        {
            "backbone":
                backbone,

            "model_name":
                model_name,

            "backbone_parameters":
                int(
                    backbone_params
                ),

            "backbone_parameters_million":
                backbone_params
                / 1e6,

            "Wp_parameters":
                WP,

            "persona_classifier_parameters":
                PERSONA_CLASSIFIER,

            "stage1_trainable_parameters":
                STAGE1_TRAINABLE,

            "content_extractor_parameters":
                CONTENT_EXTRACTOR,

            "content_classifier_parameters":
                CONTENT_CLASSIFIER,

            "content_baseline_trainable_parameters":
                CONTENT_BASELINE_TRAINABLE,

            "gate_parameters":
                GATE,

            "adaptive_critic_parameters":
                ADAPTIVE_CRITIC,

            "final_main_trainable_parameters":
                FINAL_MAIN_TRAINABLE,

            "final_total_trainable_including_critic":
                FINAL_TOTAL_TRAINABLE,

            "all_auxiliary_training_graph_parameters":
                ALL_AUXILIARY_TRAINING_GRAPH,

            "full_training_graph_parameters":
                full_training_graph,

            "representation_inference_overhead_parameters":
                REPRESENTATION_INFERENCE_OVERHEAD,

            "content_prediction_inference_overhead_parameters":
                CONTENT_PREDICTION_INFERENCE_OVERHEAD,

            "representation_inference_total_parameters":
                representation_inference_total,

            "content_prediction_inference_total_parameters":
                content_inference_total,

            "auxiliary_overhead_vs_backbone_percent":
                (
                    ALL_AUXILIARY_TRAINING_GRAPH
                    / backbone_params
                    * 100.0
                ),

            "final_trainable_vs_backbone_percent":
                (
                    FINAL_TOTAL_TRAINABLE
                    / backbone_params
                    * 100.0
                ),

            "final_main_trainable_vs_backbone_percent":
                (
                    FINAL_MAIN_TRAINABLE
                    / backbone_params
                    * 100.0
                ),

            "representation_inference_overhead_percent":
                (
                    REPRESENTATION_INFERENCE_OVERHEAD
                    / backbone_params
                    * 100.0
                ),

            "content_prediction_inference_overhead_percent":
                (
                    CONTENT_PREDICTION_INFERENCE_OVERHEAD
                    / backbone_params
                    * 100.0
                ),

            "backbone_frozen":
                True,

            "critic_required_at_inference":
                False,

            "model_retrained":
                False,

            "test_split_used":
                False,
        }
    )

    del model
    del config
    gc.collect()


df = pd.DataFrame(
    rows
)

assert len(df) == 3


# ============================================================
# Save detailed table
# ============================================================

detail_path = (
    TABLES
    / "E8_01_PARAMETER_OVERHEAD_DETAILED_V001.csv"
)

df.to_csv(
    detail_path,
    index=False,
)


# ============================================================
# Publication-oriented compact table
# ============================================================

compact = df[
    [
        "backbone",
        "backbone_parameters_million",
        "stage1_trainable_parameters",
        "final_main_trainable_parameters",
        "adaptive_critic_parameters",
        "final_total_trainable_including_critic",
        "final_trainable_vs_backbone_percent",
        "representation_inference_overhead_parameters",
        "representation_inference_overhead_percent",
    ]
].copy()


compact_path = (
    TABLES
    / "E8_01_PARAMETER_OVERHEAD_PUBLICATION_V001.csv"
)

compact.to_csv(
    compact_path,
    index=False,
)


# ============================================================
# Component table independent of backbone
# ============================================================

components = pd.DataFrame(
    [
        ["Wp", WP, "Stage-1 + inference"],
        [
            "Persona classifier",
            PERSONA_CLASSIFIER,
            "Stage-1 / Stage-2 reference training"
        ],
        [
            "Content extractor",
            CONTENT_EXTRACTOR,
            "Stage-2 + inference"
        ],
        [
            "Content classifier",
            CONTENT_CLASSIFIER,
            "Stage-2 content prediction"
        ],
        [
            "Gate logits",
            GATE,
            "Stage-2 + inference"
        ],
        [
            "Adaptive critic",
            ADAPTIVE_CRITIC,
            "Training only"
        ],
    ],
    columns=[
        "component",
        "parameters",
        "role",
    ],
)


component_path = (
    TABLES
    / "E8_01_COMPONENT_PARAMETER_COUNTS_V001.csv"
)

components.to_csv(
    component_path,
    index=False,
)


# ============================================================
# Status
# ============================================================

status = {
    "experiment":
        "E8",

    "subexperiment":
        "E8_01",

    "name":
        "parameter_and_architectural_overhead",

    "status":
        "DONE",

    "component_counts":
        actual,

    "backbones_analyzed":
        list(
            BACKBONES.keys()
        ),

    "backbone_architectures_loaded_from":
        "local Hugging Face configs",

    "pretrained_weights_downloaded":
        False,

    "backbone_frozen":
        True,

    "critic_required_at_inference":
        False,

    "model_retrained":
        False,

    "test_split_used":
        False,

    "detailed_table":
        str(
            detail_path
        ),

    "publication_table":
        str(
            compact_path
        ),

    "component_table":
        str(
            component_path
        ),
}


(
    SUMMARY
    / "E8_01_FINAL_STATUS_V001.json"
).write_text(
    json.dumps(
        status,
        indent=2
    )
    + "\n"
)


# ============================================================
# Console
# ============================================================

print()
print("=" * 122)
print("E8_01 — COMPONENT PARAMETER COUNTS")
print("=" * 122)

print(
    components.to_string(
        index=False
    )
)


print()
print("=" * 122)
print("E8_01 — BACKBONE / ADVV2 PARAMETER OVERHEAD")
print("=" * 122)

show = compact.copy()

print(
    show.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print()
print("=" * 122)
print("ARCHITECTURAL AUDIT")
print("=" * 122)

print(
    "Wp                                  :",
    WP
)

print(
    "Stage-1 trainable                   :",
    STAGE1_TRAINABLE
)

print(
    "Content baseline trainable          :",
    CONTENT_BASELINE_TRAINABLE
)

print(
    "Gate                                :",
    GATE
)

print(
    "Adaptive critic                     :",
    ADAPTIVE_CRITIC
)

print(
    "Final main trainable                :",
    FINAL_MAIN_TRAINABLE
)

print(
    "Final trainable including critic    :",
    FINAL_TOTAL_TRAINABLE
)

print(
    "All auxiliary training-graph params :",
    ALL_AUXILIARY_TRAINING_GRAPH
)

print(
    "Representation inference overhead   :",
    REPRESENTATION_INFERENCE_OVERHEAD
)

print(
    "Critic required at inference        : FALSE"
)

print(
    "Backbone frozen                     : TRUE"
)

print(
    "Model retrained                     : FALSE"
)

print(
    "Test used                           : FALSE"
)

print("=" * 122)
