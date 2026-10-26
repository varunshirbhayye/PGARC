#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import sys


ROOT = Path(
    "/data/mtech/Varun/Project3/"
    "adv_v2_persona_subspace_distilbert_k200"
)

SOURCE = (
    ROOT
    / "TCSS_REFORM"
    / "02_CODE"
    / "TCSS_14_RUN_FIXED_ATTACKERS_V001.py"
)

spec = importlib.util.spec_from_file_location(
    "tcss14_fixed_attacker_wrapper",
    SOURCE,
)

if (
    spec is None
    or spec.loader is None
):
    raise RuntimeError(
        "Could not import canonical "
        "Task-14 attacker wrapper."
    )

m = importlib.util.module_from_spec(
    spec
)

sys.modules[
    spec.name
] = m

spec.loader.exec_module(
    m
)

# ------------------------------------------------------------
# Redirect paths only.
# Historical E9 attacker algorithms, hyperparameters,
# attacker seed=42 and fixed-probe verification are untouched.
# ------------------------------------------------------------

m.CACHE_BASE = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "FIXED_PROBE_CACHE"
)

m.RUN_BASE = (
    ROOT
    / "TCSS_REFORM"
    / "03_RESULTS"
    / "TCSS_18_MLP_CRITIC"
    / "FIXED_ATTACKERS"
)

m.CONTROLS = [
    "MLP_CRITIC",
]


if __name__ == "__main__":
    m.main()
