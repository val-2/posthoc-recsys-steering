#!/usr/bin/env python3
"""Evaluate the declared replication families on already selected backbones."""

import argparse
import json
from pathlib import Path
import torch
from scripts.steering import run_publication_study as study

METHODS = (
    "residual",
    "residual_k500",
    "residual_t2",
    "robust",
    "magnitude",
    "global_gate",
    "margin05",
    "robust_margin05",
    "rocchio",
    "rocchio_robust",
    "history_pop",
    "fold_uniform1",
    "fold_hard1",
    "fold_hard_robust",
    "calibration_joint",
    "calibration_independent",
    "tten",
    "reform",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.replicas:
        path = Path(name)
        if not path.is_absolute():
            path = study.OUT / "backbones" / name
        manifest = json.loads(path.read_text())
        for run in manifest["runs"]:
            study.run_one(Path(run), METHODS)


if __name__ == "__main__":
    main()
