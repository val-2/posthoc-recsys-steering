#!/usr/bin/env python3
"""Shared utilities for thesis RecSys experiments.

This module keeps generic plumbing out of experiment scripts while leaving the
method-specific logic in each runner. It intentionally contains no WarpRec code
and writes nothing inside the external `warprec` checkout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
WARPREC_MULTI = ROOT / "experiments/warprec/multiseed_validation"
X_AXIS_VIEW = (-5.0, 25.0)
X_AXIS_TICKS = [0, 5, 10, 15, 20]

RANDOM_HOLDOUT_RUNS = [
    {
        "dataset": "movielens_100k",
        "seed": 42,
        "run_id": "movielens_100k_seed_42",
        "split": "random_holdout",
        "ratio": 0.1,
    },
    {
        "dataset": "movielens_100k",
        "seed": 123,
        "run_id": "movielens_100k_seed_123",
        "split": "random_holdout",
        "ratio": 0.1,
    },
    {
        "dataset": "movielens_1m",
        "seed": 42,
        "run_id": "movielens_1m_seed_42",
        "split": "random_holdout",
        "ratio": 0.1,
    },
]

MOVIELENS_1M_SEED_42 = {
    "dataset": "movielens_1m",
    "seed": 42,
    "run_id": "movielens_1m_seed_42",
    "split": "random_holdout",
    "ratio": 0.1,
}


@dataclass(frozen=True)
class GroupKey:
    dataset: str
    split: str
    ratio: float

    @property
    def label(self) -> str:
        return f"{self.dataset}, {self.split}, ratio={self.ratio:g}"

    @property
    def slug(self) -> str:
        return f"{slug(self.dataset)}_{slug(self.split)}_{str(self.ratio).replace('.', 'p')}"


def slug(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("/", "_")


def run_paths(run: dict[str, object]) -> tuple[Path, Path, Path]:
    base = WARPREC_MULTI / str(run["run_id"])
    checkpoint = base / "serialized/BPR_HandsomeMaskedAntelope.pth"
    train = base / "split/train.tsv"
    test = base / "split/test.tsv"
    return checkpoint, train, test


def normalize_relevance(scores: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    min_score = scores.min()
    max_score = scores.max()
    denom = (max_score - min_score).clamp(min=eps)
    return (scores - min_score) / denom


def cleanup_files(directory: Path, patterns: tuple[str, ...]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for pattern in patterns:
        for path in directory.glob(pattern):
            if path.is_file():
                path.unlink()
    return directory


def cleanup_static_figures(out_dir: Path) -> Path:
    return cleanup_files(out_dir / "figures", ("*.png", "*.svg", "*.html"))


def cleanup_interactive_figures(out_dir: Path) -> Path:
    return cleanup_files(out_dir / "interactive", ("*.html",))


def remove_legacy_dashboards(out_dir: Path) -> None:
    for path in (out_dir / "dashboard.html", out_dir / "figures/dashboard.html"):
        if path.exists() and path.is_file():
            path.unlink()


def visible_y_limits(
    data: pd.DataFrame, y_col: str, x_col: str = "ndcg_loss_pct_mean"
) -> tuple[float, float] | None:
    visible = data[data[x_col].between(X_AXIS_VIEW[0], X_AXIS_VIEW[1])].dropna(
        subset=[y_col]
    )
    if visible.empty:
        return None
    y_min = min(0.0, float(visible[y_col].min()))
    y_max = max(0.0, float(visible[y_col].max()))
    y_pad = max(4.0, (y_max - y_min) * 0.14)
    return y_min - y_pad, y_max + y_pad


def fit_pca_2d(values: torch.Tensor) -> dict[str, torch.Tensor]:
    """Fit a deterministic two-dimensional PCA basis with torch.linalg.svd."""
    matrix = values.float()
    mean = matrix.mean(dim=0, keepdim=True)
    centered = matrix - mean
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:2].clone()
    for row_idx in range(components.shape[0]):
        if components[row_idx].sum() < 0:
            components[row_idx] = -components[row_idx]
    projected = centered @ components.T
    return {"mean": mean, "components": components, "projected": projected}


def transform_pca_2d(
    values: torch.Tensor, pca: dict[str, torch.Tensor]
) -> torch.Tensor:
    return (values.float() - pca["mean"]) @ pca["components"].T
