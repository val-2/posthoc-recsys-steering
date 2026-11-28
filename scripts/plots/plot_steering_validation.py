#!/usr/bin/env python3
"""Compatibility wrapper for multi-seed validation plots.

Graph policy:
- no HTML dashboards;
- no handwritten SVG markup;
- reuse the Matplotlib plotting pipeline from plot_random_holdout_report_figures.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.plots import plot_random_holdout_report_figures as report_plots

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_DIR = ROOT / "experiments/steering/multiseed_validation"
DEFAULT_OUT_DIR = DEFAULT_IN_DIR / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot multi-seed steering validation figures with Matplotlib."
    )
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def cleanup(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ["*.svg", "*.png", "*.html"]:
        for path in out_dir.glob(pattern):
            path.unlink()


def write_figures_index(out_dir: Path, paths: list[Path]) -> None:
    lines = [
        "# Steering validation figures",
        "",
        "Generated with Matplotlib through `plot_random_holdout_report_figures.py`.",
        "No HTML dashboard and no handwritten SVG are produced.",
        "",
    ]
    lines.extend(f"- `{path.name}`" for path in sorted(paths))
    (out_dir / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    aggregate_path = args.in_dir / "aggregate_summary.tsv"
    if not aggregate_path.exists():
        raise FileNotFoundError(aggregate_path)

    cleanup(args.out_dir)
    report_plots.comparison.configure_matplotlib()
    aggregate = pd.read_csv(aggregate_path, sep="\t")

    available = sorted(
        set(aggregate["dataset"]).intersection(report_plots.DATASET_TITLES)
    )
    written: list[Path] = []
    for dataset in available:
        written.extend(report_plots.plot_dataset(dataset, aggregate, args.out_dir))
    write_figures_index(args.out_dir, written)

    print(f"Wrote Matplotlib validation figures to {args.out_dir}")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
