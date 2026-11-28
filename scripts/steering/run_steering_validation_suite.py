#!/usr/bin/env python3
"""Run the thesis multi-seed, multi-dataset steering validation suite.

Why this script exists:
- the first steering results were based on one BPR checkpoint and one split;
- the thesis now needs a stronger robustness check across seeds and datasets;
- this runner keeps generated configs, datasets, checkpoints, steering outputs,
  aggregate tables and plots outside the external WarpRec checkout.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
WARPREC_DIR = ROOT / "warprec"
PYTHON = WARPREC_DIR / ".venv/bin/python"
ITEM_STEERING_MODULE = "scripts.steering.item_steering_mvp"
PLOT_MODULE = "scripts.plots.plot_steering_validation"

DATASETS_DIR = ROOT / "datasets"
CONFIG_DIR = ROOT / "config/warprec/generated_validation"
WARPREC_OUT = ROOT / "experiments/warprec/multiseed_validation"
OUT_DIR = ROOT / "experiments/steering/multiseed_validation"

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML100K_SEEDS = [42, 123]
ML1M_SEEDS = [42]
TEST_SPLITTING_STRATEGY = "random_holdout"
TEST_SPLITTING_RATIO = 0.1
ALPHAS = [
    -0.40,
    -0.35,
    -0.30,
    -0.25,
    -0.20,
    -0.15,
    -0.10,
    -0.05,
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
]
DEGREES = [-45, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30, 45]
METRICS = [
    "nDCG",
    "Recall",
    "APLT",
    "ARP",
    "ItemCoverage",
    "ShannonEntropy",
    "Gini",
    "PopREO",
    "ndcg_loss_pct",
    "aplt_gain_x",
    "arp_reduction_pct",
    "coverage_gain_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BPR steering validation suite.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing WarpRec checkpoints.",
    )
    parser.add_argument(
        "--skip-steering",
        action="store_true",
        help="Reuse existing steering summaries.",
    )
    parser.add_argument(
        "--ml100k-seeds",
        nargs="+",
        type=int,
        default=ML100K_SEEDS,
        help="Seeds to run for MovieLens 100K.",
    )
    parser.add_argument(
        "--ml1m-seeds",
        nargs="+",
        type=int,
        default=ML1M_SEEDS,
        help="Seeds to run for MovieLens 1M. Default keeps the validation lightweight.",
    )
    return parser.parse_args()


def run_command(command: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def prepare_movielens_1m() -> Path:
    """Download and convert MovieLens 1M to the thesis TSV schema."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = DATASETS_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "ml-1m.zip"
    tsv_path = DATASETS_DIR / "movielens_1m.tsv"

    if not zip_path.exists():
        print(f"Downloading MovieLens 1M from {ML_1M_URL}", flush=True)
        urllib.request.urlretrieve(ML_1M_URL, zip_path)

    if tsv_path.exists():
        return tsv_path

    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("ml-1m/ratings.dat") as source:
            rows = []
            for raw_line in source:
                user_id, item_id, rating, timestamp = (
                    raw_line.decode("latin-1").strip().split("::")
                )
                rows.append(
                    {
                        "user_id": int(user_id),
                        "item_id": int(item_id),
                        "rating": float(rating),
                        "timestamp": int(timestamp),
                    }
                )
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)
    return tsv_path


def config_text(dataset_path: Path, run_id: str, seed: int) -> str:
    return f"""# Auto-generated thesis validation config.
#
# Purpose:
# - train BPR on a seed-specific random split;
# - save the checkpoint and the split for post-hoc steering;
# - keep every artifact outside the external warprec dependency.
reader:
  loading_strategy: dataset
  data_type: transaction
  reading_method: local
  local_path: {dataset_path}
  rating_type: explicit
  sep: "\\t"
  labels:
    user_id_label: user_id
    item_id_label: item_id
    rating_label: rating
    timestamp_label: timestamp

writer:
  dataset_name: {run_id}
  writing_method: local
  local_experiment_path: {WARPREC_OUT}
  save_split: true
  recommendation:
    k: 10
    sep: "\\t"
    ext: ".tsv"
    header: true
    user_label: user_id
    item_label: item_id
    rating_label: score

splitter:
  test_splitting:
    strategy: {TEST_SPLITTING_STRATEGY}
    ratio: {TEST_SPLITTING_RATIO}
    seed: {seed}

models:
  BPR:
    meta:
      save_model: true
      save_recs: true
    optimization:
      strategy: grid
      scheduler: fifo
      device: cpu
      cpu_per_trial: 1
      gpu_per_trial: 0
      num_samples: 1
      num_workers: 0
      properties:
        seed: {seed}
    embedding_size: 64
    reg_weight: 0.001
    batch_size: 2048
    epochs: 100
    learning_rate: 0.001

evaluation:
  top_k: [10]
  metrics: [nDCG, Recall, HitRate, ItemCoverage, ShannonEntropy]
  validation_metric: nDCG@10
  strategy: sampled
  num_negatives: 99
  save_evaluation: true
  save_per_user: false

general:
  device: cpu
  ray_verbose: 1
  ray_address: null
"""


def write_config(dataset_path: Path, run_id: str, seed: int) -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / f"{run_id}.yml"
    path.write_text(config_text(dataset_path, run_id, seed), encoding="utf-8")
    return path


def latest_file(path: Path, pattern: str) -> Path:
    files = sorted(path.glob(pattern), key=lambda item: item.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} under {path}")
    return files[-1]


def run_training(config_path: Path, experiment_dir: Path, skip_training: bool) -> None:
    checkpoint_dir = experiment_dir / "serialized"
    split_dir = experiment_dir / "split"
    if skip_training or (
        checkpoint_dir.exists()
        and split_dir.exists()
        and list(checkpoint_dir.glob("*.pth"))
    ):
        print(f"Skipping training for existing run {experiment_dir.name}", flush=True)
        return
    run_command(
        [str(PYTHON), "-m", "warprec.run", "-c", str(config_path), "-p", "train"],
        cwd=WARPREC_DIR,
    )


def run_steering(
    run_id: str,
    dataset_name: str,
    checkpoint: Path,
    train: Path,
    test: Path,
    out_dir: Path,
    skip_steering: bool,
) -> None:
    summary_path = out_dir / "summary.tsv"
    if skip_steering or summary_path.exists():
        print(f"Skipping steering for existing run {run_id}", flush=True)
        return
    run_command(
        [
            str(PYTHON),
            "-m",
            ITEM_STEERING_MODULE,
            "--checkpoint-path",
            str(checkpoint),
            "--train-path",
            str(train),
            "--test-path",
            str(test),
            "--dataset-name",
            dataset_name,
            "--run-id",
            run_id,
            "--out-dir",
            str(out_dir),
            "--purpose",
            "Multi-seed/multi-dataset BPR steering validation run.",
            "--transforms",
            "tail_only_additive",
            "--alphas",
            *[str(value) for value in ALPHAS],
            "--angular-transforms",
            "tail_only_angular_relative",
            "--degrees",
            *[str(value) for value in DEGREES],
        ],
        cwd=ROOT,
    )


def method_control(row: pd.Series) -> tuple[str, str, float]:
    if row["transform"] == "tail_only_additive":
        return "tail_only_additive", "alpha", float(row["alpha"])
    if row["angular_transform"] == "tail_only_angular_relative":
        return "tail_only_angular_relative", "degree", float(row["degree"])
    return str(row["transform"]), "unknown", 0.0


def collect_results(
    runs: list[dict[str, object]], out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    for run in runs:
        summary = pd.read_csv(Path(run["steering_dir"]) / "summary.tsv", sep="\t")
        summary["dataset"] = run["dataset"]
        summary["seed"] = run["seed"]
        summary["run_id"] = run["run_id"]
        summary["test_splitting_strategy"] = run["test_splitting_strategy"]
        summary["test_splitting_ratio"] = run["test_splitting_ratio"]
        method_data = summary.apply(method_control, axis=1, result_type="expand")
        summary["method"] = method_data[0]
        summary["control_type"] = method_data[1]
        summary["control_value"] = method_data[2]
        frames.append(summary)
    results = pd.concat(frames, ignore_index=True, sort=False)

    group_cols = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "control_type",
        "control_value",
    ]
    agg_spec = {}
    for metric in METRICS:
        if metric in results.columns:
            agg_spec[metric] = ["mean", "std"]
    grouped = results.groupby(group_cols, dropna=False)
    aggregate = grouped.agg(agg_spec)
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    seed_counts = grouped["seed"].nunique().reset_index(name="n_seeds")
    aggregate = aggregate.merge(seed_counts, on=group_cols, how="left")

    selected_controls = {
        ("tail_only_additive", -0.20),
        ("tail_only_additive", -0.30),
        ("tail_only_angular_relative", 30.0),
        ("tail_only_angular_relative", 45.0),
    }
    selected = aggregate[
        aggregate.apply(
            lambda row: (row["method"], float(row["control_value"]))
            in selected_controls,
            axis=1,
        )
    ].copy()

    baseline = aggregate[
        (aggregate["method"].eq("tail_only_additive"))
        & (aggregate["control_value"].eq(0.0))
    ].copy()
    baseline["method"] = "baseline_BPR"
    baseline["control_type"] = "baseline"
    baseline["control_value"] = 0.0
    selected = pd.concat([baseline, selected], ignore_index=True, sort=False)

    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    aggregate.to_csv(out_dir / "aggregate_summary.tsv", sep="\t", index=False)
    selected.to_csv(out_dir / "selected_configurations.tsv", sep="\t", index=False)
    return results, aggregate, selected


def write_plots(
    out_dir: Path,
    aggregate: pd.DataFrame,
    selected: pd.DataFrame,
    runs: list[dict[str, object]],
) -> None:
    # The dedicated plotting script is the single source for the report
    # figures. It enforces separated plots by dataset/split and split
    # positive/negative steering directions into distinct series.
    run_command(
        [
            str(PYTHON),
            "-m",
            PLOT_MODULE,
            "--in-dir",
            str(out_dir),
            "--out-dir",
            str(out_dir / "figures"),
        ],
        cwd=ROOT,
    )


def write_readme(out_dir: Path, runs: list[dict[str, object]]) -> None:
    lines = [
        "# Multi-seed steering validation",
        "",
        "This folder contains the thesis robustness validation for post-hoc item steering.",
        "",
        "## Design",
        "",
        "- Datasets: MovieLens 100K and MovieLens 1M.",
        "- MovieLens 100K seeds: 42 and 123.",
        "- MovieLens 1M seeds: 42. A second 1M seed can be added later, but was intentionally skipped to keep the first validation lightweight.",
        "- Split: random_holdout with ratio 0.1.",
        "- Model: BPR with the same MVP hyperparameters.",
        "- Steering methods: tail-only additive and angular.",
        "",
        "## Runs",
        "",
    ]
    for run in runs:
        lines.append(
            f"- `{run['run_id']}`: dataset `{run['dataset']}`, seed `{run['seed']}`"
        )
    lines.extend(
        [
            "",
            "## Key outputs",
            "",
            "- `aggregate_results.tsv`: all per-run steering rows.",
            "- `aggregate_summary.tsv`: mean/std by dataset, split protocol, method and control value.",
            "- `selected_configurations.tsv`: baseline and main candidate configurations.",
            "- `figures/FIGURES.md`: Markdown index for the static figures.",
            "",
            f"Last generated: `{datetime.now().isoformat(timespec='seconds')}`.",
            "",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def validate_outputs(runs: list[dict[str, object]], out_dir: Path) -> None:
    missing = []
    for run in runs:
        for path in [
            Path(run["checkpoint"]),
            Path(run["train_path"]),
            Path(run["test_path"]),
            Path(run["steering_dir"]) / "results.tsv",
            Path(run["steering_dir"]) / "summary.tsv",
            Path(run["steering_dir"]) / "metadata.json",
        ]:
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Missing expected validation outputs:\n" + "\n".join(missing)
        )

    figures_dir = out_dir / "figures"
    if figures_dir.exists() and not list(figures_dir.glob("*.png")):
        raise FileNotFoundError(f"No PNG figures found in {figures_dir}")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    WARPREC_OUT.mkdir(parents=True, exist_ok=True)

    ml1m_path = prepare_movielens_1m()
    datasets = [
        ("movielens_100k", DATASETS_DIR / "movielens_100k.tsv", args.ml100k_seeds),
        ("movielens_1m", ml1m_path, args.ml1m_seeds),
    ]

    runs: list[dict[str, object]] = []
    for dataset_name, dataset_path, seeds in datasets:
        for seed in seeds:
            run_id = f"{dataset_name}_seed_{seed}"
            config_path = write_config(dataset_path, run_id, seed)
            experiment_dir = WARPREC_OUT / run_id
            steering_dir = args.out_dir / "runs" / run_id
            steering_dir.mkdir(parents=True, exist_ok=True)

            run_training(config_path, experiment_dir, args.skip_training)
            checkpoint = latest_file(experiment_dir / "serialized", "*.pth")
            train_path = experiment_dir / "split/train.tsv"
            test_path = experiment_dir / "split/test.tsv"
            run_steering(
                run_id,
                dataset_name,
                checkpoint,
                train_path,
                test_path,
                steering_dir,
                args.skip_steering,
            )
            runs.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "run_id": run_id,
                    "test_splitting_strategy": TEST_SPLITTING_STRATEGY,
                    "test_splitting_ratio": TEST_SPLITTING_RATIO,
                    "config": str(config_path),
                    "checkpoint": str(checkpoint),
                    "train_path": str(train_path),
                    "test_path": str(test_path),
                    "steering_dir": str(steering_dir),
                }
            )

    results, aggregate, selected = collect_results(runs, args.out_dir)
    write_plots(args.out_dir, aggregate, selected, runs)
    write_readme(args.out_dir, runs)
    validate_outputs(runs, args.out_dir)
    (args.out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "purpose": "Multi-seed/multi-dataset BPR steering validation.",
                "seeds": {
                    "movielens_100k": args.ml100k_seeds,
                    "movielens_1m": args.ml1m_seeds,
                },
                "datasets": [dataset_name for dataset_name, _, _ in datasets],
                "split": f"{TEST_SPLITTING_STRATEGY} ratio={TEST_SPLITTING_RATIO}",
                "runs": runs,
                "aggregate_results": str(args.out_dir / "aggregate_results.tsv"),
                "aggregate_summary": str(args.out_dir / "aggregate_summary.tsv"),
                "selected_configurations": str(
                    args.out_dir / "selected_configurations.tsv"
                ),
                "figures_index": str(args.out_dir / "figures/FIGURES.md"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote validation suite to {args.out_dir}")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
