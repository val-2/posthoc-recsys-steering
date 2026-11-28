#!/usr/bin/env python3
"""Recompute the report's five-seed curves on validation-tuned max100 backbones.

Reuse the original transforms, masks, metrics and plotting code. Historical
one/two-seed studies are deliberately out of scope. No model training or
steering-parameter selection is performed; every test curve is descriptive.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.plots import plot_posthoc_six_methods as six
from scripts.plots import plot_publication_variant_tradeoffs as variants
from scripts.plots import plot_publication_temperature_tradeoffs as temperature
from scripts.plots import plot_publication_robustness_tradeoffs as controls
from scripts.plots import plot_lightgcn_six_methods as light

study, old = variants.study, variants.old
ROOT = old.ROOT
BASELINES = ROOT / "experiments/steering/max100_backbone_search"
OUT = ROOT / "experiments/steering/optimized_report_curves"
SEEDS = (42, 123, 2026, 7, 99)
GROUPS = (
    ("amazon_temporal", "bpr"),
    ("amazon_temporal", "lightgcn"),
    ("lastfm_provided", "bpr"),
    ("lastfm_provided", "lightgcn"),
    ("ml100k_global", "bpr"),
    ("ml100k_temporal", "bpr"),
    ("ml100k_temporal", "lightgcn"),
    ("ml1m_temporal", "bpr"),
    ("ml1m_temporal", "lightgcn"),
)
VARIANTS = tuple(m for m in variants.METHODS if m != "history_pop")
METHODS = tuple(dict.fromkeys((*VARIANTS, *temperature.METHODS, *controls.METHODS)))
MODULES = (
    __file__,
    study.__file__,
    old.__file__,
    six.__file__,
    temperature.__file__,
    six.covariance.__file__,
    ROOT / "scripts/steering/run_popularity_axis_attenuation.py",
    ROOT / "scripts/steering/item_steering_mvp.py",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def load_bundle() -> tuple[pd.DataFrame, dict]:
    complete = read(OUT / "execution_complete.json")
    manifest = read(OUT / "figures.json")
    plan = read(OUT / "execution_plan.json")
    replay = read(OUT / "local_baseline_replay.json")
    if (
        replay["checked"] != 45
        or not replay["top10_original_six_metrics_replayed"]
        or not replay["both_cutoffs_original_ndcg_replayed"]
        or replay["reference_sha256"]
        != old.digest(OUT / "local_baseline_reference.tsv")
    ):
        raise ValueError("Missing independent local baseline replay")
    if complete["failures"] or len(manifest["figures"]) != 30 or manifest["runs"] != 45:
        raise ValueError("The optimized report requires all 45 runs and 30 figures")
    if old.digest(OUT / "all_results.tsv") != manifest["source_sha256"]:
        raise ValueError("Changed figure source")
    data = pd.read_csv(OUT / "all_results.tsv", sep="\t")
    if data.duplicated(["group", "model", "seed", "method", "alpha", "top_k"]).any():
        raise ValueError("Duplicate curve point")
    if set(zip(data.group, data.model)) != set(GROUPS) or not data.epochs.eq(100).all():
        raise ValueError("Unexpected optimized report scope or epoch budget")
    if not data.checkpoint_epoch.between(1, 100).all():
        raise ValueError("Checkpoint exceeds the requested 100-epoch budget")
    expected_figures = set()
    for dataset, split, model in (
        data[["dataset", "split", "model"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        families = ("variants", "temperature", "robustness")
        if model == "lightgcn" and split == "temporal":
            families += ("six_methods",)
        expected_figures.update((dataset, split, model, family) for family in families)
    actual_figures = {
        (r["dataset"], r["split"], r["model"], r["family"]) for r in manifest["figures"]
    }
    if (
        actual_figures != expected_figures
        or len({r["filename"] for r in manifest["figures"]}) != 30
    ):
        raise ValueError("Incomplete or duplicate report figure scope")
    for group, model in GROUPS:
        selection = read(BASELINES / group / model / "selection.json")
        for seed in SEEDS:
            directory = OUT / "runs" / f"{group}_{model}_s{seed}"
            audit = read(directory / "complete.json")
            if (
                not audit["baseline_replayed"]
                or not audit["inputs_unchanged"]
                or audit["new_training"]
                or audit["test_used_for_steering_parameter_selection"]
                or audit["results_sha256"] != old.digest(directory / "results.tsv")
            ):
                raise ValueError("Invalid optimized run audit")
            environment = audit["execution_environment"]
            if (
                environment["device"] != "cpu"
                or environment["system"] != plan["system"]
                or environment["machine"] != plan["machine"]
            ):
                raise ValueError("Mixed execution platforms in local report curves")
            meta = audit["identity"]["meta"]
            if (
                meta["hyperparameters"] != selection["hyperparameters"]
                or selection["test_used"]
            ):
                raise ValueError("Backbone selection mismatch")
            if audit["identity"]["local_baseline_sha256"] != replay[
                "reference_sha256"
            ] or audit["identity"]["train_partitions_sha256"] != old.digest(
                OUT / "train_partitions.json"
            ):
                raise ValueError("Changed local baseline or popularity partition")
            frame = data[
                data.group.eq(group) & data.model.eq(model) & data.seed.eq(seed)
            ]
            verify_baseline(frame, group, model, seed)
            for method in METHODS:
                for cutoff in (10, 20):
                    points = frame[frame.method.eq(method) & frame.top_k.eq(cutoff)]
                    if set(points.alpha) != {0.0, *study.ALPHAS}:
                        raise ValueError("Incomplete alpha sweep")
        for row in manifest["figures"]:
            if not (OUT / "figures" / row["filename"]).is_file():
                raise FileNotFoundError(row["filename"])
    return data, manifest


def source_for(group: str, model: str, seed: int) -> tuple[Path, dict]:
    directory = BASELINES / group / model
    plan, selection, completed = (
        read(directory / name)
        for name in ("plan.json", "selection.json", "complete.json")
    )
    if (
        selection["test_used"]
        or not completed["all_five_seeds"]
        or completed["epoch_budget"] != 100
        or plan["policy"]["automatic_extensions"]
    ):
        raise ValueError("Expected completed validation-tuned max100 backbones")
    with (directory / "final_training.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 5 or {int(row["seed"]) for row in rows} != set(SEEDS):
        raise ValueError("Missing final baseline seeds")
    row = next(row for row in rows if int(row["seed"]) == seed)
    if int(row["max_epochs"]) != 100 or int(row["best_epoch"]) > 100:
        raise ValueError("Unexpected epoch budget")
    # TSV provenance keeps remote paths; resolve only the identical repo suffix.
    suffix = row["path"].split("/experiments/", 1)[1]
    path = ROOT / "experiments" / suffix
    if not (path / "checkpoint.pt").is_file():
        raise FileNotFoundError(path / "checkpoint.pt")
    expected = next(
        r for r in completed["results"] if r["seed"] == seed and r["top_k"] == 10
    )
    if old.digest(path / "checkpoint.pt") != expected["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the completed baseline search")
    return path, dict(
        group=group,
        model=model,
        seed=seed,
        dataset=plan["dataset"],
        split=plan["split"],
        hyperparameters=selection["hyperparameters"],
    )


def configs() -> dict:
    result = {"baseline": dict(method="baseline", alpha=0.0)}
    for method, alpha in itertools.product(METHODS, study.ALPHAS):
        result[f"{method}:{alpha:g}"] = dict(method=method, alpha=alpha)
    return result


def with_zero_points(frame: pd.DataFrame, methods: tuple) -> pd.DataFrame:
    base = frame[frame.method.eq("baseline")]
    zeros = [
        base.assign(method=method, config=f"{method}:0", alpha=0.0)
        for method in methods
    ]
    return pd.concat([frame, *zeros], ignore_index=True)


def verify_baseline(frame: pd.DataFrame, group: str, model: str, seed: int) -> None:
    expected = pd.read_csv(OUT / "local_baseline_reference.tsv", sep="\t")
    expected = expected[expected.group.eq(group) & expected.model.eq(model)]
    for k in (10, 20):
        before = expected[expected.seed.eq(seed) & expected.top_k.eq(k)].iloc[0]
        after = frame[frame.method.eq("baseline") & frame.top_k.eq(k)].iloc[0]
        for metric in old.RELATIVE:
            if not np.isclose(
                before[metric], after[metric], rtol=1e-7, atol=1e-10, equal_nan=True
            ):
                raise ValueError(
                    f"Optimized baseline replay differs: {group}/{model}/{seed}/{k}/{metric}"
                )


def use_frozen_train_partition(case, group: str) -> None:
    # Unstable torch.sort ties differ across CPU platforms; reuse the baseline groups.
    metadata = read(OUT / "train_partitions.json")
    partition = metadata["partitions"][group]
    if metadata["test_used"] or partition["train_sha256"] != old.digest(
        case.path / "train.tsv"
    ):
        raise ValueError(
            "Popularity partition must use the original training data only"
        )
    head, tail = (
        torch.tensor(partition[key], dtype=torch.long) for key in ("head", "tail")
    )
    order = torch.cat((head, tail))
    if not torch.equal(order.sort().values, torch.arange(len(case.counts))):
        raise ValueError("Invalid head/tail partition")
    counts = case.counts[order]
    threshold = case.counts.sum() * metadata["pop_ratio"]
    if (
        (counts[1:] > counts[:-1]).any()
        or case.counts[head].sum() <= threshold
        or case.counts[head[:-1]].sum() > threshold
    ):
        raise ValueError("Partition does not match cumulative popularity rule")
    case.head, case.tail = head, tail


def item_curves(case, target: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """The five item-side controls; the residual is shared with the user curves."""
    methods = tuple(m for m in six.METHODS if m != "profile_euclidean")
    axis = six.popularity_axis(case.items, case.head, case.tail)
    geom = six.covariance.geometry(case.items, case.counts, axis.double())
    x, c, w, d, bc = (geom[key] for key in ("x", "c", "w", "d", "bc"))
    coords = {
        "axis_original": (x @ axis.double()).float(),
        "axis_matched": (x @ axis.double()).float(),
        "covariance_aware": (x @ w).float(),
    }
    specs = {"baseline": dict(method="baseline", alpha=0.0)}
    transformed = {}
    for method in methods:
        for alpha in six.GRIDS[method][1:]:
            key = f"{method}:{alpha:g}"
            specs[key] = dict(method=method, alpha=alpha)
            if method == "axis_attenuation_norm_preserve":
                transformed[key] = six.attenuate_axis(case.items, axis, alpha, True)
            elif method == "additive_normalized":
                q = case.items.clone()
                q[case.tail] = torch.nn.functional.normalize(
                    q[case.tail] + alpha * axis, dim=1
                ) * q[case.tail].norm(dim=1, keepdim=True)
                transformed[key] = q
    ranks = {key: np.empty((case.shape[0], 20), dtype=np.int32) for key in specs}
    for start in range(0, case.shape[0], 256):
        u = case.users[start : start + 256]
        base = u @ case.items.T
        old.mask_scores(base, case.ctx["seen"], start)
        pc = u.double() @ c
        factors = {
            "axis_original": (u.double() @ axis.double()).float(),
            "axis_matched": (pc / bc).float(),
            "covariance_aware": (pc / d).float(),
        }
        for key, spec in specs.items():
            method, alpha = spec["method"], spec["alpha"]
            if method == "baseline":
                scores = base
            elif key in transformed:
                scores = u @ transformed[key].T
                old.mask_scores(scores, case.ctx["seen"], start)
            else:
                scores = (
                    base - alpha * factors[method][:, None] * coords[method][None, :]
                )
            top = scores.topk(20)
            if not torch.isfinite(top.values).all():
                raise ValueError("Nonfinite item-side recommendation")
            ranks[key][start : start + len(u)] = top.indices.numpy()
        if start % 8192 == 0:
            print(
                "item curves",
                directory.name,
                start + len(u),
                "/",
                case.shape[0],
                flush=True,
            )
    check_rankings(case, ranks)
    moves = {key: np.full(case.shape[0], np.nan) for key in specs}
    frame, _ = study.evaluate_rankings(
        case, ranks, target, specs, moves, dict.fromkeys(specs, 0.0)
    )
    return with_zero_points(frame, methods)


def check_rankings(case, ranks: dict) -> None:
    for key, recs in ranks.items():
        if np.any(np.diff(np.sort(recs, axis=1), axis=1) == 0):
            raise ValueError(f"Duplicate recommendation: {key}")
        if np.asarray(
            case.ctx["seen"][np.repeat(np.arange(len(recs)), 20), recs.ravel()]
        ).sum():
            raise ValueError(f"Observed item recommended: {key}")


def run_one(group: str, model: str, seed: int) -> None:
    path, meta = source_for(group, model, seed)
    directory = OUT / "runs" / f"{group}_{model}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(
        meta=meta,
        source={
            name: old.digest(path / name)
            for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        },
        code={Path(name).name: old.digest(Path(name)) for name in MODULES},
        train_partitions_sha256=old.digest(OUT / "train_partitions.json"),
        local_baseline_sha256=old.digest(OUT / "local_baseline_reference.tsv"),
        configs=configs(),
        item_grids=six.GRIDS
        if model == "lightgcn" and meta["split"] == "temporal"
        else {},
    )
    # Normalize tuples for comparison with the JSON cache.
    identity = json.loads(json.dumps(identity))
    completed = directory / "complete.json"
    if completed.exists():
        if read(completed)["identity"] != identity:
            raise ValueError(
                "Refusing cached curves from other inputs, code or parameters"
            )
        return
    started = time.monotonic()
    old.save_json(
        directory / "status.json", dict(stage="context", pid=os.getpid(), meta=meta)
    )
    case = temperature.TemperatureCase(path)
    use_frozen_train_partition(case, group)
    with torch.no_grad():
        # Kappa is frozen on admissible validation candidates, not fitted on test.
        kappa = case.make_context("validation")
        case.make_context("test", kappa)
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        old.save_json(
            directory / "status.json",
            dict(stage="user_curves", pid=os.getpid(), meta=meta),
        )
        ranks, moves, times = study.recommend(
            case, identity["configs"], directory, "test"
        )
    if not np.array_equal(independent, ranks["baseline"]):
        raise ValueError(
            "Baseline top-20 differs from the independent backbone evaluator"
        )
    # Test relevance is first loaded after directions and grids have been fixed.
    target = pd.read_csv(path / "test.tsv", sep="\t")
    frame, _ = study.evaluate_rankings(
        case, ranks, target, identity["configs"], moves, times
    )
    verify_baseline(frame, group, model, seed)
    np.savez_compressed(
        directory / "baseline_recommendations.npz", baseline=ranks["baseline"]
    )
    frame = with_zero_points(frame, METHODS)
    del ranks, moves
    if identity["item_grids"]:
        old.save_json(
            directory / "status.json",
            dict(stage="item_curves", pid=os.getpid(), meta=meta),
        )
        with torch.no_grad():
            extra = item_curves(case, target, directory)
        verify_baseline(extra, group, model, seed)
        frame = pd.concat(
            [frame, extra[~extra.method.eq("baseline")]], ignore_index=True
        )
    for key, value in meta.items():
        if key != "hyperparameters":
            frame[key] = value
    frame["epochs"] = 100
    frame["checkpoint_epoch"] = case.state["epoch"]
    frame["ndcg_binary_loss_pct"] = -frame.ndcg_gain_pct
    frame.to_csv(directory / "results.tsv", sep="\t", index=False)
    if any(
        old.digest(path / name) != value for name, value in identity["source"].items()
    ):
        raise ValueError("Backbone source mutated")
    old.save_json(
        completed,
        dict(
            identity=identity,
            seconds=time.monotonic() - started,
            results_sha256=old.digest(directory / "results.tsv"),
            execution_environment=dict(
                system=platform.system(),
                machine=platform.machine(),
                torch=torch.__version__,
                device="cpu",
            ),
            kappa_validation=kappa,
            baseline_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            inputs_unchanged=True,
            new_training=False,
            test_used_for_steering_parameter_selection=False,
        ),
    )
    old.save_json(directory / "status.json", dict(stage="complete", meta=meta))
    print(
        "COMPLETE",
        directory.name,
        round(time.monotonic() - started, 1),
        "seconds",
        flush=True,
    )


def render() -> None:
    frames = []
    for (group, model), seed in itertools.product(GROUPS, SEEDS):
        directory = OUT / "runs" / f"{group}_{model}_s{seed}"
        complete = read(directory / "complete.json")
        if not complete["baseline_replayed"] or complete[
            "results_sha256"
        ] != old.digest(directory / "results.tsv"):
            raise ValueError("Incomplete optimized curves")
        frames.append(pd.read_csv(directory / "results.tsv", sep="\t"))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    keys = ["dataset", "split", "model", "method", "alpha", "top_k"]
    metrics = ["ndcg_binary_loss_pct", *old.RELATIVE.values()]
    if data.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate optimized seed/parameter point")
    grouped = data.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join(c).rstrip("_") for c in grouped.columns]
    grouped.to_csv(OUT / "grouped_curves.tsv", sep="\t", index=False)
    figures = []
    for (dataset, split, model), frame in data[data.top_k.eq(10)].groupby(
        ["dataset", "split", "model"]
    ):
        families = [
            ("variants", VARIANTS, variants.LABELS, variants.COLORS, None),
            (
                "temperature",
                temperature.METHODS,
                temperature.LABELS,
                temperature.COLORS,
                temperature.LEGEND_ORDER,
            ),
            (
                "robustness",
                controls.METHODS,
                controls.LABELS,
                controls.COLORS,
                (
                    "residual",
                    "robust",
                    "fold_uniform1",
                    "fold_hard1",
                    "calibration_independent",
                    "calibration_joint",
                    "margin05",
                ),
            ),
        ]
        if model == "lightgcn" and split == "temporal":
            residual = frame[frame.method.eq("residual")].assign(
                method="profile_euclidean"
            )
            frame = pd.concat([frame, residual], ignore_index=True)
            families.append(
                ("six_methods", six.METHODS, six.LABELS, six.COLORS, light.LEGEND_ORDER)
            )
        for family, methods, labels, colors, order in families:
            selected = frame[frame.method.isin(methods)]
            for method in methods:
                points = selected[selected.method.eq(method)]
                if set(points.seed) != set(SEEDS):
                    raise ValueError("Missing seed in figure")
            title = (
                f"{variants.DATASETS[dataset]} - {model.upper()} - "
                + {
                    "variants": "residual variants",
                    "temperature": "residual temperature",
                    "robustness": "robustness controls",
                    "six_methods": "six post-hoc steering methods",
                }[family]
            )
            subtitle = f"{variants.SPLITS[split]}; five seeds; tuned backbone; max 100 epochs; alpha sweep"
            if family == "temperature":
                subtitle += "; yellow = low / red to black = high temperature"
            target = six.plot_group(
                selected,
                dataset,
                split,
                100,
                methods=methods,
                output_dir=OUT,
                suffix=f"optimized_{model}_{family}",
                show_notes=False,
                copy_to_report=False,
                title=title,
                subtitle=subtitle,
                labels=labels,
                colors=colors,
                legend_columns=3 if family == "six_methods" else 4,
                legend_order=order,
            )
            figures.append(
                dict(
                    dataset=dataset,
                    split=split,
                    model=model,
                    family=family,
                    filename=target.name,
                    seeds=list(SEEDS),
                    epoch_budget=100,
                )
            )
    if len(figures) != 30:
        raise ValueError(
            f"Expected 30 existing five-seed report figures, got {len(figures)}"
        )
    old.save_json(
        OUT / "figures.json",
        dict(
            figures=figures,
            source_sha256=old.digest(OUT / "all_results.tsv"),
            runs=45,
            new_training=False,
            historical_one_two_seed_figures_unchanged=True,
        ),
    )
    print("RENDERED", len(figures), "figures", flush=True)


def orchestrate(workers: int, threads: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [(group, model, seed) for group, model in GROUPS for seed in SEEDS]
        old.save_json(
            OUT / "execution_plan.json",
            dict(
                jobs=jobs,
                workers=workers,
                threads=threads,
                pid=os.getpid(),
                created_at=time.time(),
                epoch_budget=100,
                new_training=False,
                system=platform.system(),
                machine=platform.machine(),
                device="cpu",
            ),
        )
        running, failures = [], []
        while jobs or running:
            while jobs and len(running) < workers:
                group, model, seed = jobs.pop(0)
                directory = OUT / "runs" / f"{group}_{model}_s{seed}"
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / "worker.log").open("a") as log:
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.steering.refresh_optimized_report_curves",
                        "--one",
                        group,
                        model,
                        str(seed),
                        "--threads",
                        str(threads),
                    ]
                    process = subprocess.Popen(
                        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                    )
                running.append((group, model, seed, process))
            active = []
            for group, model, seed, process in running:
                if process.poll() is None:
                    active.append((group, model, seed, process))
                elif process.returncode:
                    failures.append(
                        dict(
                            group=group,
                            model=model,
                            seed=seed,
                            exit_code=process.returncode,
                        )
                    )
            running = active
            old.save_json(
                OUT / "progress.json",
                dict(
                    completed=len(list((OUT / "runs").glob("*/complete.json"))),
                    total=45,
                    active=[list(row[:3]) for row in running],
                    failures=failures,
                    updated_at=time.time(),
                ),
            )
            if jobs or running:
                time.sleep(10)
        if not failures:
            render()
        old.save_json(
            OUT / "execution_complete.json",
            dict(failures=failures, completed_at=time.time()),
        )
        if failures:
            raise RuntimeError(f"{len(failures)} optimized curve runs failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", nargs=3, metavar=("GROUP", "MODEL", "SEED"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.one:
        group, model, seed = args.one
        if (group, model) not in GROUPS or int(seed) not in SEEDS:
            parser.error("Unexpected report group or seed")
        run_one(group, model, int(seed))
    elif args.render:
        render()
    else:
        orchestrate(args.workers, args.threads)


if __name__ == "__main__":
    main()
