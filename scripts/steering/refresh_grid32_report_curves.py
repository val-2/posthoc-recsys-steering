#!/usr/bin/env python3
"""CPU evaluation of grid32 weights, fresh alpha selection and cohorts.

Reuse the frozen scientific kernels, not previous checkpoint-specific sweeps.
Historical cap100 outputs stay untouched. Missing historical BPR item curves
are evaluated on the already available, budget-matched cap150/300 weights.
"""

from concurrent.futures import ProcessPoolExecutor
import argparse
import fcntl
import itertools
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import socket
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd
import torch

from scripts.steering import refresh_matched_report_curves as matched
from scripts.analysis import analyze_optimized_residual_groups as residual

ROOT, SEEDS = matched.ROOT, matched.SEEDS
previous, study, old = matched.previous, matched.study, matched.old
six, temperature, variants, light = (
    matched.six,
    matched.temperature,
    matched.variants,
    matched.light,
)
read = matched.read
BASELINES = ROOT / "experiments/steering/grid32_backbone_search"


def analysis_runtime(profile):
    if profile not in ("mac_cpu", "neo_cpu"):
        raise ValueError("Unknown grid32 analysis runtime")
    return dict(
        profile=profile,
        system="Linux" if profile == "neo_cpu" else "Darwin",
        threads=4 if profile == "neo_cpu" else 2,
        interop_threads=1,
        device="cpu",
    )


RUNTIME = analysis_runtime(os.environ.get("GRID32_ANALYSIS_PROFILE", "mac_cpu"))
THREADS = RUNTIME["threads"]
OUT = ROOT / (
    "experiments/steering/grid32_report_curves_linux"
    if RUNTIME["profile"] == "neo_cpu"
    else "experiments/steering/grid32_report_curves"
)
COHORT_OUT = OUT / "cohorts"
GROUPS = previous.GROUPS
MODULES = (
    __file__,
    *matched.MODULES,
    residual.__file__,
    residual.groups.__file__,
    residual.alignment.__file__,
    str(
        Path(__file__).resolve().parents[1]
        / "checks"
        / "verify_local_report_baselines.py"
    ),
)


def baseline_root(group):
    return BASELINES


def configure_cpu():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(RUNTIME["interop_threads"])


def source_for(group, model, seed):
    directory = BASELINES / group / model
    plan, selection, complete = (
        read(directory / name)
        for name in ("plan.json", "selection.json", "complete.json")
    )
    cap = 150 if (group, model) == ("ml1m_temporal", "bpr") else 300
    final = pd.read_csv(directory / "final_training.tsv", sep="\t")
    if (
        len(plan["settings"]) != 32
        or selection["test_used"]
        or not complete["all_five_seeds"]
        or len(final) != 5
        or set(final.seed) != set(SEEDS)
        or selection["epoch_budget"] != cap
        or not final.max_epochs.eq(cap).all()
    ):
        raise ValueError("Expected completed grid32 five-seed, matched-cap selection")
    row = final[final.seed.eq(seed)].iloc[0]
    path = ROOT / "experiments" / row.path.split("/experiments/", 1)[1]
    result = next(
        r for r in complete["results"] if r["seed"] == seed and r["top_k"] == 10
    )
    if old.digest(path / "checkpoint.pt") != result["checkpoint_sha256"]:
        raise ValueError("Grid32 selected checkpoint hash differs")
    hp = read(path / "hyperparameters.json")
    if (
        hp["max_epochs"] != cap
        or hp["patience"] != (cap + 1 if model == "bpr" else 60)
        or any(hp[k] != v for k, v in selection["hyperparameters"].items())
    ):
        raise ValueError("Selected fit hyperparameters or stopping policy differ")
    return path, dict(
        group=group,
        model=model,
        seed=seed,
        dataset=plan["dataset"],
        split=plan["split"],
        epoch_budget=cap,
        hyperparameters=selection["hyperparameters"],
    )


def use_frozen_train_partition(case, group):
    metadata = read(OUT / "train_partitions.json")
    partition = metadata["partitions"][group]
    if metadata["test_used"] or partition["train_sha256"] != old.digest(
        case.path / "train.tsv"
    ):
        raise ValueError("Frozen partition uses different train inputs")
    head, tail = (
        torch.tensor(partition[k], dtype=torch.long) for k in ("head", "tail")
    )
    order = torch.cat((head, tail))
    if not torch.equal(order.sort().values, torch.arange(len(case.counts))):
        raise ValueError("Invalid train-only partition")
    counts = case.counts[order]
    threshold = case.counts.sum() * metadata["pop_ratio"]
    if (
        (counts[1:] > counts[:-1]).any()
        or case.counts[head].sum() <= threshold
        or case.counts[head[:-1]].sum() > threshold
    ):
        raise ValueError("Frozen partition violates the original cumulative rule")
    case.head, case.tail = head, tail


def verify_baseline(frame, group, model, seed):
    reference = pd.read_csv(OUT / "local_baseline_reference.tsv", sep="\t")
    reference = reference[
        reference.group.eq(group) & reference.model.eq(model) & reference.seed.eq(seed)
    ]
    for cutoff in (10, 20):
        a = reference[reference.top_k.eq(cutoff)].iloc[0]
        b = frame[frame.method.eq("baseline") & frame.top_k.eq(cutoff)].iloc[0]
        np.testing.assert_allclose(
            a[list(old.RELATIVE)].astype(float),
            b[list(old.RELATIVE)].astype(float),
            rtol=1e-7,
            atol=1e-10,
        )


def configs():
    return {
        "baseline": dict(method="baseline", alpha=0.0),
        **{
            f"{method}:{alpha:g}": dict(method=method, alpha=alpha)
            for method, alpha in itertools.product(temperature.METHODS, study.ALPHAS)
        },
    }


def code_hashes():
    return {Path(name).name: old.digest(Path(name)) for name in MODULES}


def source_hashes(path):
    return {
        name: old.digest(path / name)
        for name in (
            "checkpoint.pt",
            "manifest.json",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
        )
    }


def check_cached(directory, identity):
    if not (directory / "complete.json").exists():
        return False
    audit = read(directory / "complete.json")
    if audit["identity"] != identity or any(
        old.digest(directory / n) != h for n, h in audit["outputs"].items()
    ):
        raise ValueError(f"Cached grid32 output changed: {directory}")
    return True


def add_meta(table, meta):
    for key, value in meta.items():
        if key != "hyperparameters":
            table[key] = value
    return table


def run_one(job):
    torch.set_num_threads(THREADS)
    started = time.monotonic()
    group, model, seed = job
    path, meta = source_for(*job)
    destination = OUT / "runs" / f"{group}_{model}_s{seed}"
    cohort = COHORT_OUT / "runs" / destination.name
    destination.mkdir(parents=True, exist_ok=True)
    cohort.mkdir(parents=True, exist_ok=True)
    identity = dict(
        meta=meta,
        source=source_hashes(path),
        code=code_hashes(),
        runtime=RUNTIME,
        configs=configs(),
        item_grids=six.GRIDS if meta["split"] == "temporal" else {},
        train_partitions_sha256=old.digest(OUT / "train_partitions.json"),
        local_baseline_sha256=old.digest(OUT / "local_baseline_reference.tsv"),
    )
    identity = json.loads(json.dumps(identity))
    if check_cached(destination, identity):
        if not (cohort / "complete.json").exists():
            raise ValueError("Missing cohort analysis for completed curve run")
        return
    old.save_json(
        destination / "status.json",
        dict(stage="validation", pid=os.getpid(), meta=meta),
    )
    case = temperature.TemperatureCase(path)
    use_frozen_train_partition(case, group)
    grid = residual.configs()
    with torch.no_grad():
        kappa = case.make_context("validation")
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        ranks, moves, times = study.recommend(case, grid, cohort, "validation")
    np.testing.assert_array_equal(ranks["baseline"], independent)
    validation, _ = study.evaluate_rankings(
        case, ranks, pd.read_csv(path / "validation.tsv", sep="\t"), grid, moves, times
    )
    validation.to_csv(cohort / "validation_metrics.tsv", sep="\t", index=False)
    # Re-read round-trip floats, exactly as publication selection will do.
    validation = pd.read_csv(
        cohort / "validation_metrics.tsv", sep="\t", float_precision="round_trip"
    )
    chosen, decisions = residual.select_alpha(validation, grid)
    key = next(k for k in chosen if k != "baseline")
    selection = dict(
        configs=chosen,
        decisions=decisions,
        kappa=kappa,
        test_used=False,
        validation_sha256=old.digest(cohort / "validation_metrics.tsv"),
    )
    old.save_json(cohort / "selection.json", selection)
    selection_hash = old.digest(cohort / "selection.json")
    del ranks, moves, independent
    old.save_json(
        destination / "status.json",
        dict(stage="test_curves", pid=os.getpid(), meta=meta),
    )
    with torch.no_grad():
        case.make_context("test", kappa)
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        ranks, moves, times = study.recommend(
            case, identity["configs"], destination, "test"
        )
    previous.check_rankings(case, ranks)
    np.testing.assert_array_equal(ranks["baseline"], independent)
    target = pd.read_csv(path / "test.tsv", sep="\t")
    frame, _ = study.evaluate_rankings(
        case, ranks, target, identity["configs"], moves, times
    )
    verify_baseline(frame, *job)
    if chosen[key].get("noop"):
        ranks[key], moves[key] = ranks["baseline"], moves["baseline"]
    metric, exposure, profiles, definitions, checks = residual.cohort_metrics(
        case, target, ranks, key, moves
    )
    selected_ranks = {k: ranks[k] for k in chosen}
    selected_moves = {k: moves[k] for k in chosen}
    selected_frame, _ = study.evaluate_rankings(
        case, selected_ranks, target, chosen, selected_moves, dict.fromkeys(chosen, 0.0)
    )
    verify_baseline(selected_frame, *job)
    for name, table in (
        ("test_metrics", selected_frame),
        ("group_metrics", metric),
        ("decile_exposure", exposure),
        ("user_profiles", profiles),
        ("item_deciles", definitions),
    ):
        add_meta(table, meta).to_csv(cohort / f"{name}.tsv", sep="\t", index=False)
    np.savez_compressed(
        cohort / "rankings.npz", baseline=ranks["baseline"], steered=ranks[key]
    )
    np.savez_compressed(
        destination / "baseline_recommendations.npz", baseline=independent
    )
    del ranks, moves, selected_ranks, selected_moves
    result = previous.with_zero_points(frame, temperature.METHODS)
    parts = [result.assign(family="temperature")]
    if meta["split"] == "temporal":
        old.save_json(
            destination / "status.json",
            dict(stage="item_curves", pid=os.getpid(), meta=meta),
        )
        with torch.no_grad():
            items = previous.item_curves(case, target, destination)
        verify_baseline(items, *job)
        parts.append(
            pd.concat(
                [
                    result[result.method.isin(("baseline", "residual"))],
                    items[~items.method.eq("baseline")],
                ],
                ignore_index=True,
            ).assign(family="six_methods")
        )
    result = add_meta(pd.concat(parts, ignore_index=True), meta)
    result["epochs"], result["checkpoint_epoch"] = (
        meta["epoch_budget"],
        case.state["epoch"],
    )
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result.to_csv(destination / "results.tsv", sep="\t", index=False)
    assert source_hashes(path) == identity["source"]
    assert old.digest(cohort / "selection.json") == selection_hash
    cohort_identity = dict(
        meta=meta,
        source=identity["source"],
        code=identity["code"],
        partitions_sha256=identity["train_partitions_sha256"],
        protocol_sha256=old.digest(COHORT_OUT / "README.md"),
        validation_source=dict(
            path=str((cohort / "validation_metrics.tsv").relative_to(ROOT)),
            sha256=selection["validation_sha256"],
            fresh_for_checkpoint=True,
        ),
    )
    outputs = {
        p.name: old.digest(p)
        for p in cohort.iterdir()
        if p.name not in ("status.json", "complete.json")
    }
    old.save_json(
        cohort / "complete.json",
        dict(
            identity=cohort_identity,
            outputs=outputs,
            selected_config=chosen[key],
            selection_sha256=selection_hash,
            selection_frozen_before_test=True,
            checks=checks,
            runtime=RUNTIME,
            baseline_replayed=True,
            residual_curve_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            new_training=False,
            device="cpu",
            system=platform.system(),
        ),
    )
    outputs = {
        p.name: old.digest(p)
        for p in destination.iterdir()
        if p.name not in ("status.json", "complete.json")
    }
    old.save_json(
        destination / "complete.json",
        dict(
            identity=identity,
            outputs=outputs,
            results_sha256=old.digest(destination / "results.tsv"),
            seconds=time.monotonic() - started,
            baseline_replayed=True,
            inputs_unchanged=True,
            no_seen_items=True,
            no_duplicates=True,
            new_training=False,
            test_used_for_steering_parameter_selection=False,
            execution_environment=dict(
                system=platform.system(),
                machine=platform.machine(),
                device="cpu",
                threads=THREADS,
                hostname=socket.gethostname(),
            ),
        ),
    )
    old.save_json(destination / "status.json", dict(stage="complete", meta=meta))
    print(
        "COMPLETE",
        destination.name,
        "alpha",
        chosen[key]["alpha"],
        round(time.monotonic() - started, 1),
        flush=True,
    )


def historical_source(group, seed):
    plan = read(BASELINES / group / "bpr/plan.json")
    data = pd.read_csv(temperature.OUT / "all_results.tsv", sep="\t")
    data = data[
        data.dataset.eq(plan["dataset"])
        & data.split.eq(plan["split"])
        & data.model.eq("bpr")
        & data.seed.eq(seed)
    ]
    if data.run_id.nunique() != 1 or set(data.epochs) != {plan["epoch_budget"]}:
        raise ValueError("Historical source is not budget matched")
    run_id = data.run_id.iloc[0]
    source = ROOT / "experiments/steering/publication_study/backbones" / run_id
    audit = read(temperature.OUT / "runs" / run_id / "complete.json")
    if any(
        old.digest(source / n) != audit["identity"]["sources"][f"source/{n}"]
        for n in source_hashes(source)
    ):
        raise ValueError("Historical temperature checkpoint or split changed")
    new, _ = source_for(group, "bpr", seed)
    if any(
        old.digest(source / f"{p}.tsv") != old.digest(new / f"{p}.tsv")
        for p in ("train", "validation", "test")
    ):
        raise ValueError("Historical/new splits differ")
    return source, data


def run_historical(job):
    torch.set_num_threads(THREADS)
    group, seed = job
    source, historical = historical_source(group, seed)
    directory = OUT / "historical_items" / f"{group}_bpr_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(
        source=source_hashes(source),
        code=code_hashes(),
        runtime=RUNTIME,
        grids=six.GRIDS,
        partitions=old.digest(OUT / "train_partitions.json"),
    )
    identity = json.loads(json.dumps(identity))
    if check_cached(directory, identity):
        return
    case = study.Case(source)
    use_frozen_train_partition(case, group)
    with torch.no_grad():
        case.make_context("test", 1.0)
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        items = previous.item_curves(
            case, pd.read_csv(source / "test.tsv", sep="\t"), directory
        )
    for cutoff in (10, 20):
        a = historical[
            historical.method.eq("baseline") & historical.top_k.eq(cutoff)
        ].iloc[0]
        b = items[items.method.eq("baseline") & items.top_k.eq(cutoff)].iloc[0]
        np.testing.assert_allclose(
            a[list(old.RELATIVE)].astype(float),
            b[list(old.RELATIVE)].astype(float),
            rtol=1e-7,
            atol=1e-10,
        )
    frozen = study.OUT / "runs" / source.name / "test_recommendations.npz"
    with np.load(frozen) as saved:
        np.testing.assert_array_equal(independent, saved["baseline"])
    result = pd.concat(
        [
            historical[historical.method.isin(("baseline", "residual"))],
            items[~items.method.eq("baseline")],
        ],
        ignore_index=True,
    )
    for key in (
        "dataset",
        "split",
        "model",
        "seed",
        "epochs",
        "run_id",
        "checkpoint_epoch",
    ):
        result[key] = historical[key].iloc[0]
    result["group"], result["family"] = group, "six_methods"
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result.to_csv(directory / "results.tsv", sep="\t", index=False)
    old.save_json(
        directory / "complete.json",
        dict(
            identity=identity,
            outputs={"results.tsv": old.digest(directory / "results.tsv")},
            no_seen_items=True,
            no_duplicates=True,
            baseline_replayed=True,
            new_training=False,
        ),
    )
    print("HISTORICAL ITEMS COMPLETE", group, seed, flush=True)


def prepare():
    if platform.system() != RUNTIME["system"]:
        raise ValueError("The selected analysis profile does not match this host")
    audit = read(BASELINES / "collection_audit.json")
    if audit["fits_verified"] != 360 or audit["selected_checkpoints"] != 45:
        raise ValueError("Incomplete remote collection audit")
    for name, expected in audit["files"].items():
        if old.digest(ROOT / name) != expected:
            raise ValueError(f"Selected export hash differs: {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    partition = OUT / "train_partitions.json"
    if partition.exists() and read(partition) != audit["train_partitions"]:
        raise ValueError("Refusing to replace a frozen partition")
    old.save_json(partition, audit["train_partitions"])
    historical = read(matched.OUT / "train_partitions.json")["partitions"]
    for group in audit["train_partitions"]["partitions"]:
        if historical[group] != audit["train_partitions"]["partitions"][group]:
            raise ValueError("Grid32 and historical train-only partitions differ")
    old.save_json(
        OUT / "collection_verified.json",
        dict(
            files=len(audit["files"]),
            checkpoints=45,
            all_hashes_verified=True,
            audit_sha256=old.digest(BASELINES / "collection_audit.json"),
        ),
    )
    from scripts.checks import verify_local_report_baselines as replay

    if not (OUT / "local_baseline_replay.json").exists():
        replay.main(sys.modules[__name__])
    baseline = read(OUT / "local_baseline_replay.json")
    if (
        baseline.get("runtime") != RUNTIME
        or baseline["checked"] != 45
        or baseline["reference_sha256"]
        != old.digest(OUT / "local_baseline_reference.tsv")
    ):
        raise ValueError("Independent replay belongs to a different runtime or source")


def load_bundle():
    complete = read(OUT / "complete.json")
    if (
        complete["runs"] != 45
        or complete["historical_item_runs"] != 15
        or complete["new_training"]
    ):
        raise ValueError("Incomplete grid32 analysis bundle")
    if old.digest(OUT / "all_results.tsv") != complete["results_sha256"]:
        raise ValueError("Grid32 analysis changed")
    return pd.read_csv(OUT / "all_results.tsv", sep="\t"), complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    configure_cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        if args.prepare_only:
            return
        jobs = [(g, m, s) for g, m in GROUPS for s in SEEDS]
        historical = [
            (g, s)
            for g in ("ml100k_temporal", "ml1m_temporal", "amazon_temporal")
            for s in SEEDS
        ]
        old.save_json(
            OUT / "execution_plan.json",
            dict(
                jobs=jobs,
                historical_item_jobs=historical,
                workers=args.workers,
                threads=THREADS,
                pid=os.getpid(),
                device="cpu",
                new_training=False,
                runtime=RUNTIME,
                system=platform.system(),
                hostname=socket.gethostname(),
                code=code_hashes(),
            ),
        )
        # Forking after the threaded replay can deadlock PyTorch on Linux.
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=configure_cpu,
        ) as pool:
            list(pool.map(run_one, jobs))
            list(pool.map(run_historical, historical))
        data = pd.concat(
            [
                pd.read_csv(OUT / "runs" / f"{g}_{m}_s{s}/results.tsv", sep="\t")
                for g, m, s in jobs
            ],
            ignore_index=True,
        )
        data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
        pd.concat(
            [
                pd.read_csv(
                    OUT / "historical_items" / f"{g}_bpr_s{s}/results.tsv", sep="\t"
                )
                for g, s in historical
            ],
            ignore_index=True,
        ).to_csv(OUT / "historical_item_results.tsv", sep="\t", index=False)
        old.save_json(
            OUT / "complete.json",
            dict(
                runs=45,
                historical_item_runs=15,
                results_sha256=old.digest(OUT / "all_results.tsv"),
                new_training=False,
                completed_at=time.time(),
                device="cpu",
                system=platform.system(),
                runtime=RUNTIME,
            ),
        )
        load_bundle()


if __name__ == "__main__":
    main()
