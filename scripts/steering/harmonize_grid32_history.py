#!/usr/bin/env python3
"""Reevaluate historical checkpoints on the frozen grid32 Linux partition.

This separate continuation never runs training or the 45 completed grid32 jobs.
First replay the original historical partition/results, then evaluate the same
rankings on the common partition and recompute its partition-dependent item axes.
Original historical files and completed new run files remain read-only inputs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from scripts.steering import refresh_grid32_report_curves as curves

ROOT, NEW, old = curves.ROOT, curves.OUT, curves.old
OUT = NEW / "harmonized_history"
MAC = curves.BASELINES / "analysis_linux/diagnostics/historical_mac_partitions.json"
KEYS = ["method", "alpha", "top_k"]
METRICS = [
    *old.RELATIVE,
    *old.RELATIVE.values(),
    "tail_recall_micro",
    "mean_relative_move",
    "changed_items",
]


def source_for(group, model, seed):
    plan = curves.read(curves.BASELINES / group / model / "plan.json")
    frame = pd.read_csv(
        curves.temperature.OUT / "all_results.tsv",
        sep="\t",
        float_precision="round_trip",
    )
    frame = frame[
        frame.dataset.eq(plan["dataset"])
        & frame.split.eq(plan["split"])
        & frame.model.eq(model)
        & frame.seed.eq(seed)
    ]
    if frame.run_id.nunique() != 1 or set(frame.epochs) != {plan["epoch_budget"]}:
        raise ValueError("Historical source must match the new split and cap")
    source = curves.study.OUT / "backbones" / frame.run_id.iloc[0]
    audit = curves.read(curves.temperature.OUT / "runs" / source.name / "complete.json")
    inputs = {f"source/{n}": source / n for n in curves.source_hashes(source)}
    previous = curves.study.OUT / "runs" / source.name
    for name in (
        "selected.json",
        "validation_metrics.tsv",
        "test_metrics.tsv",
        "test_recommendations.npz",
    ):
        inputs[f"previous/{name}"] = previous / name
    inputs["previous_curves"] = (
        curves.variants.OUT / "runs" / source.name / "results.tsv"
    )
    hashes = {key: old.digest(path) for key, path in inputs.items()}
    if hashes != audit["identity"]["sources"]:
        raise ValueError("Original historical inputs changed")
    new_source, meta = curves.source_for(group, model, seed)
    if any(
        old.digest(source / f"{p}.tsv") != old.digest(new_source / f"{p}.tsv")
        for p in ("train", "validation", "test")
    ):
        raise ValueError("Historical/grid32 data splits differ")
    selection = curves.read(previous / "selected.json")
    if (
        selection["checkpoint_sha256"] != hashes["source/checkpoint.pt"]
        or selection["validation_sha256"] != hashes["previous/validation_metrics.tsv"]
    ):
        raise ValueError("Historical selection provenance changed")
    return source, meta, frame, selection, hashes


def set_partition(case, metadata, group):
    partition = metadata["partitions"][group]
    if metadata["test_used"] or partition["train_sha256"] != old.digest(
        case.path / "train.tsv"
    ):
        raise ValueError("Historical partition is not from the identical train split")
    head, tail = (
        torch.tensor(partition[k], dtype=torch.long) for k in ("head", "tail")
    )
    order = torch.cat((head, tail))
    if not torch.equal(order.sort().values, torch.arange(len(case.counts))):
        raise ValueError("Invalid historical partition")
    counts, threshold = case.counts[order], case.counts.sum() * metadata["pop_ratio"]
    if (
        (counts[1:] > counts[:-1]).any()
        or case.counts[head].sum() <= threshold
        or case.counts[head[:-1]].sum() > threshold
    ):
        raise ValueError("Historical partition violates the cumulative train rule")
    case.head, case.tail = head, tail


def compare_original(actual, expected, metrics=METRICS):
    a, b = (f.sort_values(KEYS) for f in (actual, expected))
    if a[KEYS].to_dict("records") != b[KEYS].to_dict("records"):
        raise ValueError("Original historical curve grid differs")
    np.testing.assert_allclose(
        a[metrics].to_numpy(float),
        b[metrics].to_numpy(float),
        rtol=1e-7,
        atol=1e-10,
        equal_nan=True,
    )


def completed_new_snapshot():
    """Verify completed outputs without invoking any inference or validation."""
    snapshot = {}
    for group, model in curves.GROUPS:
        for seed in curves.SEEDS:
            source, meta = curves.source_for(group, model, seed)
            name = f"{group}_{model}_s{seed}"
            for folder in ("runs", "cohorts/runs"):
                directory = NEW / folder / name
                audit = curves.read(directory / "complete.json")
                identity = audit["identity"]
                if (
                    identity["meta"] != meta
                    or identity["source"] != curves.source_hashes(source)
                    or identity["code"] != curves.code_hashes()
                    or audit["new_training"]
                ):
                    raise ValueError("Completed grid32 provenance changed")
                if folder == "runs":
                    if (
                        identity["runtime"] != curves.RUNTIME
                        or audit["test_used_for_steering_parameter_selection"]
                    ):
                        raise ValueError("Completed grid32 runtime/selection changed")
                elif (
                    not audit["selection_frozen_before_test"]
                    or audit["runtime"] != curves.RUNTIME
                ):
                    raise ValueError("Completed grid32 validation audit changed")
                for filename, expected in {
                    **audit["outputs"],
                    "complete.json": old.digest(directory / "complete.json"),
                }.items():
                    path = directory / filename
                    if old.digest(path) != expected:
                        raise ValueError("Completed grid32 output changed")
                    snapshot[str(path.relative_to(NEW))] = expected
    return snapshot


def code_hashes():
    return {**curves.code_hashes(), Path(__file__).name: old.digest(Path(__file__))}


def run_one(job):
    torch.set_num_threads(curves.THREADS)
    group, model, seed = job
    source, meta, historical, selection, inputs = source_for(*job)
    directory = OUT / "runs" / f"{group}_{model}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(
        meta=meta,
        source=curves.source_hashes(source),
        original_inputs=inputs,
        code=code_hashes(),
        runtime=curves.RUNTIME,
        configs=curves.temperature.curve_configs(),
        item_grids=curves.six.GRIDS if meta["split"] == "temporal" else {},
        original_partition_sha256=old.digest(MAC),
        canonical_partition_sha256=old.digest(NEW / "train_partitions.json"),
        historical_results_sha256=old.digest(
            curves.temperature.OUT / "all_results.tsv"
        ),
    )
    identity = json.loads(json.dumps(identity))
    if curves.check_cached(directory, identity):
        return
    started = time.monotonic()
    old.save_json(
        directory / "status.json", dict(stage="original_replay", pid=os.getpid())
    )
    case = curves.temperature.TemperatureCase(source)
    set_partition(case, curves.read(MAC), group)
    target = pd.read_csv(source / "test.tsv", sep="\t")
    with torch.no_grad():
        case.make_context("test", selection["kappa"])
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        ranks, moves, times = curves.study.recommend(
            case, identity["configs"], directory, "test"
        )
    curves.previous.check_rankings(case, ranks)
    np.testing.assert_array_equal(ranks["baseline"], independent)
    replayed = curves.temperature.check_replay(
        ranks, selection, curves.study.OUT / "runs" / source.name
    )
    original, _ = curves.study.evaluate_rankings(
        case, ranks, target, identity["configs"], moves, times
    )
    compare_original(original, historical)
    curves.temperature.check_previous_curves(original, source)
    original.to_csv(directory / "original_replay.tsv", sep="\t", index=False)
    old.save_json(
        directory / "status.json", dict(stage="common_partition", pid=os.getpid())
    )
    # User-side temperature scores do not use head/tail: reevaluate the SAME lists.
    curves.use_frozen_train_partition(case, group)
    canonical, _ = curves.study.evaluate_rankings(
        case, ranks, target, identity["configs"], moves, times
    )
    compare_original(
        canonical, original, metrics=["nDCG_binary", "ItemCoverage", "ARP", "Gini"]
    )
    np.testing.assert_array_equal(ranks["baseline"], independent)
    parts = [canonical.assign(family="temperature")]
    del ranks, moves, independent
    if meta["split"] == "temporal":
        old.save_json(
            directory / "status.json",
            dict(stage="canonical_item_curves", pid=os.getpid()),
        )
        with torch.no_grad():
            items = curves.previous.item_curves(case, target, directory)
        compare_original(
            items[items.method.eq("baseline")],
            canonical[canonical.method.eq("baseline")],
            metrics=list(old.RELATIVE),
        )
        parts.append(
            pd.concat(
                [
                    canonical[canonical.method.isin(("baseline", "residual"))],
                    items[~items.method.eq("baseline")],
                ],
                ignore_index=True,
            ).assign(family="six_methods")
        )
    result = curves.add_meta(pd.concat(parts, ignore_index=True), meta)
    result["epochs"], result["checkpoint_epoch"], result["run_id"] = (
        meta["epoch_budget"],
        case.state["epoch"],
        source.name,
    )
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result.to_csv(directory / "results.tsv", sep="\t", index=False)
    if source_for(*job)[4] != inputs:
        raise ValueError("Historical sources changed during evaluation")
    outputs = {
        p.name: old.digest(p)
        for p in directory.iterdir()
        if p.name not in ("complete.json", "status.json")
    }
    old.save_json(
        directory / "complete.json",
        dict(
            identity=identity,
            outputs=outputs,
            original_curves_replayed=True,
            selected_rankings_replayed=replayed,
            baseline_replayed=True,
            common_partition=True,
            temperature_lists_unchanged=True,
            no_seen_items=True,
            no_duplicates=True,
            new_training=False,
            new_parameter_selection=False,
            seconds=time.monotonic() - started,
        ),
    )
    old.save_json(directory / "status.json", dict(stage="complete"))
    print(
        "HARMONIZED",
        directory.name,
        round(time.monotonic() - started, 1),
        "seconds",
        flush=True,
    )


def finalize(snapshot):
    if completed_new_snapshot() != snapshot:
        raise ValueError("The 45 completed grid32 runs changed")
    jobs = [(g, m, s) for g, m in curves.GROUPS for s in curves.SEEDS]
    frames = []
    for job in jobs:
        directory = OUT / "runs" / f"{job[0]}_{job[1]}_s{job[2]}"
        audit = curves.read(directory / "complete.json")
        if (
            audit["new_training"]
            or not audit["original_curves_replayed"]
            or not audit["common_partition"]
            or audit["identity"]["code"] != code_hashes()
            or any(old.digest(directory / n) != h for n, h in audit["outputs"].items())
        ):
            raise ValueError("Incomplete harmonized historical run")
        frames.append(pd.read_csv(directory / "results.tsv", sep="\t"))
    pd.concat(frames, ignore_index=True).to_csv(
        OUT / "all_results.tsv", sep="\t", index=False
    )
    pd.concat(
        [
            pd.read_csv(NEW / "runs" / f"{g}_{m}_s{s}/results.tsv", sep="\t")
            for g, m, s in jobs
        ],
        ignore_index=True,
    ).to_csv(NEW / "all_results.tsv", sep="\t", index=False)
    old.save_json(
        OUT / "complete.json",
        dict(
            runs=45,
            historical_item_runs=30,
            new_runs_reused=45,
            new_training=False,
            runtime=curves.RUNTIME,
            completed_new_outputs=snapshot,
            historical_results_sha256=old.digest(OUT / "all_results.tsv"),
            new_results_sha256=old.digest(NEW / "all_results.tsv"),
            canonical_partition_sha256=old.digest(NEW / "train_partitions.json"),
            completed_at=time.time(),
        ),
    )


def load_bundle():
    complete = curves.read(OUT / "complete.json")
    if (
        complete["runs"] != 45
        or complete["historical_item_runs"] != 30
        or complete["new_runs_reused"] != 45
        or complete["new_training"]
        or complete["runtime"] != curves.RUNTIME
        or complete["completed_new_outputs"] != completed_new_snapshot()
        or complete["canonical_partition_sha256"]
        != old.digest(NEW / "train_partitions.json")
        or complete["historical_results_sha256"] != old.digest(OUT / "all_results.tsv")
        or complete["new_results_sha256"] != old.digest(NEW / "all_results.tsv")
    ):
        raise ValueError(
            "Incomplete historical harmonization or changed completed new outputs"
        )
    for group, model in curves.GROUPS:
        for seed in curves.SEEDS:
            source, meta, _, _, inputs = source_for(group, model, seed)
            directory = OUT / "runs" / f"{group}_{model}_s{seed}"
            audit = curves.read(directory / "complete.json")
            identity = audit["identity"]
            if (
                identity["meta"] != meta
                or identity["source"] != curves.source_hashes(source)
                or identity["original_inputs"] != inputs
                or identity["code"] != code_hashes()
                or identity["runtime"] != curves.RUNTIME
                or identity["original_partition_sha256"] != old.digest(MAC)
                or identity["canonical_partition_sha256"]
                != complete["canonical_partition_sha256"]
                or not audit["original_curves_replayed"]
                or audit["selected_rankings_replayed"] != 2
                or not audit["common_partition"]
                or not audit["temperature_lists_unchanged"]
                or audit["new_training"]
                or audit["new_parameter_selection"]
                or not audit["no_seen_items"]
                or not audit["no_duplicates"]
                or any(
                    old.digest(directory / n) != h for n, h in audit["outputs"].items()
                )
            ):
                raise ValueError("Historical harmonization provenance changed")
    return (
        pd.read_csv(NEW / "all_results.tsv", sep="\t"),
        pd.read_csv(OUT / "all_results.tsv", sep="\t"),
        complete,
    )


def stage():
    """Add only missing historical inputs to the inactive isolated workspace."""
    base = curves.BASELINES / "analysis_linux"
    ready = curves.read(base / "deployment_ready.json")
    deployment = Path(ready["stage"])
    original = curves.read(deployment / "deployment_manifest.json")
    if old.digest(deployment / "deployment_manifest.json") != ready["manifest_sha256"]:
        raise ValueError("Original isolated deployment manifest changed")
    inputs = {**original["files"], **original["grid32_links"]}
    files = {Path(__file__), MAC}
    for group, model in curves.GROUPS:
        for seed in curves.SEEDS:
            source, _, _, _, _ = source_for(group, model, seed)
            files.update(source / n for n in curves.source_hashes(source))
            previous = curves.study.OUT / "runs" / source.name
            files.update(
                previous / n
                for n in (
                    "selected.json",
                    "validation_metrics.tsv",
                    "test_metrics.tsv",
                    "test_recommendations.npz",
                )
            )
            files.add(curves.variants.OUT / "runs" / source.name / "results.tsv")
    known = {digest: name for name, digest in inputs.items()}
    additions, links = {}, {}
    for source in sorted(files):
        name, digest = str(source.relative_to(ROOT)), old.digest(source)
        if name in inputs and inputs[name] != digest:
            raise ValueError("An existing frozen deployment input changed")
        if name not in inputs:
            if digest in known:
                links[name] = known[digest]
            else:
                additions[name] = source
                known[digest] = name
            inputs[name] = digest
    manifest = dict(
        inputs=inputs,
        links=links,
        deployment=ready["remote_subdirectory"],
        runtime=curves.analysis_runtime("neo_cpu"),
        new_runs_reused=45,
        new_training=False,
    )
    version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    directory = base / f"historical_{version}"
    for name, source in additions.items():
        target = directory / "files" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and old.digest(target) != inputs[name]:
            raise ValueError("Staged historical input changed")
        if not target.exists():
            target.symlink_to(source)
    path = directory / "manifest.json"
    if path.exists() and curves.read(path) != manifest:
        raise ValueError("Historical manifest changed")
    old.save_json(path, manifest)
    (directory / "transfer_files.txt").write_text("\n".join(sorted(additions)) + "\n")
    state = dict(
        directory=str(directory),
        manifest_sha256=old.digest(path),
        deployment=ready["remote_subdirectory"],
        transferred_files=len(additions),
        linked_files=len(links),
        bytes=sum(p.stat().st_size for p in additions.values()),
        phase="prepared_not_launched",
        new_runs_reused=45,
        new_training=False,
    )
    old.save_json(base / "historical_ready.json", state)
    print(json.dumps(state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if (
        platform.system() != "Linux"
        or curves.RUNTIME != curves.analysis_runtime("neo_cpu")
    ):
        raise ValueError("Historical continuation runs only on the Linux CPU runtime")
    manifest = curves.read(args.manifest)
    if (
        manifest["runtime"] != curves.RUNTIME
        or manifest["new_training"]
        or manifest["new_runs_reused"] != 45
    ):
        raise ValueError("Unexpected historical continuation manifest")
    for name, source in manifest["links"].items():
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in (name, source)):
            raise ValueError("Historical link outside the workspace")
        target = ROOT / name
        if old.digest(ROOT / source) != manifest["inputs"][name]:
            raise ValueError("Historical link source changed")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(ROOT / source)
    for name, expected in manifest["inputs"].items():
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or old.digest(ROOT / name) != expected
        ):
            raise ValueError(f"Historical payload hash differs: {name}")
    curves.configure_cpu()
    os.setpriority(os.PRIO_PROCESS, 0, 10)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = completed_new_snapshot()
        old.save_json(OUT / "preserved_new_runs.json", snapshot)
        jobs = [(g, m, s) for g, m in curves.GROUPS for s in curves.SEEDS]
        state = dict(
            pid=os.getpid(),
            stage="historical_only",
            runtime=curves.RUNTIME,
            jobs=jobs,
            workers=2,
            new_runs_reused=45,
            new_training=False,
            manifest_sha256=old.digest(args.manifest),
        )
        old.save_json(OUT / "execution_plan.json", state)
        try:
            with ProcessPoolExecutor(
                max_workers=2,
                mp_context=get_context("spawn"),
                initializer=curves.configure_cpu,
            ) as pool:
                list(pool.map(run_one, jobs))
            finalize(snapshot)
            state["stage"] = "complete"
        except Exception as error:
            state.update(stage="failed", error=repr(error))
            raise
        finally:
            state["finished_at"] = time.time()
            old.save_json(OUT / "execution_status.json", state)


if __name__ == "__main__":
    if os.sys.argv[1:] == ["--stage"]:
        if platform.system() != "Darwin":
            raise ValueError("Stage only from the collected Mac sources")
        stage()
    else:
        main()
