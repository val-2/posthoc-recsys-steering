#!/usr/bin/env python3
"""Paired WarpRec tests of frozen steering curves, with no training or selection.

Saved ranking blocks are passed to WarpRec's metric update API. Binary ground
truth is compacted to at most 20 positives per user only for the ideal DCG;
actual recommended-item relevance is looked up in the unchanged sparse test set.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch

from scripts.common.statistics import (  # noqa: F401  (re-exported)
    K,
    METRICS,
    NATIVE,
    SEEDS,
    RankingMetrics,
    canonical,
    correct,
    paired_rows,
    read,
    save,
    sha,
    table,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/steering/paired_statistics_20261101"
ALPHAS = [0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
TEMPS = {
    "residual_t05": 0.5,
    "residual": 1.0,
    "residual_t15": 1.5,
    "residual_t2": 2.0,
    "residual_t25": 2.5,
    "residual_t3": 3.0,
    "residual_t4": 4.0,
    "residual_uniform": None,
}

def prepare(checkpoint_root):
    """Write the job plan; checkpoint_root holds the training workspaces."""
    checkpoint_root = str(Path(checkpoint_root)) + "/"
    base = ROOT / "experiments/steering"
    old = read(base / "norms_popdcl_gpu_20261030/plan.json")
    plans = {(p["group"], p["base_model"]): p for p in old["plans"]}
    partitions = read(base / "grid32_report_curves_linux/train_partitions.json")[
        "partitions"
    ]
    jobs = []
    sources = {}

    def add(job, frame, paths):
        job["id"] = f"{job['group']}_{job['model']}_{job['loss']}_s{job['seed']}"
        frame = frame.copy()
        frame["config"] = [canonical(m, a) for m, a in zip(frame.method, frame.alpha)]
        # Same baseline and original residual occur in several plotted families.
        cols = ["config", "top_k", *METRICS]
        for _, rows in frame.groupby(["config", "top_k"]):
            assert np.allclose(
                rows[METRICS],
                rows.iloc[0][METRICS].to_numpy(float),
                rtol=1e-12,
                atol=1e-12,
            )
        frame = (
            frame[cols]
            .drop_duplicates(["config", "top_k"])
            .sort_values(["config", "top_k"])
        )
        assert set(frame.top_k) == set(K)
        assert not frame.duplicated(["config", "top_k"]).any()
        job["configs"] = sorted(set(frame.config) - {"baseline"})
        path = OUT / "references" / f"{job['id']}.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, sep="\t", index=False)
        job["reference"] = str(path.relative_to(OUT))
        job["reference_sha256"] = sha(path)
        for p in paths:
            sources[str(p.relative_to(ROOT))] = sha(p)
        jobs.append(job)

    for diag in old["diagnostics"]:
        group, model, loss, seed = (diag[k] for k in ("group", "model", "loss", "seed"))
        p = plans[(group, model)]
        job = dict(
            group=group,
            model="mf" if model == "bpr" else model,
            loss=loss,
            seed=seed,
            checkpoint=diag["checkpoint"],
            checkpoint_sha256=diag["checkpoint_sha256"],
            source=p["source"],
            inputs=p["inputs"],
            shape=p["shape"],
            partition=p["partition"],
        )
        if loss == "softmax":
            name = "mf_softmax" if model == "bpr" else "lightgcn_softmax"
            folder = base / "softmax_grid32_gpu/analysis" / group / name / f"s{seed}"
            receipt = read(folder / "complete.json")
            job.update(
                kind="saved",
                ranking=checkpoint_root
                + f"tesi-softmax-grid32-gpu-20261027/workspace/experiments/steering/softmax_grid32_gpu/rankings/{group}/{name}/s{seed}.npz",
                ranking_sha256=receipt["ranking_sha256"],
            )
            frame = table(folder / "results.tsv")
            files = [folder / "results.tsv", folder / "complete.json"]
        else:
            folder = (
                base / "grid32_report_curves_linux/runs" / f"{group}_{model}_s{seed}"
            )
            receipt = read(folder / "complete.json")
            assert (
                receipt["identity"]["source"]["checkpoint.pt"]
                == job["checkpoint_sha256"]
            )
            job.update(
                kind="legacy",
                source=str(Path(job["checkpoint"]).parent),
                partition=partitions[group],
                kappa=read(
                    base
                    / "grid32_report_curves_linux/cohorts/runs"
                    / folder.name
                    / "selection.json"
                )["kappa"],
            )
            job["kernel_dir"] = (
                checkpoint_root
                + "tesi-backbone-search/experiments/steering/grid32_backbone_search/analysis_linux/deployment_497753a0455e/workspace/scripts"
            )
            frame = table(folder / "results.tsv")
            files = [folder / "results.tsv", folder / "complete.json"]
            if group == "lastfm_provided":
                f = (
                    base
                    / "grid32_report_curves_linux/lastfm_six_methods_extension/new_mac"
                    / folder.name
                    / "results.tsv"
                )
                frame = pd.concat([frame, table(f)], ignore_index=True)
                files.append(f)
                job["local_item_source"] = str(
                    Path("experiments") / job["checkpoint"].split("/experiments/", 1)[1]
                )
        add(job, frame, files)
    for group in old["popdcl_groups"]:
        p = plans[(group, "lightgcn")]
        selection = read(
            base / "norms_popdcl_gpu_20261030/groups" / group / "selection.json"
        )
        for seed in SEEDS:
            folder = base / "norms_popdcl_gpu_20261030/analysis" / group / f"s{seed}"
            receipt = read(folder / "complete.json")
            checkpoint = (
                checkpoint_root
                + f"tesi-norms-popdcl-20261030/workspace/experiments/steering/norms_popdcl_gpu_20261030/fits/{group}/t{selection['index']:02d}_s{seed}/checkpoint.pt"
            )
            job = dict(
                group=group,
                model="lightgcn",
                loss="popdcl",
                seed=seed,
                kind="saved",
                checkpoint=checkpoint,
                checkpoint_sha256=receipt["identity"]["checkpoint_sha256"],
                source=p["source"],
                inputs=p["inputs"],
                shape=p["shape"],
                partition=p["partition"],
                ranking=str(
                    Path(checkpoint).parents[3]
                    / "analysis"
                    / group
                    / f"s{seed}"
                    / "rankings.npz"
                ),
                ranking_sha256=receipt["ranking_sha256"],
            )
            add(
                job,
                table(folder / "results.tsv"),
                [folder / "results.tsv", folder / "complete.json"],
            )
    pilot = base / "sasrec_gpu_pilot"
    p = read(pilot / "plan.json")
    for loss, selected in read(pilot / "selection.json").items():
        checkpoint = (
            checkpoint_root
            + "tesi-sasrec-gpu-20261028/workspace/"
            + selected["path"]
            + "/checkpoint.pt"
        )
        receipt = read(ROOT / selected["path"] / "complete.json")
        job = dict(
            group="ml100k_temporal",
            model="sasrec",
            loss=loss,
            seed=42,
            kind="sasrec",
            checkpoint=checkpoint,
            checkpoint_sha256=receipt["outputs"]["checkpoint.pt"],
            source=checkpoint_root + "tesi-sasrec-gpu-20261028/workspace/" + p["source"],
            inputs=p["inputs"],
            shape=p["shape"],
            partition=p["partition"],
        )
        fs = [
            pilot / "six_method_sweep/results.tsv",
            pilot / "temperature_sweep/results.tsv",
        ]
        f = pd.concat([table(x) for x in fs], ignore_index=True)
        add(job, f[f.loss.eq(loss)], fs)
    assert len(jobs) == 112 and len({j["id"] for j in jobs}) == 112
    plan = dict(
        protocol_sha256=sha(OUT / "protocol.json"),
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        jobs=jobs,
        sources=sources,
        missing_grid="MF-BPR MovieLens100K global: historical five item-control curves absent; temperature/residual curves included",
        framework_commit="2653c2e56d972debe5bd6cfd4e9a92ec43507162",
    )
    save(OUT / "plan.json", plan)
    print(
        "Prepared",
        len(jobs),
        "checkpoints;",
        sum(len(j["configs"]) for j in jobs),
        "nonzero configurations",
    )


def extract(job):
    path = OUT / "users" / f"{job['id']}.npz"
    done = path.with_suffix(".json")
    identity = dict(
        job=job, code_sha256=sha(__file__), plan_sha256=sha(OUT / "plan.json")
    )
    if done.exists():
        audit = read(done)
        assert audit["identity"] == identity and sha(path) == audit["users_sha256"]
        return
    assert sha(job["checkpoint"]) == job["checkpoint_sha256"]
    frames = {
        name: table(Path(job["source"]) / f"{name}.tsv") for name in job["inputs"]
    }
    for name, digest in job["inputs"].items():
        assert sha(Path(job["source"]) / f"{name}.tsv") == digest
    evaluator = RankingMetrics(
        frames["train"],
        frames["test"],
        frames["validation"],
        job["shape"],
        job["partition"],
    )
    refs = table(OUT / job["reference"])
    assert sha(OUT / job["reference"]) == job["reference_sha256"]
    rankpath = Path(job.get("ranking", OUT / "rankings" / f"{job['id']}.npz"))
    if job["kind"] == "saved":
        assert sha(rankpath) == job["ranking_sha256"]
    values = {}
    checks = []
    with np.load(rankpath, allow_pickle=False) as ranks:
        aliases = {
            canonical(
                key.rsplit("/", 1)[-1].split(":")[0], float(key.split(":")[-1])
            ): key
            for key in ranks.files
            if ":" in key
        }
        aliases["baseline"] = "baseline"
        for config in ["baseline", *job["configs"]]:
            selected_ranks = ranks[aliases[config]]
            array = evaluator.evaluate(selected_ranks)
            assert np.isfinite(array[:, :, evaluator.valid]).all()
            values[config] = array
            reference = refs[refs.config.eq(config)].set_index("top_k")
            for i, k in enumerate(K):
                observed = np.nanmean(array[i], axis=1)
                expected = reference.loc[k, METRICS].to_numpy(float)
                # Legacy tables include FP32 aggregate rounding; record the exact error.
                good = np.isclose(observed, expected, rtol=1e-7, atol=1e-10)
                native_good = good.copy()
                replayed = observed.copy()
                if job["kind"] == "legacy":
                    counts = np.asarray(evaluator.train.sum(0)).ravel()
                    recommended = selected_ranks[evaluator.valid.numpy(), :k]
                    exact = float(counts[recommended].mean())
                    np.testing.assert_allclose(
                        observed[2], exact, rtol=1e-12, atol=1e-12
                    )
                    # Replay the original NumPy float32 aggregate solely as a
                    # compatibility check; statistics keep native FP64 users.
                    replayed[2] = float(
                        np.maximum(counts.astype(np.float32)[recommended], 1).mean()
                    )
                    good[2] = np.isclose(
                        replayed[2], expected[2], rtol=1e-7, atol=1e-10
                    )
                checks.extend(
                    dict(
                        config=config,
                        top_k=k,
                        metric=m,
                        observed=float(a),
                        reference=float(b),
                        passed=bool(ok),
                        native_within_tolerance=bool(native_ok),
                        original_aggregation_replay=float(old),
                        absolute_error=float(abs(a - b)),
                    )
                    for m, a, b, ok, native_ok, old in zip(
                        METRICS, observed, expected, good, native_good, replayed
                    )
                )
                if not good.all():
                    raise ValueError(
                        f"Reference replay failed {job['id']} {config} {k}: {observed - expected}"
                    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    save(
        done,
        dict(
            passed=True,
            identity=identity,
            users_sha256=sha(path),
            ranking_sha256=sha(rankpath),
            source_inputs_unchanged=all(
                sha(Path(job["source"]) / f"{n}.tsv") == h
                for n, h in job["inputs"].items()
            ),
            n_users=int(evaluator.valid.sum()),
            replayed_metric_values=len(checks),
            max_replay_absolute_error=max(c["absolute_error"] for c in checks),
        ),
    )
    pd.DataFrame(checks).to_csv(path.with_suffix(".replay.tsv"), sep="\t", index=False)
    print("EXTRACTED", job["id"], len(values), "rankings", flush=True)


def finish(ready_only=False):
    plan = read(OUT / "plan.json")
    rows = []
    main = []
    configs = []
    groups = {}
    for job in plan["jobs"]:
        groups.setdefault(tuple(job[k] for k in ("group", "model", "loss")), []).append(
            job
        )
    for (group, model, loss), jobs in sorted(groups.items()):
        seeds = [j["seed"] for j in jobs]
        assert sorted(seeds) == sorted(SEEDS) or (model == "sasrec" and seeds == [42])
        assert all(j["configs"] == jobs[0]["configs"] for j in jobs)
        if not all((OUT / "users" / f"{j['id']}.json").exists() for j in jobs):
            if ready_only:
                continue
            raise ValueError(f"Missing checkpoint metrics: {group} {model} {loss}")
        cache = OUT / "raw_cases" / f"{group}_{model}_{loss}"
        cached = cache.with_suffix(".json")
        inputs = {
            j["id"]: read(OUT / "users" / f"{j['id']}.json")["users_sha256"]
            for j in jobs
        }
        if cached.exists():
            audit = read(cached)
            assert audit["inputs"] == inputs
            for suffix, digest in audit["outputs"].items():
                assert sha(cache.with_suffix(suffix)) == digest
            rows.extend(table(cache.with_suffix(".checkpoint.tsv")).to_dict("records"))
            main.extend(table(cache.with_suffix(".mean.tsv")).to_dict("records"))
            continue
        start_rows, start_main = len(rows), len(main)
        sums = {}
        seed_effects = {}
        for job in jobs:
            path = OUT / "users" / f"{job['id']}.npz"
            receipt = read(path.with_suffix(".json"))
            assert (
                receipt["passed"]
                and receipt["identity"]["job"] == job
                and sha(path) == receipt["users_sha256"]
            )
            with np.load(path, allow_pickle=False) as arrays:
                baseline = arrays["baseline"]
                for config in ["baseline", *job["configs"]]:
                    values = arrays[config]
                    sums[config] = sums.get(config, 0) + values
                    if config == "baseline":
                        continue
                    method, alpha = config.split(":")
                    meta = dict(
                        group=group,
                        model=model,
                        loss=loss,
                        seed=job["seed"],
                        config=config,
                        method=method,
                        alpha=float(alpha),
                    )
                    current = paired_rows(baseline, values, meta)
                    rows.extend(current)
                    seed_effects.setdefault(config, []).append(
                        [r["benefit"] for r in current]
                    )
        for config in jobs[0]["configs"]:
            method, alpha = config.split(":")
            meta = dict(
                group=group,
                model=model,
                loss=loss,
                seeds=len(jobs),
                config=config,
                method=method,
                alpha=float(alpha),
            )
            current = paired_rows(
                sums["baseline"] / len(jobs), sums[config] / len(jobs), meta
            )
            effects = np.array(seed_effects[config])
            for i, row in enumerate(current):
                row["seeds_positive"] = int((effects[:, i] > 0).sum())
                row["seed_delta_min"] = float(effects[:, i].min())
                row["seed_delta_max"] = float(effects[:, i].max())
                main.append(row)
        cache.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows[start_rows:]).to_csv(
            cache.with_suffix(".checkpoint.tsv"), sep="\t", index=False
        )
        pd.DataFrame(main[start_main:]).to_csv(
            cache.with_suffix(".mean.tsv"), sep="\t", index=False
        )
        save(
            cached,
            dict(
                inputs=inputs,
                code_sha256=sha(__file__),
                uncorrected=True,
                outputs={
                    s: sha(cache.with_suffix(s))
                    for s in (".checkpoint.tsv", ".mean.tsv")
                },
            ),
        )
        print("TESTED", group, model, loss, flush=True)
    if ready_only:
        print(
            "RAW_TESTS_READY",
            len(main),
            "primary rows; global correction awaits all cases",
            flush=True,
        )
        return
    per_seed = correct(pd.DataFrame(rows))
    primary = correct(pd.DataFrame(main))
    per_seed.to_csv(OUT / "per_checkpoint_tests.tsv", sep="\t", index=False)
    primary.to_csv(OUT / "seed_mean_tests.tsv", sep="\t", index=False)
    save(
        OUT / "complete.json",
        dict(
            passed=True,
            checkpoints=len(plan["jobs"]),
            cases=24,
            primary_tests=len(primary),
            checkpoint_tests=len(per_seed),
            no_training=True,
            no_test_selection=True,
            protocol_sha256=sha(OUT / "protocol.json"),
            plan_sha256=sha(OUT / "plan.json"),
            completed_utc=datetime.now(timezone.utc).isoformat(),
            outputs={
                p: sha(OUT / p)
                for p in ["per_checkpoint_tests.tsv", "seed_mean_tests.tsv"]
            },
        ),
    )
    print("COMPLETE", len(primary), len(per_seed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["prepare", "extract", "prepare-tests", "finish"]
    )
    parser.add_argument("--job")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="folder with the training workspaces (required by prepare)",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.mode == "prepare":
        if args.checkpoint_root is None:
            parser.error("prepare needs --checkpoint-root")
        prepare(args.checkpoint_root)
    elif args.mode in ("finish", "prepare-tests"):
        finish(ready_only=args.mode == "prepare-tests")
    else:
        extract(next(j for j in read(OUT / "plan.json")["jobs"] if j["id"] == args.job))
