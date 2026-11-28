#!/usr/bin/env python3
"""Train-only cohorts on frozen tuned models; validation selection before test.

Reuse the original residual and sparse evaluator, with APLT-priority selection.
See the experiment
README for the hypothesis, frozen protocol and interpretation of non-intervention.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.steering import refresh_matched_report_curves as matched
from scripts.analysis import run_popularity_decile_exposure as groups
from scripts.analysis import analyze_train_exposure_alignment as alignment

ROOT = matched.ROOT
LEGACY = ROOT / "experiments/steering/optimized_residual_user_groups"
OUT = LEGACY / "aplt_priority"
study, old = matched.study, matched.old
GROUPS = matched.previous.GROUPS
COHORTS = ("niche", "intermediate", "mainstream")
MODULES = (__file__, *matched.MODULES, groups.__file__, alignment.__file__)


def configs():
    return {
        "baseline": dict(method="baseline", alpha=0.0),
        **{f"residual:{a:g}": dict(method="residual", alpha=a) for a in study.ALPHAS},
    }


def select_alpha(validation, grid):
    """Maximize APLT under exact validation binary nDCG non-inferiority.

    Coverage is a tie-break, not an admissibility constraint. Keep baseline if
    no positive step improves APLT; no test metric or cohort enters this rule.
    """
    top = validation[validation.top_k.eq(10)]
    if top.config.duplicated().any() or set(top.config) != set(grid):
        raise ValueError("Incomplete or duplicated validation grid")
    if (
        not np.isfinite(top[["nDCG_binary", "APLT", "ItemCoverage", "alpha"]])
        .all()
        .all()
    ):
        raise ValueError("Nonfinite validation selection metric")
    base = top[top.config.eq("baseline")].iloc[0]
    good = top[
        top.method.eq("residual")
        & top.nDCG_binary.ge(base.nDCG_binary)
        & top.APLT.gt(base.APLT)
    ]
    selected = {"baseline": grid["baseline"]}
    if len(good):
        win = good.sort_values(
            ["APLT", "ItemCoverage", "nDCG_binary", "alpha"],
            ascending=[False, False, False, True],
            kind="stable",
        ).iloc[0]
        key = str(win["config"])
        selected[key] = {**grid[key], "validation_aplt_improvement": True}
    else:
        win = base
        key = "residual:noop"
        selected[key] = dict(
            method="residual", alpha=0.0, noop=True, validation_aplt_improvement=False
        )
    decision = dict(
        method="residual",
        criterion="max_aplt_no_ndcg_loss",
        selected=key,
        feasible=bool(len(good)),
        validation_ndcg=float(win.nDCG_binary),
        validation_aplt=float(win.APLT),
        validation_coverage=float(win.ItemCoverage),
        baseline_ndcg=float(base.nDCG_binary),
        baseline_aplt=float(base.APLT),
    )
    return selected, [decision]


def frozen_validation(name, meta, sources):
    """Reuse the entire pre-existing validation sweep after verifying its audit."""
    directory = LEGACY / "runs" / name
    audit = matched.read(directory / "complete.json")
    selection = matched.read(directory / "selection.json")
    if (
        audit["identity"]["meta"] != meta
        or audit["identity"]["source"] != sources
        or selection["test_used"]
    ):
        raise ValueError("Validation source uses different frozen inputs")
    for filename, digest in audit["identity"]["code"].items():
        source = (
            LEGACY / "legacy_max_ndcg_scripts" / filename
            if filename == Path(__file__).name
            else script_path(filename)
        )
        if old.digest(source) != digest:
            raise ValueError("Original validation calculation code differs")
    path = directory / "validation_metrics.tsv"
    digest = old.digest(path)
    if (
        digest != audit["outputs"]["validation_metrics.tsv"]
        or digest != selection["validation_sha256"]
    ):
        raise ValueError("Frozen validation sweep changed")
    return (
        pd.read_csv(path, sep="\t", float_precision="round_trip"),
        selection["kappa"],
        dict(
            path=str(path.relative_to(ROOT)),
            sha256=digest,
            audit_sha256=old.digest(directory / "complete.json"),
        ),
    )


def cohort_metrics(case, target, ranks, selected_key, moves):
    contexts = {
        k: study.sparse_eval_context(target, *case.shape, top_k=k) for k in (10, 20)
    }
    valid = contexts[10]["valid"]
    np.testing.assert_array_equal(valid, contexts[20]["valid"])
    tail = np.zeros(case.shape[1], dtype=bool)
    tail[case.tail.numpy()] = True
    profiles = groups.user_profile_groups(case.train, case.counts.numpy(), valid, tail)
    masks = {
        "all": np.ones(len(valid), dtype=bool),
        **{name: profiles.user_group.eq(name).to_numpy() for name in COHORTS},
    }
    np.testing.assert_array_equal(sum(masks[n] for n in COHORTS), np.ones(len(valid)))
    deciles, definitions = groups.popularity_deciles(case.counts.numpy())
    definitions["n_long_tail_items"] = [
        int(tail[deciles == d].sum()) for d in range(1, 11)
    ]
    personal = np.zeros((case.shape[0], 10))
    np.add.at(personal, (case.train.uidx.to_numpy(), deciles[case.train.iidx] - 1), 1)
    personal = 100 * personal / personal.sum(1, keepdims=True)
    rows, exposures, checks = [], [], []
    for k, context in contexts.items():
        before, after = (ranks[key][valid, :k] for key in ("baseline", selected_key))
        changed = k - (after[:, :, None] == before[:, None, :]).any(2).sum(1)
        for name, mask in masks.items():
            ctx = groups.subset_context(context, mask)
            user_ids = valid[mask]
            metric = lambda rec: study.corrected_metrics_sparse(
                torch.from_numpy(rec[mask].astype(np.int64)),
                ctx,
                case.counts,
                case.head,
                case.tail,
                *case.shape,
            )
            base, steered = metric(before), metric(after)
            history = alignment.history_counts(case.train, user_ids, deciles)
            h = alignment.percentage_distribution(history)
            b, a = (
                alignment.percentage_distribution(groups.exposure(rec[mask], deciles))
                for rec in (before, after)
            )
            record = dict(
                cohort=name,
                top_k=k,
                n_users=int(mask.sum()),
                changed_items=float(changed[mask].mean()),
                changed_users_pct=float(100 * (changed[mask] > 0).mean()),
                relative_move=float(moves[selected_key][valid][mask].mean()),
                tv_before_pp=alignment.total_variation_pp(h, b),
                tv_after_pp=alignment.total_variation_pp(h, a),
                train_tail_pct=float(
                    100
                    * tail[
                        case.train.loc[case.train.uidx.isin(user_ids), "iidx"]
                    ].mean()
                ),
                **{f"before_{m}": v for m, v in base.items()},
                **{f"after_{m}": v for m, v in steered.items()},
            )
            for label, rec in (("before", before[mask]), ("after", after[mask])):
                counts = np.bincount(
                    (np.arange(mask.sum())[:, None] * 10 + deciles[rec] - 1).ravel(),
                    minlength=int(mask.sum()) * 10,
                ).reshape(-1, 10)
                record[f"personal_tv_{label}_pp"] = float(
                    np.abs(personal[user_ids] - 100 * counts / k).sum(1).mean() / 2
                )
            for m, key in old.RELATIVE.items():
                sign = -1 if key.endswith("reduction_pct") else 1
                record[key] = (
                    float(sign * 100 * (steered[m] / base[m] - 1))
                    if base[m]
                    else np.nan
                )
            record["aplt_change_pp"] = 100 * (steered["APLT"] - base["APLT"])
            record["tv_improvement_pp"] = record["tv_before_pp"] - record["tv_after_pp"]
            record["personal_tv_improvement_pp"] = (
                record["personal_tv_before_pp"] - record["personal_tv_after_pp"]
            )
            rows.append(record)
            bc, ac = (groups.exposure(rec[mask], deciles) for rec in (before, after))
            assert bc.sum() == ac.sum() == int(mask.sum()) * k
            exposures.extend(
                dict(
                    cohort=name,
                    top_k=k,
                    decile=d,
                    n_users=int(mask.sum()),
                    train_interactions=int(history[d - 1]),
                    baseline_positions=int(bc[d - 1]),
                    steered_positions=int(ac[d - 1]),
                    train_share_pct=h[d - 1],
                    baseline_share_pct=b[d - 1],
                    steered_share_pct=a[d - 1],
                )
                for d in range(1, 11)
            )
        current = pd.DataFrame(rows[-4:]).set_index("cohort")
        for label in ("before", "after"):
            for m in ("nDCG_binary", "nDCG", "APLT", "ARP", "Recall", "HitRate"):
                weighted = sum(
                    current.loc[n, "n_users"] * current.loc[n, f"{label}_{m}"]
                    for n in COHORTS
                ) / len(valid)
                np.testing.assert_allclose(
                    weighted, current.loc["all", f"{label}_{m}"], rtol=1e-6, atol=1e-12
                )
        hist = pd.DataFrame(exposures[-40:])
        for column in ("train_interactions", "baseline_positions", "steered_positions"):
            np.testing.assert_array_equal(
                hist[hist.cohort.isin(COHORTS)].groupby("decile")[column].sum(),
                hist[hist.cohort.eq("all")][column],
            )
        checks.append(
            dict(top_k=k, metric_recomposition=True, exposure_conservation=True)
        )
    return pd.DataFrame(rows), pd.DataFrame(exposures), profiles, definitions, checks


def run_one(job):
    torch.set_num_threads(2)
    started = time.monotonic()
    group, model, seed = job
    path, meta = matched.source_for(*job)
    destination = OUT / "runs" / f"{group}_{model}_s{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    sources = {
        name: old.digest(path / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    validation, kappa, provenance = frozen_validation(destination.name, meta, sources)
    identity = dict(
        meta=meta,
        source=sources,
        validation_source=provenance,
        code={Path(name).name: old.digest(Path(name)) for name in MODULES},
        protocol_sha256=old.digest(OUT / "README.md"),
        partitions_sha256=old.digest(matched.OUT / "train_partitions.json"),
    )
    identity = json.loads(json.dumps(identity))
    completed = destination / "complete.json"
    if completed.exists():
        audit = matched.read(completed)
        if audit["identity"] != identity or any(
            old.digest(destination / n) != h for n, h in audit["outputs"].items()
        ):
            raise ValueError("Cached cohort analysis changed")
        return
    grid = configs()
    validation.to_csv(destination / "validation_metrics.tsv", sep="\t", index=False)
    selected, decisions = select_alpha(validation, grid)
    key = next(k for k in selected if k != "baseline")
    selection = dict(
        configs=selected,
        decisions=decisions,
        kappa=kappa,
        test_used=False,
        validation_sha256=old.digest(destination / "validation_metrics.tsv"),
        saved_at=time.time(),
    )
    old.save_json(destination / "selection.json", selection)
    selection_hash = old.digest(destination / "selection.json")
    old.save_json(destination / "status.json", dict(stage="test", pid=os.getpid()))
    case = study.Case(path)
    matched.use_frozen_train_partition(case, group)
    with torch.no_grad():
        case.make_context("test", kappa)
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        ranks, moves, times = study.recommend(case, selected, destination, "test")
    matched.previous.check_rankings(case, ranks)
    np.testing.assert_array_equal(independent, ranks["baseline"])
    with np.load(
        matched.OUT / "runs" / destination.name / "baseline_recommendations.npz"
    ) as archive:
        np.testing.assert_array_equal(ranks["baseline"], archive["baseline"])
    target = pd.read_csv(path / "test.tsv", sep="\t")
    frame, _ = study.evaluate_rankings(case, ranks, target, selected, moves, times)
    matched.verify_baseline(frame, *job)
    previous = pd.read_csv(
        matched.OUT / "runs" / destination.name / "results.tsv", sep="\t"
    )
    for cutoff in (10, 20):
        actual = frame[frame.config.eq(key) & frame.top_k.eq(cutoff)].iloc[0]
        method = "baseline" if selected[key].get("noop") else "residual"
        reference = previous[
            previous.method.eq(method)
            & previous.alpha.eq(selected[key]["alpha"])
            & previous.top_k.eq(cutoff)
        ].iloc[0]
        np.testing.assert_allclose(
            actual[list(old.RELATIVE)].astype(float),
            reference[list(old.RELATIVE)].astype(float),
            rtol=1e-7,
            atol=1e-10,
        )
    metrics, exposure, profiles, definitions, checks = cohort_metrics(
        case, target, ranks, key, moves
    )
    for table in (frame, metrics, exposure, profiles, definitions):
        for field, value in meta.items():
            if field != "hyperparameters":
                table[field] = value
    for name, table in (
        ("test_metrics", frame),
        ("group_metrics", metrics),
        ("decile_exposure", exposure),
        ("user_profiles", profiles),
        ("item_deciles", definitions),
    ):
        table.to_csv(destination / f"{name}.tsv", sep="\t", index=False)
    np.savez_compressed(
        destination / "rankings.npz", baseline=ranks["baseline"], steered=ranks[key]
    )
    assert old.digest(destination / "selection.json") == selection_hash
    assert all(old.digest(path / n) == h for n, h in identity["source"].items())
    outputs = {
        p.name: old.digest(p)
        for p in destination.iterdir()
        if p.name not in ("complete.json", "status.json")
    }
    old.save_json(
        completed,
        dict(
            identity=identity,
            outputs=outputs,
            selected_config=selected[key],
            selection_sha256=selection_hash,
            selection_frozen_before_test=True,
            checks=checks,
            baseline_replayed=True,
            residual_curve_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            new_training=False,
            device="cpu",
            system=platform.system(),
            seconds=time.monotonic() - started,
        ),
    )
    old.save_json(destination / "status.json", dict(stage="complete"))
    print(
        "COMPLETE",
        destination.name,
        "alpha",
        selected[key]["alpha"],
        round(time.monotonic() - started, 1),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--group", choices=sorted({g for g, _ in GROUPS}))
    parser.add_argument("--seed", type=int, choices=matched.SEEDS)
    args = parser.parse_args()
    jobs = [
        (g, m, s)
        for g, m in GROUPS
        for s in matched.SEEDS
        if (not args.group or args.group == g) and (not args.seed or args.seed == s)
    ]
    old.save_json(
        OUT / "execution_plan.json",
        dict(
            jobs=jobs,
            workers=args.workers,
            threads=2,
            device="cpu",
            new_training=False,
            pid=os.getpid(),
            system=platform.system(),
        ),
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
