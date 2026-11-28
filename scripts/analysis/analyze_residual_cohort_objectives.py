#!/usr/bin/env python3
"""WarpRec evaluation of frozen APLT/no-loss and nDCG-first cohort selections.

The normal path reuses saved rankings and selections, with framework metrics
and thesis-owned exposure/disparity analysis. --replay-historical additionally
requires agreement with the old results. The original search is retained
behind --legacy-search; its exact source is archived for historical audits.
"""

from pathlib import Path
import argparse
import runpy
import sys
import json

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.steering import refresh_grid32_report_curves as frozen
from scripts.analysis import analyze_optimized_residual_groups as cohorts

ROOT = frozen.ROOT
OUT = ROOT / "experiments/steering/residual_cohort_objectives"
LEGACY = ROOT / "experiments/steering/grid32_report_curves_linux"
POLICIES = ("aplt", "ndcg")
DENOMINATOR = 20000
MAX_TICK = 16000
STEPS = (100, 10, 1)  # 0.005, 0.0005, 0.00005, without float-key drift.
PROTOCOL = dict(
    version=1,
    policies=list(POLICIES),
    domain=[0.0, 0.8],
    denominator=DENOMINATOR,
    steps=list(STEPS),
    best_points=5,
    top_k=10,
    validation_global=True,
    cohort_selection=False,
    test_selection=False,
    new_training=False,
)
METRICS = ("nDCG_binary", "APLT", "ARP", "ItemCoverage", "Gini", "PopREO")
MIGRATION_OUT = ROOT / "experiments/framework/warprec_analysis_migration"
EVALUATION_OUT = ROOT / "experiments/framework/warprec_evaluation"
LEGACY_RUNNER = MIGRATION_OUT / "legacy_scripts" / Path(__file__).name


def ranked_points(frame, policy):
    """Exact lexicographic comparisons; never introduce a loss tolerance."""
    if policy not in POLICIES:
        raise ValueError("Unknown selection policy")
    if frame.tick.duplicated().any() or not frame.tick.eq(0).any():
        raise ValueError("Missing baseline or duplicated alpha")
    if not np.isfinite(frame[["nDCG_binary", "APLT"]]).all().all():
        raise ValueError("Nonfinite selection metric")
    base = frame[frame.tick.eq(0)].iloc[0]
    if policy == "aplt":
        eligible = frame[
            frame.nDCG_binary.ge(base.nDCG_binary) & frame.APLT.gt(base.APLT)
        ]
        if eligible.empty:
            return frame[frame.tick.eq(0)]
        columns = ["APLT", "nDCG_binary", "tick"]
    else:
        eligible = frame
        columns = ["nDCG_binary", "APLT", "tick"]
    return eligible.sort_values(columns, ascending=[False, False, True], kind="stable")


def refinement_ticks(frame, previous_step, next_step):
    """Both policies see the union, including every sampled feasibility change."""
    if previous_step <= next_step or previous_step % next_step:
        raise ValueError("Invalid refinement steps")
    intervals = []
    for policy in POLICIES:
        for tick in ranked_points(frame, policy).tick.head(5):
            intervals.append(
                (
                    max(0, int(tick) - previous_step),
                    min(MAX_TICK, int(tick) + previous_step),
                )
            )
    ordered = frame.sort_values("tick")
    baseline = float(frame[frame.tick.eq(0)].nDCG_binary.iloc[0])
    ticks = ordered.tick.to_numpy(dtype=int)
    feasible = ordered.nDCG_binary.to_numpy() >= baseline
    for index in np.flatnonzero(feasible[1:] != feasible[:-1]):
        intervals.append((int(ticks[index]), int(ticks[index + 1])))
    result = set()
    for left, right in intervals:
        result.update(
            range(
                ((left + next_step - 1) // next_step) * next_step, right + 1, next_step
            )
        )
        result.update((left, right))
    return sorted(result - set(frame.tick.astype(int)))


def selections(frame):
    winners = {policy: ranked_points(frame, policy).iloc[0] for policy in POLICIES}
    base = frame[frame.tick.eq(0)].iloc[0]
    return {
        policy: dict(
            tick=int(win.tick),
            alpha=int(win.tick) / DENOMINATOR,
            noop=bool(win.tick == 0),
            validation_ndcg=float(win.nDCG_binary),
            validation_aplt=float(win.APLT),
            baseline_ndcg=float(base.nDCG_binary),
            baseline_aplt=float(base.APLT),
        )
        for policy, win in winners.items()
    }


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_originals(path, directory, meta):
    """Validate original inputs/audits without writing into the old bundle."""
    audit = frozen.read(directory / "complete.json")
    if audit["runtime"] != frozen.analysis_runtime("neo_cpu") or audit["new_training"]:
        raise ValueError("Expected verified Linux inference outputs")
    if audit["identity"]["meta"] != meta:
        raise ValueError("Frozen checkpoint metadata differs")
    for name, expected in audit["identity"]["source"].items():
        if frozen.old.digest(path / name) != expected:
            raise ValueError(f"Changed checkpoint input: {name}")
    for name, expected in audit["identity"]["code"].items():
        if frozen.old.digest(script_path(name)) != expected:
            raise ValueError(f"Changed frozen kernel: {name}")
    if (
        frozen.old.digest(LEGACY / "train_partitions.json")
        != audit["identity"]["partitions_sha256"]
    ):
        raise ValueError("Changed frozen item partition")
    for name, expected in audit["outputs"].items():
        if frozen.old.digest(directory / name) != expected:
            raise ValueError(f"Changed original output: {name}")
    return audit


def user_deltas(case, target, ranks, selected_key, profiles):
    """Frozen reference used only to audit previously published user outcomes."""
    context = frozen.study.sparse_eval_context(target, *case.shape, top_k=10)
    valid = context["valid"]
    values = {}
    for label, name in (("before", "baseline"), ("after", selected_key)):
        rec = ranks[name][valid, :10]
        row = np.broadcast_to(np.arange(len(valid))[:, None], rec.shape)
        ratings = context["target"][row, rec]
        ratings = (
            ratings.toarray() if hasattr(ratings, "toarray") else np.asarray(ratings)
        )
        hits = ratings.reshape(rec.shape) > 0
        values[label] = (hits @ context["discounts"]) / context["binary_idcg"]
    table = pd.DataFrame(
        dict(
            user_index=valid,
            ndcg_before=values["before"],
            ndcg_after=values["after"],
            ndcg_delta=values["after"] - values["before"],
        )
    )
    table = table.merge(
        profiles[["user_index", "user_group"]], on="user_index", validate="one_to_one"
    )
    rows = []
    for name in ("all", *cohorts.COHORTS):
        delta = (
            table.ndcg_delta
            if name == "all"
            else table.loc[table.user_group.eq(name), "ndcg_delta"]
        )
        rows.append(
            dict(
                cohort=name,
                improved_pct=100 * float((delta > 0).mean()),
                unchanged_pct=100 * float((delta == 0).mean()),
                worsened_pct=100 * float((delta < 0).mean()),
            )
        )
    return table, pd.DataFrame(rows)


def warprec_cohort_tables(
    train, ranks, selection, profiles, partition, evaluated, user_scores, diagnostics
):
    """Thesis-specific analysis; all absolute accuracy/bias metrics are inputs.

    The only reused embedding diagnostic is relative_move, which cannot be
    reconstructed from item lists. Everything about exposure and substitutions
    is rebuilt from train and the saved rankings.
    """
    profiles = profiles.sort_values("user_index").reset_index(drop=True)
    valid = profiles.user_index.to_numpy()
    counts = np.bincount(train.iidx, minlength=max(train.iidx) + 1)
    tail = np.zeros(len(counts), dtype=bool)
    tail[partition["tail"]] = True
    derived = cohorts.groups.user_profile_groups(train, counts, valid, tail)
    pd.testing.assert_frame_equal(
        derived[["user_index", "user_group"]], profiles[["user_index", "user_group"]]
    )
    deciles, definitions = cohorts.groups.popularity_deciles(counts)
    definitions["n_long_tail_items"] = [
        int(tail[deciles == d].sum()) for d in range(1, 11)
    ]
    personal = np.zeros((len(ranks["baseline"]), 10))
    np.add.at(personal, (train.uidx.to_numpy(), deciles[train.iidx] - 1), 1)
    personal = 100 * personal / personal.sum(1, keepdims=True)
    tables = {
        name: []
        for name in ("group_metrics", "decile_exposure", "user_deltas", "disparities")
    }
    absolute = evaluated.set_index(["configuration", "cohort"])
    scores = user_scores.pivot(
        index="user_index", columns="configuration", values="nDCG_binary"
    )
    np.testing.assert_array_equal(scores.index, valid)
    for policy in POLICIES:
        choice = selection["policies"][policy]
        before, after = (ranks[name][valid, :10] for name in ("baseline", policy))
        changed = 10 - (after[:, :, None] == before[:, None, :]).any(2).sum(1)
        users = profiles[["user_index", "user_group"]].copy()
        users["ndcg_before"] = scores.loc[valid, "baseline"].to_numpy()
        users["ndcg_after"] = scores.loc[valid, policy].to_numpy()
        users["ndcg_delta"] = users.ndcg_after - users.ndcg_before
        records, exposures = [], []
        for name in ("all", *cohorts.COHORTS):
            mask = (
                np.ones(len(valid), dtype=bool)
                if name == "all"
                else profiles.user_group.eq(name).to_numpy()
            )
            ids = valid[mask]
            base = absolute.loc[("baseline", name)]
            steered = absolute.loc[(policy, name)]
            assert int(base.n_users) == int(steered.n_users) == len(ids)
            bcounts, acounts = (
                cohorts.groups.exposure(rec[mask], deciles) for rec in (before, after)
            )
            history = cohorts.alignment.history_counts(train, ids, deciles)
            h, b, a = (
                cohorts.alignment.percentage_distribution(v)
                for v in (history, bcounts, acounts)
            )
            delta = users.loc[mask, "ndcg_delta"]
            record = dict(
                cohort=name,
                top_k=10,
                n_users=len(ids),
                changed_items=float(changed[mask].mean()),
                changed_users_pct=float(100 * (changed[mask] > 0).mean()),
                relative_move=float(
                    diagnostics.loc[
                        (diagnostics.policy == policy) & (diagnostics.cohort == name),
                        "relative_move",
                    ].iloc[0]
                ),
                tv_before_pp=cohorts.alignment.total_variation_pp(h, b),
                tv_after_pp=cohorts.alignment.total_variation_pp(h, a),
                train_tail_pct=float(
                    100 * tail[train.loc[train.uidx.isin(ids), "iidx"]].mean()
                ),
                improved_pct=100 * float((delta > 0).mean()),
                unchanged_pct=100 * float((delta == 0).mean()),
                worsened_pct=100 * float((delta < 0).mean()),
                **{f"before_{m}": float(base[m]) for m in METRICS},
                **{f"after_{m}": float(steered[m]) for m in METRICS},
            )
            for stage, rec in (("before", before[mask]), ("after", after[mask])):
                per_user = np.bincount(
                    (np.arange(len(ids))[:, None] * 10 + deciles[rec] - 1).ravel(),
                    minlength=len(ids) * 10,
                ).reshape(-1, 10)
                record[f"personal_tv_{stage}_pp"] = float(
                    np.abs(personal[ids] - 100 * per_user / 10).sum(1).mean() / 2
                )
            for metric, label in frozen.old.RELATIVE.items():
                sign = -1 if label.endswith("reduction_pct") else 1
                record[label] = (
                    float(sign * 100 * (steered[metric] / base[metric] - 1))
                    if base[metric]
                    else np.nan
                )
            record["aplt_change_pp"] = 100 * (steered.APLT - base.APLT)
            record["tv_improvement_pp"] = record["tv_before_pp"] - record["tv_after_pp"]
            record["personal_tv_improvement_pp"] = (
                record["personal_tv_before_pp"] - record["personal_tv_after_pp"]
            )
            # Means and individual improvements come from the same framework scores.
            np.testing.assert_allclose(
                [
                    users.loc[mask, "ndcg_before"].mean(),
                    users.loc[mask, "ndcg_after"].mean(),
                ],
                [base.nDCG_binary, steered.nDCG_binary],
                rtol=1e-12,
                atol=1e-15,
            )
            records.append(record)
            assert bcounts.sum() == acounts.sum() == len(ids) * 10
            exposures.extend(
                dict(
                    cohort=name,
                    top_k=10,
                    decile=d,
                    n_users=len(ids),
                    train_interactions=int(history[d - 1]),
                    baseline_positions=int(bcounts[d - 1]),
                    steered_positions=int(acounts[d - 1]),
                    train_share_pct=h[d - 1],
                    baseline_share_pct=b[d - 1],
                    steered_share_pct=a[d - 1],
                )
                for d in range(1, 11)
            )
        metrics = pd.DataFrame(records)
        groups = metrics[metrics.cohort.isin(cohorts.COHORTS)].set_index("cohort")
        b, a = groups.before_nDCG_binary, groups.after_nDCG_binary
        disparities = pd.DataFrame(
            [
                dict(
                    gap_before=float(b.max() - b.min()),
                    gap_after=float(a.max() - a.min()),
                    gap_delta=float((a.max() - a.min()) - (b.max() - b.min())),
                    mainstream_niche_before=float(b["mainstream"] - b["niche"]),
                    mainstream_niche_after=float(a["mainstream"] - a["niche"]),
                )
            ]
        )
        for name, table in (
            ("group_metrics", metrics),
            ("decile_exposure", pd.DataFrame(exposures)),
            ("user_deltas", users),
            ("disparities", disparities),
        ):
            table["policy"], table["alpha"], table["noop"] = (
                policy,
                choice["alpha"],
                choice["noop"],
            )
            tables[name].append(table)
    return {
        name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()
    }, definitions


def evaluate_saved_run(run, output, *, replay_historical=False):
    """Production evaluation path: frozen lists -> WarpRec -> cohort analysis."""
    from scripts.common.warprec_evaluation_adapter import WarpRecRankingEvaluator

    run, output = Path(run).resolve(), Path(output).resolve()
    if any(
        output.is_relative_to(p.resolve())
        for p in (OUT, LEGACY, frozen.BASELINES)
    ):
        raise ValueError("Use a separate framework output directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    complete = frozen.read(run / "complete.json")
    meta = complete["identity"]["meta"]
    path, actual_meta = frozen.source_for(meta["group"], meta["model"], meta["seed"])
    if (
        actual_meta != meta
        or complete["new_training"]
        or not complete["selection_frozen_before_test"]
    ):
        raise ValueError("Expected a frozen, validation-selected cohort run")
    protected = {
        path / name: sha for name, sha in complete["identity"]["source"].items()
    }
    protected.update({run / name: sha for name, sha in complete["outputs"].items()})
    for source, sha in protected.items():
        if frozen.old.digest(source) != sha:
            raise ValueError(f"Frozen input changed: {source}")
    for source in (
        run / "complete.json",
        LEGACY / "train_partitions.json",
    ):
        protected[source] = frozen.old.digest(source)
    partition = frozen.read(LEGACY / "train_partitions.json")["partitions"][
        meta["group"]
    ]
    if partition["train_sha256"] != protected[path / "train.tsv"]:
        raise ValueError("Frozen partition uses another train")
    selection = frozen.read(run / "selection.json")
    if selection["test_used"] or selection["protocol"] != PROTOCOL:
        raise ValueError("Selection protocol changed")
    frames = {
        name: pd.read_csv(path / f"{name}.tsv", sep="\t")
        for name in ("train", "validation", "test")
    }
    profiles = pd.read_csv(run / "user_profiles.tsv", sep="\t")
    reference = pd.read_csv(run / "group_metrics.tsv", sep="\t")
    adapter = WarpRecRankingEvaluator(
        frames["train"],
        frames["test"],
        validation=frames["validation"],
        cohorts=profiles,
        partition=partition,
        cutoffs=(10,),
    )
    metric_parts, user_parts = [], []
    with np.load(run / "rankings.npz", allow_pickle=False) as archive:
        ranks = {name: archive[name] for name in ("baseline", *POLICIES)}
    for name, ranking in ranks.items():
        metrics, users = adapter.evaluate(ranking, return_users=True)
        metrics["configuration"], users["configuration"] = name, name
        metric_parts.append(metrics)
        user_parts.append(users)
    absolute = pd.concat(metric_parts, ignore_index=True)
    users = pd.concat(user_parts, ignore_index=True)
    tables, definitions = warprec_cohort_tables(
        frames["train"],
        ranks,
        selection,
        profiles,
        partition,
        absolute,
        users,
        reference,
    )
    replay = {}
    comparison = None
    if replay_historical:
        try:
            comparison, replay = check_historical_replay(tables, reference, run)
        except AssertionError as error:
            save_json(
                output.with_suffix(".failure.json"),
                dict(
                    status="failed",
                    mode="historical_replay",
                    stage="historical_replay",
                    error=str(error),
                    tolerance=dict(rtol=1e-7, atol=1e-10),
                    original_results_unchanged=True,
                ),
            )
            raise
    for column in ("ndcg_before", "ndcg_after"):
        assert np.isfinite(tables["user_deltas"][column]).all()
    for table in tables.values():
        for field, value in meta.items():
            if field != "hyperparameters":
                table[field] = value
    output.mkdir(parents=True, exist_ok=False)
    for name, table in {
        **tables,
        "ranking_metrics": absolute,
        "user_profiles": profiles,
        "item_deciles": definitions,
        **({"comparison": comparison} if replay_historical else {}),
    }.items():
        table.to_csv(
            output / (name + ".tsv.gz" if name == "user_deltas" else name + ".tsv"),
            sep="\t",
            index=False,
        )
    for source, sha in protected.items():
        if frozen.old.digest(source) != sha:
            raise ValueError(f"Input changed during evaluation: {source}")
    save_json(
        output / "verification.json",
        dict(
            passed=True,
            mode="historical_replay" if replay_historical else "evaluation",
            historical_replay_passed=True if replay_historical else None,
            runtime=adapter.runtime,
            meta=meta,
            source_run=str(run.relative_to(ROOT)),
            source_checkpoint=str(path.relative_to(ROOT)),
            selection=selection["policies"],
            exact_imported_rankings=True,
            metric_comparisons=len(comparison) if replay_historical else 0,
            **replay,
            new_training=False,
            new_sweep=False,
            new_selection=False,
            sources_unchanged=True,
            reused_diagnostics=["relative_move"],
            source_sha256={
                str(p.relative_to(ROOT)): sha for p, sha in protected.items()
            },
            code_sha256={
                p.name: frozen.old.digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).resolve().parents[1]
                    / "common"
                    / "warprec_evaluation_adapter.py",
                )
            },
            outputs={p.name: frozen.old.digest(p) for p in output.iterdir()},
        ),
    )
    print(
        "WarpRec COHORTS",
        "REPLAY PASSED" if replay_historical else "EVALUATED",
        run.name,
        flush=True,
    )
    return tables


def check_historical_replay(tables, reference, run):
    """Strict legacy comparisons; never a condition of new metric production."""
    comparisons = []
    for row in tables["group_metrics"].itertuples(index=False):
        old = reference[
            (reference.policy == row.policy) & (reference.cohort == row.cohort)
        ].iloc[0]
        for stage in ("before", "after"):
            for metric in METRICS:
                column = f"{stage}_{metric}"
                expected, actual = float(old[column]), float(getattr(row, column))
                comparisons.append(
                    dict(
                        policy=row.policy,
                        cohort=row.cohort,
                        metric=column,
                        reference=expected,
                        warprec=actual,
                        passed=bool(
                            np.isclose(
                                actual, expected, rtol=1e-7, atol=1e-10, equal_nan=True
                            )
                        ),
                    )
                )
        # Replay also checks the published diagnostics and outcome classification.
        for column in (
            "n_users",
            "changed_items",
            "changed_users_pct",
            "tv_before_pp",
            "tv_after_pp",
            "personal_tv_before_pp",
            "personal_tv_after_pp",
            "improved_pct",
            "unchanged_pct",
            "worsened_pct",
        ):
            np.testing.assert_allclose(
                getattr(row, column), old[column], rtol=1e-12, atol=1e-12
            )
    comparison = pd.DataFrame(comparisons)
    np.testing.assert_array_equal(comparison.passed, True)
    original_users = pd.read_csv(run / "user_deltas.tsv.gz", sep="\t").sort_values(
        ["policy", "user_index"]
    )
    current_users = tables["user_deltas"].sort_values(["policy", "user_index"])
    np.testing.assert_array_equal(
        np.sign(current_users.ndcg_delta), np.sign(original_users.ndcg_delta)
    )
    original_gaps = pd.read_csv(run / "disparities.tsv", sep="\t").set_index("policy")
    new_gaps = tables["disparities"].set_index("policy")
    np.testing.assert_array_equal(
        np.sign(new_gaps.gap_delta),
        np.sign(original_gaps.loc[new_gaps.index, "gap_delta"]),
    )
    return comparison, dict(
        rtol=1e-7,
        atol=1e-10,
        user_outcome_signs_identical=True,
        exposure_and_substitutions_identical=True,
        disparity_direction_identical=True,
        user_values_max_abs_error=float(
            np.max(
                np.abs(
                    current_users[["ndcg_before", "ndcg_after"]].to_numpy()
                    - original_users[["ndcg_before", "ndcg_after"]].to_numpy()
                )
            )
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--evaluate-saved",
        type=Path,
        help="Evaluate one frozen run through WarpRec; no search or scoring",
    )
    mode.add_argument(
        "--legacy-search",
        action="store_true",
        help="Explicit historical Linux search, not a WarpRec migration",
    )
    parser.add_argument(
        "--output", type=Path, help="Separate destination for saved-run evaluation"
    )
    parser.add_argument(
        "--replay-historical",
        action="store_true",
        help="Also require strict agreement with the historical metrics and diagnostics",
    )
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--group", choices=sorted({g for g, _ in frozen.GROUPS}))
    parser.add_argument("--model", choices=("bpr", "lightgcn"))
    parser.add_argument("--seed", type=int, choices=frozen.SEEDS)
    args = parser.parse_args()
    if args.evaluate_saved:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        evaluate_saved_run(
            args.evaluate_saved,
            args.output
            or (MIGRATION_OUT if args.replay_historical else EVALUATION_OUT)
            / "cohorts"
            / args.evaluate_saved.name,
            replay_historical=args.replay_historical,
        )
        return
    if args.output or args.replay_historical:
        parser.error("--output and --replay-historical apply only to --evaluate-saved")
    sys.argv = [
        str(LEGACY_RUNNER),
        *[value for value in sys.argv[1:] if value != "--legacy-search"],
    ]
    runpy.run_path(str(LEGACY_RUNNER), run_name="__main__")


if __name__ == "__main__":
    main()
