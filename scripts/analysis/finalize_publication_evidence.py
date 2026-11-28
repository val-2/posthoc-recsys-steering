#!/usr/bin/env python3
"""Audit final replica selections and compare the publication hypotheses.

This analysis never trains, changes a ranking, or selects a new parameter.
It separates fixed-split training-seed uncertainty, conditional user statistics,
and the matched-movement diagnostics. See publication_study/PROTOCOL.md.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from scripts.steering import run_posthoc_discovery as old
from scripts.steering import run_publication_study as study
from scripts.analysis.analyze_margin_matched_movement import replicas
from scripts.steering.compare_publication_replicas import METHODS

GROUP = ["dataset", "split", "model"]
EXPECTED_SEEDS = {42, 123, 2026, 7, 99}
CONTRASTS = (
    ("residual", "baseline"),
    ("residual_t2", "baseline"),
    ("robust", "baseline"),
    ("magnitude", "baseline"),
    ("margin05", "baseline"),
    ("rocchio", "baseline"),
    ("history_pop", "baseline"),
    ("reform", "baseline"),
    ("residual_t2", "residual"),
    ("robust", "residual"),
    ("robust", "magnitude"),
    ("robust", "global_gate"),
    ("margin05", "residual"),
    ("robust_margin05", "robust"),
    ("rocchio", "residual"),
    ("history_pop", "residual"),
    ("fold_hard1", "residual"),
    ("calibration_joint", "calibration_independent"),
    ("rocchio_robust", "rocchio"),
    ("fold_hard_robust", "fold_hard1"),
)


def interval(values: np.ndarray) -> tuple[float, float, float, float]:
    """Descriptive t interval across seeds, conditional on the fixed data."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("A finite vector with at least two observations is required")
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    half = float(t.ppf(0.975, len(x) - 1)) * sd / np.sqrt(len(x))
    return mean, sd, mean - half, mean + half


def sign_flip_p(values: np.ndarray) -> float:
    """Exact two-sided sign-flip test under symmetry/exchangeability of pairs."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not 1 <= len(x) <= 16 or not np.isfinite(x).all():
        raise ValueError("Expected 1..16 finite paired differences")
    observed = abs(float(x.mean()))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(x))))
    null = np.abs(signs @ x / len(x))
    tolerance = 1e-13 * max(float(np.max(np.abs(x))), 1e-12)
    return float(np.mean(null >= observed - tolerance))


def holm(values: np.ndarray) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return result


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_final() -> tuple[pd.DataFrame, list[dict]]:
    sources = replicas()
    check(len(sources) == 45, f"Expected 45 final replicas, got {len(sources)}")
    frames, checks = [], []
    for source in sources:
        result = study.OUT / "runs" / source.name
        check(
            (result / "complete.json").exists(), f"Incomplete comparison: {source.name}"
        )
        meta = json.loads((source / "manifest.json").read_text())
        provenance = json.loads((result / "manifest.json").read_text())
        selected = json.loads((result / "selected.json").read_text())
        grid = json.loads((result / "grid.json").read_text())
        val = pd.read_csv(result / "validation_metrics.tsv", sep="\t")
        chosen, decisions = study.select(val, grid)
        check(
            chosen == selected["configs"],
            f"Validation selection does not reproduce: {source.name}",
        )
        check(len(decisions) == len(selected["decisions"]), "Decision log dimensions")
        for current, saved in zip(decisions, selected["decisions"]):
            for field in ("method", "selected", "feasible", "best_nonzero"):
                check(
                    current[field] == saved[field],
                    f"Validation decision log differs: {source.name}",
                )
            # CSV and JSON float round trips may differ by one last decimal;
            # configuration identities above must still agree exactly.
            check(
                np.isclose(
                    current["best_nonzero_ndcg_gain"],
                    saved["best_nonzero_ndcg_gain"],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Validation diagnostic gain differs",
            )
        check(
            old.digest(result / "validation_metrics.tsv")
            == selected["validation_sha256"],
            "Validation hash mismatch",
        )
        for filename, digest in provenance["sources"].items():
            check(
                old.digest(source / filename) == digest,
                f"Changed source {source.name}/{filename}",
            )
        check(
            selected["checkpoint_sha256"] == provenance["sources"]["checkpoint.pt"],
            "Checkpoint mismatch",
        )
        df = pd.read_csv(result / "test_metrics.tsv", sep="\t")
        check(
            set(df.method) == {"baseline", *METHODS},
            f"Incorrect method coverage: {source.name}",
        )
        check(
            len(df) == 2 * (len(METHODS) + 1),
            f"Missing/duplicate metrics: {source.name}",
        )
        check(
            set(df.config) == set(chosen),
            "Test configurations differ from validation selection",
        )
        df["noop"] = df.config.map(lambda key: bool(chosen[key].get("noop", False)))
        df["params"] = df.config.map(
            lambda key: json.dumps(chosen[key], sort_keys=True)
        )
        df["all_six"] = df[list(old.RELATIVE.values())].gt(1e-10).all(axis=1)
        for k in (10, 20):
            mask = df.top_k.eq(k)
            base = df[mask & df.method.eq("baseline")].iloc[0]
            for absolute, relative in old.RELATIVE.items():
                sign = -1 if relative.endswith("reduction_pct") else 1
                expected = sign * 100 * (df.loc[mask, absolute] / base[absolute] - 1)
                check(
                    np.allclose(
                        expected,
                        df.loc[mask, relative],
                        rtol=1e-10,
                        atol=1e-10,
                        equal_nan=True,
                    ),
                    "Relative metric mismatch",
                )
            df.loc[mask, "ndcg_delta"] = df.loc[mask, "nDCG_binary"] - base.nDCG_binary
            df.loc[mask, "tail_recall_gain_pct"] = (
                100 * (df.loc[mask, "tail_recall_micro"] / base.tail_recall_micro - 1)
                if base.tail_recall_micro > 0
                else np.nan
            )
        with np.load(result / "user_deltas.npz", allow_pickle=False) as archive:
            for row in df[df.top_k.eq(10)].itertuples():
                delta = archive[row.config]
                check(len(delta) == row.n_users, "User delta dimensions")
                check(
                    abs(float(delta.mean()) - row.ndcg_delta) < 1e-12,
                    "Per-user delta does not reproduce nDCG",
                )
                if row.noop:
                    check(np.count_nonzero(delta) == 0, "No-op changed recommendations")
        for key in GROUP:
            df[key] = meta[key]
        df["seed"], df["run_id"], df["max_epochs"] = (
            meta["seed"],
            source.name,
            meta["epochs"],
        )
        df["selected_epoch"] = json.loads(
            (source / "training_selection.json").read_text()
        )["epoch"]
        frames.append(df)
        checks.append(
            {
                "run_id": source.name,
                "selection_reproduced": True,
                "source_hashes_verified": True,
                "user_deltas_reproduced": True,
                "test_metrics_sha256": old.digest(result / "test_metrics.tsv"),
                "selected_sha256": old.digest(result / "selected.json"),
            }
        )
    combined = pd.concat(frames, ignore_index=True)
    groups = combined[combined.method.eq("baseline") & combined.top_k.eq(10)]
    check(
        len(groups.groupby(GROUP)) == 9, "Expected nine dataset/split/backbone groups"
    )
    for _, group in groups.groupby(GROUP):
        check(
            len(group) == 5 and set(group.seed) == EXPECTED_SEEDS,
            "Incorrect seed coverage",
        )
        check(group.max_epochs.nunique() == 1, "Training budget changed within group")
    return combined, checks


def summaries(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, contrasts = [], []
    for key, group in data.groupby(GROUP + ["top_k"]):
        group_key = dict(zip(GROUP + ["top_k"], key))
        for method, part in group.groupby("method"):
            mean, sd, lo, hi = interval(part.ndcg_gain_pct.to_numpy())
            row = {
                **group_key,
                "method": method,
                "runs": len(part),
                "mean_ndcg_gain_pct": mean,
                "sd_ndcg_gain_pct": sd,
                "seed_ci_low_pct": lo,
                "seed_ci_high_pct": hi,
                "min_ndcg_gain_pct": part.ndcg_gain_pct.min(),
                "max_ndcg_gain_pct": part.ndcg_gain_pct.max(),
                "joint_successes": int(part.all_six.sum()),
                "noops": int(part.noop.sum()),
            }
            for name in (
                *old.RELATIVE,
                *list(old.RELATIVE.values())[1:],
                "ndcg_delta",
                "tail_recall_micro",
                "tail_recall_gain_pct",
                "hurt_fraction",
                "helped_fraction",
                "mean_negative_delta",
                "changed_items",
                "mean_relative_move",
            ):
                row["mean_" + name] = float(part[name].mean())
            rows.append(row)
        for first, second in CONTRASTS:
            a = group[group.method.eq(first)].set_index("seed").sort_index()
            b = group[group.method.eq(second)].set_index("seed").sort_index()
            check(a.index.equals(b.index) and len(a) == 5, "Unpaired seed comparison")
            absolute = a.nDCG_binary.to_numpy() - b.nDCG_binary.to_numpy()
            relative = a.ndcg_gain_pct.to_numpy() - b.ndcg_gain_pct.to_numpy()
            mean, sd, lo, hi = interval(relative)
            contrasts.append(
                {
                    **group_key,
                    "first": first,
                    "second": second,
                    "n_seeds": len(a),
                    "mean_absolute_ndcg_difference": float(absolute.mean()),
                    "mean_difference_pp": mean,
                    "sd_difference_pp": sd,
                    "seed_ci_low_pp": lo,
                    "seed_ci_high_pp": hi,
                    "first_better_seeds": int((absolute > 1e-12).sum()),
                    "second_better_seeds": int((absolute < -1e-12).sum()),
                    "two_sided_sign_flip_p": sign_flip_p(absolute),
                }
            )
    tests = pd.DataFrame(contrasts)
    for _, indices in tests.groupby("top_k").groups.items():
        tests.loc[indices, "holm_p_all_planned_contrasts"] = holm(
            tests.loc[indices, "two_sided_sign_flip_p"].to_numpy()
        )
    return pd.DataFrame(rows), tests


def matched_summary(final: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(study.OUT / "margin_matched_results.tsv", sep="\t")
    check(
        set(frame.run_id) == set(final.run_id),
        "Matched movement is not complete for all final replicas",
    )
    records = []
    for (run, k), part in frame.groupby(["run_id", "top_k"]):
        margin = part[part.method.eq("margin05")].iloc[0]
        radial = part[part.method.eq("matched_radial")].iloc[0]
        saved = final[
            final.run_id.eq(run) & final.top_k.eq(k) & final.method.eq("margin05")
        ].iloc[0]
        record = {name: margin[name] for name in GROUP + ["seed", "run_id", "top_k"]}
        for absolute, relative in old.RELATIVE.items():
            check(
                np.isclose(margin[absolute], saved[absolute], rtol=1e-10, atol=1e-10),
                "Matched source metric changed",
            )
            record[relative + "_difference_pp"] = margin[relative] - radial[relative]
        values = np.array([record[r + "_difference_pp"] for r in old.RELATIVE.values()])
        record["margin_dominates"] = bool(
            (values >= -1e-10).all() and (values > 1e-10).any()
        )
        record["radial_dominates"] = bool(
            (values <= 1e-10).all() and (values < -1e-10).any()
        )
        records.append(record)
    paired = pd.DataFrame(records)
    rows = []
    for key, group in paired.groupby(GROUP + ["top_k"]):
        for relative in old.RELATIVE.values():
            values = group[relative + "_difference_pp"].to_numpy()
            mean, sd, lo, hi = interval(values)
            rows.append(
                {
                    **dict(zip(GROUP + ["top_k"], key)),
                    "metric": relative,
                    "n_seeds": len(group),
                    "mean_margin_minus_radial_pp": mean,
                    "sd_difference_pp": sd,
                    "seed_ci_low_pp": lo,
                    "seed_ci_high_pp": hi,
                    "margin_better_seeds": int((values > 1e-10).sum()),
                    "radial_better_seeds": int((values < -1e-10).sum()),
                    "two_sided_sign_flip_p": sign_flip_p(values),
                }
            )
    results = pd.DataFrame(rows)
    for _, indices in results.groupby("top_k").groups.items():
        results.loc[indices, "holm_p_all_matched_metrics"] = holm(
            results.loc[indices, "two_sided_sign_flip_p"].to_numpy()
        )
    return paired, results


def development_tables(destination: Path) -> dict:
    ablations, stress, matched = [], [], []
    for result in sorted((study.OUT / "runs").iterdir()):
        source = old.OUT / result.name
        if not source.exists() or not (result / "complete.json").exists():
            continue
        meta = json.loads((source / "manifest.json").read_text())
        for origin, suite in (
            (result, "publication_development"),
            (source / "ablation", "historical_ablation"),
        ):
            if not (origin / "test_metrics.tsv").exists():
                continue
            data = pd.read_csv(origin / "test_metrics.tsv", sep="\t")
            data["suite"], data["run_id"] = suite, result.name
            for field in ("dataset", "split", "seed", "epochs"):
                data[field] = meta[field]
            ablations.append(data)
        diagnostic = study.OUT / "diagnostics" / result.name
        if (diagnostic / "complete.json").exists():
            st = pd.read_csv(diagnostic / "stress_metrics.tsv", sep="\t")
            mm = pd.read_csv(diagnostic / "matched_motion.tsv", sep="\t")
            mm["run_id"] = result.name
            for data in (st, mm):
                for field in ("dataset", "split", "seed", "epochs"):
                    data[field] = meta[field]
            check(
                np.allclose(
                    mm.mean_robust_motion_all,
                    mm.mean_global_motion_all,
                    rtol=0,
                    atol=1e-6,
                ),
                "Stress movements do not match",
            )
            stress.append(st)
            matched.append(mm)
    check(len(stress) == 9, "Expected all nine development stress studies")
    pd.concat(ablations, ignore_index=True).to_csv(
        destination / "development_and_historical_ablations.tsv", sep="\t", index=False
    )
    pd.concat(stress, ignore_index=True).to_csv(
        destination / "development_stress.tsv", sep="\t", index=False
    )
    motion = pd.concat(matched, ignore_index=True)
    motion.to_csv(
        destination / "robust_vs_equal_mean_movement.tsv", sep="\t", index=False
    )
    return {
        "stress_runs": len(stress),
        "stress_cases": len(motion),
        "robust_beats_global_cases": int(
            (motion.robust_minus_global_ndcg > 1e-12).sum()
        ),
        "robust_loses_global_cases": int(
            (motion.robust_minus_global_ndcg < -1e-12).sum()
        ),
    }


def main() -> None:
    destination = study.OUT / "consolidated"
    destination.mkdir(exist_ok=True)
    final, checks = load_final()
    grouped, contrasts = summaries(final)
    matched, matched_groups = matched_summary(final)
    for name, data in [
        ("final_selected_results", final),
        ("final_grouped_results", grouped),
        ("seed_paired_contrasts", contrasts),
        ("matched_six_metric_pairs", matched),
        ("matched_six_metric_summary", matched_groups),
    ]:
        data.to_csv(destination / f"{name}.tsv", sep="\t", index=False)
    diagnostic_counts = development_tables(destination)
    primary = grouped[grouped.top_k.eq(10) & grouped.method.ne("baseline")]
    tally = (
        primary.groupby("method")
        .agg(
            groups=("dataset", "size"),
            runs=("runs", "sum"),
            joint_successes=("joint_successes", "sum"),
            noops=("noops", "sum"),
            positive_mean_groups=(
                "mean_ndcg_gain_pct",
                lambda x: int((x > 1e-10).sum()),
            ),
            worst_group_mean_ndcg=("mean_ndcg_gain_pct", "min"),
        )
        .reset_index()
    )
    tally.to_csv(destination / "descriptive_method_tally.tsv", sep="\t", index=False)
    old.save_json(
        destination / "checks.json",
        {
            "final_runs": len(checks),
            "groups": 9,
            "methods_per_run_excluding_baseline": len(METHODS),
            "metric_rows": len(final),
            "paired_contrasts_per_cutoff": len(CONTRASTS) * 9,
            "matched_metrics_per_cutoff": 6 * 9,
            "minimum_five_seed_two_sided_p": 2 / 32,
            "seed_intervals_are_conditional_descriptive": True,
            "not_a_new_parameter_selection": True,
            **diagnostic_counts,
            "sources": checks,
            "analysis_code_sha256": old.digest(Path(__file__)),
        },
    )
    print(
        tally.sort_values(
            ["joint_successes", "method"], ascending=[False, True]
        ).to_string(index=False),
        flush=True,
    )
    print(
        primary[
            primary.method.isin(
                [
                    "residual",
                    "residual_t2",
                    "robust",
                    "margin05",
                    "rocchio",
                    "history_pop",
                    "reform",
                ]
            )
        ][
            GROUP
            + [
                "method",
                "mean_ndcg_gain_pct",
                "seed_ci_low_pct",
                "seed_ci_high_pct",
                "joint_successes",
                "noops",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("STRESS", diagnostic_counts, flush=True)


if __name__ == "__main__":
    main()
