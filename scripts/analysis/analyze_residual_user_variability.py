"""Paired user-level audit of the frozen validation-selected R0--R3 rankings.

No training, ranking generation, parameter selection or report publication.
WarpRec supplies individual nDCG, PLT (whose user mean is APLT), and ARP.
User heterogeneity is summarized within each seed, then seed stability separately.
"""

from pathlib import Path
import datetime
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT
from warprec.evaluation.metrics.bias.arp import ARP

from scripts.common.softmax_gpu_common import ROOT, read, save, sha, source_data, matrix
from scripts.common.warprec_evaluation_adapter import pinned_runtime

SOURCE = ROOT / "experiments/analysis/residual_stationarity_local_20261111"
OUT = SOURCE / "user_variability_20261112"
METRICS = ("nDCG_binary", "PLT", "ARP")


def describe(before, after):
    """Absolute paired differences; relative changes are undefined at baseline zero."""
    delta = after - before
    result = {}
    for label, values in (("before", before), ("after", after), ("delta", delta)):
        result.update(
            {
                f"{label}_mean": float(values.mean()),
                f"{label}_sd_users": float(values.std(ddof=1)),
            }
        )
    for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        result[f"delta_q{round(100 * q):02d}"] = float(np.quantile(delta, q))
    result.update(
        users=len(delta),
        increased_share=float((delta > 0).mean()),
        decreased_share=float((delta < 0).mean()),
        unchanged_share=float((delta == 0).mean()),
        baseline_zero_share=float((before == 0).mean()),
        worst_5pct_mean_delta=float(
            np.sort(delta)[: max(1, math.ceil(0.05 * len(delta)))].mean()
        ),
    )
    return result


def user_metrics(ranks, target, counts, partition, k):
    ids = np.flatnonzero(np.diff(target.indptr))
    lists = ranks[ids, :k]
    looked_up = target[ids[:, None], lists]
    hits = torch.from_numpy(
        (
            looked_up.toarray() if sparse.issparse(looked_up) else np.asarray(looked_up)
        ).astype(np.float64)
    )
    ideal = torch.from_numpy(
        (np.arange(k)[None, :] < np.diff(target.indptr)[ids, None]).astype(np.float64)
    )
    pop = torch.from_numpy(counts).double()
    metrics = (
        nDCGRendle2020(k=k, num_users=len(ids)),
        APLT(k=k, num_users=len(ids), item_interactions=pop),
        ARP(k=k, num_users=len(ids), item_interactions=pop),
    )
    metrics[1].long_tail = torch.tensor(partition["tail"], dtype=torch.long)
    blocks = {
        f"top_{k}_indices": torch.from_numpy(lists.astype(np.int64)),
        f"top_{k}_values": torch.zeros_like(hits),
    }
    values = {}
    for name, metric in zip(METRICS, metrics):
        metric.set_dtype(torch.float64)
        value = metric.compute_scores(
            preds=hits, target=ideal, top_k_rel=hits, **blocks
        ).numpy()
        assert value.shape == (len(ids),) and np.isfinite(value).all()
        values[name] = value
    return ids, values


def plot_summary(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = summary[summary.top_k.eq(10) & summary.metric.eq("nDCG_binary")]
    cases = sorted(set(zip(chosen.group, chosen.model)))
    methods = ["R0", "R1", "R2", "R3"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 9), layout="constrained", sharey=True)
    for ax, column, title, maximum in zip(
        axes,
        ("decreased_share_mean", "loss_gt_005_share_mean"),
        (
            "Users with nDCG below the baseline",
            "Users with an absolute nDCG loss > 0.05",
        ),
        (100, 100),
    ):
        values = np.array(
            [
                [
                    100
                    * chosen[
                        (chosen.group == g) & (chosen.model == m) & (chosen.method == r)
                    ][column].iloc[0]
                    for r in methods
                ]
                for g, m in cases
            ]
        )
        image = ax.imshow(values, vmin=0, vmax=maximum, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(4), methods)
        ax.set_title(title, fontsize=10)
        for (i, j), value in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 65 else "black",
            )
    axes[0].set_yticks(range(len(cases)), [f"{g} · {m}" for g, m in cases], fontsize=9)
    fig.colorbar(
        image, ax=axes, label="Share of users (%), mean over the 5 seeds", shrink=0.7
    )
    fig.suptitle(
        "Individual risk after validation selection · test top 10\nSeeds with alpha 0 included; the 0.05 threshold is descriptive, not an acceptance criterion",
        fontsize=11,
    )
    fig.savefig(OUT / "individual_ndcg_risk.png", dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    assert read(SOURCE / "CPU_final_verification.json")["passed"]
    plan = read(SOURCE / "CPU_analysis_plan.json")
    runtime = pinned_runtime(SOURCE / "framework_reference.json")
    framework = Path(__import__("warprec").__file__).resolve().parent
    assert {
        str(p.relative_to(framework)): sha(p) for p in framework.rglob("*.py")
    } == plan["framework_source_hashes"]
    saved_plan = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        purpose=__doc__,
        source_plan_sha256=sha(SOURCE / "CPU_analysis_plan.json"),
        sources={str(Path(__file__).resolve().relative_to(ROOT)): sha(__file__)},
        methods=["R0", "R1", "R2", "R3"],
        cutoffs=[10, 20],
        phase="test",
        selection="existing frozen validation choices, including alpha zero",
        dispersion="sample SD across target users within each seed; seed SD reported separately",
        comparisons="paired absolute changes, no division by zero baselines",
        ndcg_loss_thresholds_absolute=[0.01, 0.05],
        thresholds_are_acceptance_criteria=False,
        no_training=True,
        no_ranking_generation=True,
        test_used_for_selection=False,
        runtime=runtime,
    )
    save(OUT / "plan.json", saved_plan)
    recipes = read(
        ROOT / "experiments/steering/softmax_retuned_report_20261109/plans.json"
    )
    summaries = []
    risks = []
    protected = {}
    replay_max = 0.0
    contexts = {}
    for index, job in enumerate(plan["jobs"]):
        directory = (
            SOURCE / "CPU_analysis" / job["group"] / job["model"] / f"s{job['seed']}"
        )
        receipt = read(directory / "complete.json")
        assert receipt["identity"]["plan_sha256"] == sha(
            SOURCE / "CPU_analysis_plan.json"
        )
        for name in (
            "selected_rankings.npz",
            "selected_metrics.tsv",
            "selection.json",
            "curves.tsv",
        ):
            path = directory / name
            digest = sha(path)
            assert digest == receipt["files"][name]
            protected[str(path.relative_to(ROOT))] = digest
        key = (
            job["group"],
            "bpr" if job["model"] in ("bpr", "mf_softmax") else "lightgcn",
        )
        if key not in contexts:
            p = next(p for p in recipes if (p["group"], p["base_model"]) == key)
            frames, train = source_data(p, test=True)
            contexts[key] = (
                p,
                matrix(frames["test"], train.shape),
                np.asarray(train.sum(0)).ravel(),
            )
        p, target, counts = contexts[key]
        choice = read(directory / "selection.json")
        assert choice["test_targets_loaded"] is False
        reference = pd.read_csv(
            directory / "selected_metrics.tsv", sep="\t", float_precision="round_trip"
        )
        curves = pd.read_csv(
            directory / "curves.tsv", sep="\t", float_precision="round_trip"
        )
        export = {}
        tags = {k: job[k] for k in ("group", "model", "seed")}
        with np.load(
            directory / "selected_rankings.npz", allow_pickle=False
        ) as archive:
            for k in (10, 20):
                ids, before = user_metrics(
                    archive["test_baseline"], target, counts, p["partition"], k
                )
                baseline = curves[
                    curves.phase.eq("test")
                    & curves.method.eq("R0")
                    & curves.alpha.eq(0)
                    & curves.top_k.eq(k)
                ].iloc[0]
                for metric in METRICS:
                    np.testing.assert_allclose(
                        before[metric].mean(),
                        baseline["APLT" if metric == "PLT" else metric],
                        rtol=0,
                        atol=1e-12,
                    )
                export["user_index"] = ids
                for metric, v in before.items():
                    export[f"baseline_{k}_{metric}"] = v
                for method in ("R0", "R1", "R2", "R3"):
                    _, after = user_metrics(
                        archive[f"test_{method}"], target, counts, p["partition"], k
                    )
                    alpha = choice["choices"][method]["alpha"]
                    selected = reference[
                        reference.phase.eq("test")
                        & reference.method.eq(method)
                        & reference.top_k.eq(k)
                    ].iloc[0]
                    assert float(selected.alpha) == alpha
                    for metric in METRICS:
                        expected = float(
                            selected["APLT" if metric == "PLT" else metric]
                        )
                        error = abs(after[metric].mean() - expected)
                        replay_max = max(replay_max, error)
                        np.testing.assert_allclose(
                            after[metric].mean(), expected, rtol=0, atol=1e-12
                        )
                        record = dict(
                            **tags,
                            method=method,
                            top_k=k,
                            metric=metric,
                            alpha=alpha,
                            **describe(before[metric], after[metric]),
                        )
                        if metric == "nDCG_binary":
                            delta = after[metric] - before[metric]
                            record.update(
                                loss_gt_001_share=float((delta < -0.01).mean()),
                                loss_gt_005_share=float((delta < -0.05).mean()),
                            )
                        summaries.append(record)
                        export[f"{method}_{k}_{metric}"] = after[metric]
                    ndcg = after["nDCG_binary"] - before["nDCG_binary"]
                    plt = after["PLT"] - before["PLT"]
                    risks.append(
                        dict(
                            **tags,
                            method=method,
                            top_k=k,
                            alpha=alpha,
                            users=len(ids),
                            joint_gain_share=float(((ndcg > 0) & (plt > 0)).mean()),
                            tail_gain_accuracy_loss_share=float(
                                ((ndcg < 0) & (plt > 0)).mean()
                            ),
                            both_unchanged_share=float(
                                ((ndcg == 0) & (plt == 0)).mean()
                            ),
                        )
                    )
                    if alpha == 0:
                        assert all(np.array_equal(before[m], after[m]) for m in METRICS)
        dest = OUT / "users" / job["group"] / job["model"]
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / f"s{job['seed']}.npz", **export)
        print(
            "USER_AUDIT",
            index + 1,
            "/90",
            job["group"],
            job["model"],
            job["seed"],
            flush=True,
        )
    summary = pd.DataFrame(summaries)
    risk = pd.DataFrame(risks)
    assert len(summary) == 2160 and len(risk) == 720
    summary.to_csv(OUT / "per_seed_statistics.tsv", sep="\t", index=False)
    risk.to_csv(OUT / "per_seed_joint_outcomes.tsv", sep="\t", index=False)
    keys = ["group", "model", "method", "top_k", "metric"]
    numeric = [c for c in summary.select_dtypes("number") if c not in ("seed", "top_k")]
    combined = summary.groupby(keys)[numeric].agg(["mean", "std"])
    combined.columns = [f"{a}_{b}" for a, b in combined.columns]
    combined = combined.reset_index()
    combined.to_csv(OUT / "five_seed_summary.tsv", sep="\t", index=False)
    plot_summary(combined)
    assert all(sha(ROOT / n) == h for n, h in protected.items())
    files = {
        str(p.relative_to(OUT)): sha(p)
        for p in OUT.rglob("*")
        if p.is_file() and p.name not in ("complete.json", "plan.json")
    }
    save(
        OUT / "complete.json",
        dict(
            passed=True,
            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            jobs=90,
            comparisons=720,
            metric_summaries=2160,
            aggregate_replay_max_absolute_error=replay_max,
            saved_rankings_and_selections_unchanged=True,
            files=files,
            protected_input_hashes=protected,
        ),
    )


if __name__ == "__main__":
    # Meaningful check: unchanged users remain paired; opposite gains can cancel in the mean.
    check = describe(np.array([0.0, 1.0, 0.5]), np.array([0.2, 0.8, 0.5]))
    assert (
        abs(check["delta_mean"]) < 1e-15
        and check["increased_share"] == 1 / 3
        and check["decreased_share"] == 1 / 3
    )
    main()
