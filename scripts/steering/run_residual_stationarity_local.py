"""Evaluate R0--R3 locally after the separate selected-configuration CPU fits.

Raw checkpoints and validation-only selection are retained. WarpRec owns all
six metrics; the thesis owns geometry, list overlap and descriptive figures.
This produces a separate experiment, never edits the published report.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import warprec
from warprec.evaluation import Evaluator

from scripts.steering import residual_stationarity as geometry
from scripts.common.residual_selection_rules import ranked_points, DENOMINATOR
from scripts.common.softmax_gpu_common import ROOT, read, save, sha, source_data, matrix
from scripts.common.warprec_evaluation_adapter import WarpRecRankingEvaluator, METRICS
from scripts.training import run_softmax_selected_cpu as cpu

OUT = ROOT / "experiments/analysis/residual_stationarity_local_20261111"
PLAN = OUT / "CPU_analysis_plan.json"
MEASURES = tuple(METRICS)


class NativeLists:
    """Stream the original direct-metric protocol, with bounded CPU ground truth.

    The adapter checks ID mapping, target/seen separation and the frozen
    popularity partition. Metric updates visit only users with held-out targets.
    """

    def __init__(self, frames, p, phase, reference):
        self.adapter = WarpRecRankingEvaluator(
            frames["train"],
            frames[phase],
            validation=frames["validation"] if phase == "test" else None,
            partition=p["partition"],
            cutoffs=(10, 20),
            reference=reference,
        )
        dataset = self.adapter.datasets["all"]
        self.target = matrix(frames[phase], tuple(p["shape"]))
        self.ids = np.flatnonzero(np.diff(self.target.indptr))
        self.evaluator = Evaluator(
            list(METRICS.values()), [10, 20], train_set=dataset.train_set.get_sparse()
        )
        for metrics in self.evaluator.metrics.values():
            for metric in metrics:
                for attr, key in (("short_head", "head"), ("long_tail", "tail")):
                    if hasattr(metric, attr):
                        setattr(
                            metric,
                            attr,
                            torch.tensor(p["partition"][key], dtype=torch.long),
                        )
                metric.set_dtype(torch.float64)

    def direct(self, ranks):
        assert ranks.shape == (self.target.shape[0], 20)
        assert (np.diff(np.sort(ranks, axis=1), axis=1) > 0).all()
        assert ranks.min() >= 0 and ranks.max() < self.target.shape[1]
        seen = self.adapter.seen[np.repeat(np.arange(len(ranks)), 20), ranks.ravel()]
        assert not (seen.nnz if sparse.issparse(seen) else np.asarray(seen).any())
        self.evaluator.reset_metrics()
        for begin in range(0, len(self.ids), 128):
            ids = torch.tensor(self.ids[begin : begin + 128])
            ground = torch.from_numpy(self.target[ids.numpy()].toarray()).double()
            indices = torch.from_numpy(ranks[ids.numpy()].astype(np.int64))
            for k, metrics in self.evaluator.metrics.items():
                preds = -torch.arange(k, dtype=torch.float64).expand(len(ids), -1)
                blocks = dict(
                    binary_relevance=ground,
                    valid_users=torch.ones(len(ids), dtype=torch.bool),
                    user_indices=ids,
                    **{
                        f"top_{k}_indices": indices[:, :k],
                        f"top_{k}_values": preds,
                        f"top_{k}_binary_relevance": ground.gather(1, indices[:, :k]),
                    },
                )
                for metric in metrics:
                    metric.update(preds, **blocks)
        result = self.evaluator.compute_results()
        return [
            dict(
                top_k=k,
                **{
                    name: float(result[k][native].double().nanmean())
                    if isinstance(result[k][native], torch.Tensor)
                    else float(result[k][native])
                    for name, native in METRICS.items()
                },
            )
            for k in (10, 20)
        ]


def prepare():
    if PLAN.exists():
        return read(PLAN)
    assert read(cpu.OUT / "run_complete.json")["passed"]
    training = cpu.verify()
    old = read(OUT / "plan.json")
    jobs = []
    for j in old["jobs"]:
        new = dict(j)
        if j["loss"] == "softmax":
            directory = cpu.OUT / "fits" / j["group"] / j["model"] / f"s{j['seed']}"
            receipt = read(directory / "complete.json")
            assert receipt["passed"] and receipt["spec"]["setting"] == j["setting"]
            assert (
                receipt["spec"]["job"]["seed"] == j["seed"] and not receipt["test_used"]
            )
            assert all(sha(directory / n) == h for n, h in receipt["files"].items())
            new.update(
                checkpoint=str((directory / "best.pt").relative_to(ROOT)),
                checkpoint_sha256=receipt["files"]["best.pt"],
                validation_ndcg=receipt["row"]["validation_ndcg"],
                best_epoch=receipt["row"]["best_epoch"],
                checkpoint_origin="new CPU fit at prior selected configuration",
            )
        else:
            assert sha(ROOT / j["checkpoint"]) == j["checkpoint_sha256"]
            new["checkpoint_origin"] = "existing frozen BPR checkpoint"
        jobs.append(new)
    sources = dict(old["sources"])
    sources["scripts/steering/run_residual_stationarity_local.py"] = sha(__file__)
    sources[str((cpu.OUT / "plan.json").relative_to(ROOT))] = sha(cpu.OUT / "plan.json")
    result = dict(
        created_utc=cpu.now(),
        jobs=jobs,
        sources=sources,
        groups_expected=18,
        analyses_expected=90,
        curve_rows_expected=11520,
        scoring_device="cpu",
        main_cutoff=10,
        secondary_cutoff=20,
        new_training_source=str(cpu.OUT.relative_to(ROOT)),
        original_CUDA_input_plan_sha256=sha(OUT / "plan.json"),
        CPU_CUDA_equivalence_claimed=False,
        test_used_for_selection=False,
        framework_source_hashes=training["framework_source_hashes"],
    )
    save(OUT / "framework_reference.json", dict(commit=training["framework_commit"]))
    save(PLAN, result)
    return result


def verify(plan):
    for path, digest in plan["sources"].items():
        assert sha(ROOT / path) == digest, path
    framework = Path(warprec.__file__).resolve().parent
    assert {
        str(p.relative_to(framework)): sha(p) for p in framework.rglob("*.py")
    } == plan["framework_source_hashes"]


def load(job):
    path = ROOT / job["checkpoint"]
    assert sha(path) == job["checkpoint_sha256"]
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = None
    if job["loss"] == "softmax":
        cls = (
            cpu.original.MFSoftmax
            if job["model"] == "mf_softmax"
            else cpu.original.LightGCNSoftmax
        )
        model = cls.from_checkpoint(state["warprec"]).cpu().eval()
        assert model.temperature == job["tau"] and model.reg_weight == job["rho"]
        assert all(p["weight_decay"] == 0 for p in state["optimizer"]["param_groups"])
        with torch.no_grad():
            users, items = (
                model.propagate_embeddings()
                if job["model"] == "lightgcn_softmax"
                else (model.user_embedding.weight, model.item_embedding.weight)
            )
        items = items[: model.n_items]
    else:
        users, items = state["users"], state["items"]
    return (
        users.detach().float().contiguous(),
        items.detach().float().contiguous(),
        model,
    )


def gradient_check(model, train, users, items, tau, rho):
    """Real MF checkpoint: analytical user gradient vs native loss, no update."""
    ids = np.arange(min(3, len(users)))
    uid = np.repeat(ids, np.diff(train.indptr)[ids])
    positive = np.concatenate(
        [train.indices[train.indptr[u] : train.indptr[u + 1]] for u in ids]
    )
    negative = []
    for u in uid:
        seen = set(train.indices[train.indptr[u] : train.indptr[u + 1]])
        negative.append(next(i for i in range(len(items)) if i not in seen))
    m = cpu.original.MFSoftmax.from_checkpoint(model.get_state()).double()
    batch = tuple(torch.tensor(a, dtype=torch.long) for a in (uid, positive, negative))
    loss = m.training_step(batch, 0)
    (actual,) = torch.autograd.grad(loss, m.user_embedding.weight)
    p, q = m.user_embedding.weight, m.item_embedding.weight[: len(items)]
    h = geometry.history_mean(train, q.detach())
    expected = torch.zeros_like(p)
    for u in ids:
        residual = h[u] - (p[u] @ q.T / tau).softmax(0) @ q
        expected[u] = (
            np.count_nonzero(uid == u) / len(uid) * (-residual / tau + rho * p[u])
        )
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    return dict(
        passed=True,
        users_checked=len(ids),
        no_optimizer_step=True,
        max_absolute_error=float((actual - expected).abs().max().detach()),
    )


def analyze(job, plan):
    directory = OUT / "CPU_analysis" / job["group"] / job["model"] / f"s{job['seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(plan_sha256=sha(PLAN), checkpoint_sha256=job["checkpoint_sha256"])
    if (directory / "complete.json").exists():
        old = read(directory / "complete.json")
        assert old["identity"] == identity and all(
            sha(directory / n) == h for n, h in old["files"].items()
        )
        return
    p = next(
        p
        for p in read(
            ROOT / "experiments/steering/softmax_retuned_report_20261109/plans.json"
        )
        if p["group"] == job["group"]
        and p["base_model"]
        == ("bpr" if job["model"] in ("bpr", "mf_softmax") else "lightgcn")
    )
    frames, train = source_data(p)  # Test targets are not loaded before selection.
    users, items, model = load(job)
    rho = job["rho"] if job["model"] == "mf_softmax" else None
    diagnostic = geometry.diagnostics(users, items, train, job["tau"], rho)
    diagnostic.to_csv(
        directory / "diagnostics.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    check = (
        gradient_check(model, train, users, items, job["tau"], rho)
        if rho is not None
        else dict(applicable=False)
    )
    save(directory / "gradient_verification.json", check)
    rows, choices, stored = [], {}, {}
    for phase in ("validation", "test"):
        if phase == "test":
            frames, _ = source_data(p, test=True)
        observed = (
            train
            if phase == "validation"
            else train + matrix(frames["validation"], train.shape)
        )
        ranks = geometry.curves(users, items, train, observed, job["tau"])
        evaluator = NativeLists(frames, p, phase, OUT / "framework_reference.json")
        cache = {key: evaluator.direct(value) for key, value in ranks.items()}
        # Independent full native adapter on the real pilot baseline, both cutoffs.
        if job == plan["jobs"][0]:
            reference = evaluator.adapter.evaluate(ranks["baseline"])
            for r in cache["baseline"]:
                other = reference[reference.top_k.eq(r["top_k"])].iloc[0]
                for metric in MEASURES:
                    np.testing.assert_allclose(
                        r[metric], other[metric], rtol=1e-12, atol=1e-12
                    )
        if phase == "validation" and job["loss"] == "softmax":
            np.testing.assert_allclose(
                cache["baseline"][0]["nDCG_binary"],
                job["validation_ndcg"],
                rtol=0,
                atol=1e-12,
            )
        baseline = ranks["baseline"]
        for method in geometry.VARIANTS:
            for alpha in geometry.GRID:
                key = f"{method}:{alpha:g}" if alpha else "baseline"
                selected = evaluator.ids
                overlap = (
                    (ranks[key][selected, :10, None] == baseline[selected, None, :10])
                    .any(2)
                    .sum(1)
                )
                for metrics in cache[key]:
                    rows.append(
                        dict(
                            phase=phase,
                            method=method,
                            alpha=alpha,
                            tick=round(alpha * DENOMINATOR),
                            overlap_top10=float(overlap.mean() / 10),
                            replaced_top10=float((10 - overlap).mean()),
                            **metrics,
                        )
                    )
        if phase == "validation":
            frame = pd.DataFrame(rows)
            frame.to_csv(directory / "validation_curves.tsv", sep="\t", index=False)
            for method in geometry.VARIANTS:
                win = ranked_points(
                    frame[frame.method.eq(method) & frame.top_k.eq(10)], "aplt"
                ).iloc[0]
                choices[method] = dict(
                    alpha=float(win.alpha),
                    validation_ndcg=float(win.nDCG_binary),
                    validation_aplt=float(win.APLT),
                )
            # Persist the choice while only validation targets have been opened.
            save(
                directory / "selection.json",
                dict(
                    identity=identity,
                    choices=choices,
                    test_targets_loaded=False,
                    validation_curves_sha256=sha(directory / "validation_curves.tsv"),
                ),
            )
        stored[f"{phase}_baseline"] = baseline
        for method, choice in choices.items():
            stored[f"{phase}_{method}"] = (
                ranks[f"{method}:{choice['alpha']:g}"] if choice["alpha"] else baseline
            )
        del ranks, evaluator, cache
    frame = pd.DataFrame(rows)
    assert len(frame) == 128
    frame.to_csv(directory / "curves.tsv", sep="\t", index=False)
    operational = frame[
        frame.apply(lambda r: r.alpha == choices[r.method]["alpha"], axis=1)
    ]
    operational.to_csv(directory / "selected_metrics.tsv", sep="\t", index=False)
    np.savez_compressed(directory / "selected_rankings.npz", **stored)
    files = [
        "diagnostics.tsv.gz",
        "gradient_verification.json",
        "validation_curves.tsv",
        "selection.json",
        "curves.tsv",
        "selected_metrics.tsv",
        "selected_rankings.npz",
    ]
    save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=identity,
            execution_device="cpu",
            rows=128,
            test_used_for_selection=False,
            files={n: sha(directory / n) for n in files},
        ),
    )
    print("ANALYSIS_COMPLETE", job["group"], job["model"], job["seed"], flush=True)


def plot_case(group, model, g, d, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(geometry.VARIANTS, ("#6b7280", "#2563eb", "#d97706", "#7c3aed")))
    seeds = g.seed.nunique()
    fig, axes = plt.subplots(5, 1, figsize=(7, 13), layout="constrained")
    for ax, metric in zip(axes, MEASURES[1:]):
        for method in geometry.VARIANTS:
            points = (
                g[g.method.eq(method)].groupby("alpha")[["nDCG_binary", metric]].mean()
            )
            x, y = points.nDCG_binary.to_numpy(), points[metric].to_numpy()
            (line,) = ax.plot(
                x, y, "o-", color=colors[method], label=method, markersize=3
            )
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
        ax.set_ylabel(metric)
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel("nDCG@10 (absolute)")
    fig.suptitle(
        f"{group} · {model} · CPU analysis · {seeds} seed(s)\nFull alpha grid 0–0.8; test curves are descriptive"
    )
    paths = [destination / f"CPU-{group}-{model}-curves.png"]
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, metric in zip(axes, ("cosine", "orthogonal_fraction", "epsilon")):
        values = d[metric].dropna()
        if len(values):
            ax.hist(values, bins=40, color=colors["R3"])
            ax.axvline(values.median(), color="black", ls="--", label="median")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "MF-softmax only", ha="center", transform=ax.transAxes)
        ax.set_xlabel(metric)
        ax.set_ylabel("user × seed observations")
    fig.suptitle(f"{group} · {model} · R0 geometry · {seeds} seed(s)")
    paths.append(destination / f"CPU-{group}-{model}-diagnostics.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return {path.name: sha(path) for path in paths}


def summarize(plan):
    frames, diagnostics, selected_frames = [], [], []
    for job in plan["jobs"]:
        directory = (
            OUT / "CPU_analysis" / job["group"] / job["model"] / f"s{job['seed']}"
        )
        tags = {k: job[k] for k in ("group", "model", "seed")}
        frames.append(pd.read_csv(directory / "curves.tsv", sep="\t").assign(**tags))
        diagnostics.append(
            pd.read_csv(directory / "diagnostics.tsv.gz", sep="\t").assign(**tags)
        )
        selected_frames.append(
            pd.read_csv(directory / "selected_metrics.tsv", sep="\t").assign(**tags)
        )
    frame, diag = (
        pd.concat(frames, ignore_index=True),
        pd.concat(diagnostics, ignore_index=True),
    )
    assert (
        len(frame) == 11520
        and frame.groupby(["group", "model"]).seed.nunique().eq(5).all()
    )
    frame.to_csv(OUT / "CPU_curves.tsv", sep="\t", index=False)
    selected = pd.concat(selected_frames, ignore_index=True)
    assert len(selected) == 1440
    selected.to_csv(OUT / "CPU_selected_metrics.tsv", sep="\t", index=False)
    selected.groupby(["group", "model", "phase", "method", "top_k"])[
        list(MEASURES) + ["alpha", "overlap_top10", "replaced_top10"]
    ].agg(["mean", "std"]).to_csv(OUT / "CPU_selected_summary.tsv", sep="\t")
    frame[frame.method.eq("R0") & frame.alpha.eq(0)].to_csv(
        OUT / "CPU_baselines.tsv", sep="\t", index=False
    )
    keys = ["group", "model", "phase", "method", "alpha", "top_k"]
    frame.groupby(keys)[list(MEASURES) + ["overlap_top10", "replaced_top10"]].agg(
        ["mean", "std"]
    ).to_csv(OUT / "CPU_curve_summary.tsv", sep="\t")
    diag.groupby(["group", "model", "seed"])[
        ["cosine", "orthogonal_fraction", "epsilon"]
    ].describe(percentiles=[0.25, 0.5, 0.75]).to_csv(
        OUT / "CPU_diagnostic_summary.tsv", sep="\t"
    )
    figures, interpretation = (
        {},
        [
            "# CPU analysis of the residual: results",
            "",
            "Softmax hyperparameters selected in the earlier CUDA tuning; new CPU replicas. "
            "The BPR checkpoints are the frozen ones. The differences do not causally isolate the loss alone. "
            "Operational selection on validation; descriptive test curves. Alpha 0.05 is the illustrative point "
            "already used in the earlier studies, not a parameter selected on test.",
            "",
        ],
    )
    for (group, model), g in frame[frame.phase.eq("test") & frame.top_k.eq(10)].groupby(
        ["group", "model"]
    ):
        d = diag[diag.group.eq(group) & diag.model.eq(model)]
        figures.update(plot_case(group, model, g, d, OUT))
        baseline = g[g.method.eq("R0") & g.alpha.eq(0)].set_index("seed")
        interpretation.extend(
            [
                f"## {group} — {model}",
                f"Baseline test: nDCG@10 {baseline.nDCG_binary.mean():.6f} ± {baseline.nDCG_binary.std():.6f}; "
                f"APLT {baseline.APLT.mean():.6f} ± {baseline.APLT.std():.6f} (5 seeds). "
                f"R0 geometric medians: cosine {d.cosine.median():.6f}, orthogonal fraction {d.orthogonal_fraction.median():.6f}.",
            ]
        )
        if model == "mf_softmax":
            interpretation.append(
                f"Median relative error of the stationarity relation: {d.epsilon.median():.6f}. "
                "The native loss and the actual gradient are verified; the gap describes the checkpoint selected "
                "on validation, without attributing to it convergence to the training optimum."
            )
        else:
            interpretation.append(
                "For this model the MF-softmax relation is not a constraint "
                "on the final representations: the measures are descriptive."
            )
        interpretation.append("")
        for method in geometry.VARIANTS:
            point = g[g.method.eq(method) & g.alpha.eq(0.05)].set_index("seed")
            ndcg = 100 * (point.nDCG_binary / baseline.nDCG_binary - 1)
            aplt = 100 * (point.APLT / baseline.APLT - 1)
            interpretation.append(
                f"- {method}, alpha 0.05: nDCG {ndcg.mean():+.3f}% ± {ndcg.std():.3f}, "
                f"APLT {aplt.mean():+.3f}% ± {aplt.std():.3f}, overlap top 10 {100 * point.overlap_top10.mean():.3f}%. "
                "Sample means and SDs across the five seeds."
            )
        interpretation.append("")
    assert len(figures) == 36
    save(OUT / "CPU_figures.json", figures)
    (OUT / "CPU_interpretation.md").write_text("\n".join(interpretation) + "\n")


def run():
    implementation = read(OUT / "CPU_implementation_verification.json")
    assert implementation["passed"]
    for path, digest in implementation["sources"].items():
        assert sha(ROOT / path) == digest, path
    plan = prepare()
    verify(plan)
    assert read(cpu.OUT / "integration_verified.json")["passed"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (OUT / "CPU_analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for index, job in enumerate(plan["jobs"]):
                analyze(job, plan)
                save(
                    OUT / "CPU_progress.json",
                    dict(completed=index + 1, expected=90, updated_utc=cpu.now()),
                )
            summarize(plan)
            save(
                OUT / "CPU_complete.json",
                dict(
                    passed=True,
                    analyses=90,
                    groups=18,
                    seeds=5,
                    curve_rows=11520,
                    figures=36,
                    execution_device="cpu",
                    test_used_for_selection=False,
                    completed_utc=cpu.now(),
                ),
            )
        except BaseException:
            save(
                OUT / "CPU_failure.json",
                dict(utc=cpu.now(), traceback=traceback.format_exc()),
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run",))
    parser.parse_args()
    run()
