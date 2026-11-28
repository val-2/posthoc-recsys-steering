#!/usr/bin/env python3
"""Seed-42 MF loss pilot and six-method curves; see the experiment PROTOCOL.md.

WarpRec owns the model, loss, optimizer and metrics. This runner owns the frozen
split, paired batch schedule, validation-only selection and thesis transforms.
Training and analysis write only a new experiment, never historical results.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts.training import train_publication_backbones as training
from scripts.steering import thesis_six_method_rankings as six
from scripts.common.warprec_evaluation_adapter import (
    ROOT,
    METRICS,
    WarpRecRankingEvaluator,
    pinned_runtime,
)
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.bpr import (
    BPR,
)
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.mf_softmax import (
    MFSoftmax,
)

OUT = ROOT / "experiments/steering/mf_softmax_pilot"
SOURCE = ROOT / (
    "experiments/steering/grid32_backbone_search/ml100k_temporal/bpr/attempts/cap300/"
    "movielens_100k_temporal_split20261006_seed42_paired_epochs300_tuned_bpr_g10_s42"
)
GRID = tuple(
    itertools.product((0.0001, 0.0003, 0.001, 0.003), (0.0001, 0.001, 0.01, 0.03))
)


def ranked_points(frame):
    """Exact nDCG/APLT/alpha ordering; no cohort-runner runtime side effects."""
    return frame.sort_values(
        ["nDCG_binary", "APLT", "tick"], ascending=[False, False, True], kind="stable"
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def inputs():
    expected = json.loads((OUT / "inputs.json").read_text())
    for name, sha in expected["sha256"].items():
        if digest(SOURCE / name) != sha:
            raise ValueError(f"Input changed: {name}")
    frames = {
        name: pd.read_csv(SOURCE / f"{name}.tsv", sep="\t")
        for name in ("train", "validation", "test")
    }
    train = frames["train"]
    shape = (int(train.uidx.max()) + 1, int(train.iidx.max()) + 1)
    seen = sparse.csr_matrix(
        (np.ones(len(train), np.float32), (train.uidx, train.iidx)), shape=shape
    )
    if seen.nnz != len(train):
        raise ValueError("Duplicate training interaction")
    return frames, seen, expected


def metric_context(target, counts, partition, shape):
    dense = torch.zeros(shape, dtype=torch.float64)
    dense[target.uidx.to_numpy(), target.iidx.to_numpy()] = 1
    valid = dense.sum(1).gt(0)
    ndcg = nDCGRendle2020(k=10, num_users=shape[0]).set_dtype(torch.float64)
    aplt = APLT(k=10, num_users=shape[0], item_interactions=counts).set_dtype(
        torch.float64
    )
    aplt.long_tail = torch.tensor(partition["tail"], dtype=torch.long)
    return dense, valid, ndcg, aplt


def ranking_stats(rankings, context):
    target, valid, ndcg, aplt = context
    rankings = torch.as_tensor(rankings, dtype=torch.long)
    hits = target.gather(1, rankings)
    scores = ndcg.compute_scores(preds=hits, target=target, top_k_rel=hits)
    lt = torch.isin(rankings, aplt.long_tail)
    proportions = aplt._aggregate(lt, torch.full((len(rankings),), rankings.shape[1]))
    return dict(
        nDCG_binary=float(scores[valid].mean()), APLT=float(proportions[valid].mean())
    )


@torch.no_grad()
def rank(users, items, seen):
    pieces = []
    for start in range(0, len(users), 128):
        scores = users[start : start + 128] @ items.T
        six.discovery.mask_scores(scores, seen, start)
        top = scores.topk(20)
        if not top.values.isfinite().all():
            raise ValueError("Short candidate list")
        pieces.append(top.indices[:, :10])
    return torch.cat(pieces)


def train_fit(loss_name, index, device, *, smoke=False):
    runtime = pinned_runtime()
    frames, seen, frozen = inputs()
    lr, reg = GRID[index]
    epochs = 2 if smoke else 300
    directory = OUT / ("smoke" if smoke else "fits") / f"{loss_name}_g{index:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(
        loss=loss_name,
        seed=42,
        embedding_size=128,
        learning_rate=lr,
        reg_weight=reg,
        batch_size=2048,
        epochs=epochs,
        device=device,
        inputs=frozen,
        framework=runtime,
        runner_sha256=digest(__file__),
    )
    if (directory / "complete.json").exists():
        old = json.loads((directory / "complete.json").read_text())
        if old["spec"] != spec or old["checkpoint_sha256"] != digest(
            directory / "checkpoint.pt"
        ):
            raise ValueError("Completed fit has different code/settings/checkpoint")
        return directory
    if (directory / "spec.json").exists() and json.loads(
        (directory / "spec.json").read_text()
    ) != spec:
        raise ValueError("Refusing to overwrite a different unfinished fit")
    write_json(directory / "spec.json", spec)
    params = {
        key: spec[key]
        for key in (
            "embedding_size",
            "learning_rate",
            "reg_weight",
            "batch_size",
            "epochs",
        )
    }
    model = (BPR if loss_name == "bpr" else MFSoftmax)(
        params, dict(n_users=seen.shape[0], n_items=seen.shape[1]), seed=42
    ).to(device)
    optimizer = model.configure_optimizers()
    if any(group["weight_decay"] != 0 for group in optimizer.param_groups):
        raise ValueError("Unexpected optimizer weight decay")
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    context = metric_context(
        frames["validation"], counts, frozen["partition"], seen.shape
    )
    # Reuse the existing vectorized uniform rejection sampler. Its independent
    # stream preserves exactly the same positive and negative batches per loss.
    order_rng, negative_rng = np.random.default_rng(42), np.random.default_rng(43)
    positive_u, positive_i = (
        frames["train"].uidx.to_numpy(),
        frames["train"].iidx.to_numpy(),
    )
    history, best, start = [], -float("inf"), time.monotonic()
    schedule_hash = hashlib.sha256()
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")
    for epoch in range(1, epochs + 1):
        order = order_rng.permutation(len(positive_u))
        us, ps = positive_u[order], positive_i[order]
        ns = training.negative_samples(negative_rng, us, seen)
        for values in (us, ps, ns):
            schedule_hash.update(values.astype("<i8", copy=False).tobytes())
        values = [torch.from_numpy(v).to(device) for v in (us, ps, ns)]
        epoch_loss = torch.zeros((), device=device)
        model.train()
        for begin in range(0, len(us), 2048):
            batch = tuple(v[begin : begin + 2048] for v in values)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_step(batch, begin // 2048)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(batch[0]) / len(us)
        if not epoch_loss.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            users = model.user_embedding.weight.detach().cpu()
            items = model.item_embedding.weight[:-1].detach().cpu()
            stats = ranking_stats(rank(users, items, seen), context)
            history.append(
                dict(
                    epoch=epoch,
                    training_loss=float(epoch_loss),
                    seconds=time.monotonic() - start,
                    **stats,
                )
            )
            if stats["nDCG_binary"] > best:
                best = stats["nDCG_binary"]
                torch.save(
                    dict(
                        users=users.clone(),
                        items=items.clone(),
                        epoch=epoch,
                        validation_ndcg=best,
                        state_dict={
                            k: v.cpu().clone() for k, v in model.state_dict().items()
                        },
                    ),
                    directory / "checkpoint.pt",
                )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            if epoch % 50 == 0 or epoch == epochs:
                print(
                    loss_name,
                    index,
                    epoch,
                    stats,
                    f"{time.monotonic() - start:.1f}s",
                    flush=True,
                )
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    manifest.update(
        model="mf_" + loss_name,
        seed=42,
        epochs=epochs,
        embedding_dim=128,
        learning_rate=lr,
        reg_weight=reg,
    )
    write_json(directory / "manifest.json", manifest)
    for name in ("train.tsv", "validation.tsv", "test.tsv"):
        link = directory / name
        if not link.exists():
            link.symlink_to(os.path.relpath(SOURCE / name, directory))
    state = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    write_json(
        directory / "complete.json",
        dict(
            spec=spec,
            checkpoint_sha256=digest(directory / "checkpoint.pt"),
            best_epoch=state["epoch"],
            validation_ndcg=best,
            batch_schedule_sha256=schedule_hash.hexdigest(),
            seconds=time.monotonic() - start,
            test_used=False,
        ),
    )
    return directory


@torch.no_grad()
def residual_scores(directory, seen):
    state = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    users, items = state["users"], state["items"]
    train = pd.read_csv(directory / "train.tsv", sep="\t")
    history = sparse.csr_matrix(
        (np.ones(len(train), np.float32), (train.uidx, train.iidx)), shape=seen.shape
    )
    profile = torch.from_numpy(
        np.asarray(history @ items.numpy()) / np.diff(history.indptr)[:, None]
    ).float()
    bases, deltas, norms = [], [], []
    for start in range(0, len(users), 128):
        u = users[start : start + 128]
        base = u @ items.T
        six.discovery.mask_scores(base, seen, start)
        values, indices = base.topk(200)
        tau = values.std(1, unbiased=False).clamp_min(0.05)
        mean = ((values / tau[:, None]).softmax(1)[:, :, None] * items[indices]).sum(1)
        residual = profile[start : start + len(u)] - mean
        step = six.discovery.unit_step(residual, u)
        # Cache the direction only; apply alpha before the matmul, as in the
        # current inference arithmetic, rather than scaling rounded deltas.
        bases.append(base)
        deltas.append(step)
        norms.append(torch.stack((u.norm(dim=1), residual.norm(dim=1)), dim=1))
    return torch.cat(bases), torch.cat(deltas), items, torch.cat(norms)


def residual_ranking(base, step, items, alpha):
    result = []
    for start in range(0, len(base), 128):
        scores = (
            base[start : start + 128] + (alpha * step[start : start + 128]) @ items.T
        )
        result.append(scores.topk(20).indices[:, :10])
    return torch.cat(result)


def analyze():
    frames, seen, frozen = inputs()
    results_dir = OUT / "analysis"
    if results_dir.exists():
        raise FileExistsError("Analysis already exists; preserve it")
    records, schedules = [], set()
    for loss_name in ("bpr", "softmax"):
        for index in range(len(GRID)):
            directory = OUT / "fits" / f"{loss_name}_g{index:02d}"
            done = json.loads((directory / "complete.json").read_text())
            if done["checkpoint_sha256"] != digest(directory / "checkpoint.pt"):
                raise ValueError("Checkpoint changed")
            schedules.add(done["batch_schedule_sha256"])
            records.append(
                dict(
                    loss=loss_name,
                    grid_index=index,
                    path=str(directory.relative_to(ROOT)),
                    learning_rate=GRID[index][0],
                    reg_weight=GRID[index][1],
                    validation_ndcg=done["validation_ndcg"],
                    best_epoch=done["best_epoch"],
                )
            )
    if len(schedules) != 1:
        raise ValueError("Losses/configurations did not receive identical batches")
    candidates = pd.DataFrame(records)
    winners = (
        candidates.sort_values(
            ["validation_ndcg", "learning_rate", "reg_weight"],
            ascending=[False, True, True],
        )
        .groupby("loss", sort=True)
        .head(1)
    )
    results_dir.mkdir()
    candidates.to_csv(results_dir / "tuning.tsv", sep="\t", index=False)
    write_json(
        results_dir / "checkpoints_selected.json",
        dict(winners=winners.to_dict("records"), test_used=False),
    )
    curves, selected_rows, diagnostics = [], [], []
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    context = metric_context(
        frames["validation"], counts, frozen["partition"], seen.shape
    )
    # Freeze both alphas before reading any test metric or drawing test curves.
    chosen = {}
    for row in winners.itertuples():
        directory = ROOT / row.path
        base, step, items, norms = residual_scores(directory, seen)
        points = {}
        for previous, stride in ((None, 100), (100, 10), (10, 1)):
            if previous is None:
                ticks = range(0, 16001, stride)
            else:
                ticks = sorted(
                    {
                        t
                        for center in ranked_points(
                            pd.DataFrame(points.values())
                        ).tick.head(5)
                        for t in range(
                            max(0, int(center) - previous),
                            min(16000, int(center) + previous) + 1,
                            stride,
                        )
                    }
                    - points.keys()
                )
            for tick in ticks:
                stats = ranking_stats(
                    residual_ranking(base, step, items, tick / 20000), context
                )
                points[tick] = dict(tick=tick, alpha=tick / 20000, **stats)
        table = pd.DataFrame(points.values()).sort_values("tick")
        win = ranked_points(table).iloc[0]
        chosen[row.loss] = dict(
            alpha=float(win.alpha),
            tick=int(win.tick),
            validation_ndcg=float(win.nDCG_binary),
            validation_aplt=float(win.APLT),
        )
        table.to_csv(
            results_dir / f"{row.loss}_validation_alpha.tsv", sep="\t", index=False
        )
        ratios = (norms[:, 1] / norms[:, 0]).numpy()
        finite = ratios[np.isfinite(ratios)]
        diagnostics.append(
            dict(
                loss=row.loss,
                mean=float(finite.mean()),
                q25=float(np.quantile(finite, 0.25)),
                median=float(np.median(finite)),
                q75=float(np.quantile(finite, 0.75)),
                undefined=int((~np.isfinite(ratios)).sum()),
                user_norm_mean=float(norms[:, 0].mean()),
                residual_norm_mean=float(norms[:, 1].mean()),
                context="validation candidates; train history",
            )
        )
    write_json(
        results_dir / "alphas_selected.json", dict(selections=chosen, test_used=False)
    )
    pd.DataFrame(diagnostics).to_csv(
        results_dir / "residual_norms.tsv", sep="\t", index=False
    )
    for row in winners.itertuples():
        directory = ROOT / row.path
        rankings, partition = six.generate_rankings(
            directory, directory, 128, partition=frozen["partition"]
        )
        observed = seen + sparse.csr_matrix(
            (
                np.ones(len(frames["validation"])),
                (frames["validation"].uidx, frames["validation"].iidx),
            ),
            shape=seen.shape,
        )
        base, step, items, _ = residual_scores(directory, observed)
        rankings["selected_residual"] = residual_ranking(
            base, step, items, chosen[row.loss]["alpha"]
        ).numpy()
        np.savez_compressed(results_dir / f"{row.loss}_rankings.npz", **rankings)
        evaluator = WarpRecRankingEvaluator(
            frames["train"],
            frames["test"],
            validation=frames["validation"],
            partition=partition,
        )
        baseline = evaluator.evaluate(rankings["baseline"]).iloc[0].to_dict()
        for method in six.METHODS:
            for alpha in six.GRIDS[method]:
                metrics = (
                    baseline
                    if alpha == 0
                    else evaluator.evaluate(rankings[f"{method}:{alpha:g}"])
                    .iloc[0]
                    .to_dict()
                )
                record = dict(
                    loss=row.loss,
                    seed=42,
                    epochs=300,
                    method=method,
                    alpha=alpha,
                    **metrics,
                )
                for key, column, sign in (
                    ("nDCG_binary", "ndcg_gain_pct", 1),
                    ("APLT", "aplt_gain_pct", 1),
                    ("ItemCoverage", "coverage_gain_pct", 1),
                    ("ARP", "arp_reduction_pct", -1),
                    ("Gini", "gini_reduction_pct", -1),
                    ("PopREO", "popreo_reduction_pct", -1),
                ):
                    record[column] = (
                        sign * 100 * (metrics[key] - baseline[key]) / baseline[key]
                        if baseline[key]
                        else float("nan")
                    )
                record["ndcg_binary_loss_pct"] = -record["ndcg_gain_pct"]
                curves.append(record)
        for condition, key in (
            ("baseline", "baseline"),
            ("residual", "selected_residual"),
        ):
            metrics = evaluator.evaluate(rankings[key]).iloc[0].to_dict()
            selected_rows.append(
                dict(
                    loss=row.loss,
                    condition=condition,
                    alpha=0.0 if condition == "baseline" else chosen[row.loss]["alpha"],
                    **metrics,
                )
            )
    curves = pd.DataFrame(curves)
    curves.to_csv(results_dir / "six_methods.tsv", sep="\t", index=False)
    pd.DataFrame(selected_rows).to_csv(
        results_dir / "selected_test.tsv", sep="\t", index=False
    )
    plot(curves)
    write_json(
        results_dir / "complete.json",
        dict(
            passed=True,
            runtime=pinned_runtime(),
            inputs=frozen,
            batch_schedule_sha256=next(iter(schedules)),
            test_selection=False,
            curve_rows=len(curves),
            selections=chosen,
            runner_sha256=digest(__file__),
            files={p.name: digest(p) for p in results_dir.iterdir() if p.is_file()},
        ),
    )


def plot(frame):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from scripts.plots import plot_backbone_comparison as plotting

    fig, axes = plotting.figure_layout()
    means = tuple(
        plotting.summary(frame[frame.loss.eq(loss)], six.METHODS, six.GRIDS)
        for loss in ("bpr", "softmax")
    )
    xlim, ylim = plotting.shared_limits(means, six.METHODS)
    for side, (loss_name, data) in enumerate(zip(("bpr", "softmax"), means)):
        for index, (metric, label) in enumerate(six.covariance.METRICS):
            ax = axes[index, side]
            for method in six.METHODS:
                line = data[data.method.eq(method)].sort_values("alpha")
                style = (
                    "--"
                    if method == "axis_original"
                    else "-."
                    if method == "axis_attenuation_norm_preserve"
                    else "-"
                )
                ax.plot(
                    line.ndcg_binary_loss_pct,
                    line[metric],
                    color=six.six.COLORS[method],
                    label=six.six.LABELS[method],
                    linestyle=style,
                    linewidth=2,
                    marker="o" if method == "profile_euclidean" else None,
                    markersize=3,
                )
            ax.axvline(5, color="#dc2626", linestyle=":", linewidth=1)
            ax.axvline(0, color="#cbd5e1", linewidth=0.8)
            ax.scatter([0], [0], color="#111827", s=20, zorder=5)
            ax.set(xlim=xlim, ylim=ylim[metric], title=label)
            xticks = MaxNLocator(nbins=5).tick_values(*xlim)
            ax.set_xticks(
                np.unique(
                    np.r_[xticks[(xticks >= xlim[0]) & (xticks <= xlim[1])], 12.0]
                )
            )
            ax.set_yticks(MaxNLocator(nbins=5).tick_values(*ylim[metric]))
            ax.set_xlim(xlim)
            ax.set_ylim(ylim[metric])
            six.covariance.configure(ax)
            if side:
                other = axes[index, 0]
                assert (
                    ax.get_xlim() == other.get_xlim()
                    and ax.get_ylim() == other.get_ylim()
                )
                np.testing.assert_array_equal(ax.get_xticks(), other.get_xticks())
                np.testing.assert_array_equal(ax.get_yticks(), other.get_yticks())
        bounds = axes[0, side].get_position()
        fig.text(
            (bounds.x0 + bounds.x1) / 2,
            0.892,
            f"MF-{'BPR' if loss_name == 'bpr' else 'full softmax'}\n"
            "max 300 epochs | seed 42 | independent validation tuning\n"
            + plotting.baseline_text(frame[frame.loss.eq(loss_name)]),
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            linespacing=1.5,
        )
    fig.suptitle(
        "MovieLens 100K - MF loss pilot - six steering methods",
        y=0.986,
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.965,
        "Same per-user temporal split and architecture; descriptive test curves",
        ha="center",
        fontsize=11,
        color="#64748b",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.949),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.012,
        "Negative x: higher accuracy. Higher y: larger metric benefit. Each curve is relative to its own baseline; one training seed.",
        ha="center",
        fontsize=9.5,
        color="#64748b",
    )
    fig.savefig(OUT / "analysis/six_methods_mf_bpr_vs_softmax.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "analyze", "plot"))
    parser.add_argument("--loss", choices=("bpr", "softmax"))
    parser.add_argument("--index", type=int, choices=range(16))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase == "train":
        if args.loss is None or args.index is None:
            parser.error("train requires --loss and --index")
        train_fit(args.loss, args.index, args.device, smoke=args.smoke)
    elif args.phase == "analyze":
        analyze()
    else:
        plot(pd.read_csv(OUT / "analysis/six_methods.tsv", sep="\t"))


if __name__ == "__main__":
    main()
