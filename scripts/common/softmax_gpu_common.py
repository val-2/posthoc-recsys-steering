"""GPU scoring/metrics for the softmax extension; no metric formulas live here.

WarpRec supplies masking, binary nDCG and all final metrics. Existing thesis
functions supply the six transformations and candidate-temperature weighting.
CPU work is limited to data loading, uniform sampling, persistence and plotting.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn

from scripts.plots import plot_posthoc_six_methods as six
from scripts.plots.plot_publication_temperature_tradeoffs import (
    candidate_mean,
    TEMPERATURES,
)
from scripts.common.warprec_evaluation_adapter import (
    ROOT,
    METRICS,
    WarpRecRankingEvaluator,
    pinned_runtime,
)
from warprec.data.ranking import SeenItems
from warprec.evaluation import Evaluator
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020

OUT = ROOT / "experiments/steering/softmax_grid32_gpu"
SEEDS = (42, 123, 2026, 7, 99)
DEVICE = "cuda"
GROUPS = (
    "amazon_temporal",
    "lastfm_provided",
    "ml100k_global",
    "ml100k_temporal",
    "ml1m_temporal",
)
TITLES = {
    "amazon_temporal": "Amazon Video Games 2014 5-core — per-user temporal",
    "lastfm_provided": "LastFM — public test and random validation",
    "ml100k_global": "MovieLens 100K — global temporal",
    "ml100k_temporal": "MovieLens 100K — per-user temporal",
    "ml1m_temporal": "MovieLens 1M — per-user temporal",
}
BACKBONES = {"mf_softmax": "MF", "lightgcn_softmax": "LightGCN"}
REVISION = OUT / "loss_comparison"


def sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def gpu_runtime(reference=None):
    """Deterministic CUDA settings plus the verified WarpRec runtime.

    ``reference`` defaults to the central pin in config/warprec; replayed plans
    pass their own recorded WarpRec commit.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA; no CPU fallback")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(
        **(pinned_runtime() if reference is None else pinned_runtime(reference)),
        device=DEVICE,
        gpu=torch.cuda.get_device_name(),
        training_dtype="float32",
        metric_dtype="float64",
        amp=False,
        tf32=False,
    )


def matrix(frame, shape):
    return sparse.csr_matrix(
        (np.ones(len(frame), np.float32), (frame.uidx, frame.iidx)), shape=shape
    )


def source_data(plan, *, test=False):
    source = ROOT / plan["source"]
    names = ("train", "validation", "test") if test else ("train", "validation")
    frames = {}
    for name in names:
        if sha(source / f"{name}.tsv") != plan["inputs"][name]:
            raise ValueError(f"Frozen split changed: {name}")
        frames[name] = pd.read_csv(source / f"{name}.tsv", sep="\t")
    shape = tuple(plan["shape"])
    seen = matrix(frames["train"], shape)
    if seen.nnz != len(frames["train"]):
        raise ValueError("Duplicate train pair")
    return frames, seen


def validation_context(target, shape, device=DEVICE):
    """Binary ground-truth lookups on device, with IDCG inputs capped at k."""
    keys = torch.tensor(
        np.sort(target.uidx.to_numpy() * shape[1] + target.iidx.to_numpy()),
        device=device,
    )
    counts = torch.tensor(np.bincount(target.uidx, minlength=shape[0]), device=device)
    metric = (
        nDCGRendle2020(k=10, num_users=shape[0]).set_dtype(torch.float64).to(device)
    )
    metric.set_dtype(torch.float64)
    return dict(keys=keys, counts=counts, metric=metric, n_items=shape[1])


@torch.no_grad()
def validation_ndcg(users, items, mask, context, batch_size=256):
    scores = []
    for start in range(0, len(users), batch_size):
        ids = torch.arange(
            start, min(start + batch_size, len(users)), device=users.device
        )
        prediction = users[ids] @ items.T
        mask.mask(prediction, ids)
        top = prediction.topk(20)
        if not top.values.isfinite().all():
            raise ValueError("Short validation list")
        ranking = top.indices[:, :10]
        query = ids[:, None] * context["n_items"] + ranking
        positions = torch.searchsorted(context["keys"], query).clamp_max(
            len(context["keys"]) - 1
        )
        hits = context["keys"][positions].eq(query).double()
        ideal = (
            torch.arange(10, device=users.device)[None, :]
            < context["counts"][ids, None]
        ).double()
        # WarpRec's public binary-nDCG implementation computes DCG and IDCG.
        value = context["metric"].compute_scores(
            preds=hits, target=ideal, top_k_rel=hits
        )
        scores.append(value[context["counts"][ids] > 0])
    return float(torch.cat(scores).mean())


class SavedRankingModel(nn.Module):
    """Expose GPU-ranked lists to WarpRec without re-ranking or a CSV proxy."""

    def __init__(self, rankings, n_items):
        super().__init__()
        self.register_buffer("rankings", rankings)
        self.n_items = n_items

    def predict(self, user_indices, **kwargs):
        chosen = self.rankings[user_indices]
        result = torch.full(
            (len(chosen), self.n_items), -torch.inf, device=chosen.device
        )
        scores = -torch.arange(
            chosen.shape[1], device=chosen.device, dtype=torch.float32
        )
        return result.scatter_(1, chosen, scores.expand(len(chosen), -1))


class GPUListEvaluator:
    """Use the existing mapping checks and the full WarpRec Evaluator on CUDA."""

    def __init__(self, train, target, validation, partition, *, device=DEVICE):
        adapter = WarpRecRankingEvaluator(
            train,
            target,
            validation=validation,
            partition=partition,
            cutoffs=(10, 20),
            batch_size=256,
        )
        self.shape = adapter.shape
        self.dataset = adapter.datasets["all"]
        self.seen = SeenItems(adapter.seen, device)
        self.device = device
        self.evaluator = Evaluator(
            list(METRICS.values()),
            [10, 20],
            train_set=self.dataset.train_set.get_sparse(),
        )
        for metrics in self.evaluator.metrics.values():
            for metric in metrics:
                for attr in ("short_head", "long_tail"):
                    if hasattr(metric, attr):
                        setattr(
                            metric,
                            attr,
                            torch.tensor(
                                partition["head" if attr == "short_head" else "tail"],
                                dtype=torch.long,
                            ),
                        )
                metric.set_dtype(torch.float64)
        self.evaluator.metrics_to(device)

    @torch.no_grad()
    def evaluate(self, rankings):
        if rankings.device.type != torch.device(self.device).type or rankings.shape != (
            self.shape[0],
            20,
        ):
            raise ValueError("Expected full top20 rankings on the evaluation device")
        if rankings.min() < 0 or rankings.max() >= self.shape[1]:
            raise ValueError("Invalid item ID")
        if (rankings.sort(1).values.diff(dim=1) == 0).any():
            raise ValueError("Duplicate recommendation")
        model = SavedRankingModel(rankings, self.shape[1])
        for start in range(0, len(rankings), 256):
            ids = torch.arange(
                start, min(start + 256, len(rankings)), device=rankings.device
            )
            scores = model.predict(ids)
            self.seen.mask(scores, ids)
            if not scores.gather(1, rankings[ids]).isfinite().all():
                raise ValueError("Observed item in ranking")
        self.evaluator.evaluate(
            model,
            self.dataset.get_evaluation_dataloader(),
            "full",
            self.dataset,
            device=self.device,
        )
        rows = []
        for cutoff, metrics in self.evaluator.compute_results().items():
            row = dict(top_k=cutoff)
            for name, key in METRICS.items():
                value = metrics[key]
                row[name] = (
                    float(value.double().nanmean())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )
            rows.append(row)
        return rows


@torch.no_grad()
def generate_curves(users, items, train, observed, partition, batch_size=128):
    """Unchanged six-method and temperature grids, scored entirely on device."""
    device = users.device
    head, tail = (torch.tensor(partition[k], device=device) for k in ("head", "tail"))
    history = torch.sparse_csr_tensor(
        torch.tensor(train.indptr, dtype=torch.long, device=device),
        torch.tensor(train.indices, dtype=torch.long, device=device),
        torch.ones(train.nnz, device=device),
        size=train.shape,
    )
    profile = (
        torch.sparse.mm(history, items)
        / torch.tensor(np.diff(train.indptr), device=device)[:, None]
    )
    counts = torch.tensor(np.asarray(train.sum(0)).ravel(), device=device)
    axis = six.popularity_axis(items, head, tail)
    geometry = six.covariance.geometry(items, counts, axis.double())
    x, c, w, d, bc = (geometry[k] for k in ("x", "c", "w", "d", "bc"))
    coordinates = {
        "axis_original": (x @ axis.double()).float(),
        "axis_matched": (x @ axis.double()).float(),
        "covariance_aware": (x @ w).float(),
    }
    transformed = {}
    for alpha in six.LAMBDAS[1:]:
        transformed[("axis_attenuation_norm_preserve", alpha)] = six.attenuate_axis(
            items, axis, alpha, True
        )
    for alpha in six.ADDITIVE[1:]:
        q = items.clone()
        q[tail] = torch.nn.functional.normalize(
            items[tail] + alpha * axis, dim=1
        ) * items[tail].norm(dim=1, keepdim=True)
        transformed[("additive_normalized", alpha)] = q
    configs = [
        (method, alpha)
        for method in six.METHODS
        for alpha in six.GRIDS[method]
        if alpha
    ]
    temp_configs = [
        (method, alpha) for method in TEMPERATURES for alpha in six.PROFILE if alpha
    ]
    pieces = {
        f"{family}/{method}:{alpha:g}": []
        for family, values in (("six", configs), ("temperature", temp_configs))
        for method, alpha in values
    }
    pieces["baseline"] = []
    mask = SeenItems(observed, device)
    max_norm_error = 0.0
    for start in range(0, len(users), batch_size):
        ids = torch.arange(start, min(start + batch_size, len(users)), device=device)
        u = users[ids]
        base = u @ items.T
        mask.mask(base, ids)
        top = base.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than200 candidates")
        baseline = base.topk(20).indices
        pieces["baseline"].append(baseline)
        means = {
            key: candidate_mean(top.values, items[top.indices], value)
            for key, value in TEMPERATURES.items()
        }
        steps = {
            key: six.discovery.unit_step(profile[ids] - value, u)
            for key, value in means.items()
        }
        step = steps["residual"]
        max_norm_error = max(
            max_norm_error,
            max(
                float((value.norm(dim=1) - u.norm(dim=1)).abs().max())
                for value in steps.values()
            ),
        )
        factors = {
            "axis_original": (u.double() @ axis.double()).float(),
            "axis_matched": ((u.double() @ c) / bc).float(),
            "covariance_aware": ((u.double() @ c) / d).float(),
        }
        for method, alpha in configs:
            if method in factors:
                scores = (
                    base
                    - alpha * factors[method][:, None] * coordinates[method][None, :]
                )
            elif method == "profile_euclidean":
                scores = base + (alpha * step) @ items.T
            else:
                scores = u @ transformed[(method, alpha)].T
                mask.mask(scores, ids)
            pieces[f"six/{method}:{alpha:g}"].append(scores.topk(20).indices)
        for method, alpha in temp_configs:
            pieces[f"temperature/{method}:{alpha:g}"].append(
                (base + (alpha * steps[method]) @ items.T).topk(20).indices
            )
    rankings = {key: torch.cat(value) for key, value in pieces.items()}
    for alpha in six.PROFILE[1:]:
        if not torch.equal(
            rankings[f"six/profile_euclidean:{alpha:g}"],
            rankings[f"temperature/residual:{alpha:g}"],
        ):
            raise ValueError("Original residual differs between curve families")
    return rankings, dict(
        same_original_residual=True,
        max_absolute_step_norm_error=max_norm_error,
        candidate_count=200,
        scoring_device=str(device),
        geometry_device=str(x.device),
    )


def relative(row, baseline):
    result = dict(row)
    for raw, column, sign in (
        ("nDCG_binary", "ndcg_gain_pct", 1),
        ("APLT", "aplt_gain_pct", 1),
        ("ItemCoverage", "coverage_gain_pct", 1),
        ("ARP", "arp_reduction_pct", -1),
        ("Gini", "gini_reduction_pct", -1),
        ("PopREO", "popreo_reduction_pct", -1),
    ):
        result[column] = (
            sign * 100 * (row[raw] - baseline[raw]) / baseline[raw]
            if baseline[raw]
            else float("nan")
        )
    result["ndcg_binary_loss_pct"] = -result["ndcg_gain_pct"]
    return result
