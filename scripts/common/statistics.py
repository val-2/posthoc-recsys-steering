"""Paired statistical tests of steered rankings against their baseline.

Shared by the paired-statistics runner and its finishers: JSON/TSV helpers,
canonical configuration names, a WarpRec metric evaluator for saved top-k
blocks, per-user paired t-tests and the joint Holm/Bonferroni correction.
"""

import hashlib
import json
from pathlib import Path

import narwhals as nw
import numpy as np
import pandas as pd
from scipy import sparse, stats
import torch
from warprec.evaluation import Evaluator
from warprec.evaluation.statistical_significance import (
    compute_paired_statistical_test,
    apply_holm_bonferroni_correction,
    apply_bonferroni_correction,
)

SEEDS = [42, 123, 2026, 7, 99]
METRICS = ["nDCG_binary", "APLT", "ARP"]
NATIVE = ["nDCGRendle2020", "APLT", "ARP"]
K = [10, 20]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def canonical(method, alpha):
    if alpha == 0 or method == "baseline":
        return "baseline"
    if method == "profile_euclidean":
        method = "residual"
    return f"{method}:{alpha:g}"


class RankingMetrics:
    """Update native metrics with saved top-k blocks, without rescoring a catalogue."""

    def __init__(self, train, target, validation, shape, partition):
        self.shape = tuple(shape)
        self.train = sparse.csr_matrix(
            (np.ones(len(train)), (train.uidx, train.iidx)), shape=shape
        )
        self.target = sparse.csr_matrix(
            (np.ones(len(target)), (target.uidx, target.iidx)), shape=shape
        )
        self.seen = self.train + sparse.csr_matrix(
            (np.ones(len(validation)), (validation.uidx, validation.iidx)), shape=shape
        )
        assert self.target.multiply(self.seen).nnz == 0
        count = np.diff(self.target.indptr)
        self.valid = torch.tensor(count > 0)
        self.ground = torch.tensor(
            np.arange(20)[None, :] < count[:, None], dtype=torch.float64
        )
        self.ids = torch.arange(shape[0])
        self.rows = np.arange(shape[0])[:, None]
        self.evaluator = Evaluator(NATIVE, K, train_set=self.train)
        for metrics in self.evaluator.metrics.values():
            for metric in metrics:
                if hasattr(metric, "long_tail"):
                    metric.long_tail = torch.tensor(partition["tail"])
                metric.set_dtype(torch.float64)

    @torch.no_grad()
    def evaluate(self, rankings):
        ranks = np.asarray(rankings, dtype=np.int64)
        assert ranks.shape == (*self.shape[:1], 20)
        assert ranks.min() >= 0 and ranks.max() < self.shape[1]
        assert not (np.diff(np.sort(ranks, axis=1), axis=1) == 0).any()
        seen = self.seen[self.rows, ranks]
        truth = self.target[self.rows, ranks]
        seen = seen.toarray() if sparse.issparse(seen) else np.asarray(seen)
        truth = truth.toarray() if sparse.issparse(truth) else np.asarray(truth)
        assert not seen.any()
        relevant = torch.tensor(truth, dtype=torch.float64)
        self.evaluator.reset_metrics()
        for k, metrics in self.evaluator.metrics.items():
            preds = -torch.arange(k, dtype=torch.float64).expand(len(ranks), -1)
            blocks = dict(
                binary_relevance=self.ground,
                valid_users=self.valid,
                user_indices=self.ids,
                **{
                    f"top_{k}_indices": torch.from_numpy(ranks[:, :k]),
                    f"top_{k}_values": preds,
                    f"top_{k}_binary_relevance": relevant[:, :k],
                },
            )
            for metric in metrics:
                metric.update(preds, **blocks)
        result = self.evaluator.compute_results()
        return np.stack([[result[k][m].numpy() for m in NATIVE] for k in K])


def paired_rows(baseline, steered, meta):
    a = torch.tensor(baseline)
    b = torch.tensor(steered)
    results = {
        name: {
            k: {m: tensor[i, j] for j, m in enumerate(NATIVE)} for i, k in enumerate(K)
        }
        for name, tensor in [("steered", b), ("baseline", a)]
    }
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        native = compute_paired_statistical_test(
            results, "paired_t_test", backend="pandas"
        ).to_native()
    rows = []
    for i, k in enumerate(K):
        for j, m in enumerate(METRICS):
            x, y = steered[i, j], baseline[i, j]
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            diff = x - y
            assert len(diff) >= 2
            raw = native[(native.Metric == NATIVE[j]) & (native.Cutoff == k)].iloc[0]
            if not np.any(diff):
                t, p, lo, hi = 0.0, 1.0, 0.0, 0.0
            else:
                t, p = float(raw.Statistic), float(raw["p-value"])
                width = float(
                    stats.t.ppf(0.975, len(diff) - 1)
                    * diff.std(ddof=1)
                    / np.sqrt(len(diff))
                )
                lo, hi = float(diff.mean() - width), float(diff.mean() + width)
            assert np.isfinite(p) and 0 <= p <= 1
            mean = float(diff.mean())
            sign = -1 if m == "ARP" else 1
            rows.append(
                dict(
                    **meta,
                    top_k=k,
                    metric=m,
                    n_users=len(diff),
                    baseline_mean=float(y.mean()),
                    steered_mean=float(x.mean()),
                    delta=mean,
                    benefit=sign * mean,
                    relative_benefit_pct=sign * 100 * mean / y.mean()
                    if y.mean()
                    else np.nan,
                    t_statistic=t,
                    p_value=p,
                    ci_low=lo,
                    ci_high=hi,
                    helped_fraction=float((sign * diff > 0).mean()),
                    hurt_fraction=float((sign * diff < 0).mean()),
                )
            )
    return rows


def correct(frame):
    # One joint family, never a separate correction for each two-model call.
    temp = frame.reset_index(names="row_id").rename(columns={"p_value": "p-value"})
    native = nw.from_native(temp)
    out = apply_bonferroni_correction(
        apply_holm_bonferroni_correction(native)
    ).to_native()
    out = (
        out.sort_values("row_id")
        .drop(columns="row_id")
        .rename(columns={"p-value": "p_value"})
    )
    out["holm_significant"] = out["Significance (Holm-Bonferroni)"].eq("Significant")
    out["bonferroni_significant"] = (
        out.filter(regex="^Significance \\(Bonferroni").iloc[:, 0].eq("Significant")
    )
    out["family_size"] = len(out)
    return out
