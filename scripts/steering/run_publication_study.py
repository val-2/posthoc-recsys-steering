#!/usr/bin/env python3
"""Residual variants, fold-in and calibration methods, selected on validation.

``configs_grid`` lists every method and strength, ``recommend`` builds their
lists on the trained checkpoints and ``select`` chooses each method's strength
on the validation split. These test splits had already been explored, so the
test results here serve for development.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.nn import functional as F

from scripts.steering import run_posthoc_discovery as old
from scripts.steering.run_covariance_aware_attenuation import (
    corrected_metrics_sparse,
    sparse_eval_context,
)

ROOT = old.ROOT
OUT = ROOT / "experiments/steering/publication_study"
ALPHAS = old.ALPHAS
VERSION = 1


def configs_grid():
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    methods = (
        "residual",
        "raw_residual",
        "magnitude",
        "robust",
        "robust2",
        "length_gate",
        "global_gate",
        "permuted_gate",
        "history",
        "negative_only",
        "matched_shuffle",
        "fold_uniform1",
        "fold_uniform3",
        "fold_hard1",
        "fold_hard3",
        "fold_hard_robust",
        "margin0",
        "margin05",
        "robust_margin0",
        "robust_margin05",
        "calibration_cluster",
        "calibration_pop",
        "calibration_independent",
        "calibration_joint",
        "residual_k50",
        "residual_k500",
        "residual_t05",
        "residual_t2",
    )
    for method in methods:
        for alpha in ALPHAS:
            configs[f"{method}:{alpha:g}"] = {"method": method, "alpha": alpha}
    for method in ("rocchio", "rocchio_robust"):
        for beta in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
            for gamma in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
                if beta or gamma:
                    configs[f"{method}:{beta:g}:{gamma:g}"] = {
                        "method": method,
                        "alpha": beta,
                        "gamma": gamma,
                    }
    for alpha in ALPHAS:
        for gamma in (0.025, 0.1, 0.4, 0.8):
            configs[f"history_pop:{alpha:g}:{gamma:g}"] = {
                "method": "history_pop",
                "alpha": alpha,
                "gamma": gamma,
            }
    for power in (0.1, 0.25, 0.5, 0.75, 1.0):
        configs[f"tten:{power:g}"] = {"method": "tten", "alpha": power}
    for alpha in (0.0, 0.5, 1.0, 2.0):
        for beta in (0.0,) if alpha == 0 else (0.0, 0.5):
            configs[f"reform:{alpha:g}:{beta:g}"] = {
                "method": "reform",
                "alpha": alpha,
                "beta": beta,
            }
    return configs


def robust_step(residual, epsilon, radius, lam):
    """Exact minimizer of .5*lam*||d||²-r.d+epsilon*||d|| on a ball."""
    n = residual.norm(dim=-1)
    length = torch.minimum(radius, (n - epsilon).clamp_min(0) / lam)
    return residual * (length / n.clamp_min(1e-12))[:, None]


def constrained_prox(v, threshold, radius, normals, bounds, max_iter=300):
    """Solve the convex norm/ball/halfspace problem by enumerating active faces.

    Five halfspaces require 32 faces. On each face x=x0+c*v_null; the norm
    penalty determines c by a monotone scalar equation, and the ball caps c.
    Minimizing over all feasible face optima recovers the convex optimum.
    max_iter remains accepted for backward-compatible test calls.
    """
    v, normals, bounds = v.double(), normals.double(), bounds.double()
    threshold, radius = threshold.double(), radius.double()
    if (bounds > 1e-12).any():
        raise ValueError("The origin must satisfy every protected margin")
    batch, m, dim = normals.shape
    if m > 8:
        raise ValueError("Active-face enumeration is intended for at most 8 pairs")
    masks = ((torch.arange(2**m)[:, None] >> torch.arange(m)[None]) & 1).double()
    gram = normals @ normals.transpose(1, 2)
    systems = gram[None] * masks[:, None, :, None] * masks[:, None, None, :]
    systems += torch.diag_embed(1 - masks)[:, None]
    inverse = torch.linalg.pinv(systems, rtol=1e-11)
    rhs = bounds[None] * masks[:, None]
    av = (normals * v[:, None]).sum(2)
    x0 = torch.einsum(
        "fbm,bmd->fbd", (inverse @ rhs[:, :, :, None]).squeeze(-1), normals
    )
    proj = torch.einsum(
        "fbm,bmd->fbd",
        (inverse @ (av[None] * masks[:, None])[:, :, :, None]).squeeze(-1),
        normals,
    )
    vn = v[None] - proj
    n0 = x0.square().sum(2).clamp_min(0)
    nn = vn.square().sum(2).clamp_min(1e-30)
    lo = torch.zeros_like(n0)
    hi = torch.ones_like(n0)
    for _ in range(42):
        mid = (lo + hi) / 2
        derivative = (
            mid
            * (1 + threshold[None] / (n0 + mid.square() * nn).sqrt().clamp_min(1e-15))
            - 1
        )
        hi = torch.where(derivative > 0, mid, hi)
        lo = torch.where(derivative <= 0, mid, lo)
    c = (lo + hi) / 2
    c = torch.where(n0 < 1e-20, (1 - threshold[None] / nn.sqrt()).clamp_min(0), c)
    cap = ((radius[None].square() - n0).clamp_min(0) / nn).sqrt().clamp_max(1)
    c = torch.minimum(c, cap)
    candidates = x0 + c[:, :, None] * vn
    distance = torch.einsum("bmd,fbd->fbm", normals, candidates) - bounds[None]
    feasible = (distance.amin(2) >= -2e-7) & (n0 <= radius[None].square() + 1e-9)
    feasible &= candidates.norm(dim=2) <= radius[None] + 2e-7
    objective = 0.5 * (candidates - v[None]).square().sum(2) + threshold[
        None
    ] * candidates.norm(dim=2)
    objective = objective.masked_fill(~feasible, torch.inf)
    # Zero is feasible and also handles degenerate numerical faces explicitly.
    zero = 0.5 * v.square().sum(1)
    values, face = objective.min(0)
    x = candidates[face, torch.arange(batch)]
    fallback = ~torch.isfinite(values)
    x = torch.where((values > zero)[:, None], torch.zeros_like(x), x)
    if fallback.any():
        raise ValueError("No feasible active-face solution")
    violation = (bounds - (normals * x[:, None]).sum(2)).clamp_min(0).max()
    ball = (x.norm(dim=1) - radius).clamp_min(0).max()
    error = float(torch.maximum(violation, ball))
    if error > 2e-6:
        raise ValueError("Active-face solver is infeasible")
    return x.float(), {
        "iterations": 42,
        "change": float((hi - lo).max()),
        "violation": error,
    }


def bootstrap_profiles(history, items):
    n = np.diff(history.indptr)
    means = torch.from_numpy(np.asarray(history @ items.numpy()) / n[:, None]).float()
    eps = np.empty(len(n), dtype=np.float32)
    for u in range(len(n)):
        ids = history.indices[history.indptr[u] : history.indptr[u + 1]]
        rng = np.random.default_rng(64129 + u)
        draws = rng.choice(ids, size=(32, len(ids)), replace=True)
        error = items[torch.from_numpy(draws)].mean(1) - means[u]
        eps[u] = float(torch.quantile(error.norm(dim=1), 0.9))
    return means, torch.from_numpy(eps), torch.from_numpy(n.astype(np.float32))


def spherical_clusters(items, k=8):
    q = F.normalize(items, dim=1)
    rng = np.random.default_rng(8841)
    centers = q[torch.from_numpy(rng.choice(len(q), k, replace=False))].clone()
    for _ in range(25):
        labels = (q @ centers.T).argmax(1)
        new = torch.stack(
            [
                q[labels == j].mean(0) if (labels == j).any() else centers[j]
                for j in range(k)
            ]
        )
        centers = F.normalize(new, dim=1)
    return (q @ centers.T).argmax(1)


def matched_permutation(activity, pop):
    """Permute within 3x3 train activity/popularity rank strata, no fixed points."""
    n = len(activity)
    arank = (
        np.argsort(np.argsort(activity.numpy(), kind="stable"), kind="stable") * 3 // n
    )
    prank = np.argsort(np.argsort(pop.numpy(), kind="stable"), kind="stable") * 3 // n
    label = arank * 3 + prank
    perm = np.arange(n)
    rng = np.random.default_rng(9271)
    for g in range(9):
        idx = np.flatnonzero(label == g)
        rng.shuffle(idx)
        if len(idx) > 1:
            perm[idx] = np.roll(idx, 1)
    return torch.from_numpy(perm)


class Case:
    def __init__(self, path: Path, fraction=1.0):
        self.path = path
        self.manifest, self.train, self.seen_train = old.load_train(path)
        state = torch.load(
            path / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        self.users, self.items = state["users"].float(), state["items"].float()
        self.state = state
        self.shape = self.seen_train.shape
        self.hashes = {
            n: old.digest(path / n)
            for n in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        }
        self.counts = torch.from_numpy(
            np.asarray(self.seen_train.sum(0)).ravel()
        ).float()
        self.head, self.tail = old.original.compute_head_tail(self.counts, 0.8)
        y = self.counts.clamp_min(1).log()
        self.pop = (y - y.mean()) / y.std(unbiased=False).clamp_min(1e-8)
        self.history = self.seen_train.copy()
        if fraction < 1:
            rr, cc = [], []
            for u in range(self.shape[0]):
                ids = self.history.indices[
                    self.history.indptr[u] : self.history.indptr[u + 1]
                ]
                ids = np.random.default_rng(7181 + u).choice(
                    ids, max(1, math.ceil(len(ids) * fraction)), replace=False
                )
                rr.extend([u] * len(ids))
                cc.extend(ids.tolist())
            self.history = sparse.csr_matrix(
                (np.ones(len(rr), dtype=np.float32), (rr, cc)), shape=self.shape
            )
        self.profile, self.eps, self.activity = bootstrap_profiles(
            self.history, self.items
        )
        self.profile_pop = torch.from_numpy(
            np.asarray(self.history @ self.pop.numpy()).ravel() / self.activity.numpy()
        ).float()
        self.permutation = matched_permutation(self.activity, self.profile_pop)
        cluster = spherical_clusters(self.items)
        popbin = torch.empty(len(self.items), dtype=torch.long)
        order = torch.argsort(self.counts, stable=True)
        popbin[order] = torch.arange(len(order)) * 3 // len(order)
        self.labels = {"cluster": cluster, "pop": popbin, "joint": cluster * 3 + popbin}
        self.hist_dist, self.prior = {}, {}
        for key, lab in self.labels.items():
            feat = F.one_hot(
                lab, num_classes={"cluster": 8, "pop": 3, "joint": 24}[key]
            ).float()
            self.prior[key] = feat.mean(0).clamp_min(1e-5)
            hist = torch.from_numpy(np.asarray(self.history @ feat.numpy()))
            self.hist_dist[key] = (hist + 10 * self.prior[key]) / (
                self.activity[:, None] + 10
            )

    def make_context(self, phase, kappa=None):
        seen = self.seen_train.copy()
        if phase == "test":
            val = pd.read_csv(self.path / "validation.tsv", sep="\t")
            seen += sparse.csr_matrix(
                (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)),
                shape=self.shape,
            )
        n = self.shape[0]
        tops, temps, means, normals, margins = [], [], {}, [], []
        methods = {
            "default": (200, 1.0),
            "k50": (50, 1.0),
            "k500": (500, 1.0),
            "t05": (200, 0.5),
            "t2": (200, 2.0),
        }
        for start in range(0, n, 256):
            u = self.users[start : start + 256]
            scores = u @ self.items.T
            old.mask_scores(scores, seen, start)
            top = scores.topk(min(500, len(self.items)))
            if not torch.isfinite(top.values).all():
                raise ValueError("Less than 500 admissible candidates")
            tops.append(top.indices)
            for name, (k, t) in methods.items():
                temperature = (
                    top.values[:, :k].std(1, unbiased=False).clamp_min(0.05) * t
                )
                prob = (top.values[:, :k] / temperature[:, None]).softmax(1)
                m = (prob[:, :, None] * self.items[top.indices[:, :k]]).sum(1)
                means.setdefault(name, []).append(m)
                if name == "default":
                    temps.append(temperature)
            diffs = top.values[:, :19] - top.values[:, 1:20]
            which = diffs.topk(5).indices
            i = top.indices.gather(1, which)
            j = top.indices.gather(1, which + 1)
            a = self.items[i] - self.items[j]
            norm = a.norm(dim=2).clamp_min(1e-10)
            normals.append(a / norm[:, :, None])
            margins.append(diffs.gather(1, which) / norm)
        means = {key: torch.cat(v) for key, v in means.items()}
        r = self.profile - means["default"]
        unorm = self.users.norm(dim=1).clamp_min(1e-12)
        if kappa is None:
            kappa = float(torch.median(r.norm(dim=1) / unorm).clamp_min(1e-8))
        gate = ((r.norm(dim=1) - self.eps).clamp_min(0) / (kappa * unorm)).clamp_max(1)
        self.ctx = {
            "seen": seen,
            "top": torch.cat(tops),
            "temperature": torch.cat(temps),
            "means": means,
            "r": r,
            "kappa": kappa,
            "gate": gate,
            "normal": torch.cat(normals),
            "margin": torch.cat(margins),
            "fold_sample_cache": {},
        }
        return kappa

    def fold(self, start, end, alpha, hard, steps, gated=False):
        u0 = self.users[start:end]
        user_ids = np.arange(start, end)
        ps, ns = [], []
        cache = self.ctx.setdefault("fold_sample_cache", {})
        cache_key = (start, end, hard)
        for u in [] if cache_key in cache else user_ids:
            rng = np.random.default_rng(131071 + int(u))
            ids = self.history.indices[
                self.history.indptr[u] : self.history.indptr[u + 1]
            ]
            ps.append(rng.choice(ids, 32))
            if hard:
                ns.append(rng.choice(self.ctx["top"][u, :200].numpy(), 32))
            else:
                neg = rng.integers(0, self.shape[1], size=32)
                values = self.ctx["seen"][u, neg]
                bad = (
                    values.toarray() if sparse.issparse(values) else np.asarray(values)
                ).ravel() > 0
                while bad.any():
                    neg[bad] = rng.integers(0, self.shape[1], int(bad.sum()))
                    values = self.ctx["seen"][u, neg]
                    bad = (
                        values.toarray()
                        if sparse.issparse(values)
                        else np.asarray(values)
                    ).ravel() > 0
                ns.append(neg)
        if cache_key not in cache:
            cache[cache_key] = (
                torch.from_numpy(np.array(ps)),
                torch.from_numpy(np.array(ns)),
            )
        positive, negative = cache[cache_key]
        diff = self.items[positive] - self.items[negative]
        u = u0.clone()
        budget = alpha * u0.norm(dim=1)
        if gated:
            budget *= self.ctx["gate"][start:end]
        for _ in range(steps):
            weight = torch.sigmoid(-(diff * u[:, None]).sum(2))
            gradient = (weight[:, :, None] * diff).mean(1)
            u += F.normalize(gradient, dim=1) * (budget / steps)[:, None]
        return u - u0

    def category_delta(self, kind, start, end):
        c = self.ctx
        top = c["top"][start:end, :200]
        scores = (self.items[top] * self.users[start:end, None]).sum(2)
        prob = (scores / c["temperature"][start:end, None]).softmax(1)
        lab = self.labels[kind]
        dist = torch.zeros(end - start, len(self.prior[kind]))
        dist.scatter_add_(1, lab[top], prob)
        # Smoothing prevents unsupported zero-mass categories from exploding.
        dist = 0.98 * dist + 0.02 * self.prior[kind]
        target = 0.98 * self.hist_dist[kind][start:end] + 0.02 * self.prior[kind]
        coef = (target / dist.clamp_min(1e-8)).log().clamp(-3, 3)
        return coef[:, lab]

    def correction(self, spec, start, end):
        method, alpha = spec["method"], spec["alpha"]
        u = self.users[start:end]
        r = self.ctx["r"][start:end]
        un = u.norm(dim=1).clamp_min(1e-12)
        h = self.profile[start:end]
        m = self.ctx["means"]["default"][start:end]
        eps = self.eps[start:end]
        kappa = self.ctx["kappa"]
        gate = self.ctx["gate"][start:end]
        check = {}
        if method.startswith("fold_"):
            d = self.fold(
                start,
                end,
                alpha,
                "hard" in method,
                3 if method.endswith("3") else 1,
                "robust" in method,
            )
        elif method in ("rocchio", "rocchio_robust"):
            d = alpha * h - spec["gamma"] * m
            if method.endswith("robust"):
                d *= gate[:, None]
        elif method == "raw_residual":
            d = alpha * r / kappa
        elif method in ("magnitude", "robust", "robust2"):
            e = eps * (0 if method == "magnitude" else 2 if method == "robust2" else 1)
            d = robust_step(r, e, alpha * un, torch.full_like(un, kappa / alpha))
        elif "margin" in method:
            robust = method.startswith("robust")
            target = r / (kappa * un)[:, None] if robust else F.normalize(r, dim=1)
            threshold = eps / (kappa * un) if robust else torch.zeros_like(un)
            eta = 0.5 if method.endswith("05") else 0.0
            normals = self.ctx["normal"][start:end]
            bounds = -eta * self.ctx["margin"][start:end] / (alpha * un)[:, None]
            x, check = constrained_prox(
                target, threshold, torch.ones_like(un), normals, bounds
            )
            d = x * (alpha * un)[:, None]
            check["direction_cosine"] = float(F.cosine_similarity(d, r, dim=1).mean())
        else:
            direction = r
            scale = torch.ones_like(un)
            if method == "length_gate":
                scale = self.activity[start:end] / (self.activity[start:end] + 20)
            elif method == "global_gate":
                scale = torch.ones_like(un) * self.ctx["gate"].mean()
            elif method == "permuted_gate":
                scale = self.ctx["gate"][self.permutation[start:end]]
            elif method in ("history", "history_pop"):
                direction = h
            elif method == "negative_only":
                direction = -m
            elif method == "matched_shuffle":
                direction = self.profile[self.permutation[start:end]] - m
            elif method.startswith("residual_"):
                direction = h - self.ctx["means"][method[9:]][start:end]
            elif method != "residual":
                raise ValueError(method)
            d = alpha * old.unit_step(direction, u) * scale[:, None]
        return d, check


def reform_embeddings(case, alpha, beta):
    """REFORM's matrix objective; randomized SVD via low-rank+sparse operator."""
    u, q = (
        F.normalize(case.users, dim=1).double().numpy(),
        F.normalize(case.items, dim=1).double().numpy(),
    )
    coo = case.seen_train.tocoo()
    activity = np.asarray(case.seen_train.sum(1)).ravel()
    pop = case.counts.numpy()
    weights = (
        alpha
        / ((activity[coo.row] / activity.max()) * (pop[coo.col] / pop.max())) ** beta
    )
    correction = weights - np.einsum("ij,ij->i", u[coo.row], q[coo.col])
    residual = sparse.csr_matrix((correction, (coo.row, coo.col)), shape=case.shape)

    def left(x):
        return u @ (q.T @ x) + residual @ x

    def right(x):
        return q @ (u.T @ x) + residual.T @ x

    rank = case.items.shape[1]
    # Oversampling improves the numerical approximation without changing the
    # target rank or matrix objective; this differs from the official q=d solver.
    sketch = min(*case.shape, rank + 8)
    omega = np.random.default_rng(337).standard_normal((case.shape[1], sketch))
    z = np.linalg.qr(left(omega), mode="reduced")[0]
    for _ in range(10):
        w = np.linalg.qr(right(z), mode="reduced")[0]
        z = np.linalg.qr(left(w), mode="reduced")[0]
    small = right(z).T
    a, s, b = np.linalg.svd(small, full_matrices=False)
    return torch.from_numpy(
        (z @ a[:, :rank]) * np.sqrt(s[:rank])
    ).float(), torch.from_numpy(b[:rank].T * np.sqrt(s[:rank])).float()


def recommend(case, configs, output, phase, batch_size=256):
    nu, ni = case.shape
    ranks = {key: np.empty((nu, 20), dtype=np.int32) for key in configs}
    movement = {key: [] for key in configs}
    checks = {}
    timings = {key: 0.0 for key in configs}
    special = {}
    for key, spec in configs.items():
        if spec["method"] == "reform" and not spec.get("noop", False):
            t = time.monotonic()
            special[key] = reform_embeddings(case, spec["alpha"], spec["beta"])
            timings[key] += time.monotonic() - t
    for start in range(0, nu, batch_size):
        end = min(start + batch_size, nu)
        u = case.users[start:end]
        base = u @ case.items.T
        old.mask_scores(base, case.ctx["seen"], start)
        category = {}
        for key, spec in configs.items():
            t = time.monotonic()
            method = spec["method"]
            if method == "baseline" or spec.get("noop", False):
                scores = base
                relative = torch.zeros(end - start)
            elif key in special:
                uu, qq = special[key]
                scores = uu[start:end] @ qq.T
                old.mask_scores(scores, case.ctx["seen"], start)
                relative = torch.full((end - start,), float("nan"))
            elif method == "tten":
                scores = (
                    base
                    / case.items.norm(dim=1).clamp_min(1e-10)[None] ** spec["alpha"]
                )
                relative = torch.full((end - start,), float("nan"))
            elif method.startswith("calibration_"):
                kind = method[12:]
                kinds = ("cluster", "pop") if kind == "independent" else (kind,)
                for k in kinds:
                    if k not in category:
                        category[k] = case.category_delta(k, start, end)
                delta = sum(category[k] for k in kinds)
                scores = (
                    base
                    + spec["alpha"] * case.ctx["temperature"][start:end, None] * delta
                )
                relative = torch.full((end - start,), float("nan"))
            else:
                d, check = case.correction(spec, start, end)
                scores = base + d @ case.items.T
                if method == "history_pop":
                    scores -= (
                        spec["gamma"]
                        * case.ctx["temperature"][start:end, None]
                        * case.pop[None]
                    )
                relative = d.norm(dim=1) / u.norm(dim=1).clamp_min(1e-12)
                if check:
                    vals = checks.setdefault(
                        key,
                        {"max_violation": 0.0, "max_iterations": 0, "max_change": 0.0},
                    )
                    vals["max_violation"] = max(
                        vals["max_violation"], check["violation"]
                    )
                    vals["max_iterations"] = max(
                        vals["max_iterations"], check["iterations"]
                    )
                    vals["max_change"] = max(vals["max_change"], check["change"])
            top = scores.topk(20)
            if not torch.isfinite(top.values).all():
                raise ValueError("Nonfinite recommendation")
            ranks[key][start:end] = top.indices.numpy()
            movement[key].append(relative.numpy())
            timings[key] += time.monotonic() - t
        if start % 8192 == 0:
            print(phase, case.path.name, min(end, nu), "/", nu, flush=True)
    for key, recs in ranks.items():
        if (np.diff(np.sort(recs, axis=1), axis=1) == 0).any():
            raise ValueError("Duplicates")
        if np.asarray(
            case.ctx["seen"][np.repeat(np.arange(nu), 20), recs.ravel()]
        ).sum():
            raise ValueError("Known item in ranking")
    old.save_json(output / f"{phase}_solver_checks.json", checks)
    return ranks, {k: np.concatenate(v) for k, v in movement.items()}, timings


def evaluate_rankings(case, ranks, target, configs, movement, timings):
    metrics = []
    users = {}
    tailmask = np.zeros(case.shape[1], dtype=bool)
    tailmask[case.tail.numpy()] = True
    for k in (10, 20):
        context = sparse_eval_context(target, *case.shape, top_k=k)
        valid = context["valid"]
        gt = context["target"]
        base = ranks["baseline"][valid, :k]
        ix = np.broadcast_to(np.arange(len(valid))[:, None], base.shape)
        values = gt[ix, base]
        basehits = (
            values.toarray() if sparse.issparse(values) else np.asarray(values)
        ).reshape(base.shape) > 0
        basedcg = (basehits @ context["discounts"]) / context["binary_idcg"]
        relevant_tail = np.asarray((gt > 0)[:, tailmask].sum(1)).ravel()
        for key, recsall in ranks.items():
            recs = recsall[valid, :k]
            m = corrected_metrics_sparse(
                torch.from_numpy(recs.astype(np.int64)),
                context,
                case.counts,
                case.head,
                case.tail,
                *case.shape,
            )
            values = gt[ix, recs]
            hits = (
                values.toarray() if sparse.issparse(values) else np.asarray(values)
            ).reshape(recs.shape) > 0
            dcg = (hits @ context["discounts"]) / context["binary_idcg"]
            tailhits = (hits & tailmask[recs]).sum(1)
            diff = dcg - basedcg
            changed = k - (recs[:, :, None] == base[:, None, :]).any(2).sum(1)
            row = {
                "config": key,
                "method": configs[key]["method"],
                "alpha": configs[key]["alpha"],
                "top_k": k,
                "n_users": len(valid),
                **m,
                "tail_recall_micro": float(
                    tailhits.sum() / max(1, relevant_tail.sum())
                ),
                "hurt_fraction": float((diff < -1e-12).mean()),
                "helped_fraction": float((diff > 1e-12).mean()),
                "mean_negative_delta": float(np.minimum(diff, 0).mean()),
                "changed_items": float(changed.mean()),
                "mean_relative_move": float(np.mean(movement[key][valid])),
                "scoring_seconds": timings[key],
            }
            metrics.append(row)
            if k == 10:
                users[key] = {
                    "uidx": valid,
                    "ndcg": dcg,
                    "delta": diff,
                    "tail_hits": tailhits,
                    "tail_targets": relevant_tail,
                    "changed": changed,
                    "move": movement[key][valid],
                }
    df = pd.DataFrame(metrics)
    for k in (10, 20):
        mask = df.top_k.eq(k)
        base = df[mask & df.config.eq("baseline")].iloc[0]
        for metric, relative in old.RELATIVE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            df.loc[mask, relative] = (
                sign * 100 * (df.loc[mask, metric] / base[metric] - 1)
                if base[metric]
                else np.nan
            )
    return df, users


def select(validation, configs):
    chosen = {"baseline": configs["baseline"]}
    decisions = []
    for method in sorted({v["method"] for v in configs.values()} - {"baseline"}):
        rows = validation[validation.top_k.eq(10) & validation.method.eq(method)]
        good = rows[
            (rows.ndcg_gain_pct >= -1e-10)
            & (rows.aplt_gain_pct > 1e-10)
            & (rows.coverage_gain_pct >= -1e-10)
        ]
        best = rows.sort_values(
            ["nDCG_binary", "APLT", "ItemCoverage", "alpha"],
            ascending=[False, False, False, True],
        ).iloc[0]
        if len(good):
            win = good.sort_values(
                ["nDCG_binary", "APLT", "ItemCoverage", "alpha"],
                ascending=[False, False, False, True],
            ).iloc[0]
            chosen[win["config"]] = {
                **configs[win["config"]],
                "validation_joint_success": True,
            }
            selected = win["config"]
        else:
            selected = f"{method}:noop"
            chosen[selected] = {
                "method": method,
                "alpha": 0.0,
                "noop": True,
                "validation_joint_success": False,
            }
        decisions.append(
            {
                "method": method,
                "selected": selected,
                "feasible": bool(len(good)),
                "best_nonzero": best["config"],
                "best_nonzero_ndcg_gain": float(best.ndcg_gain_pct),
            }
        )
    return chosen, decisions


def user_statistics(case, user_values, out):
    from scipy.stats import ttest_rel

    base = user_values["baseline"]["ndcg"]
    valid = user_values["baseline"]["uidx"]
    result = []
    groups = []
    for key, v in user_values.items():
        diff = v["delta"]
        rng = np.random.default_rng(112358)
        boot = []
        for _ in range(20):
            idx = rng.integers(0, len(diff), size=(50, len(diff)))
            boot.extend(diff[idx].mean(1).tolist())
        lo, hi = np.quantile(boot, [0.025, 0.975])
        p = float(ttest_rel(v["ndcg"], base).pvalue) if np.any(diff) else 1.0
        result.append(
            {
                "config": key,
                "delta_mean": float(diff.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "relative_ci_low_pct": 100 * lo / base.mean(),
                "relative_ci_high_pct": 100 * hi / base.mean(),
                "paired_t_p": p,
                "conditional_checkpoint_bootstrap": True,
            }
        )
        for label, feature in [
            ("activity", case.activity.numpy()[valid]),
            ("popularity", case.profile_pop.numpy()[valid]),
        ]:
            order = np.argsort(feature, kind="stable")
            for group, indices in enumerate(np.array_split(order, 4)):
                groups.append(
                    {
                        "config": key,
                        "grouping": label,
                        "quartile": group + 1,
                        "n_users": len(indices),
                        "baseline_ndcg": float(base[indices].mean()),
                        "ndcg_delta": float(diff[indices].mean()),
                        "hurt_fraction": float((diff[indices] < -1e-12).mean()),
                        "tail_recall_micro": float(
                            v["tail_hits"][indices].sum()
                            / max(1, v["tail_targets"][indices].sum())
                        ),
                        "changed_items": float(v["changed"][indices].mean()),
                    }
                )
    stats = pd.DataFrame(result)
    nonbase = stats.index[stats.config.ne("baseline")].to_numpy()
    ordered = nonbase[np.argsort(stats.loc[nonbase, "paired_t_p"].to_numpy())]
    adjusted = np.maximum.accumulate(
        np.minimum(
            1,
            stats.loc[ordered, "paired_t_p"].to_numpy()
            * np.arange(len(ordered), 0, -1),
        )
    )
    stats.loc[ordered, "holm_p_within_checkpoint"] = adjusted
    stats.to_csv(out / "paired_statistics.tsv", sep="\t", index=False)
    pd.DataFrame(groups).to_csv(out / "user_groups.tsv", sep="\t", index=False)


def run_one(path, limited=None):
    out = OUT / "runs" / path.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        print("completed output exists", path.name, flush=True)
        return
    started = time.monotonic()
    case = Case(path)
    grid = configs_grid()
    if limited:
        grid = {
            k: v
            for k, v in grid.items()
            if v["method"] == "baseline" or v["method"] in limited
        }
    old.save_json(out / "grid.json", grid)
    old.save_json(
        out / "manifest.json",
        {
            "version": VERSION,
            "sources": case.hashes,
            "code_hash": old.digest(Path(__file__)),
            "run": case.manifest,
            "configurations": len(grid),
            "stage": "development on previously explored splits",
        },
    )
    kappa = case.make_context("validation")
    with torch.no_grad():
        ranks, moves, times = recommend(case, grid, out, "validation")
    val = pd.read_csv(path / "validation.tsv", sep="\t")
    df, _ = evaluate_rankings(case, ranks, val, grid, moves, times)
    df.to_csv(out / "validation_metrics.tsv", sep="\t", index=False)
    selected, decisions = select(df, grid)
    old.save_json(
        out / "selected.json",
        {
            "configs": selected,
            "decisions": decisions,
            "kappa": kappa,
            "validation_sha256": old.digest(out / "validation_metrics.tsv"),
            "checkpoint_sha256": case.hashes["checkpoint.pt"],
        },
    )
    del ranks, moves
    case.make_context("test", kappa)
    with torch.no_grad():
        ranks, moves, times = recommend(case, selected, out, "test")
    # This is the first access to test relevance in this run.
    test = pd.read_csv(path / "test.tsv", sep="\t")
    df, peruser = evaluate_rankings(case, ranks, test, selected, moves, times)
    df.to_csv(out / "test_metrics.tsv", sep="\t", index=False)
    np.savez_compressed(out / "test_recommendations.npz", **ranks)
    np.savez_compressed(
        out / "user_deltas.npz",
        uidx=peruser["baseline"]["uidx"],
        **{key: v["delta"] for key, v in peruser.items()},
    )
    user_statistics(case, peruser, out)
    diagnostics = pd.DataFrame(
        {
            "uidx": np.arange(case.shape[0]),
            "history_length": case.activity.numpy(),
            "profile_logpop": case.profile_pop.numpy(),
            "residual_norm": case.ctx["r"].norm(dim=1).numpy(),
            "bootstrap_radius": case.eps.numpy(),
            "robust_gate": case.ctx["gate"].numpy(),
        }
    )
    diagnostics.to_csv(out / "residual_diagnostics.tsv", sep="\t", index=False)
    if any(old.digest(path / n) != h for n, h in case.hashes.items()):
        raise ValueError("Source mutated")
    old.save_json(
        out / "complete.json",
        {
            "seconds": time.monotonic() - started,
            "n_validation_configs": len(grid),
            "n_test_configs": len(selected),
            "sources_unchanged": True,
            "no_seen_items": True,
            "no_duplicate_items": True,
        },
    )
    print("DONE", path.name, flush=True)
    print(
        df[df.top_k.eq(10)][
            [
                "method",
                "alpha",
                "ndcg_gain_pct",
                "aplt_gain_pct",
                "coverage_gain_pct",
                "hurt_fraction",
            ]
        ].to_string(index=False),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run directory or name under posthoc_discovery",
    )
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.run:
        path = Path(name) if Path(name).is_absolute() else old.OUT / name
        run_one(path, args.methods)


if __name__ == "__main__":
    main()
