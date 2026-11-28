"""Train-only score-metric steering for explicit long-tail promotion.

The metric is catalog score variance, not embedding distance or nDCG. The
conditioned direction preserves the existing score/log-popularity covariance.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


class ScoreGeometry:
    def __init__(self, items: torch.Tensor, counts: torch.Tensor, tail: torch.Tensor):
        q = items.double()
        self.x = q - q.mean(0)
        self.sigma = self.x.T @ self.x / len(q)
        eigen = torch.linalg.eigvalsh(self.sigma)
        if eigen.min() <= 0 or (counts <= 0).any():
            raise ValueError("Positive train counts and invertible covariance required")
        self.condition = float(eigen.max() / eigen.min())
        y = counts.double().log()
        self.c = self.x.T @ (y - y.mean()) / len(q)
        self.w = torch.linalg.solve(self.sigma, self.c)
        self.denom = self.c @ self.w
        if self.denom <= 1e-15 or not tail.any() or tail.all():
            raise ValueError("Degenerate popularity signal or head/tail partition")
        self.gap = q[tail].mean(0) - q[~tail].mean(0)
        t = tail.double()
        self.ct = self.x.T @ (t - t.mean()) / len(q)
        self.wt = torch.linalg.solve(self.sigma, self.ct)
        self.tail_denom = self.ct @ self.wt
        self.tail_fraction = float(t.mean())

    def score_scale(self, users: torch.Tensor) -> torch.Tensor:
        p = users.double()
        return ((p @ self.sigma) * p).sum(1).clamp_min(0).sqrt()

    def erase(
        self, users: torch.Tensor, strength: float, tail_target=False
    ) -> torch.Tensor:
        p = users.double()
        c, w, denom = (
            (self.ct, self.wt, self.tail_denom)
            if tail_target
            else (self.c, self.w, self.denom)
        )
        return -strength * ((p @ c) / denom)[:, None] * w

    def natural(self, gradient: torch.Tensor, protected=False) -> torch.Tensor:
        g = gradient.double()
        vector = torch.linalg.solve(self.sigma, g.T).T
        if protected:
            vector = vector - ((vector @ self.c) / self.denom)[:, None] * self.w
        return vector

    def promotion(
        self,
        users: torch.Tensor,
        gradient: torch.Tensor,
        strength: float,
        protected=False,
    ) -> torch.Tensor:
        p = users.double()
        g = torch.broadcast_to(gradient.double(), p.shape)
        v = self.natural(g, protected)
        norm = ((v @ self.sigma) * v).sum(1).clamp_min(0).sqrt()
        step = strength * self.score_scale(p) / norm.clamp_min(1e-15)
        step = torch.where(norm > 1e-12, step, torch.zeros_like(step))
        return v * step[:, None]


def boundary_gradient(
    users: torch.Tensor,
    head_items: torch.Tensor,
    tail_items: torch.Tensor,
    temperature: torch.Tensor,
    head_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative gradient of mean softplus(head-score minus tail-score).

    Candidate IDs and temperature stay fixed at the baseline ranking. A user
    with no short-head item in the original top-10 receives a zero step.
    """
    p, h, t = users.double(), head_items.double(), tail_items.double()
    tau = temperature.double().clamp_min(1e-8)
    hs = (h * p[:, None]).sum(2)
    ts = (t * p[:, None]).sum(2)
    weights = torch.sigmoid((hs[:, :, None] - ts[:, None, :]) / tau[:, None, None])
    if head_valid is None:
        head_valid = torch.ones(hs.shape, dtype=torch.bool)
    weights = weights * head_valid[:, :, None]
    pairs = (head_valid.sum(1) * t.shape[1]).clamp_min(1)
    weights = weights / (pairs * tau)[:, None, None]
    return (weights.sum(1)[:, :, None] * t).sum(1) - (
        weights.sum(2)[:, :, None] * h
    ).sum(1)


def boundary_loss(
    users: torch.Tensor,
    head_items: torch.Tensor,
    tail_items: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    hs = (head_items * users[:, None]).sum(2)
    ts = (tail_items * users[:, None]).sum(2)
    return F.softplus(
        (hs[:, :, None] - ts[:, None, :]) / temperature[:, None, None]
    ).mean((1, 2))
