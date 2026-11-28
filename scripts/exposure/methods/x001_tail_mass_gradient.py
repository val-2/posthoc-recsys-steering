"""Steepest ascent of the softmax share of the long-tail among the candidates.

Objective. Let C_u be the 200 eligible items with the highest baseline score
and tau_u = max(SD of their scores, 0.05) the personal temperature of the
residual. With s_ui(delta) = (p_u + delta)^T q_i, the softmax share of the
long-tail candidates is P_u(delta) = sum_{i in C_u, i in I_T} pi_ui(delta),
where pi_ui are the softmax probabilities of the candidates. The objective is

    Psi_u(delta) = tau_u log P_u(delta)
                 = tau_u log sum_{C_u cap I_T} exp(s/tau_u)
                   - tau_u log sum_{C_u} exp(s/tau_u).

It contains the long-tail explicitly and grows with the probability that the
softmax over the candidates assigns to long-tail items. As tau_u decreases the
softmax concentrates on the top of the list, so P_u is a smooth surrogate of
the long-tail share of the top positions, the quantity APLT measures.

Direction. Each log-sum-exp term has gradient equal to the softmax-weighted
centroid of its items, so at delta = 0

    grad Psi_u(0) = m_u^T - m_u,

with m_u^T the centroid of the long-tail candidates weighted by the softmax
renormalized inside the long-tail, and m_u the centroid of all candidates.

Step. Among the shifts of length at most alpha ||p_u||, Cauchy-Schwarz gives
the largest first-order increase of Psi_u along the gradient, so
delta_u = alpha ||p_u|| (m_u^T - m_u) / ||m_u^T - m_u||. Users without
long-tail candidates get no step. Candidates, temperature and step length are
those of the residual R3; only the objective changes, from the history
likelihood to the long-tail share.
"""

import torch

from scripts.exposure.harness import DENSE_GRID
from scripts.steering import residual_stationarity as geometry

NAME = "x001_tail_mass_gradient"
FAMILY = "exposure"
DESCRIPTION = "grad of tau log softmax tail share over top-200: m_T - m, R3 step"
GRID = DENSE_GRID
LINEAR = True
CANDIDATES = 200


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    top = scores.topk(CANDIDATES)
    tau = top.values.std(1, unbiased=False).clamp_min(0.05)
    weights = (top.values / tau[:, None]).softmax(1)
    embeddings = context.items[top.indices]
    mean = (weights[:, :, None] * embeddings).sum(1)
    in_tail = context.tail_mask[top.indices].to(weights.dtype)
    tail_weights = weights * in_tail
    tail_total = tail_weights.sum(1, keepdim=True)
    has_tail = tail_total.squeeze(1) > 0
    tail_mean = (tail_weights[:, :, None] * embeddings).sum(1) / tail_total.clamp_min(
        1e-30
    )
    direction = torch.where(has_tail[:, None], tail_mean - mean, 0.0)
    return geometry.unit_step(direction, context.users[rows]) @ context.items.T
