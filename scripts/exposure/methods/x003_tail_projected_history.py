"""Long-tail share ascent constrained not to lower the history likelihood.

Objective. Psi_u = tau_u log P_u(long-tail) is the softmax share of the
long-tail candidates (x001), with gradient g_u = m_u^T - m_u at the baseline.
The residual potential Phi_u has gradient -r_u = m_u - h_u, so to first order
a shift delta changes the history likelihood by r_u^T delta. The method solves

    max_delta g_u^T delta  s.t.  r_u^T delta >= 0,  ||delta|| <= alpha ||p_u||,

the steepest ascent of exposure among the shifts that do not make the history
less likely to first order. By the KKT conditions the solution is g_u when
g_u^T r_u >= 0, otherwise the projection g_u - (g_u^T r_u / ||r_u||^2) r_u of g_u
onto the half-space, scaled to length alpha ||p_u||. The constraint only
removes the part of the exposure gradient that conflicts with the history, so
without it the method reduces to x001 and still moves toward the long-tail.
"""

import torch

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import (
    candidate_softmax,
    tail_share_gradient,
)
from scripts.steering import residual_stationarity as geometry

NAME = "x003_tail_projected_history"
FAMILY = "exposure"
DESCRIPTION = "x001 gradient projected onto {r^T delta >= 0} (history not less likely)"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    indices, weights, embeddings, _ = candidate_softmax(context, scores)
    gradient, mean, _ = tail_share_gradient(context, indices, weights, embeddings)
    residual = context.profile[rows] - mean
    inner = (gradient * residual).sum(1, keepdim=True)
    norm2 = residual.square().sum(1, keepdim=True).clamp_min(1e-30)
    projected = gradient - torch.where(inner < 0, inner / norm2, 0.0) * residual
    return geometry.unit_step(projected, context.users[rows]) @ context.items.T
