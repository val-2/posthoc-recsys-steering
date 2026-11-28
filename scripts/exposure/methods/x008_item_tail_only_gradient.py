"""Item-side ascent of the long-tail share that moves only the long-tail items.

Objective. As in x005, C_u are the 200 items outside the train history with
the highest baseline score, tau_u the personal temperature and P_u the softmax
share of the long-tail among C_u; the objective is J = sum_u tau_u log P_u.
Here only the long-tail items move, as in the raw additive steering, so the
short-head items and their scores stay fixed.

Direction. For a long-tail item i the derivative of J with respect to q_i is

    G_i = sum_{u : i in C_u} pi_ui (1/P_u - 1) p_u ,

a nonnegative combination of the users that have i among their candidates,
weighted by the softmax of i and by the long-tail deficit 1/P_u - 1. Each item
moves toward its own audience instead of along a common direction.

Step. Each long-tail item moves by alpha ||mu_H - mu_T|| G_i/||G_i||, the
translation length of the raw additive at the same alpha, so the comparison
with the raw additive isolates the direction. Long-tail items that are nobody's
candidate do not move. The score change is alpha ||mu_H - mu_T|| p_u^T
G_i/||G_i||, linear in alpha.
"""

import torch

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._shared import raw_direction
from scripts.steering import residual_stationarity as geometry

NAME = "x008_item_tail_only_gradient"
FAMILY = "exposure"
DESCRIPTION = "tail items + alpha*||muH-muT||*G_i/||G_i||, G_i=sum_u pi_ui(1/P_u-1)p_u"
GRID = DENSE_GRID
LINEAR = True
CANDIDATES = 200
BLOCK = 256


def prepare(context):
    users, items = context.users, context.items
    gradient = torch.zeros_like(items)
    tail = context.tail_mask
    for start in range(0, len(users), BLOCK):
        block = users[start : start + BLOCK]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(CANDIDATES)
        tau = top.values.std(1, unbiased=False).clamp_min(0.05)
        weights = (top.values / tau[:, None]).softmax(1)
        in_tail = tail[top.indices].to(weights.dtype)
        share = (weights * in_tail).sum(1, keepdim=True)
        deficit = torch.where(share > 0, 1 / share.clamp_min(1e-30) - 1, 0.0)
        coefficient = weights * in_tail * deficit
        contribution = coefficient[:, :, None] * block[:, None, :]
        gradient.index_add_(
            0, top.indices.reshape(-1), contribution.reshape(-1, items.shape[1])
        )
    gradient[~tail] = 0
    norm = gradient.norm(dim=1, keepdim=True)
    length = raw_direction(context).norm()
    step = torch.where(norm > 0, gradient * length / norm.clamp_min(1e-30), 0.0)
    return {"step": step}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
