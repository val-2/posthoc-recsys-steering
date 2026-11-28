"""Item-side steepest ascent of the long-tail share, on a fine strength grid.

Same method as x005. In x005 the 5% nDCG budget is reached at alpha between
0.05 and 0.14, where the dense grid has steps of 0.02, so the measured maxima
underestimate the curve. This file only changes the grid to 81 points spaced
0.004 between 0 and 0.32.

Objective. For every user u let C_u be the 200 items not in the train history
with the highest baseline score, tau_u the personal temperature of the
residual and P_u the softmax share of the long-tail among C_u, as in x001.
The candidates use the train history only, so they are the same in every
phase. The method moves the item vectors to increase the total share

    J = sum_u tau_u log P_u .

Direction. For an item i in C_u, the derivative of tau_u log P_u with respect
to q_i is (pi^T_ui 1[i in I_T] - pi_ui) p_u, where pi_ui is the candidate
softmax and pi^T_ui the softmax renormalized inside the long-tail. Hence

    G_i = sum_{u : i in C_u} (pi^T_ui 1[i in I_T] - pi_ui) p_u .

For a long-tail item pi^T_ui - pi_ui = pi_ui (1/P_u - 1) >= 0, so G_i points
toward the users that already have it among their candidates; a short-head
item gets -pi_ui p_u and moves away from them. Items that are nobody's
candidate do not move.

Step. Each item moves by alpha ||q_i|| G_i/||G_i||, the steepest ascent step
under a per-item bound proportional to its norm. The score of user u for item i
changes by alpha ||q_i|| p_u^T G_i/||G_i||, linear in alpha.
"""

import torch

from scripts.steering import residual_stationarity as geometry

NAME = "x007_item_tail_share_fine_grid"
FAMILY = "exposure"
DESCRIPTION = (
    "item-side grad of sum_u tau log P_u(tail), top-200 train-masked candidates"
)
GRID = tuple(round(i * 0.004, 3) for i in range(81))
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
        tail_weights = torch.where(
            share > 0, weights * in_tail / share.clamp_min(1e-30), 0.0
        )
        coefficient = tail_weights - weights
        contribution = coefficient[:, :, None] * block[:, None, :]
        gradient.index_add_(
            0, top.indices.reshape(-1), contribution.reshape(-1, items.shape[1])
        )
    norm = gradient.norm(dim=1, keepdim=True)
    step = torch.where(
        norm > 0,
        gradient * items.norm(dim=1, keepdim=True) / norm.clamp_min(1e-30),
        0.0,
    )
    return {"step": step}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
