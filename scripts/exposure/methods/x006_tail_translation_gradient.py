"""Common translation of the long-tail items along the exposure gradient.

Objective. As in x005, C_u are the 200 items outside the train history with
the highest baseline score, tau_u the personal temperature of the residual and
P_u the softmax share of the long-tail among C_u. All long-tail items move by
the same vector t, q'_i = q_i + t for i in I_T, as in the raw additive
steering, and the method chooses t to increase J(t) = sum_u tau_u log P_u.

Direction. For a long-tail candidate i of user u the derivative of
tau_u log P_u with respect to q_i is (pi^T_ui - pi_ui) p_u. Summing over the
long-tail candidates, sum_i (pi^T_ui - pi_ui) = 1 - P_u, so

    grad_t J(0) = sum_u (1 - P_u) p_u ,

the mean user vector weighted by the long-tail deficit of each user. The raw
additive uses mu_H - mu_T instead, which does not depend on the users and gives
a negative bonus to the users with p_u^T (mu_H - mu_T) < 0.

Step. t = alpha ||mu_H - mu_T|| g/||g||, so the translation has the same
length as in the raw additive at every alpha and only the direction changes.
The score of user u for a long-tail item grows by alpha ||mu_H - mu_T||
p_u^T g/||g||, linear in alpha.
"""

import torch

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._shared import raw_direction
from scripts.steering import residual_stationarity as geometry

NAME = "x006_tail_translation_gradient"
FAMILY = "exposure"
DESCRIPTION = "tail items + alpha*||muH-muT||*g/||g||, g=sum_u (1-P_u(tail)) p_u"
GRID = DENSE_GRID
LINEAR = True
CANDIDATES = 200
BLOCK = 256


def deficit_direction(context):
    users, items = context.users, context.items
    direction = torch.zeros(items.shape[1], dtype=torch.float64)
    for start in range(0, len(users), BLOCK):
        block = users[start : start + BLOCK]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(CANDIDATES)
        tau = top.values.std(1, unbiased=False).clamp_min(0.05)
        weights = (top.values / tau[:, None]).softmax(1)
        share = (weights * context.tail_mask[top.indices].to(weights.dtype)).sum(1)
        direction += ((1 - share).double()[:, None] * block.double()).sum(0)
    return direction.float()


def prepare(context):
    gradient = deficit_direction(context)
    length = raw_direction(context).norm()
    return {"t": gradient * length / gradient.norm()}


def block_delta(context, state, rows, scores):
    return (context.users[rows] @ state["t"])[:, None] * context.tail_mask
