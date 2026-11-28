"""Decorrelate the short-head from popularity and move the long-tail to its audience.

The two transforms act on disjoint sets of items, so neither undoes the other.

Short-head (x017). With y the centered log train popularity, x the centered
items, c = Cov(q, y), w = Sigma^-1 c and d = c^T w, each short-head item
becomes q~_i = q_i - lambda (x_i^T w) c/d with its original norm restored. The
popular items lose the part of their direction that predicts popularity, so
for every user with p_u^T c > 0 their advantage over the long-tail shrinks.

Long-tail (x008). Each long-tail item moves by beta L G_i/||G_i||, where
G_i = sum_u pi_ui (1/P_u - 1) p_u is the derivative of the total log long-tail
share sum_u tau_u log P_u over the train-masked top-200 candidates of the
original model, and L = ||mu_H - mu_T||. The long-tail is not decorrelated, so
the users with p_u^T c < 0 are not pushed away from it, which is what hurt the
composite x013 on Amazon.

Path. lambda = min(alpha/2, 1) and beta = alpha, on 81 values of alpha in [0, 3].
Both transforms move the lists toward the long-tail; there is no accuracy term.
"""

import torch

from scripts.exposure.methods._exposure import audience_gradient, scaled_rows
from scripts.exposure.methods._shared import axis_geometry, raw_direction

NAME = "x019_half_head_decorrelation_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x017 on short-head with lambda = min(a/2,1), x008 tail step a*L"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2


def prepare(context):
    _, geom = axis_geometry(context)
    x, c, w, d = (geom[key] for key in ("x", "c", "w", "d"))
    coordinate = x @ w
    items = context.items.double()
    norms = items.norm(dim=1, keepdim=True)
    step = scaled_rows(
        audience_gradient(context, candidates=200, objective="log_share"),
        raw_direction(context).norm(),
    ).double()
    tail = context.tail
    transformed = {}
    for strength in GRID[1:]:
        attenuation = min(strength / RATE, 1.0)
        modified = items - attenuation * coordinate[:, None] * (c / d)[None, :]
        modified = torch.nn.functional.normalize(modified, dim=1) * norms
        modified[tail] = items[tail] + strength * step[tail]
        transformed[strength] = modified.float()
    return transformed


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
