"""Variant of x013 with half the decorrelation along the path.

Change. lambda = min(alpha/2, 1) instead of min(alpha, 1). In x013 the
decorrelation lowered the APLT gain of the audience step on Amazon LightGCN,
where it moves a quarter of the users toward popular items, so here it grows
at half the rate of the audience step.

The rest follows x013.

Two exposure mechanisms that gained APLT without nDCG loss on complementary
cases are composed along one strength path.

Decorrelation (x009). With y the centered log train popularity, x the
centered items, c = Cov(q, y), w = Sigma^-1 c and d = c^T w, the items become
q~_i = q_i - lambda (x_i^T w) c/d with the original norm restored. Every user's
scores lose the share p_u^T c of their covariance with popularity in
proportion to lambda, and at lambda = 1 the scores are uncorrelated with log
popularity.

Audience ascent (x008). Each long-tail item then moves by beta L G_i/||G_i||,
where G_i = sum_u pi_ui (1/P_u - 1) p_u is the derivative of the total log
long-tail share sum_u tau_u log P_u over the train-masked top-200 candidates of
the original model, and L = ||mu_H - mu_T||.

Path. lambda = min(alpha, 1) and beta = alpha. Up to alpha = 1 the two
mechanisms grow together; beyond, the covariance stays at zero and only the
audience step grows, which is how x008 reaches the 5% budget. Both terms move
the lists toward the long-tail, so the composite is an exposure method with no
accuracy term.
"""

import torch

from scripts.exposure.methods._exposure import audience_gradient, scaled_rows
from scripts.exposure.methods._shared import axis_geometry, raw_direction

NAME = "x014_half_decorrelation_audience"
FAMILY = "exposure"
DESCRIPTION = "x013 with lambda=min(a/2,1)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False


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
    transformed = {}
    for strength in GRID[1:]:
        attenuation = min(strength / 2, 1.0)
        modified = items - attenuation * coordinate[:, None] * (c / d)[None, :]
        modified = torch.nn.functional.normalize(modified, dim=1) * norms
        transformed[strength] = (modified + strength * step).float()
    return transformed


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
