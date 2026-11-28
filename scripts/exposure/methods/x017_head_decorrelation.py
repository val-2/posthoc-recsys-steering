"""Covariance-aware attenuation with norm preserved, applied to the short-head only.

Change from x009. Only the short-head items are transformed; the long-tail
items keep their embeddings. The popular items lose the component that
predicts popularity, and the long-tail is not rotated, so on Amazon the users
with p_u^T c < 0 do not see long-tail items pushed away from them.

The rest follows x009.

Objective. Let y_i be the centered log train popularity of item i, x_i the
centered item embedding, Sigma = Cov(q, q), c = Cov(q, y), w = Sigma^-1 c the
linear decoder of popularity and d = c^T w. For every user the covariance
between the scores and the log popularity over the catalog is
Cov_i(p_u^T q_i, y_i) = p_u^T c. The transform

    q~_i = q_i - lambda (x_i^T w) c / d

gives Cov(q~, y) = (1 - lambda) c, so at lambda = 1 no user's scores can be
linearly predicted from item popularity. The objective is the popularity
advantage p_u^T c of every user, which the transform reduces by the factor
(1 - lambda); it acts on the popularity directly and lowers the scores of the
popular items relative to the long-tail. This is the covariance-aware
attenuation of the thesis (Section 3.2.3).

Norm. The original norm of each item is restored, q'_i = ||q_i|| q~_i/||q~_i||,
as in the norm-preserving attenuation of the axis b. Among the references, norm
preservation turns the attenuation of b from S0 = 3.4 into S0 = 56.6, because
the popular items lose the popularity component of their direction without
losing their scale. The question is whether the decoder w, which targets
popularity more directly than b, keeps this behaviour. The grid has 41 values
in [0, 1]; beyond 1 the covariance would change sign.
"""

import torch

from scripts.exposure.methods._shared import axis_geometry

NAME = "x017_head_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x009 applied to short-head items only"
GRID = tuple(round(i * 0.025, 3) for i in range(41))
LINEAR = False


def prepare(context):
    _, geom = axis_geometry(context)
    x, c, w, d = (geom[key] for key in ("x", "c", "w", "d"))
    coordinate = x @ w
    items = context.items.double()
    norms = items.norm(dim=1, keepdim=True)
    transformed = {}
    for strength in GRID[1:]:
        modified = items - strength * coordinate[:, None] * (c / d)[None, :]
        modified = torch.nn.functional.normalize(modified, dim=1) * norms
        modified[context.tail] = items[context.tail]
        transformed[strength] = modified.float()
    return transformed


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
