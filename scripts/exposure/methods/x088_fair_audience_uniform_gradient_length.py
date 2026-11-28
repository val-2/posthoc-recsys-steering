"""Control of x084 (A4 without softmax): step length proportional to ||G_i||.

Direction as in x084: G_i = sum_{u : i in C_u} (1 - P_u)/P_u^2 p_u with
uniform weights on the 200 candidates. x084 moves every long-tail item by the
same length alpha L along G_i/||G_i||. Here, as in x074 for A4, the bound is on
the whole displacement, sum_i ||delta_i||^2 <= alpha^2 L^2 n_G, with n_G the
long-tail items with a nonzero gradient, so delta_i = alpha L G_i / RMS(G):
the items with a large audience gradient move more. Grid as in x084. The
score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_uniform
from scripts.exposure.methods._shared import raw_direction

NAME = "x088_fair_audience_uniform_gradient_length"
FAMILY = "exposure"
DESCRIPTION = "control of x084: delta_i = alpha L G_i / RMS(G), length proportional to ||G_i|| (x074 without softmax)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_uniform(context, candidates=200)
    norms = gradient.norm(dim=1)
    rms = norms[norms > 0].square().mean().sqrt()
    return {"step": gradient * raw_direction(context).norm() / rms}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
