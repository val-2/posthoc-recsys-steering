"""Control of x084 (A4 without softmax): every eligible item is a candidate.

x084 with all the items outside the train history of the user as candidates,
as x078 for A4. Each eligible item has weight 1/|C_u|, P_u is the long-tail
fraction of the eligible items and
G_i = sum_{u : i not in train_u} (1 - P_u)/P_u^2 p_u / |C_u|. Without the
scores the candidates no longer depend on the model. Step alpha L
G_i/||G_i|| on the long-tail items and grid as in x084. The score change is
linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_uniform, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x091_fair_audience_uniform_all_candidates"
FAMILY = "exposure"
DESCRIPTION = "control of x084: all eligible items as candidates (x078 without softmax)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_uniform(context, candidates=None)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
