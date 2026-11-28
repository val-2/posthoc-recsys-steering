"""Control of x084 (A4 without softmax): 100 candidates.

x084 with the 100 eligible items of highest baseline score as candidates
instead of 200, as x076 for A4. Uniform weights 1/100, P_u the long-tail
fraction of the candidates and G_i = sum_{u : i in C_u} (1 - P_u)/P_u^2 p_u.
Step alpha L G_i/||G_i|| on the long-tail items and grid as in x084. The
score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_uniform, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x089_fair_audience_uniform_100"
FAMILY = "exposure"
DESCRIPTION = "control of x084: 100 candidates (x076 without softmax)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_uniform(context, candidates=100)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
