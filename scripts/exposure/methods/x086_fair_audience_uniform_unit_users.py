"""Ablation control of x084: unit user vectors inside the direction.

x084 with each user entering the sum of the direction as p_u/||p_u||:

    G_i = sum_{u : i in C_u} (1 - P_u) / P_u^2 p_u / ||p_u||

Candidates C_u (200, uniform weights) and P_u come from the original scores,
as in x084. The step alpha L G_i/||G_i|| on the long-tail items, the grid and
the scores after the step, which use the original p_u, are those of x084:
the normalization enters only the computation of G_i. It checks whether the
user norm, which gives more weight to the users with a longer vector, helps.
Users with ||p_u|| = 0 are left out of the sum. The score change is linear in
alpha.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_uniform_unit_users,
    scaled_rows,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x086_fair_audience_uniform_unit_users"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x084 with p_u/||p_u|| inside the direction"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient, _ = audience_gradient_uniform_unit_users(context, candidates=200, exponent=2.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
