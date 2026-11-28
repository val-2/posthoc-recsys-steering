"""Control of x084 (A4 without softmax): the whole catalog moves.

x084 moves only the long-tail items. Here, as x073 for A4, every item moves
along its own derivative of the objective: the long-tail coefficient is
(1 - P_u)/P_u^2 and the short-head one is -P_u^(1 - a) = -1/P_u (a = 2), with
uniform weights on the 200 candidates. Short-head items move away from their
audience. Every item with a nonzero gradient moves by alpha L along
G_i/||G_i||, grid as in x084. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_uniform, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x092_fair_audience_uniform_all_items"
FAMILY = "exposure"
DESCRIPTION = "control of x084: every item moves along its gradient, short-head away from its audience (x073 without softmax)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_uniform(context, candidates=200, all_items=True)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
