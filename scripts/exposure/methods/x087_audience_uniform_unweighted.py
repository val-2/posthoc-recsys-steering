"""Control of x084 (A4 without softmax): no user weight.

x084 moves every long-tail item along
G_i = sum_{u : i in C_u} (1 - P_u)/P_u^2 p_u, with uniform weights on the 200
candidates C_u of each user and P_u the long-tail fraction of the candidates.
Here the weight (1 - P_u)/P_u^2 is dropped:

    G_i = sum_{u : i in C_u} p_u ,

the audience centroid of the item, as in A2 (x069) without the softmax.
Candidates, step alpha L G_i/||G_i|| on the long-tail items, short-head kept
fixed and grid are those of x084. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_uniform, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x087_audience_uniform_unweighted"
FAMILY = "exposure"
DESCRIPTION = "control of x084: no user weight, G_i = sum of the audience vectors (A2 without softmax)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_uniform(context, candidates=200, weighted=False)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
