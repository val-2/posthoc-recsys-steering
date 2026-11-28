"""Ablation control of A4 (x067): step length proportional to ||G_i||.

Objective and direction as in x067: the alpha-fair long-tail share with
exponent 2 over the 200 candidates, and for every long-tail item
G_i = sum_u pi_ui (1 - P_u)/P_u^2 p_u.

Step. x067 moves every long-tail item by the same length alpha L along
G_i/||G_i||. Here the bound is on the whole displacement,
sum_i ||delta_i||^2 <= alpha^2 L^2 n_G, with n_G the number of long-tail items
with a nonzero gradient, so by Cauchy-Schwarz delta_i = alpha L G_i / RMS(G).
The mean squared length equals that of x067, but the items with a large
audience gradient move more. This is x012 with the objective of x067 and the
grid of x067. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_control
from scripts.exposure.methods._shared import raw_direction

NAME = "x074_fair_audience_gradient_length"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with delta_i = alpha L G_i / RMS(G) (length proportional to ||G_i||)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_control(context, candidates=200, exponent=2.0)
    norms = gradient.norm(dim=1)
    rms = norms[norms > 0].square().mean().sqrt()
    return {"step": gradient * raw_direction(context).norm() / rms}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
