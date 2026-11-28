"""Ablation control of A4 (x067): every item moves, not only the long-tail.

Objective. As in x067, the alpha-fair long-tail share with exponent 2,
F = -sum_u tau_u (1/P_u - 1), over the 200 train-masked candidates of each
user at the temperature of the residual.

Direction. Since dP_u/ds_ui = pi_ui (1[i in I_T] - P_u)/tau_u, the derivative
with respect to any item is

    G_i = sum_u pi_ui (1[i in I_T] - P_u) / P_u^2 p_u .

For a long-tail item this is the audience gradient of x067. For a short-head
item the coefficient -pi_ui/P_u is negative, so the item moves away from the
users that have it among their candidates.

Step. Every item with a nonzero gradient moves by alpha L G_i/||G_i||, with
L = ||mu_H - mu_T||, as the long-tail items of x067. The only change from x067
is that the short-head items move too, along the same objective. The score
change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_control, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x073_fair_audience_all_items"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with every item moving along its gradient (short-head away from its audience)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_control(context, candidates=200, exponent=2.0, all_items=True)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
