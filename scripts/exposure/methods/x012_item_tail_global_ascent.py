"""Item-side ascent of the long-tail share with a global step budget.

Objective and direction as in x008: J = sum_u tau_u log P_u over the
train-masked top-200 candidates, and for every long-tail item the derivative
G_i = sum_{u : i in C_u} pi_ui (1/P_u - 1) p_u. Short-head items do not move.

Step. x008 bounds each item separately, ||delta_i|| <= alpha L, which moves
every long-tail item by the same length L = ||mu_H - mu_T||. Here the bound is
on the whole displacement, sum_i ||delta_i||^2 <= alpha^2 L^2 n_G, where n_G is
the number of long-tail items with a nonzero gradient. By Cauchy-Schwarz the
first-order increase sum_i G_i^T delta_i is largest for delta_i proportional to
G_i, so

    delta_i = alpha L G_i / RMS(G),

with RMS(G) the root mean square of ||G_i|| over those items. The mean squared
length is the one of x008, but the items with a larger audience gradient move
more and the items with a weak gradient barely move. The score change is
linear in alpha.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import audience_gradient
from scripts.exposure.methods._shared import raw_direction

NAME = "x012_item_tail_global_ascent"
FAMILY = "exposure"
DESCRIPTION = "x008 direction, global step budget: delta_i = alpha*L*G_i/RMS(G)"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    gradient = audience_gradient(context, candidates=200, objective="log_share")
    norms = gradient.norm(dim=1)
    rms = norms[norms > 0].square().mean().sqrt()
    return {"step": gradient * raw_direction(context).norm() / rms}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
