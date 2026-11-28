"""Variant of x008 (item-side ascent of the long-tail share, long-tail only).

Change. The candidates are all eligible items instead of the top 200, so every long-tail item that some user can still receive gets an audience direction, as in the raw additive that moves all long-tail items. tau_u is the SD of all eligible scores, floored at 0.05, as in the R2b variant of the residual.

Objective and direction otherwise follow x008. With C_u the candidates of
user u from the train-masked baseline scores, pi_u their softmax with the
personal temperature tau_u and P_u the long-tail share, each long-tail item
moves along G_i = sum_{u : i in C_u} coef_ui p_u, the derivative of the
objective with respect to q_i, a nonnegative combination of its audience.

Step. Each long-tail item moves by alpha ||mu_H - mu_T|| G_i/||G_i||, the
translation length of the raw additive at the same alpha; short-head items do
not move. The score change alpha ||mu_H - mu_T|| p_u^T G_i/||G_i|| is linear in
alpha.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import audience_gradient, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x010_item_tail_only_full_catalog"
FAMILY = "exposure"
DESCRIPTION = "x008 with all eligible items as candidates (full-catalog softmax)"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    gradient = audience_gradient(context, candidates=None, objective="log_share")
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
