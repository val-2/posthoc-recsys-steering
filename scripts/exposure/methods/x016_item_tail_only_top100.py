"""Variant of x008 (item-side ascent of the long-tail share, long-tail only).

Change. The candidates are the top 100 eligible items instead of 200, so the audience of an item is restricted to the users that rank it higher.

Objective and direction otherwise follow x008: with C_u the train-masked
candidates of user u, pi_u their softmax and P_u the long-tail share, each
long-tail item moves along G_i = sum_{u : i in C_u} pi_ui (1/P_u - 1) p_u, the
derivative of sum_u tau_u log P_u with respect to q_i.

Step. Each long-tail item moves by alpha ||mu_H - mu_T|| G_i/||G_i||; short-head
items do not move. The score change is linear in alpha.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import (
    audience_gradient_tempered,
    scaled_rows,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x016_item_tail_only_top100"
FAMILY = "exposure"
DESCRIPTION = "x008 with 100 candidates instead of 200"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    gradient = audience_gradient_tempered(context, candidates=100, multiplier=1.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
