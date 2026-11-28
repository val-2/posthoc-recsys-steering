"""Ablation control of A4 (x067): every eligible item is a candidate.

Objective, direction and step as in x067, with the softmax taken over all the
items outside the train history of each user and tau_u the SD of all their
scores, as in x010. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_control, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x078_fair_audience_all_candidates"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with all eligible items as candidates"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_control(context, candidates=None, exponent=2.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
