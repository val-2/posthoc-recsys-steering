"""Ablation control of A4 (x067): temperature halved.

Objective, direction and step as in x067, with tau_u = 0.5 max(SD of the 200
candidate scores, 0.05), as in x015. A lower temperature concentrates the
softmax on the top of the list. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_control, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x079_fair_audience_half_temperature"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with the temperature halved"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_control(context, candidates=200, exponent=2.0, multiplier=0.5)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
