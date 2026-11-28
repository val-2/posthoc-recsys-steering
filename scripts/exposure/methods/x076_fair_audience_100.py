"""Ablation control of A4 (x067): 100 candidates instead of 200.

Objective, direction and step as in x067, with P_u, pi_ui and tau_u computed
on the 100 train-masked items with the highest baseline score instead of 200.
tau_u is the SD of those 100 scores, as in x016. The score change is linear in
alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_control, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x076_fair_audience_100"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with 100 candidates"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient = audience_gradient_control(context, candidates=100, exponent=2.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
