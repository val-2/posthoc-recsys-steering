"""Ablation control of A4 (x067): temperature shared by all users.

Objective, candidates, coefficients, direction and step as in x067. The
softmax over the 200 candidates uses one temperature for every user, the mean
over the users of the checkpoint of tau_u = max(SD of the candidate scores,
0.05), instead of the personal tau_u. It checks whether the personal
temperature is needed. The score change is linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_temperature, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x083_fair_audience_shared_temperature"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with temperature shared by all users"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient, _ = audience_gradient_temperature(context, "shared", candidates=200, exponent=2.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
