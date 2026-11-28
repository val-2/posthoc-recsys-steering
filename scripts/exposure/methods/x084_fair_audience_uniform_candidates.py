"""Ablation control of A4 (x067): uniform candidate weights, no softmax.

Objective, candidates, coefficients, direction and step as in x067, in the
infinite-temperature limit: pi_ui = 1/200 for every candidate, so P_u is the
fraction of long-tail items among the 200 candidates and

    G_i = sum_{u : i in C_u} (1 - P_u) / P_u^2 p_u

up to the constant 1/200. Users with P_u = 0 contribute nothing, as in x067.
It checks whether the temperature is needed at all. The score change is
linear in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_temperature, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x084_fair_audience_uniform_candidates"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with uniform candidate weights, no softmax"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient, _ = audience_gradient_temperature(context, "uniform", candidates=200, exponent=2.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
