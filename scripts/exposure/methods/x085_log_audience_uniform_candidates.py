"""Ablation control of x084: exponent 1, uniform candidate weights.

x084 without softmax, with the weight of A3 (x068) instead of that of A4:
pi_ui = 1/200 for every candidate, P_u the fraction of long-tail items among
the 200 candidates and

    G_i = sum_{u : i in C_u} (1 - P_u) / P_u p_u

up to the constant 1/200. Users with P_u = 0 contribute nothing. Step and
grid as in x067. Compared with x068 it checks the softmax at exponent 1, and
compared with x084 the exponent without softmax. The score change is linear
in alpha.
"""

from scripts.exposure.methods._exposure import audience_gradient_temperature, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x085_log_audience_uniform_candidates"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x084 with exponent 1, weight (1 - P_u)/P_u"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = True


def prepare(context):
    gradient, _ = audience_gradient_temperature(context, "uniform", candidates=200, exponent=1.0)
    return {"step": scaled_rows(gradient, raw_direction(context).norm())}


def block_delta(context, state, rows, scores):
    return context.users[rows] @ state["step"].T
