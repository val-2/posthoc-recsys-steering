"""Ablation control of A4 (x067): the gradient is recomputed along the path.

Objective as in x067: the alpha-fair long-tail share with exponent 2,
F = -sum_u tau_u (1/P_u - 1), over the 200 train-masked candidates at the
temperature of the residual, with derivative
G_i = sum_u pi_ui (1 - P_u)/P_u^2 p_u for every long-tail item.

Path. x067 takes one first-order step from the baseline. Here G_i is
recomputed every 0.25 L of displacement, L = ||mu_H - mu_T||, with the
candidates, the temperatures and the shares P_u of the moved items, so the
path is normalized gradient ascent of F with step 0.25 L per long-tail item.
Between two recomputations the displacement is linear in alpha, so the first
segment coincides with x067. This is x027 with the objective of x067 and
without the decorrelation of the short-head. The short-head items do not move.
"""

import dataclasses

import torch

from scripts.exposure.methods._exposure import audience_gradient_fair, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x081_fair_audience_iterated"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with the gradient recomputed every 0.25 L (x027 without decorrelation)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
KNOT = 0.25


def prepare(context):
    length = raw_direction(context).norm()
    offsets, steps = [], []
    offset = torch.zeros_like(context.items)
    for _ in range(round(GRID[-1] / KNOT)):
        moved = dataclasses.replace(context, items=context.items + offset)
        step = scaled_rows(
            audience_gradient_fair(moved, candidates=200, exponent=2.0), length
        )
        offsets.append(offset)
        steps.append(step)
        offset = offset + KNOT * step
    return {"offsets": offsets, "steps": steps, "cache": None}


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    cache = state["cache"]
    if (
        cache is None
        or len(cache["rows"]) != len(rows)
        or not (cache["rows"] == rows).all()
    ):
        users = context.users[rows]
        cache = {"rows": rows.copy(), "users": users, "base": users @ context.items.T}
        state["cache"] = cache
    knot = min(int(strength / KNOT), len(state["steps"]) - 1)
    displacement = (
        state["offsets"][knot] + (strength - knot * KNOT) * state["steps"][knot]
    )
    return cache["base"] + cache["users"] @ displacement.T
