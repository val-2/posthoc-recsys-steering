"""Iterated long-tail audience ascent with amplification-gated decorrelation.

Objective. As in x008, Psi = sum_u tau_u log P_u, with P_u the softmax share of
the long-tail among the train-masked top-200 candidates of user u. Its
derivative with respect to a long-tail item is
G_i = sum_u pi_ui (1/P_u - 1) p_u, the users that have i among the candidates,
weighted by their long-tail deficit.

Direction. x008 takes one first-order step from the baseline. Once the
long-tail items move, the candidate sets and the shares P_u change: the users
whose share has grown get a smaller weight 1/P_u - 1, and long-tail items
enter the candidates of new users. This method recomputes G_i every
0.25 L of displacement, so the path is normalized gradient ascent of Psi with
respect to each long-tail item, with step 0.25 L per item and
L = ||mu_H - mu_T||. Between two recomputations the displacement is linear in
alpha, so the first segment coincides with x008.

Short-head. As in x025, the short-head is decorrelated from log popularity
with lambda = min(2 alpha, 1) only where at lambda = 1 this brings the
long-tail share of the train-masked top-10 lists to the long-tail share of the
training interactions. There each gradient is computed with the short-head
decorrelated at the lambda of its starting point.
"""

import dataclasses

import torch

from scripts.exposure.methods._exposure import (
    audience_gradient,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x027_iterated_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x025 with the audience gradient recomputed every 0.25 L"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0
KNOT = 0.25


def decorrelated_items(context, scalars, strength):
    if strength == 0:
        return context.items
    items = context.items.double()
    moved = items - strength * (scalars["k"] / scalars["d"])[:, None] * scalars["c"]
    ratio = scalars["norm2"].sqrt() / moved.norm(dim=1).clamp_min(1e-30)
    return (moved * ratio[:, None]).to(context.items.dtype)


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    length = raw_direction(context).norm()
    offsets, steps = [], []
    offset = torch.zeros_like(context.items)
    for knot in range(round(GRID[-1] / KNOT)):
        attenuation = min(RATE * knot * KNOT, 1.0) if gate else 0.0
        items = decorrelated_items(context, scalars, attenuation) + offset
        moved = dataclasses.replace(context, items=items)
        step = scaled_rows(audience_gradient(moved, candidates=200), length)
        offsets.append(offset)
        steps.append(step)
        offset = offset + KNOT * step
    return {
        "scalars": scalars,
        "gate": gate,
        "offsets": offsets,
        "steps": steps,
        "cache": None,
    }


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
        cache = {
            "rows": rows.copy(),
            "users": users,
            "base": users @ context.items.T,
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    base = cache["base"]
    if state["gate"]:
        attenuation = min(RATE * strength, 1.0)
        base = head_decorrelated_scores(
            state["scalars"], base, cache["user_c"], attenuation
        )
    knot = min(int(strength / KNOT), len(state["steps"]) - 1)
    displacement = (
        state["offsets"][knot] + (strength - knot * KNOT) * state["steps"][knot]
    )
    return base + cache["users"] @ displacement.T
