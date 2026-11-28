"""x040 with the log-share gradient taken after the decorrelation.

The method is x040, x034 measured at alpha = s/4 where the gate is on. Where
the gate is on, the gradient of the log share G_i = sum_u pi_ui (1/P_u - 1) p_u
is computed with the short-head already decorrelated at lambda = 1, as in
x037: the decorrelation alone raises the long-tail share of the train-masked
top-10 lists from 2-3% to 29-69% on MovieLens100K, so the baseline candidates
and shares are not those the long-tail step meets along the path. With the
coarse grid x037 lost a little on all four MovieLens100K cases, within one
grid step. Where the gate is off the method is x034 unchanged.
"""

import dataclasses

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_items,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x043_dense_audience_after_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x040 with the log-share gradient on the decorrelated short-head"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    if gate:
        items = head_decorrelated_items(context, scalars, 1.0)
        source = dataclasses.replace(context, items=items)
        gradient = audience_gradient(source, candidates=200, objective="log_share")
    else:
        gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    step = scaled_rows(gradient, raw_direction(context).norm())
    return {"scalars": scalars, "step": step, "gate": gate, "cache": None}


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    if state["gate"]:
        strength = strength / DENSITY
    cache = state["cache"]
    if (
        cache is None
        or len(cache["rows"]) != len(rows)
        or not (cache["rows"] == rows).all()
    ):
        users = context.users[rows]
        cache = {
            "rows": rows.copy(),
            "base": users @ context.items.T,
            "tail": users @ state["step"].T,
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    base = cache["base"]
    if state["gate"]:
        attenuation = min(RATE * strength, 1.0)
        base = head_decorrelated_scores(
            state["scalars"], base, cache["user_c"], attenuation
        )
    return base + strength * cache["tail"]
