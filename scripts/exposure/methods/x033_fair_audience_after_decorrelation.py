"""x031 with the fair audience gradient taken after the decorrelation.

Objective and direction as in x031: the alpha-fair long-tail share with
exponent 2, -sum_u tau_u (1/P_u - 1), whose derivative with respect to a
long-tail item is G_i = sum_u pi_ui (1 - P_u) / P_u^2 p_u. Each long-tail item
moves by alpha L along G_i/||G_i||, L = ||mu_H - mu_T||.

Point of the gradient. Where the gate activates the short-head decorrelation,
the decorrelation alone raises the long-tail share of the train-masked top-10
lists from 2-3% to 29-69% on MovieLens100K, so the shares P_u at the baseline
no longer measure the deficit that the long-tail step has to close. With
exponent 2 the weight (1 - P_u)/P_u^2 depends strongly on P_u. This method
computes G_i with the short-head decorrelated at lambda = 1, so the weights
follow the deficit that remains once the popularity component of the
short-head is removed. Where the gate is off the method equals x031.

Short-head and gate as in x025: lambda = min(2 alpha, 1), only where at
lambda = 1 the decorrelation brings the long-tail share of the train-masked
top-10 lists to the long-tail share of the training interactions.
"""

import dataclasses

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_items,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x033_fair_audience_after_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x031 with the gradient computed on the decorrelated short-head"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    source = context
    if gate:
        items = head_decorrelated_items(context, scalars, 1.0)
        source = dataclasses.replace(context, items=items)
    step = scaled_rows(
        audience_gradient_fair(source, candidates=200, exponent=2.0),
        raw_direction(context).norm(),
    )
    return {"scalars": scalars, "step": step, "gate": gate, "cache": None}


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
