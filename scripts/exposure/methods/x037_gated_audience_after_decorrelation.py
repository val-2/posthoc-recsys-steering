"""x034 with the log-share audience gradient taken after the decorrelation.

Where the gate of x025 is off, the method is x034: the long-tail step follows
the alpha-fair share with exponent 2.

Where the gate is on, the short-head is decorrelated with lambda = min(2 alpha, 1)
and the long-tail step follows the log share sum_u tau_u log P_u, as in x025,
but its gradient G_i = sum_u pi_ui (1/P_u - 1) p_u is computed with the
short-head already decorrelated at lambda = 1. The decorrelation alone raises
the long-tail share of the train-masked top-10 lists from 2-3% to 29-69% on
MovieLens100K, so the candidates, the softmax weights and the shares P_u of
the baseline are not those the long-tail step meets along the path. With
exponent 2 this choice recovered about half of what x031 lost against x025
on MovieLens100K (x033). Each long-tail item moves by alpha L along
G_i/||G_i||, L = ||mu_H - mu_T||.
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

NAME = "x037_gated_audience_after_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x034 with the log-share gradient computed on the decorrelated short-head where the gate is on"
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
