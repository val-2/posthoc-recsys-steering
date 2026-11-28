"""x034 with the path sampled four times more densely where the gate is on.

The method is x034: the same transformations T_alpha along the same path.
Only the points where the path is measured change. With the decorrelation
active, lambda = min(2 alpha, 1) and the long-tail step move together, and on
MovieLens100K one grid step of 0.025 in alpha raises the nDCG loss by 3-5
points and the APLT gain by 200-400 points near the 5% budget. The measured
maxima then depend on where the grid falls rather than on the method. Where
the gate is on, the grid value s is mapped to alpha = s/4, so alpha runs from
0 to 0.25 in steps of 0.00625 and from 0.25 to 0.75 in steps of 0.0125, a
superset of the points of x034 up to alpha = 0.75, where the nDCG loss is
already far above 5%. Where the gate is off the method is x034 unchanged.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x040_gated_fair_audience_dense"
FAMILY = "exposure"
DESCRIPTION = "x034 sampled at alpha = s/4 where the gate is on"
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
        gradient = audience_gradient(context, candidates=200, objective="log_share")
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
