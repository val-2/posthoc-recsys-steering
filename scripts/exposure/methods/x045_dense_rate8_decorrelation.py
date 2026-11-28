"""x042 with the decorrelation at rate 8, lambda = min(8 alpha, 1).

The method is x042 with the short-head decorrelation four times faster than
in x040 instead of twice. On MovieLens100K MF-BPR the zero-loss APLT gain was
+537% with decorrelation alone (x017, the limit of an infinite rate), +614%
with rate 2 and +788% with rate 4. This experiment measures rate 8. Where the
gate is off the method is x034 unchanged.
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

NAME = "x045_dense_rate8_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x040 with lambda = min(8 alpha, 1)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 8.0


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
