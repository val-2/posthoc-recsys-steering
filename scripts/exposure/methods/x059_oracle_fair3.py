"""x057 with exponent 3 in the alpha-fair long-tail step everywhere.

The method is x057 with the long-tail step following the alpha-fair share
with exponent 3, -sum_u tau_u (P_u^-2 - 1)/2, in all cases. Without
decorrelation exponent 3 raised the four LastFM cases and lowered three of the
four Amazon cases (x036 against x034). With the oracle decorrelation, moving
from exponent 1 to 2 raised MovieLens100K (x057 against x051), so the trend
may continue there.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x059_oracle_fair3"
FAMILY = "exposure"
DESCRIPTION = "x057 with exponent 3 everywhere"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    gradient = audience_gradient_fair(context, candidates=200, exponent=3.0)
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
