"""x057 with the oracle decorrelation at rate 4, lambda = min(4 alpha, 1).

The method is x057: oracle short-head decorrelation where the gate is on,
the alpha-fair long-tail step with exponent 2 everywhere, measured at
alpha = s/4 where the gate is on. With the log-share step, rate 4 was the
best for S0 (x050, 207.1) and rate 2 for S5 (x051). x057 uses rate 2; this
experiment measures rate 4 with exponent 2.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x058_oracle_fair_rate4"
FAMILY = "exposure"
DESCRIPTION = "x057 with lambda = min(4 alpha, 1)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 4.0


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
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
