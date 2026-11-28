"""x051 with the oracle decorrelation at rate 1, lambda = min(alpha, 1).

The method is x051: the short-head decorrelated with the train log
popularity (x048) where the gate is on, the log-share audience step there and
the alpha-fair step with exponent 2 elsewhere, measured at alpha = s/4 where
the gate is on. With the predicted decorrelation the best rate for S5 was 2
(rate 1 in x018, 2 in x021 and x040, 4 in x026 and x042). The oracle edit acts
about twice as fast: alone at lambda = 1 it brings the long-tail share of the
train-masked top-10 lists to 0.86-0.99 on MovieLens100K, against 0.29-0.69 for
the predicted one. This experiment halves the rate.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x053_oracle_decorrelation_rate1"
FAMILY = "exposure"
DESCRIPTION = "x051 with lambda = min(alpha, 1)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 1.0


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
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
