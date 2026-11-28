"""x025 with a softer temperature in the long-tail audience gradient.

Objective. As in x008, Psi = sum_u tau_u log P_u, with P_u the softmax share of
the long-tail among the train-masked top-200 candidates of user u, and
G_i = sum_u pi_ui (1/P_u - 1) p_u for a long-tail item i. Here
tau_u = 2 max(SD of the candidate scores, 0.05), twice the temperature of the
residual. A softer softmax spreads the weight pi_ui over more candidates, so
P_u measures the long-tail share of a longer prefix of the list and the
audience of each long-tail item also includes the users that rank it lower.
The sharper temperature of x015 lowered S5 of x008 from 482 to 471; this
experiment tests the opposite direction.

Short-head and gate as in x025: lambda = min(2 alpha, 1), only where at
lambda = 1 the decorrelation brings the long-tail share of the train-masked
top-10 lists to the long-tail share of the training interactions.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_tempered,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x028_soft_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x025 with temperature 2 tau_u in the audience gradient"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0
TEMPERATURE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    step = scaled_rows(
        audience_gradient_tempered(context, candidates=200, multiplier=TEMPERATURE),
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
