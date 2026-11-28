"""x025 with the alpha-fair audience step where the decorrelation is off.

Mechanisms. Where the gate of x025 is on, the method is x025: short-head
decorrelation with lambda = min(2 alpha, 1) and the long-tail audience step of
x008, the gradient of the log share sum_u tau_u log P_u. Where the gate is
off, the long-tail step follows the alpha-fair share with exponent 2,
-sum_u tau_u (1/P_u - 1), as in x031, whose derivative with respect to a
long-tail item is G_i = sum_u pi_ui (1 - P_u) / P_u^2 p_u.

Reason. The exponent sets how much the users with a small long-tail share
count. Without decorrelation the baseline shares P_u are the deficits the step
has to close, and the stronger weight of x031 raised S5 on all eight cases of
LastFM and Amazon. With the decorrelation the shares change a lot along the
path, the train-list long-tail share grows from 2-3% to 29-69% on
MovieLens100K, and there x031 lost against x025 on all four cases. A possible
reason is that the baseline P_u overstate the deficit of the users whose lists
the decorrelation already opens; x033 tests it. Each long-tail item moves by alpha L along G_i/||G_i||,
L = ||mu_H - mu_T||. The gate is that of x025.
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

NAME = "x034_gated_fair_audience"
FAMILY = "exposure"
DESCRIPTION = "x025 with the alpha-fair (a = 2) audience step where the gate is off"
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
        gradient = audience_gradient(context, candidates=200, objective="log_share")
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
