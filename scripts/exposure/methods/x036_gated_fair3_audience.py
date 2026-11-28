"""x034 with exponent 3 in the alpha-fair audience step where the gate is off.

Objective. Where the decorrelation of x025 is off, the long-tail step follows
the alpha-fair share sum_u tau_u (P_u^(1-a) - 1)/(1 - a) with a = 3, that is
-sum_u tau_u (P_u^-2 - 1)/2, whose derivative with respect to a long-tail item
is G_i = sum_u pi_ui (1 - P_u) / P_u^3 p_u. On the eight cases without
decorrelation S5 grew with the exponent: the share (a = 0, x011), the log share
(a = 1, x008) and a = 2 (x031) gave increasing values. This experiment checks
whether the trend continues. As a grows the objective approaches the max-min
share, which only counts the user with the smallest long-tail share.

Where the gate is on, the method is x025. Each long-tail item moves by alpha L
along G_i/||G_i||, L = ||mu_H - mu_T||.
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

NAME = "x036_gated_fair3_audience"
FAMILY = "exposure"
DESCRIPTION = "x034 with exponent a = 3 where the gate is off"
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
        gradient = audience_gradient_fair(context, candidates=200, exponent=3.0)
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
