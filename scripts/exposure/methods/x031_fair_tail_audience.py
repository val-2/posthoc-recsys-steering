"""x025 with an alpha-fair long-tail share with exponent 2 across users.

Objective. P_u is the softmax share of the long-tail among the train-masked
top-200 candidates of user u, at the temperature tau_u of the residual. The
alpha-fair family sum_u tau_u (P_u^(1-a) - 1)/(1 - a) contains the total share
(a = 0, x011) and the log share (a -> 1, x008). A larger a gives more weight to
the users with a smaller long-tail share. APLT is the mean over users of the
long-tail fraction of their lists, so a long-tail item that enters a list
without long-tail counts as much as one that enters a list that already has
some. Moving from a = 0 to a = 1 raised S5 of the audience step from 463 to
482; this experiment takes a = 2, the objective -sum_u tau_u (1/P_u - 1).

Direction. Since dP_u/ds_ui = pi_ui (1 - P_u)/tau_u for a long-tail candidate,
the derivative with respect to a long-tail item is
G_i = sum_u pi_ui (1 - P_u) / P_u^2 p_u. Each long-tail item moves by alpha L
along G_i/||G_i||, L = ||mu_H - mu_T||.

Short-head and gate as in x025: lambda = min(2 alpha, 1), only where at
lambda = 1 the decorrelation brings the long-tail share of the train-masked
top-10 lists to the long-tail share of the training interactions.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x031_fair_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x025 with the alpha-fair (a = 2) long-tail share objective"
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
    step = scaled_rows(
        audience_gradient_fair(context, candidates=200, exponent=2.0),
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
