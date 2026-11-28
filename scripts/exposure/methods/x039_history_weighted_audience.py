"""x034 with each user weighted by the long-tail share of its history.

Objective. Psi = sum_u h_u tau_u f_a(P_u), with P_u the softmax share of the
long-tail among the train-masked top-200 candidates, f_a the log share
(a = 1) where the decorrelation of x025 is on and the alpha-fair share with
exponent 2 where it is off, as in x034. The weight h_u >= 0 is the long-tail
share of the training history of user u. Psi grows with every P_u, so it is
still an exposure objective, and with unit weights it is x034. The weights
say whose long-tail exposure counts: a long-tail item entering the list of a
user who consumes long-tail counts more than one entering the list of a user
who never does. On Amazon 41% of the users have no long-tail item in their
training history, on LastFM 9% and on MovieLens100K 5%.

Direction. The derivative with respect to a long-tail item is
G_i = sum_u h_u pi_ui (1 - P_u) P_u^-a p_u. Each long-tail item moves by
alpha L along G_i/||G_i||, L = ||mu_H - mu_T||. Short-head and gate as in x025.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_weighted,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    history_tail_share,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x039_history_weighted_audience"
FAMILY = "exposure"
DESCRIPTION = "x034 with users weighted by the long-tail share of their train history"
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
    gradient = audience_gradient_weighted(
        context,
        history_tail_share(context),
        candidates=200,
        exponent=1.0 if gate else 2.0,
    )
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
