"""x025 with the untruncated audience gradient for items outside all candidates.

Objective. As in x008, Psi = sum_u tau_u log P_u, with P_u the softmax share of
the long-tail among the train-masked top-200 candidates of user u, and
G_i = sum_u pi_ui (1/P_u - 1) p_u for a long-tail item i. A long-tail item
that is not among the top-200 candidates of any user has G_i = 0, so x008
never moves it. These items are 19% of the long-tail on Amazon
LightGCN-softmax, with 15% of its training interactions, and about 20% on
MovieLens100K.

Direction. Without truncation the same objective over all eligible items,
with tau_u the SD of all eligible scores, has a nonzero gradient
G_i^full = sum_u pi^full_ui (1/P^full_u - 1) p_u for every long-tail item. It
points to the users that rank the item highest, weighted by their long-tail
deficit, that is where the item first enters the candidates. The method keeps
G_i where it is nonzero and uses G_i^full where it is zero. Each long-tail
item moves by alpha L along its unit direction, L = ||mu_H - mu_T||.

Short-head and gate as in x025: lambda = min(2 alpha, 1), only where at
lambda = 1 the decorrelation brings the long-tail share of the train-masked
top-10 lists to the long-tail share of the training interactions.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x029_full_audience_fallback"
FAMILY = "exposure"
DESCRIPTION = (
    "x025 with the untruncated audience gradient where the top-200 one is zero"
)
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
    gradient = audience_gradient(context, candidates=200, objective="log_share")
    missing = gradient.norm(dim=1) == 0
    full = audience_gradient(context, candidates=None, objective="log_share")
    gradient[missing] = full[missing]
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
