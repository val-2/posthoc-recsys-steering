"""x040 with the long-tail step anchored to the item's own training users.

Objective. Where the decorrelation is off, x040 ascends the alpha-fair
long-tail share Psi = -sum_u tau_u (1/P_u - 1), with gradient G_i for a
long-tail item. Here the training likelihood of the long-tail interactions,
sum_{i in T} sum_{u in N(i)} tau_u log pi~_ui over the whole catalog, enters as
a regularizer with weight mu. Its gradient with respect to q_i is
sum_{u in N(i)} (1 - pi~_ui) p_u, approximately D_i = sum_{u in N(i)} p_u since
pi~_ui is small over the whole catalog (the declared approximation). Long-tail
items receive few positive updates during training, so D_i is the pull they
lacked (Ren et al., ICDM 2022).

Direction. Each long-tail item moves by alpha L along
(G_i/||G_i|| + mu D_i/||D_i||) normalized, with mu = 0.5 and
L = ||mu_H - mu_T||. With mu = 0 the method is x040, so it still moves the
lists toward the long-tail. On seed 42 the median cosine between G_i and D_i
is 0.67-0.84, lowest on the MF models, where x040 has its weakest V5.
Where the gate is on the method is x040 unchanged.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_audience,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x052_train_anchored_audience"
FAMILY = "exposure"
DESCRIPTION = "x040 with direction unit(G) + 0.5 unit(D), D_i the sum of its train users, where the gate is off"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
ANCHOR = 0.5
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    if gate:
        gradient = audience_gradient(context, candidates=200, objective="log_share")
    else:
        fair = audience_gradient_fair(context, candidates=200, exponent=2.0)
        anchor = train_audience(context)
        anchor[~context.tail_mask] = 0
        gradient = scaled_rows(fair, 1.0) + ANCHOR * scaled_rows(anchor, 1.0)
        gradient[fair.norm(dim=1) == 0] = 0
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
