"""x042 with the alpha-fair long-tail step everywhere, also with decorrelation.

The method is x042: short-head decorrelation at lambda = min(4 alpha, 1) where
the gate of x025 is on, measured at alpha = s/4 there. The long-tail step
follows the alpha-fair share with exponent 2, -sum_u tau_u (1/P_u - 1), also
where the decorrelation is on, as in x031 and x041. With the dense grid and
lambda = min(2 alpha, 1), exponent 2 raised the zero-loss gain on
MovieLens100K MF-BPR from +614% to +720% (x041 against x040). Each long-tail
item moves by alpha L along G_i/||G_i||, L = ||mu_H - mu_T||.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x044_dense_faster_decorrelation_fair"
FAMILY = "exposure"
DESCRIPTION = "x042 with exponent 2 also where the gate is on"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 4.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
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
