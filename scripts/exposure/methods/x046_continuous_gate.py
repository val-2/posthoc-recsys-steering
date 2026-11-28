"""x040 with a continuous gate: the share of the amplification gap closed.

Gate. x025 decorrelates the short-head only where, at lambda = 1, the
long-tail share of the train-masked top-10 lists reaches the long-tail share
of the training interactions, a hard threshold. Here
g = (A_1 - A_0) / (D - A_0), clipped to [0, 1], is the fraction of the gap
between the list share A_0 and the interaction share D that the full
decorrelation closes on the train lists (A_1). It is 1 on MovieLens100K,
0 where the decorrelation lowers the list share, and between 0.01 and 0.25 on
the other cases of LastFM and Amazon.

Mechanisms. The short-head is decorrelated with lambda = min(2 alpha, g), so
the decorrelation goes only as far as the share of the gap it explains. The
long-tail step follows the alpha-fair share with exponent a = 2 - g: the log
share (a = 1) where the decorrelation closes the gap, as in x040, and the
exponent 2 where it closes nothing. Each long-tail item moves by alpha L along
G_i/||G_i||, L = ||mu_H - mu_T||. Where g = 1 the path is measured at
alpha = s/4 as in x040.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x046_continuous_gate"
FAMILY = "exposure"
DESCRIPTION = "x040 with lambda <= g and exponent 2 - g, g the share of the amplification gap closed"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    before = train_list_tail_share(context, scalars, 0.0)
    after = train_list_tail_share(context, scalars, 1.0)
    closed = min(max((after - before) / (data_share - before), 0.0), 1.0)
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0 - closed)
    step = scaled_rows(gradient, raw_direction(context).norm())
    return {
        "scalars": scalars,
        "step": step,
        "closed": closed,
        "gate": closed >= 1.0,
        "cache": None,
    }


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
    if state["closed"] > 0:
        attenuation = min(RATE * strength, state["closed"])
        base = head_decorrelated_scores(
            state["scalars"], base, cache["user_c"], attenuation
        )
    return base + strength * cache["tail"]
