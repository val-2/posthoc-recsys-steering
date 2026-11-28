"""x051 with the popularity rank percentile as the concept of the decorrelation.

The method is x051 with a different popularity concept y in the oracle
decorrelation of the short-head: the rank percentile of the train popularity
in [0, 1] instead of the train log popularity. c = Cov(q, y), and a short-head
item j moves by -lambda (y_j - y_bar) c / S_H, then its norm is restored, so the
covariance with y is zero at lambda = 1. With the log, the push grows with the
log count and is largest for the few most popular items; with the rank it is
spread more evenly over the short-head. For the norm compression the even
push (x032, S5 415) did much better than the push concentrated on the most
popular items (x055, S5 165). The gate is that of x051, computed with the
log-popularity edit, so the decorrelation is active on the same cases.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_concept_scalars,
    oracle_head_decorrelation_scalars,
    popularity_rank_percentile,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x056_rank_oracle_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x051 with the popularity rank percentile as concept"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0


def prepare(context):
    reference = oracle_head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, reference, 1.0) >= data_share
    scalars = oracle_concept_scalars(context, popularity_rank_percentile(context))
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
