"""x042 with the short-head decorrelated by the train log popularity.

The method is x042, lambda = min(4 alpha, 1), with the decorrelation of
x048 in place of that of x017: each short-head item moves by
-lambda (y_j - y_bar) c / S_H, with y the train log popularity and
S_H = sum_{j in H} (y_j - y_bar)^2 / n, then its norm is restored (oracle LEACE
on the short-head). Alone, this edit reached S0 = 163.3 against 117.3 for
x017, with zero-loss gains of +772%, +537%, +411% and +240% on the four
MovieLens100K models, and no zero-loss gain on LastFM and Amazon.

The gate uses the same edit: the decorrelation is active only where at
lambda = 1 it brings the long-tail share of the train-masked top-10 lists to
the long-tail share of the training interactions. On seed 42 that share at
lambda = 1 is 0.86-0.99 on MovieLens100K and at most 0.18 elsewhere, so the
gate selects the same cases as before. Where it is off the method is x042
unchanged; where it is on the path is measured at alpha = s/4.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x050_oracle_decorrelation_s0"
FAMILY = "exposure"
DESCRIPTION = "x042 with the oracle (train popularity) short-head decorrelation"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 4.0


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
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
