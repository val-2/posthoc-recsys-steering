"""x018 with the decorrelation of the short-head growing twice as fast.

Short-head (x017): each short-head item becomes q_i - lambda (x_i^T w) c/d
with its norm restored, which removes the part of its direction that predicts
log popularity (c = Cov(q, y), w = Sigma^-1 c, d = c^T w). Long-tail (x008):
each long-tail item moves by alpha L G_i/||G_i||, with G_i the derivative of the
total log long-tail share sum_u tau_u log P_u over the train-masked top-200
candidates and L = ||mu_H - mu_T||. The two transforms act on disjoint items.

Change from x018. lambda = min(2 alpha, 1) instead of min(alpha, 1). In x018
the composite beat the raw additive on MovieLens100K, where the decorrelation
gains, and lost to x008 on Amazon, where it does not; this run measures the
balance when the decorrelation saturates at alpha = 0.5.

Scores. On the short-head r_i (p^T q_i - lambda k_i p^T c/d), on the long-tail
p^T q_i + alpha L p^T G_i/||G_i||; equal to the explicit transform up to FP32
rounding.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x021_fast_head_decorrelation_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x018 with lambda=min(2a,1)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0


def prepare(context):
    step = scaled_rows(
        audience_gradient(context, candidates=200, objective="log_share"),
        raw_direction(context).norm(),
    )
    return {"scalars": head_decorrelation_scalars(context), "step": step, "cache": None}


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
            "base": context.users[rows] @ context.items.T,
            "tail": users @ state["step"].T,
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    attenuation = min(RATE * strength, 1.0)
    decorrelated = head_decorrelated_scores(
        state["scalars"], cache["base"], cache["user_c"], attenuation
    )
    return decorrelated + strength * cache["tail"]
