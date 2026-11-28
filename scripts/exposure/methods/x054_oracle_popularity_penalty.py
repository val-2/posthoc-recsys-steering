"""x048 continued beyond the decorrelation, lambda up to 4.

The edit is that of x048: each short-head item moves by
-lambda (y_j - y_bar) c / S_H, y the train log popularity, then its norm is
restored. At lambda = 1 the covariance between item vectors and log
popularity is zero. Beyond 1 the same edit keeps lowering this covariance
below zero: for every user u the covariance between the scores and the
popularity, p_u^T Cov(q, y) = (1 - lambda) p_u^T c before the norm is restored,
changes sign, so for the users with p_u^T c > 0 the short-head items are
penalized in proportion to their popularity. The exposure objective, a lower
covariance between scores and popularity, does not stop at zero. On LastFM
and Amazon x048 ended below 5% nDCG loss in two cases (Amazon LightGCN at
3.3% and 2.5%), and on seed 42 the long-tail share of the train-masked top-10
lists at lambda = 2 and 4 rises in all twelve cases. This experiment measures
the whole path on lambda in [0, 4].
"""

from scripts.exposure.methods._exposure import (
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
)

NAME = "x054_oracle_popularity_penalty"
FAMILY = "exposure"
DESCRIPTION = "x048 with lambda in [0, 4]"
GRID = tuple(round(i * 0.05, 2) for i in range(81))
LINEAR = False


def prepare(context):
    return {"scalars": oracle_head_decorrelation_scalars(context), "cache": None}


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
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    return head_decorrelated_scores(
        state["scalars"], cache["base"], cache["user_c"], strength
    )
