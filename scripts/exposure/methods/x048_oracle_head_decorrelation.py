"""Short-head decorrelation with the train popularity instead of its prediction.

Objective. As in x017: remove the covariance between the item vectors and
log popularity y, c = Cov(q, y), so that for every user the scores no longer
covary with popularity (Cov_i(s_ui, y_i) = p_u^T c). Only short-head items are
edited, and their norms are restored.

Direction. x017 moves a short-head item by -lambda k_j c/d with
k_j = (q_j - mu)^T Sigma^-1 c, the log popularity predicted linearly from the
embedding. That is the LEACE eraser (Belrose et al., 2023) restricted to the
short-head. Here the known concept value replaces the prediction, as in
oracle LEACE: q_j - lambda (y_j - y_bar) c / S_H with
S_H = sum_{j in H} (y_j - y_bar)^2 / n. Among the edits that move only
short-head items along c it zeroes the covariance exactly at lambda = 1, and it
pushes every short-head item down in proportion to how far its popularity
exceeds the mean. x017 instead raises the 10-28% of short-head items whose
embedding looks unpopular (k_j < 0) on LastFM and Amazon, and those items
compete with the long-tail. On the train-masked top-10 lists of seed 42 this
edit at lambda = 1 raises the long-tail share more than x017 on LastFM MF-BPR
(0.038 to 0.144 against 0.057) and MF-softmax, and on Amazon MF-softmax.

Path: lambda on [0, 1], as in x017, with the scores computed in closed form by
head_decorrelated_scores.
"""

from scripts.exposure.methods._exposure import (
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
)

NAME = "x048_oracle_head_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x017 with the train log popularity in place of its linear prediction (oracle LEACE)"
GRID = tuple(round(i * 0.025, 3) for i in range(41))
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
