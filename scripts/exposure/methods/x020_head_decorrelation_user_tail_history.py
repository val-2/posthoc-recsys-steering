"""Short-head decorrelation composed with the user step of x002.

Two exposure mechanisms that gain APLT without nDCG loss on different cases.

Short-head decorrelation (x017). With y the centered log train popularity,
c = Cov(q, y), w = Sigma^-1 c and d = c^T w, each short-head item becomes
q_i - lambda (x_i^T w) c/d with its norm restored. The popular items lose the
part of their direction that predicts popularity. It gains on MovieLens100K
with lambda between 0.25 and 0.75.

User step (x002). Each user moves along the gradient of Psi_u - Phi_u at the
baseline, (m_u^T - m_u) + (h_u - m_u): the softmax long-tail share among the
top-200 candidates, regularized by the softmax likelihood of the history. With
the history term at zero it is the long-tail share gradient of x001. It gains
on LastFM and Amazon LightGCN with step lengths between 0.02 and 0.14 ||p_u||.

Path. lambda = alpha and the user step has length (alpha/5) ||p_u||, for alpha
in [0, 1], so that both mechanisms cross their zero-loss ranges together. The
ratio 1/5 comes from those ranges, measured on validation. The scores are
r_i (p'^T q_i - lambda k_i p'^T c/d) on the short-head and p'^T q_i on the
long-tail, with p' the moved user.
"""

from scripts.exposure.methods._exposure import (
    candidate_softmax,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    tail_share_gradient,
)
from scripts.steering import residual_stationarity as geometry

NAME = "x020_head_decorrelation_user_tail_history"
FAMILY = "exposure"
DESCRIPTION = "x017 head decorrelation lambda=a plus x002 user step (a/5)*||p||"
GRID = tuple(round(i * 0.0125, 4) for i in range(81))
LINEAR = False
USER_RATE = 0.2


def prepare(context):
    return {"scalars": head_decorrelation_scalars(context), "cache": None}


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    cache = state["cache"]
    if (
        cache is None
        or len(cache["rows"]) != len(rows)
        or not (cache["rows"] == rows).all()
    ):
        indices, weights, embeddings, _ = candidate_softmax(context, scores)
        gradient, mean, _ = tail_share_gradient(context, indices, weights, embeddings)
        direction = gradient + (context.profile[rows] - mean)
        step = geometry.unit_step(direction, context.users[rows])
        users = context.users[rows].double()
        cache = {
            "rows": rows.copy(),
            "base": context.users[rows] @ context.items.T,
            "delta": step @ context.items.T,
            "user_c": users @ state["scalars"]["c"],
            "step_c": step.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    shift = USER_RATE * strength
    return head_decorrelated_scores(
        state["scalars"],
        cache["base"] + shift * cache["delta"],
        cache["user_c"] + shift * cache["step_c"],
        strength,
    )
