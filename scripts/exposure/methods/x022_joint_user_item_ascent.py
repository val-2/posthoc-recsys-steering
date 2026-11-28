"""Joint ascent of the long-tail share over the users and the long-tail items.

Objective. J = sum_u tau_u log P_u, with P_u the softmax share of the
long-tail among the top-200 candidates of user u (train-masked for the item
gradient, phase-masked for the user gradient, as in x008 and x001).

Directions. The derivative with respect to the user vector is
m_u^T - m_u (x001); the derivative with respect to a long-tail item is
G_i = sum_u pi_ui (1/P_u - 1) p_u (x008). Moving both blocks along their
gradients increases J faster than moving one block, to first order.

Steps. Users move by a1 ||p_u|| along the normalized m_u^T - m_u and long-tail
items by a2 L along G_i/||G_i||, with L = ||mu_H - mu_T||. The two blocks have
separate budgets, a1 = alpha/8 and a2 = alpha: the 5% budget is reached by x001
at step lengths around 0.1-0.2 ||p_u|| and by x008 at alpha around 0.2-1.8, and
the ratio 1/8 makes the two blocks cross these ranges together. The scores
(p + a1 s_u)^T (q_i + a2 g_i) contain the product term a1 a2 s_u^T g_i, so the
method is not linear in alpha and is computed exactly.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import (
    audience_gradient,
    candidate_softmax,
    scaled_rows,
    tail_share_gradient,
)
from scripts.exposure.methods._shared import raw_direction
from scripts.steering import residual_stationarity as geometry

NAME = "x022_joint_user_item_ascent"
FAMILY = "exposure"
DESCRIPTION = "x001 user step (a/8)*||p|| jointly with x008 tail step a*L"
GRID = DENSE_GRID
LINEAR = False
USER_RATE = 0.125


def prepare(context):
    step = scaled_rows(
        audience_gradient(context, candidates=200, objective="log_share"),
        raw_direction(context).norm(),
    )
    return {"step": step, "cache": None}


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
        gradient, _, _ = tail_share_gradient(context, indices, weights, embeddings)
        users = context.users[rows]
        user_step = geometry.unit_step(gradient, users)
        cache = {
            "rows": rows.copy(),
            "base": context.users[rows] @ context.items.T,
            "user": user_step @ context.items.T,
            "item": users @ state["step"].T,
            "cross": user_step @ state["step"].T,
        }
        state["cache"] = cache
    a1 = USER_RATE * strength
    return (
        cache["base"]
        + a1 * cache["user"]
        + strength * cache["item"]
        + a1 * strength * cache["cross"]
    )
