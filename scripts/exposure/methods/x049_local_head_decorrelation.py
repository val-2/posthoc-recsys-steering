"""Short-head decorrelation from log popularity inside clusters of items.

Objective. For every user u and every cluster p of items, the scores of the
items of the cluster should not covary with their log popularity y:
Cov_{i in p}(s_ui, y_i) = p_u^T c_p = 0, with c_p = Cov_p(q, y). x017 removes
the global covariance c instead, and on Amazon and LastFM 16-25% of the users
have p_u^T c < 0: for them the global edit raises popular short-head items,
and on the LightGCN models the long-tail share of the lists falls. Inside
clusters this anti-alignment almost disappears: 96-99.6% of the candidate
softmax mass of each user lies in clusters with p_u^T c_p > 0. The edit also
leaves the preferences between clusters untouched.

Direction. In each cluster the LEACE eraser of y (Belrose et al., 2023), with a
ridge because some clusters have fewer items than dimensions:
w_p = (Sigma_p + rho I)^-1 c_p, d_p = c_p^T w_p, and a short-head item j moves
by -lambda k_j c_p/d_p with k_j = (q_j - mu_p)^T w_p, then its norm is
restored; long-tail items do not move, as in x017. Items are grouped by
k-means with 20 clusters on the unit item vectors (fixed seed), ridge
rho = 0.1 trace(Sigma_p)/d. On the train-masked top-10 lists of seed 42 the
edit at lambda = 1 raises the long-tail share in all 8 cases of LastFM and
Amazon, including the LightGCN cases where x017 lowers it.

Path: lambda on [0, 1], as in x017.
"""

from scripts.exposure.methods._exposure import (
    local_head_decorrelated_scores,
    local_head_decorrelation_scalars,
)

NAME = "x049_local_head_decorrelation"
FAMILY = "exposure"
DESCRIPTION = (
    "x017 inside 20 k-means clusters of items (per-cluster LEACE of log popularity)"
)
GRID = tuple(round(i * 0.025, 3) for i in range(41))
LINEAR = False


def prepare(context):
    return {"scalars": local_head_decorrelation_scalars(context), "cache": None}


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
            "user_shift": users.double() @ state["scalars"]["shift"].T,
        }
        state["cache"] = cache
    return local_head_decorrelated_scores(
        state["scalars"], cache["base"], cache["user_shift"], strength
    )
