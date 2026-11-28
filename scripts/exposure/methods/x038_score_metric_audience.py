"""x034 with the long-tail step measured by its effect on the scores.

Objective. As in x034: the log long-tail share where the decorrelation of
x025 is on, the alpha-fair share with exponent 2 where it is off, with
gradient G_i with respect to the long-tail item i.

Constraint. x008 and its successors move each long-tail item by a fixed
Euclidean length, so the steepest-ascent direction is G_i/||G_i||. The harm of
the step to the other users, however, is the change of the item score for
users outside its audience. Over all users the mean squared score change of a
step delta is delta^T Sigma_U delta, with Sigma_U the second moment of the
user vectors. The method constrains delta^T M delta, with M = Sigma_U + mu I
and mu = trace(Sigma_U)/d, which weighs this score change and the Euclidean
length equally; with Sigma_U alone the solution follows directions with almost
no user variance (condition numbers up to 3e6 on LightGCN-softmax). The
steepest ascent of Psi under delta^T M delta <= (alpha ell)^2 is

    delta_i = alpha ell M^-1 G_i / sqrt(G_i^T M^-1 G_i),

which raises the item score for its audience while changing it less for the
other users. ell matches on average the M-norm of the Euclidean step of
length L = ||mu_H - mu_T||, so the grid keeps its scale. Short-head and gate
as in x025.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    audience_gradient_fair,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    score_metric_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x038_score_metric_audience"
FAMILY = "exposure"
DESCRIPTION = "x034 with steepest ascent under the metric Sigma_U + mu I"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    if gate:
        gradient = audience_gradient(context, candidates=200, objective="log_share")
    else:
        gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    step = score_metric_rows(context, gradient, raw_direction(context).norm())
    return {"scalars": scalars, "step": step, "gate": gate, "cache": None}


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
