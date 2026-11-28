"""Audience step with unit user weights, alone, on the grid of x031.

Family. C_u are the 200 items outside the train history with the highest
baseline score, tau_u the personal temperature of the residual, pi_u the
softmax over C_u and P_u the softmax share of the long-tail among C_u. For an
objective sum_u tau_u f(P_u), since dP_u/ds_ui = pi_ui (1 - P_u)/tau_u for a
long-tail candidate, the derivative with respect to a long-tail item is

    G_i = sum_{u : i in C_u} w_u pi_ui p_u ,   w_u = f'(P_u) (1 - P_u) .

The share f = P gives w_u = 1 - P_u (x070), the log share f = log P gives
w_u = (1 - P_u)/P_u (x068) and the alpha-fair share with exponent 2 gives
w_u = (1 - P_u)/P_u^2 (x067).

Objective. Here w_u = 1, that is f'(P) = 1/(1 - P) and

    J = -sum_u tau_u log(1 - P_u) ,

minus the log of the short-head share of the candidates. It grows whenever a
long-tail candidate gains score. Since
-tau_u log(1 - P_u) = tau_u log sum_{i in C_u} e^{s_ui/tau_u}
- tau_u log sum_{i in C_u, short-head} e^{s_ui/tau_u} and the short-head items
do not move, the second term is constant: J equals, up to a constant, the
tau_u-scaled logsumexp of the scores of all the candidates, whose derivative
with respect to s_ui is pi_ui. The user weight does not depend on the
long-tail share of the user.

Direction. G_i = sum_{u : i in C_u} pi_ui p_u, the exact gradient of J with
respect to the long-tail item i, a nonnegative combination of the users that
have i among their candidates. Each item moves toward its own audience.

Step. Each long-tail item moves by alpha L G_i/||G_i||, L = ||mu_H - mu_T||,
the translation length of the raw additive at the same alpha. Long-tail items
that are nobody's candidate do not move. The short-head items and their scores
stay fixed on every dataset. The score change alpha L p_u^T G_i/||G_i|| is
linear in alpha; the scores are built as in x067 and x068, on the same grid.
"""

import torch

from scripts.exposure.methods._exposure import scaled_rows
from scripts.exposure.methods._shared import raw_direction
from scripts.steering import residual_stationarity as geometry

NAME = "x069_unweighted_audience_alone"
FAMILY = "exposure"
DESCRIPTION = (
    "tail items + alpha*||muH-muT||*G_i/||G_i||, G_i=sum_u pi_ui p_u "
    "(objective -sum_u tau_u log(1-P_u)), no short-head change, grid of x031"
)
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False


def weighted_audience_gradient(context, weight, candidates=200, block_size=256):
    """Long-tail item gradients sum_u w_u pi_ui p_u, with train-masked candidates.

    ``weight`` maps the column of the long-tail shares P_u of a block of users
    to the column of their weights w_u. The candidates, the temperature and
    the softmax are those of ``_exposure.audience_gradient``, which this
    function reproduces with w_u = (1 - P_u)/P_u. Short-head rows are zero.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
        weights = torch.zeros_like(scores).scatter_(
            1, top.indices, (top.values / tau).softmax(1)
        )
        share = (weights * tail).sum(1, keepdim=True)
        gradient += (weights * tail * weight(share)).T @ block
    gradient[~tail] = 0
    return gradient


def prepare(context):
    step = scaled_rows(
        weighted_audience_gradient(context, torch.ones_like, candidates=200),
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
        users = context.users[rows]
        cache = {
            "rows": rows.copy(),
            "base": users @ context.items.T,
            "tail": users @ state["step"].T,
        }
        state["cache"] = cache
    return cache["base"] + strength * cache["tail"]
