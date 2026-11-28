"""Audience step of the log long-tail share, alone, on the grid of x031.

Objective. C_u are the 200 items outside the train history with the highest
baseline score, tau_u the personal temperature of the residual and P_u the
softmax share of the long-tail among C_u. The objective is
J = sum_u tau_u log P_u, the alpha-fair long-tail share with a -> 1 (x067 takes
a = 2). It grows whenever a long-tail candidate gains score.

Direction. Since dP_u/ds_ui = pi_ui (1 - P_u)/tau_u for a long-tail candidate,
the derivative with respect to a long-tail item is

    G_i = sum_{u : i in C_u} pi_ui (1/P_u - 1) p_u ,

a nonnegative combination of the users that have i among their candidates,
weighted by the softmax of i and by the long-tail deficit 1/P_u - 1. Each item
moves toward its own audience.

Step. Each long-tail item moves by alpha L G_i/||G_i||, L = ||mu_H - mu_T||,
the translation length of the raw additive at the same alpha. Long-tail items
that are nobody's candidate do not move. The short-head items and their scores
stay fixed on every dataset: this is x025 without the short-head decorrelation
and without its gate, and x008 on the grid of x031, so that x067 and x068
compare the two exponents point by point. The score change
alpha L p_u^T G_i/||G_i|| is linear in alpha; the scores are built as in x025,
so that the lists coincide with those of x025 where its gate is off.
"""

from scripts.exposure.methods._exposure import audience_gradient, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x068_log_audience_alone"
FAMILY = "exposure"
DESCRIPTION = (
    "tail items + alpha*||muH-muT||*G_i/||G_i||, log share, "
    "no short-head change, grid of x031"
)
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False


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
        users = context.users[rows]
        cache = {
            "rows": rows.copy(),
            "base": users @ context.items.T,
            "tail": users @ state["step"].T,
        }
        state["cache"] = cache
    return cache["base"] + strength * cache["tail"]
