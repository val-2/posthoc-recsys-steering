"""Audience step of the total long-tail share, alone, on the grid of x031.

Objective. C_u are the 200 items outside the train history with the highest
baseline score, tau_u the personal temperature of the residual, pi_u the
softmax over C_u and P_u the softmax share of the long-tail among C_u. The
objective is J = sum_u tau_u P_u, the total long-tail share of the candidates,
the alpha-fair long-tail share with a = 0 and the objective of x011. It grows
whenever a long-tail candidate gains score.

Direction. Since dP_u/ds_ui = pi_ui (1 - P_u)/tau_u for a long-tail candidate,
the derivative with respect to a long-tail item is

    G_i = sum_{u : i in C_u} (1 - P_u) pi_ui p_u ,

a nonnegative combination of the users that have i among their candidates. In
the family G_i = sum_u w_u pi_ui p_u the user weight is w_u = 1 - P_u, against
1 in x069, (1 - P_u)/P_u in x068 and (1 - P_u)/P_u^2 in x067: the users with a
small long-tail share weigh the least among the three share objectives.

Step. Each long-tail item moves by alpha L G_i/||G_i||, L = ||mu_H - mu_T||,
the translation length of the raw additive at the same alpha. Long-tail items
that are nobody's candidate do not move. The short-head items and their scores
stay fixed on every dataset: this is x011 on the grid of x031. The score
change alpha L p_u^T G_i/||G_i|| is linear in alpha; the scores are built as
in x067 and x068, on the same grid.
"""

from scripts.exposure.methods._exposure import audience_gradient, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x070_share_audience_alone"
FAMILY = "exposure"
DESCRIPTION = (
    "tail items + alpha*||muH-muT||*G_i/||G_i||, total share "
    "(w_u = 1 - P_u), no short-head change, grid of x031"
)
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False


def prepare(context):
    step = scaled_rows(
        audience_gradient(context, candidates=200, objective="share"),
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
