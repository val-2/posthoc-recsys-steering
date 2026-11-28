"""Ablation control of A4 (x067): every long-tail item keeps its norm.

Objective and step as in x067: the alpha-fair long-tail share with exponent 2
over the 200 candidates, and the step s_i = L G_i/||G_i|| with
L = ||mu_H - mu_T||. The moved vector is brought back to the sphere of
radius ||q_i||:

    q_i(alpha) = (q_i + alpha s_i) ||q_i|| / ||q_i + alpha s_i|| .

To first order this is the projection of the step on the tangent space of the
sphere, so it is the steepest ascent of the same objective with the norm of
each item fixed. This is x065 without the decorrelation of the short-head and
without its gate: it separates the direction of the step of x067 from the
growth of the long-tail norms. The short-head items do not move.
"""

from scripts.exposure.methods._exposure import audience_gradient_fair, scaled_rows
from scripts.exposure.methods._shared import raw_direction

NAME = "x075_fair_audience_norm_kept"
FAMILY = "exposure"
DESCRIPTION = "ablation control: x067 with each long-tail item brought back to ||q_i|| (x065 without decorrelation)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False


def prepare(context):
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    step = scaled_rows(gradient, raw_direction(context).norm())
    items = context.items.double()
    step64 = step.double()
    return {
        "step": step,
        "norm2": items.square().sum(1),
        "qs": (items * step64).sum(1),
        "ss": step64.square().sum(1),
        "cache": None,
    }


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
    moved = state["norm2"] + 2 * strength * state["qs"] + strength**2 * state["ss"]
    ratio = (state["norm2"].sqrt() / moved.clamp_min(1e-30).sqrt()).float()
    return ratio[None, :] * (cache["base"] + strength * cache["tail"])
