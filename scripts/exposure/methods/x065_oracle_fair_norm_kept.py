"""x057 with the long-tail step taken on the sphere of each item's norm.

Objective. The objective is that of x057, the alpha-fair long-tail share with
exponent 2, -sum_u tau_u (1/P_u - 1), over the 200 candidates at the residual
temperature. Its gradient with respect to a long-tail item is G_i, and x057
moves every long-tail item by alpha L G_i/||G_i|| with L = ||mu_H - mu_T||.

Constraint. Here every long-tail item keeps its norm. The step is the same and
the moved vector is brought back to the sphere of radius ||q_i||:

    q_i(alpha) = (q_i + alpha s_i) ||q_i|| / ||q_i + alpha s_i||,
    s_i = L G_i / ||G_i||.

To first order in alpha this is q_i + alpha (I - q^_i q^_i^T) s_i, the
projection of the gradient step on the tangent space of the sphere, so it is
the steepest ascent of the same objective when the norm of each item is fixed.
The direction still comes from the long-tail share, so the step raises the
long-tail without any accuracy term.

Question. The step of x057 also lengthens the long-tail items, and the gains
of the decorrelation come almost entirely from restoring the norms. With the
norm fixed, the method shows how much of the gain of the step comes from its
direction and how much from the growth of the long-tail norms. The
decorrelation of the short-head, the gate and the dense grid are those of
x057.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x065_oracle_fair_norm_kept"
FAMILY = "exposure"
DESCRIPTION = "x057 with the long-tail step brought back to ||q_i|| (direction vs norm growth)"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    step = scaled_rows(gradient, raw_direction(context).norm())
    items = context.items.double()
    step64 = step.double()
    return {
        "scalars": scalars,
        "step": step,
        "gate": gate,
        "norm2": items.square().sum(1),
        "qs": (items * step64).sum(1),
        "ss": step64.square().sum(1),
        "cache": None,
    }


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    if state["gate"]:
        strength = strength / DENSITY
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
    moved = state["norm2"] + 2 * strength * state["qs"] + strength**2 * state["ss"]
    ratio = (state["norm2"].sqrt() / moved.clamp_min(1e-30).sqrt()).float()
    return ratio[None, :] * (base + strength * cache["tail"])
