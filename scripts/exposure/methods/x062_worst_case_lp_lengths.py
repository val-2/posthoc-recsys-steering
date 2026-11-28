"""x057 with the worst-case bound of x060 and the l_p budget of x061 together.

Lengths are proportional to (1 / max_u |p_u^T g_i| / tau_u) ||G_i||^0.1, the
product of the per-user score bound of x060 and the l_p budget of x061. On the
train-only proxy the two effects add: at matched long-tail share the cost
falls by 9-22% on LastFM and Amazon against x057.
Direction and short-head as in x057: each long-tail item moves along
G_i/||G_i||, G_i the gradient of the alpha-fair long-tail share with exponent
2 over the top-200 candidates, and the short-head is decorrelated with the
train log popularity where the gate is on. Only the length of each long-tail
step changes; lengths are rescaled to mean L = ||mu_H - mu_T|| over the moving
items, so the grid keeps its scale.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
    worst_case_lengths,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x062_worst_case_lp_lengths"
FAMILY = "exposure"
DESCRIPTION = "x057 with lengths (1/max_u |p_u^T g_i|/tau_u) ||G_i||^0.1"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0
GAMMA = 0.1


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    unit, norm = scaled_rows(gradient, 1.0), gradient.norm(dim=1)
    lengths = worst_case_lengths(context, unit) * norm.clamp_min(1e-30) ** GAMMA
    moved = norm > 0
    lengths = raw_direction(context).norm() * lengths / lengths[moved].mean()
    step = unit * lengths[:, None]
    return {"scalars": scalars, "step": step, "gate": gate, "cache": None}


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
    return base + strength * cache["tail"]
