"""x057 with per-item step lengths from a worst-case score bound.

Constraint. x057 maximizes G_i^T delta under ||delta|| <= alpha L for every
long-tail item. Here the bound is on the users instead: no user sees the score
of the item move by more than c tau_u, |p_u^T delta| <= c tau_u for every u,
with tau_u the temperature of the residual. Keeping delta along G_i (a declared
approximation of the linear program), the largest feasible length is
l_i = c / max_u |p_u^T g_i| / tau_u, g_i = G_i/||G_i||. The bound is a score
stability constraint; without it the step still moves the lists toward the
long-tail. On train-masked lists of seed 42, at the long-tail share x057
reaches at its 5% point, these lengths move insertions from the most
rank-sensitive users to the least sensitive ones and lower a softmax-DCG cost
proxy by 3-14% on LastFM and Amazon.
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

NAME = "x060_worst_case_lengths"
FAMILY = "exposure"
DESCRIPTION = "x057 with lengths 1/max_u |p_u^T g_i|/tau_u"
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
    unit, norm = scaled_rows(gradient, 1.0), gradient.norm(dim=1)
    lengths = worst_case_lengths(context, unit)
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
