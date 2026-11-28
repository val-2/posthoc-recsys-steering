"""x057 with step lengths from an l_p budget over the long-tail items.

Objective and budget. Maximize sum_i G_i^T delta_i subject to
sum_i ||delta_i||^p <= n (alpha L)^p. The Lagrange solution moves each item
along G_i with length proportional to ||G_i||^gamma, gamma = 1/(p - 1). x057 is
the limit p -> infinity (equal lengths, gamma = 0) and x012 is p = 2 (gamma = 1),
which collapsed to S5 = 258. This experiment takes gamma = 0.1 (p = 11), chosen
on a train-only proxy: at the long-tail share x057 reaches at its 5% point, it
lowers a softmax-DCG cost proxy by 7-15% on LastFM and Amazon and raises the
share of users with at least one long-tail item from 0.40-0.70 to
0.53-0.79.
Direction and short-head as in x057: each long-tail item moves along
G_i/||G_i||, G_i the gradient of the alpha-fair long-tail share with exponent
2 over the top-200 candidates, and the short-head is decorrelated with the
train log popularity where the gate is on. Only the length of each long-tail
step changes; lengths are rescaled to mean L = ||mu_H - mu_T|| over the moving
items, so the grid keeps its scale.
"""

import torch

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x061_lp_budget_lengths"
FAMILY = "exposure"
DESCRIPTION = "x057 with lengths proportional to ||G_i||^0.1 (l_p budget, p = 11)"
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
    lengths = torch.where(norm > 0, norm.clamp_min(1e-30) ** GAMMA, 0.0)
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
