"""Gated short-head decorrelation composed with the long-tail audience step.

Mechanisms. Short-head (x017): each short-head item becomes
q_i - lambda (x_i^T w) c/d with its norm restored, which removes the part of its
direction that predicts log popularity. Long-tail (x008): each long-tail item
moves by alpha L G_i/||G_i||, with G_i the derivative of the total log
long-tail share sum_u tau_u log P_u over the train-masked top-200 candidates
and L = ||mu_H - mu_T||. Path: lambda = min(2 alpha, 1).

Gate. The exposure objective is the long-tail share of the recommendation
lists. APLT@10 depends only on the lists and on the partition, so the method
measures it on the model's own train-masked top-10 lists of all users, with no
held-out interaction. The decorrelation enters only if it raises this share at
lambda = 1; otherwise the method is x008. On Amazon LightGCN the decorrelation
lowers the long-tail share of the lists, so it does not serve the objective
there, while the audience step does.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x024_gated_fast_head_decorrelation_tail_audience"
FAMILY = "exposure"
DESCRIPTION = "x021 with the head decorrelation gated by its train-list APLT"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    gate = train_list_tail_share(context, scalars, 1.0) > train_list_tail_share(
        context, scalars, 0.0
    )
    step = scaled_rows(
        audience_gradient(context, candidates=200, objective="log_share"),
        raw_direction(context).norm(),
    )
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
