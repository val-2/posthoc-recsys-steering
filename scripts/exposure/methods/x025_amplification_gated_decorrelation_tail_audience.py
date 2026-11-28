"""Short-head decorrelation where it removes popularity bias amplification.

Mechanisms. Short-head (x017): each short-head item becomes
q_i - lambda (x_i^T w) c/d with its norm restored, which removes the part of its
direction that predicts log popularity. Long-tail (x008): each long-tail item
moves by alpha L G_i/||G_i||, with G_i the derivative of the total log
long-tail share sum_u tau_u log P_u over the train-masked top-200 candidates
and L = ||mu_H - mu_T||. Path: lambda = min(2 alpha, 1), as in x021.

Gate. The long-tail receives about 20% of the training interactions by
construction of the partition, while the baseline top-10 lists give it 2-7%.
This gap is the popularity bias amplification of the model. Measured on the
model's own train-masked top-10 lists of all users, with no held-out
interaction, the decorrelation enters only if at lambda = 1 it raises the
long-tail share of the lists to at least the long-tail share of the training
interactions. Then the under-exposure is explained by the popularity
component of the short-head and the decorrelation removes it. Otherwise the
long-tail items stay under-exposed for another reason, their distance from the
users in the embedding space, and only the audience step addresses it: the
method is x008.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x025_amplification_gated_decorrelation_tail_audience"
FAMILY = "exposure"
DESCRIPTION = (
    "x021 with the head decorrelation only if it brings the train-list APLT "
    "to the long-tail share of train interactions"
)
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
