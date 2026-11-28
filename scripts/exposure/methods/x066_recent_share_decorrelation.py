"""x057 with the decorrelation capped where the train lists reach recent tastes.

Target. Sort each user's train interactions by time and keep the last 10% of
the positions of each history. The long-tail share of these recent
interactions, t_R, is the share the users reached at the end of the train
period. On MovieLens100K it is about 0.31 against 0.20 over the whole train,
on Amazon Video Games about 0.20. LastFM has no timestamps, so there t_R is
the long-tail share of all train interactions.

Decorrelation. As in x057 the short-head is decorrelated from the train log
popularity with the norms restored. The train-masked top-10 lists of all users
(APLT of the model's own recommendations, train only) grow towards the
long-tail with lambda. Let lambda* be the smallest lambda in [0, 1] where this
share reaches t_R. The decorrelation stops there:

    lambda(alpha) = min(2 alpha, lambda*).

If the share stays below t_R up to lambda = 1 the decorrelation is off, which
is the gate of x057 with the train share replaced by the recent share. The
cap is an exposure target: the lists are pushed towards the long-tail until
they carry the long-tail share of recent consumption, and the alpha-fair
long-tail step of x057 continues beyond it.

Question. On MovieLens100K the decorrelation of x057 reaches lambda = 1 and
the train lists become almost entirely long-tail. The cap tells whether the
full decorrelation is needed or whether the gain comes from the first part of
the path, which brings the lists to the share of recent tastes. Only train
interactions and their timestamps are used.
"""

import numpy as np

from scripts.exposure import harness
from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_decorrelated_scores,
    oracle_head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction
from scripts.common.softmax_gpu_common import source_data

NAME = "x066_recent_share_decorrelation"
FAMILY = "exposure"
DESCRIPTION = "x057 with lambda <= lambda*, where the train lists reach the tail share of the last 10% of histories"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
DENSITY = 4.0
RATE = 2.0
RECENT = 0.9
STEPS = 14


def recent_tail_share(context):
    frames, _ = source_data(harness.recipe(context.group), test=False)
    train = frames["train"]
    tail = context.tail_mask.numpy()
    if "timestamp" not in train.columns:
        counts = context.counts
        return float(counts[context.tail_mask].sum() / counts.sum())
    train = train.sort_values(["uidx", "timestamp", "iidx"])
    position = train.groupby("uidx").cumcount().to_numpy()
    size = train.groupby("uidx")["uidx"].transform("size").to_numpy()
    recent = (position + 0.5) / size > RECENT
    return float(tail[train["iidx"].to_numpy()[recent]].mean())


def cap(context, scalars, target):
    if train_list_tail_share(context, scalars, 1.0) < target:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(STEPS):
        middle = (low + high) / 2
        if train_list_tail_share(context, scalars, middle) >= target:
            high = middle
        else:
            low = middle
    return high


def prepare(context):
    scalars = oracle_head_decorrelation_scalars(context)
    target = recent_tail_share(context)
    limit = cap(context, scalars, target)
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    step = scaled_rows(gradient, raw_direction(context).norm())
    return {
        "scalars": scalars,
        "step": step,
        "gate": limit > 0,
        "limit": limit,
        "target": target,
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
        or not (cache["rows"] == np.asarray(rows)).all()
    ):
        users = context.users[rows]
        cache = {
            "rows": np.array(rows, copy=True),
            "base": users @ context.items.T,
            "tail": users @ state["step"].T,
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    base = cache["base"]
    if state["gate"]:
        attenuation = min(RATE * strength, state["limit"])
        base = head_decorrelated_scores(
            state["scalars"], base, cache["user_c"], attenuation
        )
    return base + strength * cache["tail"]
