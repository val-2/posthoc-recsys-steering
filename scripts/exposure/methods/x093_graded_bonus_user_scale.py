"""Comparison: score bonus graded on the train popularity, user temperature.

Transformation. With tau_u = max(SD of the 200 highest eligible baseline
scores, 0.05), the temperature of A0 (x063), and

    g_i = (log(1 + pop_max) - log(1 + pop_i)) / (log(1 + pop_max) - log(1 + pop_min)),

with pop the train interactions of the item and the extremes over the whole
catalog, every item gets

    s_ui(beta) = p_u^T q_i + beta tau_u g_i.

The bonus grows as the train popularity falls, from 0 for the most popular
item to 1 for the least popular, and does not use the long-tail partition,
the embeddings or the audience of the item. It differs from A0 only in g_i:
A0 gives 1 to every long-tail item and 0 to the short-head. The score change
is linear in beta.

Role. The method is a comparison fixed in ``popularity_bonus_plan.md``: it
checks whether a bonus on the score that only follows popularity matches the
audience step. The grid is geometric, 80 points from 0.0433 to 12 after 0,
chosen from the share of replaced top-10 items on train-only rankings
(``popularity_bonus.py probe``) before any validation number.
"""

import numpy as np

from scripts.exposure.methods._popularity import graded_popularity

NAME = "x093_graded_bonus_user_scale"
FAMILY = "exposure"
DESCRIPTION = "comparison: score bonus beta tau_u g_i, g_i graded on log train popularity"
LOW, HIGH = 0.0433, 12.0
GRID = (0.0, *(float(f"{v:.4g}") for v in np.geomspace(LOW, HIGH, 80)))
LINEAR = True
CANDIDATES = 200


def prepare(context):
    return {"graded": graded_popularity(context)}


def block_delta(context, state, rows, scores):
    tau = scores.topk(CANDIDATES).values.std(1, unbiased=False).clamp_min(0.05)
    return tau[:, None] * state["graded"][None, :]
