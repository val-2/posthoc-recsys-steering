"""Comparison: score bonus graded on the train popularity, one scale for all users.

Transformation. With g_i of x093,

    g_i = (log(1 + pop_max) - log(1 + pop_i)) / (log(1 + pop_max) - log(1 + pop_min)),

and tau_bar the mean over all users of the checkpoint of tau_u = max(SD of
the 200 highest scores of the items outside the train history, 0.05), every
item gets

    s_ui(beta) = p_u^T q_i + beta tau_bar g_i.

Up to a constant per user this is the classic penalty
s_ui - (beta tau_bar / D) log(1 + pop_i), with D = log(1 + pop_max) -
log(1 + pop_min), so the ranking of each user is that of the logarithmic
popularity penalty. tau_bar only puts beta on the scale of x093 and of A0; in
validation every tau_u equals the one of x063. The score change is linear in
beta.

Role. The method is a comparison fixed in ``popularity_bonus_plan.md``. The
grid is geometric, 80 points from 0.0424 to 12 after 0, chosen from the share
of replaced top-10 items on train-only rankings (``popularity_bonus.py
probe``) before any validation number.
"""

import numpy as np

from scripts.exposure.methods._popularity import graded_popularity, mean_temperature

NAME = "x094_graded_bonus_global_scale"
FAMILY = "exposure"
DESCRIPTION = "comparison: score bonus beta tau_bar g_i, one scale for all users (log popularity penalty)"
LOW, HIGH = 0.0424, 12.0
GRID = (0.0, *(float(f"{v:.4g}") for v in np.geomspace(LOW, HIGH, 80)))
LINEAR = True


def prepare(context):
    return {"bonus": mean_temperature(context) * graded_popularity(context)}


def block_delta(context, state, rows, scores):
    return state["bonus"][None, :].expand(len(rows), -1).clone()
