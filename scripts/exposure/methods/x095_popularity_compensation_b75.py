"""Comparison: Popularity Compensation of Zhu et al. (WSDM 2021) with beta = 0.75.

Transformation. Section 6.1 of "Popularity-Opportunity Bias in Collaborative
Filtering" (Zhu, He, Zhao, Zhang, Wang, Caverlee, WSDM 2021). With the model
scores R_ui = p_u^T q_i on the whole catalog, the train interactions O_u of
the user, M items and pop(i) the train interactions of the item,

    n_u = || R_u * (1 - 1[O_u]) / (M - |O_u|) ||,
    C_ui = (R_ui beta + 1 - beta) / pop(i),
    m_u = || C_u * (1 - 1[O_u]) / (M - |O_u|) ||,
    s_ui(alpha) = R_ui + alpha C_ui n_u / m_u.

1/pop(i) follows the popularity of the item (Guideline 1 of the paper), the
factor R_ui beta + 1 - beta the preference of the user (Guideline 2) and
n_u / m_u the scale of the user's scores (Guideline 3). The scores are the raw
dot products of the checkpoint, as the paper applies the compensation
directly to the outputs of MF and BPR. Every item has at least one train
interaction, so 1/pop(i) is defined. The score change is linear in alpha.

Role. One of the five variants of x095 fixed in ``popularity_bonus_plan.md``,
beta in 0, 0.25, 0.5, 0.75 and 1. The variant with the highest S5 in
validation is the one compared with the audience step. The alpha grid is
geometric, 80 points from 0.00568 to 19.3 after 0, chosen for this
variant from the share of replaced top-10 items on train-only rankings
(``popularity_bonus.py probe``) before any validation number.
"""

import numpy as np

from scripts.exposure.methods._popularity import popularity_compensation

NAME = "x095_popularity_compensation_b75"
FAMILY = "exposure"
DESCRIPTION = "comparison: Popularity Compensation of Zhu et al. (WSDM 2021), beta = 0.75"
BETA = 0.75
LOW, HIGH = 0.00568, 19.3
GRID = (0.0, *(float(f"{v:.4g}") for v in np.geomspace(LOW, HIGH, 80)))
LINEAR = True


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    return popularity_compensation(context, rows, BETA)
