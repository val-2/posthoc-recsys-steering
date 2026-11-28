"""Literature baseline: smooth xQuAD re-ranking, as in the thesis.

Transformation. For every user the 200 highest eligible baseline scores are
the candidates and their relevance is the min-max normalized score. The
top-10 is built greedily: at every step the candidate with the highest

    (1 - lambda) rel_i + lambda sum_c 1[i in c] P(c | u) cov_c

enters, with c in {long-tail, short-head} (the frozen partition), P(c | u) the
share of the category in the user's train history and cov_c the smooth
coverage factor (1 - share of the category in the list)^(list length). This is
``xquad_select`` of ``scripts/steering/run_xquad_baseline.py`` in batched form
(``_literature.xquad_positions``). The harness ranks the list through finite
scores that put the ten chosen items first, in order.

Role. Baseline of ``literature_baselines/``. The strength is lambda. The grid
has lambda every 0.05 up to 0.8, then 50 values with 1 - lambda geometric
from 0.2 to 1e-4, and 0.9 and 1: the loss of nDCG@10 stays under 5% up to
lambda = 0.9 and grows quickly between 0.9 and 1.
"""

from scripts.exposure.methods._literature import (
    category_membership,
    category_preferences,
    xquad_scores,
)

NAME = "lit_xquad_smooth"
FAMILY = "exposure"
DESCRIPTION = "literature baseline: smooth xQuAD re-ranking of the top-200 (thesis code)"
GRID = tuple(
    sorted(
        {0.0, 0.9, 1.0}
        | {round(0.05 * k, 2) for k in range(1, 17)}
        | {round(1 - 0.2 * (1e-4 / 0.2) ** (j / 49), 6) for j in range(50)}
    )
)
LINEAR = False
CANDIDATES = 200


def prepare(context):
    membership = category_membership(context)
    return {"categories": membership, "preference": category_preferences(context, membership)}


def block_scores(context, state, rows, scores, strength):
    return xquad_scores(context, state, rows, scores, strength, "smooth", CANDIDATES)
