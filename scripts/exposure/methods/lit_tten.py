"""Literature baseline: TTEN, test-time embedding normalization (Kim, Park and Kim, CIKM 2023).

Transformation. The score of item i for user u becomes

    u^T q_i / ||q_i||^p,

with q_i the item vector that scores the checkpoint and p in [0, 1] the
normalization strength of the paper. At p = 1 the ranking is the cosine
ranking of the paper, because the user norm does not change the order of a
user's items. The expression is the ``pred_ratio`` branch of the authors'
``model.py`` (github.com/ml-postech/TTEN), where p is ``--pred_ratio``;
``literature_baselines.py check-tten`` compares the two on the same tensors.

Role. Baseline of ``literature_baselines/``. The strength is p, on 81
equally spaced values from 0 to 1, the range of the paper. The authors train
with their own loss; here the transformation is applied to the existing
checkpoints, with no other parameter.
"""

from scripts.exposure.methods._literature import item_norms, tten_scores

NAME = "lit_tten"
FAMILY = "exposure"
DESCRIPTION = "literature baseline: TTEN, scores u.q / ||q||^p with p in [0, 1]"
GRID = tuple(round(k / 80, 4) for k in range(81))
LINEAR = False


def prepare(context):
    return {"norms": item_norms(context)}


def block_scores(context, state, rows, scores, strength):
    return tten_scores(context, state, rows, scores, strength)
