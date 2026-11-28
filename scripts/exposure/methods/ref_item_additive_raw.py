"""Raw additive steering on the long-tail items (thesis, Section 3.2.1).

With the raw centroids mu_H and mu_T of the short-head and long-tail item
embeddings, v = mu_H - mu_T. Every long-tail item becomes q_i + alpha v, so its
score for user u grows by alpha p_u^T v. The change is the same for all
long-tail items of a user and it is negative when p_u^T v < 0. The score
increment per unit strength is therefore (p_u^T v) 1[i in I_T].
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._shared import raw_direction

NAME = "ref_item_additive_raw"
FAMILY = "exposure"
DESCRIPTION = "reference: raw additive v=mu_H-mu_T added to long-tail items"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {"v": raw_direction(context)}


def block_delta(context, state, rows, scores):
    users = context.users[rows]
    return (users @ state["v"])[:, None] * context.tail_mask
