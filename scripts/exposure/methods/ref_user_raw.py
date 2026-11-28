"""Raw global user shift toward the long-tail (scale control of Dense Steering).

With v = mu_H - mu_T on the raw item embeddings, every user becomes
p'_u = p_u - alpha v. The score increment per unit strength is -v^T q_i, the
same for every user, so the step does not adapt to the norm of p_u. It is the
control for the scale of the step in the global user additive study.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._shared import raw_direction

NAME = "ref_user_raw"
FAMILY = "exposure"
DESCRIPTION = "reference: user step -alpha*v, raw global direction"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {"v": raw_direction(context)}


def block_delta(context, state, rows, scores):
    return (-state["v"] @ context.items.T).expand(len(rows), -1)
