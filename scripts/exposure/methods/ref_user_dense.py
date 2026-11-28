"""Dense steering of the user vector toward the long-tail (FairSAE ablation).

The global direction v = mu_H - mu_T goes from the long-tail centroid to the
short-head centroid of the raw item embeddings. Every user moves the other
way, with the step length of the residual: p'_u = p_u - alpha ||p_u|| v/||v||.
On the catalog used for the centroids, the mean score of the long-tail
relative to the short-head grows by alpha ||p_u|| ||v|| for every user. This
is the user-side rule that FairSAE evaluates as Dense Steering, applied to the
popularity groups.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._shared import raw_direction
from scripts.steering import residual_stationarity as geometry

NAME = "ref_user_dense"
FAMILY = "exposure"
DESCRIPTION = "reference: user step -alpha*||p||*v/||v|| (Dense Steering)"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {"v": raw_direction(context)}


def block_delta(context, state, rows, scores):
    users = context.users[rows]
    return geometry.unit_step(-state["v"].expand_as(users), users) @ context.items.T
