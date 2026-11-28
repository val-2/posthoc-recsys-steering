"""Angular steering of the long-tail items, normalized variant (Section 3.2.2).

The rotation plane is spanned by b1, the long-tail-to-short-head direction, and
b2, the first principal component of the items residualized against b1. The
plane is built on the normalized embeddings, with b1 the normalized additive direction. The coordinates of each long-tail item in the
plane are rotated by the angle theta, which preserves the norm of the item.
Positive and negative angles are both evaluated, so the grid is not monotone
and the curve uses explicit item transforms.
"""

from scripts.exposure.methods._shared import DEGREES
from scripts.steering.item_steering_mvp import (
    apply_angular_transform,
    compute_angular_plane,
)

NAME = "ref_item_angular_normalized"
FAMILY = "exposure"
DESCRIPTION = "reference: angular rotation of long-tail items, normalized plane"
GRID = DEGREES
LINEAR = False


def prepare(context):
    plane = compute_angular_plane(
        context.items, context.head, context.tail, "item_pca_residual", True
    )
    return {
        degree: apply_angular_transform(
            context.items,
            degree,
            plane["b1"],
            plane["b2"],
            "tail_only_angular_relative",
            context.tail,
        )[0]
        for degree in GRID[1:]
    }


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
