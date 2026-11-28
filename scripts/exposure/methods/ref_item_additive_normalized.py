"""Normalized additive steering on the long-tail items (Section 3.2.1).

The direction v^ is the unit difference between the centroids of the
normalized short-head and long-tail embeddings, which is the popularity axis b.
Each long-tail item becomes q'_i = ||q_i|| (q_i + alpha v^) / ||q_i + alpha v^||,
so the norm is preserved and the order inside the long-tail can change. The
curve uses explicit item transforms at every strength of the historical grid.
"""

from scripts.exposure.methods._shared import (
    ADDITIVE,
    additive_normalized_items,
    axis_geometry,
)

NAME = "ref_item_additive_normalized"
FAMILY = "exposure"
DESCRIPTION = "reference: normalized additive on long-tail items, norm preserved"
GRID = ADDITIVE
LINEAR = False


def prepare(context):
    axis, _ = axis_geometry(context)
    return {
        strength: additive_normalized_items(context.items, context.tail, axis, strength)
        for strength in GRID[1:]
    }


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
