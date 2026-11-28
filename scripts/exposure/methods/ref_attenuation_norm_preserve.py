"""Attenuation of the popularity axis with item norms preserved (Section 3.2.3).

The centered coordinate of each item on the unit popularity axis b is
compressed, q~_i = q_i - lambda ((q_i - mean q)^T b) b, and the original norm is
restored, q'_i = ||q_i|| q~_i / ||q~_i||. Restoring the norm rescales each item
by its own factor, so the change of score is no longer rank one and the curve
is computed with explicit item transforms at every strength.
"""

from scripts.exposure.methods._shared import LAMBDAS, axis_geometry
from scripts.steering.run_popularity_axis_attenuation import attenuate_axis

NAME = "ref_attenuation_norm_preserve"
FAMILY = "exposure"
DESCRIPTION = "reference: popularity-axis attenuation with item norm preserved"
GRID = LAMBDAS
LINEAR = False


def prepare(context):
    axis, _ = axis_geometry(context)
    return {
        strength: attenuate_axis(context.items, axis, strength, True)
        for strength in GRID[1:]
    }


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return context.users[rows] @ state[strength].T
