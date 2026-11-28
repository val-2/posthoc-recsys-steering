"""Attenuation of the popularity axis with item norms preserved, fine grid.

Same transform as ref_attenuation_norm_preserve (Section 3.2.3): the centered
coordinate of each item on the unit popularity axis b is compressed,
q~_i = q_i - lambda ((q_i - mean q)^T b) b, and the original norm is restored.
The grid has 41 values with step 0.025 in [0, 1] instead of 21, so that the
reference is measured with the same resolution as the attenuation experiments
of the research and the bar does not depend on the grid.
"""

from scripts.exposure.methods._shared import axis_geometry
from scripts.steering.run_popularity_axis_attenuation import attenuate_axis

NAME = "ref_attenuation_norm_preserve_fine"
FAMILY = "exposure"
DESCRIPTION = "reference: popularity-axis attenuation, norm preserved, 41-point grid"
GRID = tuple(round(i * 0.025, 3) for i in range(41))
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
