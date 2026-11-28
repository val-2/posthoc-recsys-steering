"""User-side projection of the attenuation with item norm preserved (item-to-user conversion).

The item transform rescales each item by its own factor, so no exact user-side
form exists. With X and Y the centered item matrices before and after the
transform, A = argmin ||X A - Y||_F^2 is the least-squares linear map and each
user becomes p'_u = A p_u, with the items left unchanged. The map minimizes the
squared error of the centered scores of every user over the catalog; a constant
per user does not affect the ranking.
"""

import torch

from scripts.exposure.methods._shared import (
    LAMBDAS,
    axis_geometry,
    fit_user_map,
)
from scripts.steering.run_popularity_axis_attenuation import attenuate_axis

NAME = "ref_user_map_norm_preserve"
FAMILY = "exposure"
DESCRIPTION = (
    "reference: least-squares user map of the attenuation with item norm preserved"
)
GRID = LAMBDAS
LINEAR = False


def prepare(context):
    axis, geom = axis_geometry(context)
    centered = geom["x"]
    pseudoinverse = torch.linalg.pinv(centered)
    maps = {}
    for strength in GRID[1:]:
        modified = attenuate_axis(context.items, axis, strength, True)
        maps[strength] = fit_user_map(centered, pseudoinverse, context.items, modified)
    return maps


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    return (context.users[rows] @ state[strength].T) @ context.items.T
