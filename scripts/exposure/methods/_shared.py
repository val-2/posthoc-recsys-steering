"""Helpers shared by the reference methods of the exposure search.

They wrap the thesis implementations of the popularity directions, so that the
references recompute the curves of the six-method comparison, of the global
user additive study and of the item-to-user conversion with the same code.
"""

import torch

from scripts.steering import run_covariance_aware_attenuation as covariance
from scripts.steering.item_steering_mvp import compute_additive_steering_vector
from scripts.steering.run_popularity_axis_attenuation import popularity_axis

# Historical grids of the six-method comparison.
LAMBDAS = tuple(round(i * 0.05, 2) for i in range(21))
ADDITIVE = tuple(
    sorted(
        {0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, *[i * 0.25 for i in range(1, 13)]}
    )
)
DEGREES = (
    0.0,
    -45.0,
    -30.0,
    -20.0,
    -15.0,
    -10.0,
    -5.0,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    45.0,
)


def raw_direction(context):
    """v = mu_H - mu_T on the raw item embeddings."""
    return compute_additive_steering_vector(
        context.items, context.head, context.tail, normalize_items=False
    )


def axis_geometry(context):
    """Unit popularity axis b on normalized items and the covariance quantities."""
    axis = popularity_axis(context.items, context.head, context.tail)
    geom = covariance.geometry(context.items, context.counts, axis.double())
    return axis, geom


def fit_user_map(centered, pseudoinverse, original_items, transformed_items):
    """Project the centered change of scores onto the original item space."""
    change = transformed_items.double() - original_items.double()
    change -= change.mean(0)
    delta = pseudoinverse @ change
    error = torch.linalg.vector_norm(centered @ delta - change)
    scale = torch.linalg.vector_norm(change)
    relative_error = float(error / scale) if scale > 0 else 0.0
    if relative_error > 1 + 1e-10:
        raise ValueError("The least-squares map must match or improve the identity")
    delta.diagonal().add_(1)
    return delta.float()


def additive_normalized_items(items, tail, axis, strength):
    modified = items.clone()
    modified[tail] = torch.nn.functional.normalize(
        items[tail] + strength * axis, dim=1
    ) * items[tail].norm(dim=1, keepdim=True)
    return modified
