"""Control of the residual R3: the step away from the candidates alone, -m_u.

Section 3.4.3 of the thesis replaces the residual r_u = h_u - m_u with simpler
directions and keeps the step of R3. This control drops the history centroid
and keeps only the move away from the candidate centroid,

    p'_u = p_u + alpha ||p_u|| d_u / ||d_u||,   d_u = -m_u,

with m_u the softmax centroid of the top-200 eligible items at temperature
max(SD of their scores, 0.05), as in R3 with t = 1. Candidates, temperature,
step and grid are those of ``ref_calib_residual_r3``; only the direction
changes. The direction is the ``negative_candidates`` control of
``direction_checks/direction_controls.py``, whose validation curves this method
must reproduce. It is a control of the residual, not a candidate of the
search: it does not use the long-tail and is recorded with status ``control``.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering import residual_stationarity as geometry

NAME = "x082_negative_candidates_control"
FAMILY = "calibration"
DESCRIPTION = "control of R3: step along -m_u (candidate centroid only), R3 step and grid"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    top = scores.topk(200)
    if not top.values.isfinite().all():
        raise ValueError("Fewer than 200 admissible candidates")
    direction = -candidate_mean(top.values, context.items[top.indices], 1.0)
    return geometry.unit_step(direction, context.users[rows]) @ context.items.T
