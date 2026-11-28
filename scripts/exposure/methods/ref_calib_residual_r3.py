"""Personal residual between history and candidates, R3 with t = 1 (Section 3.3).

h_u is the centroid of the user's train items and m_u the centroid of the 200
eligible items with the highest score, weighted by a softmax with personal
temperature tau_u = max(SD of the candidate scores, 0.05). The direction
r_u = h_u - m_u is the steepest descent direction of Phi_u, the softmax loss of
the history against the candidates, and the step is alpha ||p_u|| r_u/||r_u||.
It never uses the popularity partition: it is a calibration toward the history
and appears only as a reference, outside the exposure bar.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering import residual_stationarity as geometry

NAME = "ref_calib_residual_r3"
FAMILY = "calibration"
DESCRIPTION = "calibration reference: residual R3, top-200 candidates, t=1"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    top = scores.topk(200)
    if not top.values.isfinite().all():
        raise ValueError("Fewer than 200 admissible candidates")
    residual = context.profile[rows] - candidate_mean(
        top.values, context.items[top.indices], 1.0
    )
    return geometry.unit_step(residual, context.users[rows]) @ context.items.T
