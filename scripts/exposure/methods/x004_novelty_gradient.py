"""Steepest ascent of the softmax-expected novelty of the candidates.

Objective. Let l_i = -log(n_i) be the novelty of item i, with n_i its train
interactions, so l_i grows as popularity falls and is largest on the
long-tail. With the candidates C_u, the personal temperature tau_u and the
softmax pi_u of the residual R3, the objective is the expected novelty of an
item drawn from the candidate softmax,

    N_u(delta) = sum_{i in C_u} pi_ui(delta) l_i .

It uses the item popularity directly instead of the binary partition, so it
also rewards moving from very popular to moderately popular items.

Direction. d pi_ui / d delta = pi_ui (q_i - m_u) / tau_u, hence

    grad N_u(0) = (1/tau_u) sum_i pi_ui (l_i - lbar_u) q_i ,

with lbar_u the expected novelty: the softmax covariance between the item
embedding and its novelty. The factor 1/tau_u does not change the direction.

Step. delta_u = alpha ||p_u|| d_u/||d_u||, the steepest ascent step of length
alpha ||p_u||, as in the residual.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import candidate_softmax
from scripts.steering import residual_stationarity as geometry

NAME = "x004_novelty_gradient"
FAMILY = "exposure"
DESCRIPTION = "grad of softmax-expected -log(pop) over top-200: cov_pi(q, novelty)"
GRID = DENSE_GRID
LINEAR = True


def prepare(context):
    return {"novelty": -context.counts.clamp_min(1).log().float()}


def block_delta(context, state, rows, scores):
    indices, weights, embeddings, _ = candidate_softmax(context, scores)
    novelty = state["novelty"][indices]
    centered = novelty - (weights * novelty).sum(1, keepdim=True)
    direction = ((weights * centered)[:, :, None] * embeddings).sum(1)
    return geometry.unit_step(direction, context.users[rows]) @ context.items.T
