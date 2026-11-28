"""Joint ascent of the long-tail share and of the history likelihood.

Objective. With the candidates C_u, the personal temperature tau_u and the
softmax pi_u of the residual R3, let Psi_u = tau_u log P_u(long-tail) be the
long-tail share of x001 and Phi_u the potential of the residual,
Phi_u = tau_u log sum_{C_u} exp(s/tau_u) - (p_u + delta)^T h_u. The method
maximizes J_u = Psi_u - lambda Phi_u with lambda = 1: the probability that the
candidate softmax assigns to the long-tail, regularized by the softmax
likelihood of the history centroid, which acts as the accuracy term. Both
terms are tau-scaled log-probabilities, so lambda = 1 weighs them equally.

Direction. grad Psi_u(0) = m_u^T - m_u and grad(-Phi_u)(0) = h_u - m_u, so

    grad J_u(0) = (m_u^T - m_u) + (h_u - m_u).

With lambda = 0 the direction is the long-tail share gradient of x001, which
increases exposure on its own; the history term only keeps the step close to
what the user already consumed.

Step. delta_u = alpha ||p_u|| grad J_u / ||grad J_u||, the steepest ascent
step of length alpha ||p_u|| as in the residual. Users without long-tail
candidates follow the history term only.
"""

from scripts.exposure.harness import DENSE_GRID
from scripts.exposure.methods._exposure import (
    candidate_softmax,
    tail_share_gradient,
)
from scripts.steering import residual_stationarity as geometry

NAME = "x002_tail_plus_history"
FAMILY = "exposure"
DESCRIPTION = "grad of Psi - Phi: (m_T - m) + (h - m), lambda=1, R3 step"
GRID = DENSE_GRID
LINEAR = True
LAMBDA = 1.0


def prepare(context):
    return {}


def block_delta(context, state, rows, scores):
    indices, weights, embeddings, _ = candidate_softmax(context, scores)
    gradient, mean, _ = tail_share_gradient(context, indices, weights, embeddings)
    direction = gradient + LAMBDA * (context.profile[rows] - mean)
    return geometry.unit_step(direction, context.users[rows]) @ context.items.T
