"""Compression of the short-head norms along the long-tail share objective.

Objective. Psi = sum_u tau_u log P_u, with P_u the softmax share of the
long-tail among the train-masked top-200 candidates of user u and tau_u the
temperature of the residual, as in x008.

Direction. Every short-head item keeps its direction and its norm is scaled
by 1 - lambda, so s_uj(lambda) = (1 - lambda) s_uj for a short-head item and
the long-tail scores do not change. Since d(tau_u log P_u)/ds_uj = -pi_uj for
a short-head candidate,

    dPsi/dlambda = sum_u sum_{j in C_u cap I_H} pi_uj s_uj,

which is positive whenever the short-head candidates have positive scores, as
at the top of the lists. The derivative with respect to the log norm of a
single short-head item j is -sum_u pi_uj s_uj, negative for the same reason,
so every short-head norm should shrink; the method uses one common rate.

Effect on the lists. For each user the short-head scores are compressed toward
zero in proportion to their size, so the first long-tail items to enter the
top-10 are those with the highest baseline score, and the order inside the
short-head and inside the long-tail does not change. The score change is
linear in lambda, -lambda s_uj on the short-head.
"""

NAME = "x032_head_norm_compression"
FAMILY = "exposure"
DESCRIPTION = "short-head norms scaled by 1 - lambda, ascent of the log tail share"
GRID = tuple(round(i * 0.0125, 4) for i in range(81))
LINEAR = True


def prepare(context):
    return {"head": (~context.tail_mask).to(context.items.dtype)}


def block_delta(context, state, rows, scores):
    return -(context.users[rows] @ context.items.T) * state["head"][None, :]
