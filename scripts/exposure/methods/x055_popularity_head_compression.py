"""Short-head norm compression in proportion to train popularity.

Objective. Psi = sum_u tau_u log P_u, with P_u the softmax share of the
long-tail among the train-masked top-200 candidates, as in x008 and x032.

Direction. x032 scales every short-head norm by the same factor 1 - lambda.
Here the rate of item j is z_j = (y_j - y_bar)^+ / max_k (y_k - y_bar)^+,
with y the train log popularity and y_bar its mean over all items, so the
short-head item j becomes (1 - lambda z_j) q_j, keeping its direction. The
derivative of Psi with respect to the compression of item j is
sum_u pi_uj s_uj, positive where its candidate scores are positive, so every
short-head norm should shrink; the rates follow popularity, as the oracle
decorrelation of x048 does. Unlike an edit along a direction, a norm
compression lowers the positive scores of every user, whatever the sign of
p_u^T c: on Amazon 16-25% of the users are anti-aligned with the popularity
direction, and there x048 and x017 fail. The score change is linear in
lambda, -lambda z_j s_uj; at lambda = 1 the most popular item scores zero.
"""

NAME = "x055_popularity_head_compression"
FAMILY = "exposure"
DESCRIPTION = (
    "short-head norms scaled by 1 - lambda z_j, z_j the rescaled excess log popularity"
)
GRID = tuple(round(i * 0.0125, 4) for i in range(81))
LINEAR = True


def prepare(context):
    y = context.counts.double().log()
    excess = (y - y.mean()).clamp_min(0) * (~context.tail_mask)
    return {"rate": (excess / excess.max()).to(context.items.dtype)}


def block_delta(context, state, rows, scores):
    return -(context.users[rows] @ context.items.T) * state["rate"][None, :]
