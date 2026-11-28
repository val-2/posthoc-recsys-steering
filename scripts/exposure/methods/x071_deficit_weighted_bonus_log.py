"""Control: long-tail bonus weighted by the user deficit of the log share.

Transformation. C_u are the 200 items outside the train history with the
highest baseline score, tau_u = max(SD of their scores, 0.05) the personal
temperature of the residual and P_u the softmax share of the long-tail among
C_u at that temperature. With the user weight of the log-share audience step
(x068), w_u = (1 - P_u)/P_u, and w_u = 0 where P_u = 0, every long-tail item
gets

    s_ui(beta) = p_u^T q_i + beta tau_u (w_u / mean_v w_v) 1[i in I_T] ,

with the mean over all the users of the checkpoint, so that the average
multiplier of the bonus of x063 is one. In terms of vectors it appends one
coordinate, tau_u w_u / mean_v w_v to the user and 1[i in I_T] to the item, so
the score stays a dot product.

Derivation. The bonus is the gradient, with respect to the appended item
coordinate, of sum_u w_u tau_u sum_{i in I_T} s_ui / mean_v w_v, the sum of the
long-tail scores with each user weighted by its long-tail deficit: it grows
with every long-tail score and it gives more to the users whose candidates
hold less long-tail. For a given user all the long-tail items receive the same
bonus, so the order inside the short-head and inside the long-tail does not
change.

Role. The method is a control between the uniform bonus (x063) and the
audience step of the log share (x068). The audience step moves each long-tail
item along G_i = sum_u w_u pi_ui p_u, so it combines the user weight w_u with a
direction per item; this control keeps the user weight and drops the direction
per item. If it matches x068, the gain over the uniform bonus comes from giving
more bonus to the users with a small long-tail share; if it does not, the gain
needs the choice of which long-tail items enter the lists.

Grid. The grid of x063, from 0 to 8 in steps of 0.05 up to 2 and of 0.2
after, so that the two bonuses are compared at the same strengths.
"""

import torch

from scripts.steering import residual_stationarity as geometry

NAME = "x071_deficit_weighted_bonus_log"
FAMILY = "exposure"
DESCRIPTION = (
    "control: bonus beta tau_u w_u/mean(w) on every long-tail item, "
    "w_u = (1-P_u)/P_u (extra coordinate)"
)
GRID = (
    0.0,
    *(round(i * 0.05, 2) for i in range(1, 41)),
    *(round(2 + i * 0.2, 1) for i in range(1, 31)),
)
LINEAR = True
CANDIDATES = 200
EXPONENT = 1.0


def deficit_weights(context, exponent, candidates=CANDIDATES, block_size=256):
    """tau_u and w_u = (1 - P_u) P_u^(-exponent) on the train-masked candidates.

    Candidates, temperature and softmax share are those of
    ``_exposure.audience_gradient_fair``; the share is accumulated in FP64 so
    that a very small P_u does not overflow the weight. w_u = 0 where P_u = 0.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    taus, weights = [], []
    for start in range(0, len(users), block_size):
        scores = users[start : start + block_size] @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = top.values.std(1, unbiased=False).clamp_min(0.05)
        softmax = (top.values / tau[:, None]).softmax(1).double()
        share = (softmax * tail[top.indices]).sum(1)
        weight = torch.where(
            share > 0, (1 - share) / share.clamp_min(1e-300).pow(exponent), 0.0
        )
        taus.append(tau)
        weights.append(weight)
    return torch.cat(taus), torch.cat(weights)


def user_bonus(context, exponent):
    tau, weight = deficit_weights(context, exponent)
    return (tau.double() * weight / weight.mean()).to(context.items.dtype)


def prepare(context):
    return {
        "bonus": user_bonus(context, EXPONENT),
        "tail": context.tail_mask.to(context.items.dtype),
    }


def block_delta(context, state, rows, scores):
    return state["bonus"][rows][:, None] * state["tail"][None, :]
