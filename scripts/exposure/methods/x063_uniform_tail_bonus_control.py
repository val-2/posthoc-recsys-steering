"""Control: the same bonus to every long-tail item, scaled by the user temperature.

Transformation. With tau_u = max(SD of the 200 highest eligible baseline
scores, 0.05), the temperature of the residual, every long-tail item gets

    s_ui(beta) = p_u^T q_i + beta tau_u 1[i in I_T].

In terms of vectors it appends one coordinate, tau_u to the user and
1[i in I_T] to the item, so the score stays a dot product. The bonus is the
gradient of the sum of the long-tail scores with respect to that coordinate,
so it raises every long-tail score by the same amount in units of the user's
score spread and keeps the order inside the short-head and inside the
long-tail.

Role. The method is a control: it measures how much of the gain of the item
steps comes from moving long-tail items as a block. Additive raw and the
short-head compression also keep the order inside the two groups, so they
differ from this bonus only in how much each user receives. A step that
beats this bonus does it by changing which long-tail items enter the list.
The grid goes from 0 to 8, in steps of 0.05 up to 2 and of 0.2 after.
"""

NAME = "x063_uniform_tail_bonus_control"
FAMILY = "exposure"
DESCRIPTION = "control: score bonus beta tau_u on every long-tail item (extra coordinate)"
GRID = (
    0.0,
    *(round(i * 0.05, 2) for i in range(1, 41)),
    *(round(2 + i * 0.2, 1) for i in range(1, 31)),
)
LINEAR = True
CANDIDATES = 200


def prepare(context):
    return {"tail": context.tail_mask.to(context.items.dtype)}


def block_delta(context, state, rows, scores):
    tau = scores.topk(CANDIDATES).values.std(1, unbiased=False).clamp_min(0.05)
    return tau[:, None] * state["tail"][None, :]
