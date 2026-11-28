"""Control: item norms divided out at inference, with exponent gamma.

Transformation. Every item vector becomes q_i / ||q_i||^gamma, so

    s_ui(gamma) = p_u^T q_i / ||q_i||^gamma.

At gamma = 1 the score is the projection of p_u on the direction of q_i and the
item norm no longer enters the ranking. This is the test-time embedding
normalization of Kim et al. (CIKM 2023), applied post hoc to the trained
vectors. The grid goes from 0 to 2 in steps of 0.025, so beyond gamma = 1 the
method also penalizes items in proportion to their norm.

Role. The method is a control from the literature on popularity bias. Its
objective does not contain the long-tail: it removes the item norm, which in
the trained models grows with train popularity, so it raises the long-tail
only through that correlation. It measures how far the norm alone explains
the gains of the item steps and of the norm-preserving decorrelation.
"""

NAME = "x064_item_norm_normalization_control"
FAMILY = "exposure"
DESCRIPTION = "control: q_i / ||q_i||^gamma (test-time embedding normalization), gamma 0..2"
GRID = tuple(round(i * 0.025, 3) for i in range(81))
LINEAR = False


def prepare(context):
    return {"log_norm": context.items.norm(dim=1).clamp_min(1e-12).log(), "cache": None}


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    cache = state["cache"]
    if (
        cache is None
        or len(cache["rows"]) != len(rows)
        or not (cache["rows"] == rows).all()
    ):
        cache = {"rows": rows.copy(), "base": context.users[rows] @ context.items.T}
        state["cache"] = cache
    return cache["base"] * (-strength * state["log_norm"]).exp()[None, :]
