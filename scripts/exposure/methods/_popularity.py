"""Score bonuses that depend only on the train popularity of the item.

They serve the comparison of the audience step with simpler post-processing
bonuses, which change the scores and leave the embeddings untouched: a bonus
that grows as the train popularity of the item falls, scaled by the user
temperature of A0 (x063) or by one constant, and the Popularity Compensation
of Zhu et al., "Popularity-Opportunity Bias in Collaborative Filtering", WSDM
2021, Section 6.1. Existing functions are never changed after an experiment
uses them; a variant gets a new function.
"""

import torch

from scripts.steering import residual_stationarity as geometry


def graded_popularity(context):
    """g_i in [0, 1], decreasing in the log train popularity, on the whole catalog.

    g_i = (log(1 + pop_max) - log(1 + pop_i)) / (log(1 + pop_max) - log(1 + pop_min)),
    with pop the train interactions of the item, so the most popular item gets
    0 and the least popular gets 1. The long-tail partition is not used.
    """
    logs = torch.log1p(context.counts)
    span = logs.max() - logs.min()
    if span <= 0:
        raise ValueError("Every item has the same train popularity")
    return ((logs.max() - logs) / span).to(context.items.dtype)


def mean_temperature(context, candidates=200, block_size=256):
    """Mean over all users of tau_u = max(SD of the 200 highest eligible scores, 0.05).

    Train items are excluded before the top-200, as in the shared temperature
    of ``audience_gradient_temperature``. In validation the excluded items are
    those the harness masks, so every tau_u equals the one of x063.
    """
    users, items = context.users, context.items
    total = 0.0
    for start in range(0, len(users), block_size):
        scores = users[start : start + block_size] @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates).values
        total += float(top.std(1, unbiased=False).clamp_min(0.05).sum())
    return total / len(users)


def popularity_compensation(context, rows, beta):
    """Popularity Compensation of Zhu et al. (WSDM 2021) per unit alpha.

    With the model scores R_u = p_u^T q_i on the whole catalog, the train
    interactions O_u of the user, M items and pop(i) the train interactions of
    the item, Section 6.1 of the paper defines

        n_u = || R_u * (1 - 1[O_u]) / (M - |O_u|) ||,
        C_ui = (R_ui beta + 1 - beta) / pop(i),
        m_u = || C_u * (1 - 1[O_u]) / (M - |O_u|) ||,
        R*_ui = R_ui + alpha C_ui n_u / m_u.

    The function returns C_ui n_u / m_u for the users ``rows``, so the scores
    of a strength alpha are R_ui + alpha times the returned rows. The scores
    are the raw dot products of the checkpoint, as the paper applies the
    compensation directly to the outputs of MF and BPR.
    """
    scores = (context.users[rows] @ context.items.T).double()
    observed = torch.from_numpy(context.train[rows].toarray() > 0)
    unobserved = (~observed).double()
    eligible = unobserved.sum(1, keepdim=True)
    compensation = (scores * beta + 1 - beta) / context.counts.double()[None, :]
    n = torch.linalg.vector_norm(scores * unobserved / eligible, dim=1, keepdim=True)
    m = torch.linalg.vector_norm(compensation * unobserved / eligible, dim=1, keepdim=True)
    if (m == 0).any():
        raise ValueError("A user has a zero compensation on every unobserved item")
    return (compensation * n / m).float()
