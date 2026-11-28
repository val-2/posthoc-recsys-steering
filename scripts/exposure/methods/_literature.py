"""Baselines from the literature, in the form of methods of the exposure-search harness.

- xQuAD (binary and smooth) as in the thesis (``scripts/steering/run_xquad_baseline.py``):
  greedy re-ranking of the 200 highest eligible scores into a top-10, with the
  two categories short-head and long-tail and the category preferences of the
  user's train history. ``xquad_positions`` is a batched copy of
  ``xquad_select``; ``literature_baselines.py check`` compares the two list by
  list.
- TTEN (Kim, Park and Kim, CIKM 2023, github.com/ml-postech/TTEN): scores
  u^T q_i / ||q_i||^p, the ``pred_ratio`` branch of the authors' ``model.py``.

Existing functions are never changed after an experiment uses them; a variant
gets a new function.
"""

import torch

from scripts.steering.item_steering_mvp import EPS


def category_membership(context):
    """Item indicators ordered as [long_tail, short_head], as build_category_membership."""
    membership = torch.zeros((len(context.items), 2), dtype=torch.float32)
    membership[context.tail, 0] = 1.0
    membership[context.head, 1] = 1.0
    return membership


def category_preferences(context, membership):
    """P(category | user) from the train history, as build_user_category_preferences.

    ``context.train`` has one entry per train interaction, summed over
    duplicates, so its product with the membership adds the same rows as the
    ``index_add_`` of the thesis function.
    """
    counts = torch.from_numpy(context.train @ membership.numpy()).float()
    totals = counts.sum(dim=1, keepdim=True)
    fallback = torch.full_like(counts, 0.5)
    return torch.where(totals > 0, counts / totals.clamp(min=EPS), fallback)


def xquad_positions(values, categories, preference, lam, method, k=10):
    """Batched copy of ``xquad_select``: positions among the candidates, best first.

    ``values`` are the candidate scores of each user in decreasing order,
    ``categories`` their [long_tail, short_head] indicators (users x candidates
    x 2) and ``preference`` the users' category preferences. ``method`` is
    ``"binary"`` or ``"smooth"``.
    """
    rows = torch.arange(len(values))
    if lam <= EPS:
        return torch.arange(k).expand(len(values), k)
    low = values.min(1, keepdim=True).values
    high = values.max(1, keepdim=True).values
    relevance = (values - low) / (high - low).clamp(min=EPS)
    counts = torch.zeros(len(values), 2)
    available = torch.ones_like(values, dtype=torch.bool)
    selected = []
    for step in range(k):
        if step == 0:
            coverage = torch.ones(len(values), 2)
        elif method == "binary":
            coverage = (counts <= 0).float()
        elif method == "smooth":
            coverage = torch.pow(1.0 - counts / float(step), step)
        else:
            raise ValueError(f"Unknown xQuAD method: {method}")
        bonus = (categories @ (preference * coverage)[:, :, None]).squeeze(-1)
        scores = (1.0 - lam) * relevance + lam * bonus
        scores = scores.masked_fill(~available, -torch.inf)
        chosen = scores.argmax(1)
        selected.append(chosen)
        counts += categories[rows, chosen]
        available[rows, chosen] = False
    return torch.stack(selected, 1)


def lists_as_scores(raw, chosen):
    """Finite scores whose top-k is ``chosen`` in order, the other items after.

    ``raw`` are the finite scores of the users (observed items included, the
    harness masks them afterwards) and ``chosen`` the item indices of the
    re-ranked list, best first.
    """
    out = raw.clone()
    top = raw.max(1, keepdim=True).values + 1
    k = chosen.shape[1]
    ladder = torch.arange(k, 0, -1, dtype=raw.dtype)[None, :]
    out.scatter_(1, chosen, top + ladder)
    return out


def xquad_scores(context, state, rows, scores, lam, method, candidates=200):
    """Scores of the harness for one block of users at strength ``lam``.

    ``scores`` are the masked baseline scores of the harness, from which the
    candidates are the ``candidates`` highest. At ``lam = 0`` the baseline
    scores are returned, with the raw scores in place of the masked entries.
    The harness calls every strength on the same block in a row, so the raw
    scores and the candidates of the last block are kept in ``state``.
    """
    key = (int(rows[0]), int(rows[-1]), len(rows))
    cache = state.get("cache")
    if cache is None or cache[0] != key:
        raw = torch.where(scores.isfinite(), scores, context.users[rows] @ context.items.T)
        cache = (key, raw, scores.topk(candidates))
        state["cache"] = cache
    _, raw, top = cache
    if lam <= EPS:
        return raw.clone()
    groups = state["categories"][top.indices]
    positions = xquad_positions(top.values, groups, state["preference"][rows], lam, method)
    return lists_as_scores(raw, top.indices.gather(1, positions))


def item_norms(context):
    """Norms of the item vectors that score the checkpoint, all positive."""
    norms = torch.norm(context.items, dim=1)
    if not (norms > 0).all():
        raise ValueError("TTEN needs item vectors with positive norm")
    return norms


def tten_scores(context, state, rows, scores, p):
    """TTEN scores u^T q_i / ||q_i||^p of one block of users.

    The expression is the ``pred_ratio`` branch of ``LightGCN.forward`` in the
    authors' ``model.py``. At ``p = 0`` the harness scores are returned, with
    the raw scores in place of the masked entries.
    """
    if p <= 0:
        return torch.where(scores.isfinite(), scores, context.users[rows] @ context.items.T)
    i_divide = torch.pow(state["norms"], p).unsqueeze(1)
    return context.users[rows] @ (context.items / i_divide).T

