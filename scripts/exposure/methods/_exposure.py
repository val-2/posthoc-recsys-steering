"""Shared pieces of the exposure objectives defined on the residual candidates.

``candidate_softmax`` returns, for a block of users, the top-M eligible items,
their softmax weights with the personal temperature of the residual and the
embeddings. ``tail_share_gradient`` returns m_T - m, the gradient of
tau log P(long-tail) at the baseline, and whether the user has long-tail
candidates. Experiments import these helpers so that the same objective is
computed in the same way across files. Existing functions are never changed
after an experiment uses them; a variant gets a new function.
"""

import torch

from scripts.steering import residual_stationarity as geometry


def candidate_softmax(context, scores, candidates=200, multiplier=1.0):
    top = scores.topk(candidates)
    tau = top.values.std(1, unbiased=False).clamp_min(0.05) * multiplier
    weights = (top.values / tau[:, None]).softmax(1)
    return top.indices, weights, context.items[top.indices], tau


def tail_share_gradient(context, indices, weights, embeddings):
    mean = (weights[:, :, None] * embeddings).sum(1)
    tail_weights = weights * context.tail_mask[indices].to(weights.dtype)
    tail_total = tail_weights.sum(1, keepdim=True)
    has_tail = tail_total.squeeze(1) > 0
    tail_mean = (tail_weights[:, :, None] * embeddings).sum(1) / tail_total.clamp_min(
        1e-30
    )
    gradient = torch.where(has_tail[:, None], tail_mean - mean, 0.0)
    return gradient, mean, has_tail


def audience_gradient(context, candidates=200, objective="log_share", block_size=256):
    """Long-tail item gradients of sum_u f(P_u), with train-masked candidates.

    ``candidates`` is the number of top eligible items, or None for all of
    them, in which case tau_u is the SD of all eligible scores. With
    ``objective="log_share"`` f = tau_u log P and the coefficient of a
    long-tail candidate is pi_ui (1/P_u - 1); with ``"share"`` f = tau_u P and
    the coefficient is pi_ui (1 - P_u). Short-head rows are zero.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        if candidates is None:
            eligible = scores.isfinite()
            count = eligible.sum(1, keepdim=True)
            mean = scores.masked_fill(~eligible, 0).sum(1, keepdim=True) / count
            centered = (scores - mean).masked_fill(~eligible, 0)
            tau = (
                (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(0.05)
            )
            weights = (scores / tau).softmax(1)
        else:
            top = scores.topk(candidates)
            tau = top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
            weights = torch.zeros_like(scores).scatter_(
                1, top.indices, (top.values / tau).softmax(1)
            )
        share = (weights * tail).sum(1, keepdim=True)
        if objective == "log_share":
            factor = torch.where(share > 0, 1 / share.clamp_min(1e-30) - 1, 0.0)
        else:
            factor = 1 - share
        gradient += (weights * tail * factor).T @ block
    gradient[~tail] = 0
    return gradient


def scaled_rows(gradient, length):
    norm = gradient.norm(dim=1, keepdim=True)
    return torch.where(norm > 0, gradient * length / norm.clamp_min(1e-30), 0.0)


def audience_gradient_tempered(context, candidates=200, multiplier=1.0, block_size=256):
    """``audience_gradient`` with log-share objective and a temperature multiplier.

    tau_u = multiplier * max(SD of the top-``candidates`` scores, 0.05). With
    multiplier 1 it equals ``audience_gradient(context, candidates)``.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = (
            top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05) * multiplier
        )
        weights = torch.zeros_like(scores).scatter_(
            1, top.indices, (top.values / tau).softmax(1)
        )
        share = (weights * tail).sum(1, keepdim=True)
        factor = torch.where(share > 0, 1 / share.clamp_min(1e-30) - 1, 0.0)
        gradient += (weights * tail * factor).T @ block
    gradient[~tail] = 0
    return gradient


def head_decorrelation_scalars(context):
    """Per-item scalars of the norm-preserving decorrelation of the short-head.

    For a short-head item q~_i = q_i - lambda k_i c/d with k_i = x_i^T w, and the
    norm is restored. The score of any user vector p becomes
    r_i(lambda) (p^T q_i - lambda k_i p^T c / d) with
    r_i = ||q_i|| / sqrt(||q_i||^2 - 2 lambda k_i q_i^T c/d + lambda^2 k_i^2 ||c||^2/d^2),
    so the transform needs only p^T q_i, p^T c and these scalars.
    """
    from scripts.exposure.methods._shared import axis_geometry

    _, geom = axis_geometry(context)
    x, c, w, d = (geom[key] for key in ("x", "c", "w", "d"))
    items = context.items.double()
    head = ~context.tail_mask
    return {
        "k": (x @ w) * head,
        "c": c,
        "d": d,
        "norm2": items.square().sum(1),
        "qc": items @ c,
        "cc": c @ c,
    }


def head_decorrelated_scores(scalars, scores, user_c, strength):
    """Scores after decorrelating the short-head with lambda = ``strength``.

    ``scores`` are p^T q_i for the block and ``user_c`` holds p^T c. Long-tail
    columns are returned unchanged because their k_i is zero.
    """
    k, d = scalars["k"], scalars["d"]
    squared = (
        scalars["norm2"]
        - 2 * strength * k * scalars["qc"] / d
        + strength**2 * k.square() * scalars["cc"] / d**2
    )
    ratio = (scalars["norm2"].sqrt() / squared.sqrt()).float()
    shift = (strength * k / d).float()
    return ratio[None, :] * (scores - user_c.float()[:, None] * shift[None, :])


def train_list_tail_share(context, scalars, strength, top_k=10, block_size=512):
    """Long-tail share of the train-masked top-k lists after head decorrelation.

    This is APLT@k of the model's own recommendations over all users, with
    only the train history masked. It needs no held-out interaction, because
    APLT depends only on the lists and on the frozen partition.
    """
    users, items = context.users, context.items
    total = 0.0
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        if strength:
            scores = head_decorrelated_scores(
                scalars, scores, block.double() @ scalars["c"], strength
            )
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(top_k).indices
        total += float(context.tail_mask[top].float().mean(1).sum())
    return total / len(users)


def audience_gradient_fair(context, candidates=200, exponent=2.0, block_size=256):
    """Long-tail item gradients of the alpha-fair long-tail share.

    The objective is sum_u tau_u (P_u^(1-a) - 1)/(1 - a), with P_u the softmax
    long-tail share over the train-masked top-``candidates`` and a =
    ``exponent``; a = 0 is the share, a -> 1 the log share. The coefficient of
    a long-tail candidate is pi_ui (1 - P_u) P_u^(-a). Short-head rows are zero.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
        weights = torch.zeros_like(scores).scatter_(
            1, top.indices, (top.values / tau).softmax(1)
        )
        share = (weights * tail).sum(1, keepdim=True)
        factor = torch.where(
            share > 0, (1 - share) / share.clamp_min(1e-30).pow(exponent), 0.0
        )
        gradient += (weights * tail * factor).T @ block
    gradient[~tail] = 0
    return gradient


def head_decorrelated_items(context, scalars, strength):
    """Item matrix with the short-head decorrelated at ``strength``, norms kept."""
    if strength == 0:
        return context.items
    items = context.items.double()
    moved = items - strength * (scalars["k"] / scalars["d"])[:, None] * scalars["c"]
    ratio = scalars["norm2"].sqrt() / moved.norm(dim=1).clamp_min(1e-30)
    return (moved * ratio[:, None]).to(context.items.dtype)


def head_compression_derivative(context, exponent=2.0, candidates=200, block_size=256):
    """d/dlambda of the alpha-fair long-tail share when short-head norms scale by 1 - lambda.

    Equals sum_u P_u^(1-a) sum_{j in C_u cap I_H} pi_uj s_uj over the users with
    long-tail candidates, the convention of ``audience_gradient_fair``.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    total = 0.0
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
        weights = (top.values / tau).softmax(1)
        in_tail = tail[top.indices]
        share = (weights * in_tail).sum(1)
        head = (weights * ~in_tail * top.values).sum(1)
        scale = torch.where(share > 0, share.clamp_min(1e-30).pow(1 - exponent), 0.0)
        total += float((scale * head).sum())
    return total


def score_metric_rows(context, gradient, length):
    """Rows of ``gradient`` turned into steepest-ascent steps in the metric M.

    M = Sigma_U + mu I, with Sigma_U = mean of p_u p_u^T over all users and
    mu = trace(Sigma_U)/d, so delta^T M delta is the mean squared score change
    of the item over the users plus mu times its squared length. Each nonzero
    row g becomes ell M^-1 g / sqrt(g^T M^-1 g), the maximizer of g^T delta with
    delta^T M delta = ell^2. ell = length * sqrt(mean of u^T M u) over the unit
    rows u = g/||g||, so on average the M-norm matches a Euclidean step of
    ``length``.
    """
    users = context.users.double()
    sigma = users.T @ users / len(users)
    metric = sigma + sigma.trace() / sigma.shape[0] * torch.eye(
        sigma.shape[0], dtype=sigma.dtype
    )
    rows = gradient.double()
    norm = rows.norm(dim=1)
    active = norm > 0
    unit = rows[active] / norm[active, None]
    ell = float(length) * float(((unit @ metric) * unit).sum(1).mean().sqrt())
    solved = torch.linalg.solve(metric, rows[active].T).T
    scale = ell / (rows[active] * solved).sum(1).sqrt()
    out = torch.zeros_like(rows)
    out[active] = solved * scale[:, None]
    return out.to(gradient.dtype)


def history_tail_share(context):
    """Long-tail share of each user's train history, h_u^T."""
    import numpy as np

    tail = context.tail_mask.numpy().astype(np.float64)
    counts = np.asarray(context.train.sum(1)).ravel()
    share = context.train @ tail / np.maximum(counts, 1)
    return torch.as_tensor(share, dtype=context.users.dtype)


def audience_gradient_weighted(
    context, user_weights, candidates=200, exponent=1.0, block_size=256
):
    """Long-tail item gradients of sum_u w_u tau_u f_a(P_u), with per-user weights.

    f_a is the alpha-fair share with exponent a (a = 1 the log share), so the
    coefficient of a long-tail candidate is w_u pi_ui (1 - P_u) P_u^(-a). With
    unit weights it equals ``audience_gradient_fair``. Short-head rows are zero.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        tau = top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
        weights = torch.zeros_like(scores).scatter_(
            1, top.indices, (top.values / tau).softmax(1)
        )
        share = (weights * tail).sum(1, keepdim=True)
        factor = torch.where(
            share > 0, (1 - share) / share.clamp_min(1e-30).pow(exponent), 0.0
        )
        factor = factor * user_weights[start : start + block_size, None]
        gradient += (weights * tail * factor).T @ block
    gradient[~tail] = 0
    return gradient


def oracle_head_decorrelation_scalars(context):
    """Scalars of the short-head edit that uses the train log popularity itself.

    With y the train log popularity, y_bar its mean over all items and
    S_H = sum_{j in H} (y_j - y_bar)^2 / n, the edit
    q_j - lambda (y_j - y_bar) c / S_H on the short-head zeroes Cov(q, y) at
    lambda = 1 (before the norm is restored). In the parametrization of
    ``head_decorrelation_scalars`` this is k_j = d (y_j - y_bar) / S_H.
    """
    scalars = head_decorrelation_scalars(context)
    y = context.counts.double().log()
    centered = y - y.mean()
    head = ~context.tail_mask
    spread = centered[head].square().sum() / len(y)
    scalars["k"] = head.double() * centered * scalars["d"] / spread
    return scalars


def local_head_decorrelation_scalars(context, clusters=20, ridge=0.1, seed=0):
    """Per-cluster LEACE of log popularity, applied to the short-head.

    Items are grouped by k-means on their unit vectors. In cluster p,
    c_p = Cov_p(q, y) with y the train log popularity,
    w_p = (Sigma_p + rho I)^-1 c_p with rho = ridge * trace(Sigma_p)/d,
    d_p = c_p^T w_p, and a short-head item j of the cluster moves by
    -lambda k_j c_p/d_p with k_j = (q_j - mu_p)^T w_p, then its norm is restored.
    """
    from sklearn.cluster import KMeans

    items = context.items.double()
    dim = items.shape[1]
    unit = (items / items.norm(dim=1, keepdim=True).clamp_min(1e-30)).numpy()
    labels = torch.as_tensor(
        KMeans(clusters, n_init=3, random_state=seed).fit_predict(unit)
    )
    y = context.counts.double().log()
    head = ~context.tail_mask
    k = torch.zeros(len(items), dtype=items.dtype)
    shift = torch.zeros(clusters, dim, dtype=items.dtype)
    eye = torch.eye(dim, dtype=items.dtype)
    for cluster in range(clusters):
        member = labels == cluster
        if int(member.sum()) < 2:
            continue
        x = items[member] - items[member].mean(0)
        target = y[member] - y[member].mean()
        sigma = x.T @ x / int(member.sum())
        cov = x.T @ target / int(member.sum())
        w = torch.linalg.solve(sigma + ridge * sigma.trace() / dim * eye, cov)
        d = cov @ w
        if d <= 0:
            continue
        shift[cluster] = cov / d
        k[member] = (x @ w) * head[member]
    moved = shift[labels]
    return {
        "labels": labels,
        "k": k,
        "shift": shift,
        "norm2": items.square().sum(1),
        "qs": (items * moved).sum(1),
        "ss": moved.square().sum(1),
    }


def local_head_decorrelated_scores(scalars, scores, user_shift, strength):
    """Scores after the per-cluster short-head edit, norms restored.

    ``user_shift`` is users.double() @ scalars["shift"].T, one column per
    cluster.
    """
    k = scalars["k"]
    squared = (
        scalars["norm2"]
        - 2 * strength * k * scalars["qs"]
        + strength**2 * k.square() * scalars["ss"]
    )
    ratio = (scalars["norm2"].sqrt() / squared.sqrt()).float()
    offset = strength * k.float()[None, :] * user_shift[:, scalars["labels"]].float()
    return ratio[None, :] * (scores - offset)


def local_train_list_tail_share(context, scalars, strength, top_k=10, block_size=512):
    """APLT@k of the train-masked lists after the per-cluster short-head edit."""
    users, items = context.users, context.items
    total = 0.0
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        if strength:
            scores = local_head_decorrelated_scores(
                scalars, scores, block.double() @ scalars["shift"].T, strength
            )
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(top_k).indices
        total += float(context.tail_mask[top].float().mean(1).sum())
    return total / len(users)


def train_audience(context):
    """D_i = sum of the vectors of the users with item i in their train history."""

    users = context.users.double().numpy()
    return torch.as_tensor(context.train.T @ users, dtype=context.users.dtype)


def oracle_concept_scalars(context, concept):
    """Short-head oracle-LEACE scalars for an arbitrary popularity concept y.

    c = Cov(q, y) over all items, and a short-head item j moves by
    -lambda (y_j - y_bar) c / S_H with S_H = sum_{j in H} (y_j - y_bar)^2 / n,
    so the covariance with y is zero at lambda = 1 before the norm is
    restored. The returned dict works with ``head_decorrelated_scores`` and
    ``train_list_tail_share`` (d = 1, k_j = (y_j - y_bar) / S_H on the short-head).
    """
    items = context.items.double()
    y = concept.double()
    centered = y - y.mean()
    c = (items - items.mean(0)).T @ centered / len(y)
    head = ~context.tail_mask
    spread = centered[head].square().sum() / len(y)
    return {
        "k": head.double() * centered / spread,
        "c": c,
        "d": torch.tensor(1.0, dtype=items.dtype),
        "norm2": items.square().sum(1),
        "qc": items @ c,
        "cc": c @ c,
    }


def popularity_rank_percentile(context):
    """Rank percentile of the train popularity in [0, 1], ties averaged."""
    from scipy.stats import rankdata

    ranks = rankdata(context.counts.double().numpy(), method="average")
    return torch.as_tensor((ranks - 1) / (len(ranks) - 1), dtype=torch.float64)


def worst_case_lengths(context, unit, candidates=200, block_size=512):
    """Per-item lengths 1 / max_u |p_u^T g_i| / tau_u, mean 1 over the moving rows.

    ``unit`` holds unit directions (zero rows do not move). tau_u is the SD of
    the train-masked top-``candidates`` scores, the temperature of the residual.
    A step of length l_i along g_i changes the score of user u by
    l_i p_u^T g_i, so these lengths bound the largest change, in units of
    tau_u, by the same constant for every item.
    """
    users, items = context.users, context.items
    worst = torch.zeros(len(items), dtype=users.dtype)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        tau = (
            scores.topk(candidates)
            .values.std(1, unbiased=False, keepdim=True)
            .clamp_min(0.05)
        )
        worst = torch.maximum(worst, ((block @ unit.T).abs() / tau).max(0).values)
    moved = unit.norm(dim=1) > 0
    lengths = torch.where(moved, 1 / worst.clamp_min(1e-12), 0.0)
    return lengths / lengths[moved].mean()


def audience_gradient_control(
    context,
    candidates=200,
    exponent=2.0,
    multiplier=1.0,
    all_items=False,
    block_size=256,
):
    """Item gradients of the alpha-fair long-tail share, with the A4 controls.

    The objective is sum_u tau_u (P_u^(1-a) - 1)/(1 - a) with a = ``exponent``
    and P_u the softmax long-tail share over the candidates of user u. With
    the defaults it equals ``audience_gradient_fair``.

    ``candidates`` is the number of top eligible items, or None for all of
    them; tau_u = ``multiplier`` * max(SD of the candidate scores, 0.05). Since
    dP_u/ds_ui = pi_ui (1[i in I_T] - P_u)/tau_u, the coefficient of a
    long-tail candidate is pi_ui (1 - P_u) P_u^(-a) and that of a short-head
    candidate is -pi_ui P_u^(1-a). With ``all_items`` False the short-head rows
    are zero, otherwise they hold the (negative) short-head derivatives. Users
    without long-tail candidates contribute nothing, as in the other helpers.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        if candidates is None:
            eligible = scores.isfinite()
            count = eligible.sum(1, keepdim=True)
            mean = scores.masked_fill(~eligible, 0).sum(1, keepdim=True) / count
            centered = (scores - mean).masked_fill(~eligible, 0)
            tau = (
                (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(0.05)
                * multiplier
            )
            weights = (scores / tau).softmax(1)
        else:
            top = scores.topk(candidates)
            tau = (
                top.values.std(1, unbiased=False, keepdim=True).clamp_min(0.05)
                * multiplier
            )
            weights = torch.zeros_like(scores).scatter_(
                1, top.indices, (top.values / tau).softmax(1)
            )
        share = (weights * tail).sum(1, keepdim=True)
        factor = torch.where(
            share > 0, (1 - share) / share.clamp_min(1e-30).pow(exponent), 0.0
        )
        if all_items:
            head_factor = torch.where(
                share > 0, -share.clamp_min(1e-30).pow(1 - exponent), 0.0
            )
            coefficients = weights * torch.where(tail, factor, head_factor)
            gradient += coefficients.T @ block
        else:
            gradient += (weights * tail * factor).T @ block
    if not all_items:
        gradient[~tail] = 0
    return gradient


def audience_gradient_temperature(context, mode, candidates=200, exponent=2.0, block_size=256):
    """A4 item gradients with the personal temperature replaced.

    Same objective, candidates and coefficients pi_ui (1 - P_u) P_u^(-a) as
    ``audience_gradient_fair``; only the candidate weights pi_ui change.

    - ``mode="shared"``: one temperature for every user, the mean over the
      users of the checkpoint of tau_u = max(SD of the candidate scores, 0.05).
    - ``mode="uniform"``: the infinite-temperature limit, pi_ui = 1/|C_u|, so
      P_u is the fraction of long-tail items among the candidates.

    Users without long-tail candidates (P_u = 0) contribute nothing, as in
    ``audience_gradient_fair``. Returns the gradient (short-head rows zero) and
    a dict with the shared temperature (``tau``, None for ``uniform``) and the
    number of users with P_u = 0 (``zero_share_users``).
    """
    if mode not in ("shared", "uniform"):
        raise ValueError(f"Unknown mode {mode}")
    users, items = context.users, context.items
    tail = context.tail_mask

    def top_scores(start):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        return block, scores.topk(candidates)

    shared = None
    if mode == "shared":
        total = 0.0
        for start in range(0, len(users), block_size):
            _, top = top_scores(start)
            total += float(top.values.std(1, unbiased=False).clamp_min(0.05).sum())
        shared = total / len(users)
    gradient = torch.zeros_like(items)
    zero_share = 0
    for start in range(0, len(users), block_size):
        block, top = top_scores(start)
        if mode == "shared":
            values = (top.values / shared).softmax(1)
        else:
            values = torch.full_like(top.values, 1.0 / candidates)
        weights = torch.zeros(len(block), len(items), dtype=items.dtype).scatter_(
            1, top.indices, values
        )
        share = (weights * tail).sum(1, keepdim=True)
        zero_share += int((share == 0).sum())
        factor = torch.where(
            share > 0, (1 - share) / share.clamp_min(1e-30).pow(exponent), 0.0
        )
        gradient += (weights * tail * factor).T @ block
    gradient[~tail] = 0
    return gradient, {"tau": shared, "zero_share_users": zero_share}


def audience_gradient_uniform_unit_users(context, candidates=200, exponent=2.0, block_size=256):
    """x084 item gradients with unit user vectors inside the sum.

    Candidates, uniform weights 1/|C_u| and P_u as in
    ``audience_gradient_temperature(context, "uniform")``, from the original
    scores, but each user enters the sum as p_u/||p_u||:

        G_i = sum_{u : i in C_u} (1 - P_u) / P_u^a p_u / ||p_u||

    up to the constant 1/|C_u|. Users with P_u = 0 or ||p_u|| = 0 contribute
    nothing. Returns the gradient (short-head rows zero) and a dict with the
    number of users with P_u = 0 (``zero_share_users``) and with ||p_u|| = 0
    (``zero_norm_users``).
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    zero_share = zero_norm = 0
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        top = scores.topk(candidates)
        weights = torch.zeros(len(block), len(items), dtype=items.dtype).scatter_(
            1, top.indices, torch.full_like(top.values, 1.0 / candidates)
        )
        share = (weights * tail).sum(1, keepdim=True)
        norms = block.norm(dim=1, keepdim=True)
        zero_share += int((share == 0).sum())
        zero_norm += int((norms == 0).sum())
        factor = torch.where(
            (share > 0) & (norms > 0),
            (1 - share) / share.clamp_min(1e-30).pow(exponent),
            0.0,
        )
        unit = block / norms.clamp_min(1e-30)
        gradient += (weights * tail * factor).T @ unit
    gradient[~tail] = 0
    return gradient, {"zero_share_users": zero_share, "zero_norm_users": zero_norm}


def audience_gradient_uniform(
    context,
    candidates=200,
    exponent=2.0,
    weighted=True,
    all_items=False,
    block_size=256,
):
    """Item gradients of x084 (uniform candidate weights), with its controls.

    Every candidate of user u has weight 1/|C_u| and P_u is the fraction of
    long-tail items among the candidates. With the defaults this is
    ``audience_gradient_temperature(context, "uniform")``.

    - ``candidates``: the number of top eligible items, or None for every
      eligible item (the train items of the user are excluded).
    - ``weighted``: False drops the user weight, G_i = sum_{u : i in C_u} p_u
      up to the constant 1/|C_u|.
    - ``all_items``: True also fills the short-head rows with their
      (negative) derivatives -P_u^(1 - a)/|C_u| p_u, so the whole catalog
      moves.

    Users without long-tail candidates contribute nothing. Returns the
    gradient.
    """
    users, items = context.users, context.items
    tail = context.tail_mask
    gradient = torch.zeros_like(items)
    for start in range(0, len(users), block_size):
        block = users[start : start + block_size]
        scores = block @ items.T
        geometry.mask_scores(scores, context.train, start)
        if candidates is None:
            eligible = scores.isfinite().to(items.dtype)
            weights = eligible / eligible.sum(1, keepdim=True)
        else:
            top = scores.topk(candidates)
            weights = torch.zeros(len(block), len(items), dtype=items.dtype).scatter_(
                1, top.indices, torch.full_like(top.values, 1.0 / candidates)
            )
        share = (weights * tail).sum(1, keepdim=True)
        if weighted:
            factor = torch.where(
                share > 0, (1 - share) / share.clamp_min(1e-30).pow(exponent), 0.0
            )
        else:
            factor = torch.where(share > 0, 1.0, 0.0).to(items.dtype)
        if all_items:
            head_factor = torch.where(
                share > 0, -share.clamp_min(1e-30).pow(1 - exponent), 0.0
            )
            gradient += (weights * torch.where(tail, factor, head_factor)).T @ block
        else:
            gradient += (weights * tail * factor).T @ block
    if not all_items:
        gradient[~tail] = 0
    return gradient
