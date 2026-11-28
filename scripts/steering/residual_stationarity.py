"""CPU geometry for the stationarity and R0--R3 experiment.

No fitting, parameter selection or metric formulas. Reuse the original
candidate-temperature and displacement kernels; keep all old studies intact.
"""

import numpy as np
import pandas as pd
import torch

from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering.run_posthoc_discovery import ALPHAS, mask_scores, unit_step

GRID = (0.0, *ALPHAS)
VARIANTS = ("R0", "R1", "R2", "R3")


def validate_vectors(users, items, train, tau):
    if users.device.type != "cpu" or items.device.type != "cpu":
        raise ValueError("This experiment runs on the Mac CPU")
    if users.ndim != 2 or items.ndim != 2 or users.shape[1] != items.shape[1]:
        raise ValueError("Incompatible raw embeddings")
    if train.shape != (len(users), len(items)) or (np.diff(train.indptr) == 0).any():
        raise ValueError("Invalid training mapping or empty history")
    if not users.isfinite().all() or not items.isfinite().all():
        raise ValueError("Nonfinite embeddings")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Temperature must be positive and finite")


def history_mean(train, items):
    """Only train positives enter h, including in the test phase."""
    return (
        torch.from_numpy(train @ items.numpy())
        / torch.tensor(np.diff(train.indptr), dtype=items.dtype)[:, None]
    )


def residual_block(users, items, profile, observed, start, tau):
    """Freeze baseline candidates, then change one centroid definition at a time."""
    scores = users @ items.T
    r0 = profile - (scores / tau).softmax(1) @ items
    eligible = scores.clone()
    mask_scores(eligible, observed, start)
    top = eligible.topk(200)
    if not top.values.isfinite().all():
        raise ValueError("Fewer than 200 admissible baseline candidates")
    q = items[top.indices]
    r1 = profile - (eligible / tau).softmax(1) @ items
    r2 = profile - ((top.values / tau).softmax(1)[:, :, None] * q).sum(1)
    r3 = profile - candidate_mean(top.values, q, 1.0)
    return eligible, dict(zip(VARIANTS, (r0, r1, r2, r3)))


def diagnostic_values(users, residual, tau, rho=None):
    """No epsilon floors: zero norms produce explicit undefined measurements.

    The epsilon relation applies only to MF-softmax. For other backbones pass
    rho=None and interpret cosine/orthogonal fraction descriptively.
    """
    pn, rn = users.norm(dim=1), residual.norm(dim=1)
    valid = pn.gt(0) & rn.gt(0)
    cosine = torch.full_like(pn, torch.nan)
    orthogonal = torch.full_like(pn, torch.nan)
    cosine[valid] = (users[valid] * residual[valid]).sum(1) / (pn[valid] * rn[valid])
    projection = (users[valid] * residual[valid]).sum(1) / pn[valid].square()
    orthogonal[valid] = (residual[valid] - projection[:, None] * users[valid]).norm(
        dim=1
    ) / rn[valid]
    epsilon = torch.full_like(pn, torch.nan)
    if rho is not None:
        epsilon[rn.gt(0)] = (residual - tau * rho * users).norm(dim=1)[rn.gt(0)] / rn[
            rn.gt(0)
        ]
    return pd.DataFrame(
        dict(
            user_index=np.arange(len(users)),
            user_norm=pn.numpy(),
            residual_norm=rn.numpy(),
            cosine=cosine.numpy(),
            orthogonal_fraction=orthogonal.numpy(),
            epsilon=epsilon.numpy(),
            zero_user=pn.eq(0).numpy(),
            zero_residual=rn.eq(0).numpy(),
        )
    )


@torch.no_grad()
def diagnostics(users, items, train, tau, rho=None, batch_size=128):
    """Full real catalogue, seen items included; FP64 numerical diagnostic."""
    validate_vectors(users, items, train, tau)
    users, items = users.double(), items.double()
    profile = history_mean(train, items)
    residuals = []
    for begin in range(0, len(users), batch_size):
        u = users[begin : begin + batch_size]
        residuals.append(
            profile[begin : begin + len(u)] - (u @ items.T / tau).softmax(1) @ items
        )
    return diagnostic_values(users, torch.cat(residuals), tau, rho)


@torch.no_grad()
def curves(users, items, train, observed, tau, batch_size=128):
    """Raw-dot FP32 scoring on the whole eligible catalogue for every variant."""
    validate_vectors(users, items, train, tau)
    if users.dtype != torch.float32 or items.dtype != torch.float32:
        raise ValueError("Curve scoring must use FP32 consistently")
    profile = history_mean(train, items)
    pieces = {"baseline": []}
    pieces.update(
        {f"{method}:{alpha:g}": [] for method in VARIANTS for alpha in GRID[1:]}
    )
    for begin in range(0, len(users), batch_size):
        u = users[begin : begin + batch_size]
        scores, residuals = residual_block(
            u, items, profile[begin : begin + len(u)], observed, begin, tau
        )
        pieces["baseline"].append(scores.topk(20).indices)
        for method, residual in residuals.items():
            delta_scores = unit_step(residual, u) @ items.T
            for alpha in GRID[1:]:
                pieces[f"{method}:{alpha:g}"].append(
                    (scores + alpha * delta_scores).topk(20).indices
                )
    return {
        key: torch.cat(value).numpy().astype(np.int32) for key, value in pieces.items()
    }


def self_check():
    """Independent small calculation catches masking, temperature and radial bugs."""
    from scipy import sparse

    generator = torch.Generator().manual_seed(20261111)
    users = torch.randn(3, 4, generator=generator)
    items = torch.randn(209, 4, generator=generator)
    train = sparse.csr_matrix(
        (np.ones(6, np.float32), ([0, 0, 1, 1, 2, 2], [0, 1, 2, 3, 4, 5])),
        shape=(3, 209),
    )
    observed = train + sparse.csr_matrix(
        (np.ones(3, np.float32), ([0, 1, 2], [6, 7, 8])), shape=train.shape
    )
    profile = history_mean(train, items)
    scores, residuals = residual_block(users, items, profile, observed, 0, 0.5)
    for user in range(3):
        raw = users[user] @ items.T
        eligible = [i for i in range(len(items)) if observed[user, i] == 0]
        top = sorted(eligible, key=lambda i: -float(raw[i]))[:200]
        for name, ids, temperature in [
            ("R0", list(range(len(items))), 0.5),
            ("R1", eligible, 0.5),
            ("R2", top, 0.5),
            ("R3", top, raw[top].std(unbiased=False).clamp_min(0.05)),
        ]:
            weights = (raw[ids] / temperature).softmax(0)
            mean = sum(
                (weights[j] * items[i] for j, i in enumerate(ids)), torch.zeros(4)
            )
            torch.testing.assert_close(residuals[name][user], profile[user] - mean)
    ranks = curves(users, items, train, observed, 0.5)
    assert len(ranks) == 29 and all(r.shape == (3, 20) for r in ranks.values())
    for ranking in ranks.values():
        assert all(observed[user, row].nnz == 0 for user, row in enumerate(ranking))
        assert all(len(np.unique(row)) == 20 for row in ranking)
    # R3 uses the exact pre-existing candidate-temperature and step functions.
    top = scores.topk(200)
    original = unit_step(
        profile - candidate_mean(top.values, items[top.indices], 1.0), users
    )
    for alpha in GRID[1:]:
        np.testing.assert_array_equal(
            ranks[f"R3:{alpha:g}"],
            (scores + alpha * (original @ items.T)).topk(20).indices.numpy(),
        )
    p = torch.tensor([[1.0, 2.0], [0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    values = diagnostic_values(p, 0.05 * p, 0.5, 0.1)
    np.testing.assert_allclose(
        values.loc[[0, 2], ["cosine", "orthogonal_fraction", "epsilon"]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        atol=1e-14,
    )
    assert values.loc[1, ["cosine", "orthogonal_fraction", "epsilon"]].isna().all()
    radial = users * 1.8
    torch.testing.assert_close(
        (users @ items.T).argsort(1), (radial @ items.T).argsort(1)
    )
    from warprec.recommenders.collaborative_filtering_recommender.latent_factor.mf_softmax import (
        MFSoftmax,
    )
    import warnings

    model = MFSoftmax(
        dict(
            embedding_size=4,
            reg_weight=0.1,
            temperature=0.5,
            batch_size=3,
            epochs=1,
            learning_rate=0.001,
        ),
        dict(n_users=3, n_items=209),
        seed=42,
    ).double()
    with torch.no_grad():
        model.user_embedding.weight.copy_(users.double())
        model.item_embedding.weight[:209].copy_(items.double())
    optimizer = model.configure_optimizers()
    assert all(group["weight_decay"] == 0 for group in optimizer.param_groups)
    uid, positive, negative = (
        torch.tensor([0, 0, 1]),
        torch.tensor([0, 1, 2]),
        torch.tensor([8, 9, 10]),
    )
    gradient_checks = 0
    for tau in (0.1, 0.2, 0.5, 1.0):
        for rho in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            model.temperature, model.reg_weight = tau, rho
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loss = model.training_step((uid, positive, negative), 0)
            (actual,) = torch.autograd.grad(loss, model.user_embedding.weight)
            p, q = model.user_embedding.weight, model.item_embedding.weight[:209]
            expected = torch.zeros_like(p)
            for user in (0, 1):
                selected = uid.eq(user)
                r = q[positive[selected]].mean(0) - (p[user] @ q.T / tau).softmax(0) @ q
                expected[user] = (
                    selected.sum().to(p.dtype) / len(uid) * (-r / tau + rho * p[user])
                )
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
            gradient_checks += 1
    return dict(
        passed=True,
        synthetic_only=True,
        variants_checked=4,
        curve_lists_checked=29,
        exact_R3_replay=True,
        observed_items_excluded=True,
        stationary_and_zero_vectors_checked=True,
        native_temperature_L2_gradients_checked=gradient_checks,
        optimizer_weight_decay=0,
        production_checkpoints_evaluated=0,
    )


if __name__ == "__main__":
    import json

    print(json.dumps(self_check(), indent=2))
