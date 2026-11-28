"""Top-10 lists of the six main steering methods for one trained model.

``generate_rankings`` loads a checkpoint, estimates the popularity direction
from the training interactions and scores every user with each method and
strength. It returns the ranked item indices, and WarpRec computes the metrics
afterwards through ``scripts.common.warprec_evaluation_adapter``.

The six methods and their names in the thesis are:

- ``axis_original``: simple attenuation along the popularity direction b;
- ``axis_attenuation_norm_preserve``: the same attenuation, followed by
  restoring each item's norm;
- ``covariance_aware``: covariance-aware attenuation along c, read through the
  regression decoder w;
- ``axis_matched``: covariance-aware control that reads the items along b;
- ``additive_normalized``: additive direction applied to the long-tail items,
  with each item's norm restored;
- ``profile_euclidean``: personal residual between history and candidates.
"""

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from scripts.plots import plot_posthoc_six_methods as six

discovery, covariance = six.discovery, six.covariance
popularity_axis, attenuate_axis = six.popularity_axis, six.attenuate_axis
LAMBDAS, ADDITIVE, GRIDS, METHODS = six.LAMBDAS, six.ADDITIVE, six.GRIDS, six.METHODS


def generate_rankings(
    directory, selection_dir, ranking_batch_size, partition=None, methods=METHODS
):
    """Return the top-10 lists of the baseline and of every (method, strength)
    pair, together with the head/tail split that defines the direction."""
    manifest, train, seen = discovery.load_train(directory)
    checkpoint = directory / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    if users.shape[0] != seen.shape[0] or items.shape[0] != seen.shape[1]:
        raise ValueError("Checkpoint dimensions do not match train")
    history_size = (
        np.diff(seen.indptr)
        if selection_dir != directory
        else np.asarray(seen.sum(1)).ravel()
    )
    profile = torch.from_numpy(
        np.asarray(seen @ items.numpy()) / history_size[:, None]
    ).float()
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    if partition is None:
        head, tail = discovery.original.compute_head_tail(counts, 0.8)
    else:
        head, tail = (
            torch.tensor(partition[key], dtype=torch.long) for key in ("head", "tail")
        )
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    test = pd.read_csv(directory / "test.tsv", sep="\t")
    seen = seen + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    if np.asarray(seen[test.uidx.to_numpy(), test.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Held-out targets intersect observed mask")
    axis = popularity_axis(items, head, tail)
    geom = covariance.geometry(items, counts, axis.double())
    x, c, w, d, bc = (geom[key] for key in ("x", "c", "w", "d", "bc"))
    centered_axis = (x @ axis.double()).float()
    centered_decoder = (x @ w).float()
    # The three attenuations below update the scores with a rank-one term.
    # Check on a few users that this equals scoring the transformed items.
    sample = users[:128].double()
    original_scores = sample @ items.double().T
    identity_errors = {}
    for method, coordinate, direction in (
        ("axis_original", x @ axis.double(), axis.double()),
        ("axis_matched", x @ axis.double(), c / bc),
        ("covariance_aware", x @ w, c / d),
    ):
        transformed_q = items.double() - 0.35 * coordinate[:, None] * direction
        direct = sample @ transformed_q.T
        rank_one = original_scores - 0.35 * (sample @ direction)[:, None] * coordinate
        error = float((direct - rank_one).abs().max())
        if error > 1e-10:
            raise ValueError(f"Rank-one score identity failed: {method}")
        identity_errors[method] = error
    # Restoring the norm makes the other two methods nonlinear in the items,
    # so their transformed embeddings are computed explicitly.
    transformed = {}
    for alpha in LAMBDAS[1:]:
        transformed[("axis_attenuation_norm_preserve", alpha)] = attenuate_axis(
            items, axis, alpha, True
        )
    for alpha in ADDITIVE[1:]:
        q = items.clone()
        q[tail] = torch.nn.functional.normalize(
            items[tail] + alpha * axis, dim=1
        ) * items[tail].norm(dim=1, keepdim=True)
        transformed[("additive_normalized", alpha)] = q
    configs = [
        (method, alpha) for method in methods for alpha in GRIDS[method] if alpha != 0
    ]
    pieces = {config: [] for config in configs}
    base_pieces = []
    with torch.no_grad():
        for start in range(0, len(users), ranking_batch_size):
            u = users[start : start + ranking_batch_size]
            base = u @ items.T
            discovery.mask_scores(base, seen, start)
            base_pieces.append(base.topk(20).indices[:, :10])
            # Keep the arithmetic and the top-k calls of the published runs,
            # because near ties can change the lists even when two formulas
            # are equivalent.
            top = base.topk(500 if selection_dir != directory else 200)
            values, indices = top.values[:, :200], top.indices[:, :200]
            # Personal residual: from the softmax-weighted mean of the top 200
            # candidates to the mean of the user's history, rescaled to the
            # norm of the user embedding.
            tau = values.std(1, unbiased=False).clamp_min(0.05)
            pi = (values / tau[:, None]).softmax(1)
            mean = (pi[:, :, None] * items[indices]).sum(1)
            residual_step = discovery.unit_step(
                profile[start : start + len(u)] - mean, u
            )
            residual_delta = residual_step @ items.T
            pc = u.double() @ c
            factors = {
                "axis_original": (u.double() @ axis.double()).float(),
                "axis_matched": (pc / bc).float(),
                "covariance_aware": (pc / d).float(),
            }
            for method, alpha in configs:
                if method in factors:
                    item_factor = (
                        centered_decoder
                        if method == "covariance_aware"
                        else centered_axis
                    )
                    scores = (
                        base - alpha * factors[method][:, None] * item_factor[None, :]
                    )
                elif method == "profile_euclidean":
                    scores = base + (
                        (alpha * residual_step) @ items.T
                        if selection_dir != directory
                        else alpha * residual_delta
                    )
                else:
                    scores = u @ transformed[(method, alpha)].T
                    discovery.mask_scores(scores, seen, start)
                topk = scores.topk(20)
                if not torch.isfinite(topk.values).all():
                    raise ValueError("Non-finite recommendation")
                pieces[(method, alpha)].append(topk.indices[:, :10])
            if start % 4096 == 0:
                print(
                    directory.name,
                    f"users {min(start + ranking_batch_size, len(users))}/{len(users)}",
                    flush=True,
                )
    baseline = torch.cat(base_pieces)
    rankings = {"baseline": baseline.numpy()}
    for (method, alpha), parts in pieces.items():
        rankings[f"{method}:{alpha:g}"] = torch.cat(parts).numpy()
    return rankings, dict(head=head.tolist(), tail=tail.tolist())
