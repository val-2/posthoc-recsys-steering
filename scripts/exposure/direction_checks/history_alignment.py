"""How much the history adds to the residual R3 on the 60 final checkpoints.

The residual of R3 is r_u = h_u - m_u, with h_u the centroid of the train items
of user u and m_u the softmax centroid of the top-200 eligible items at
temperature max(SD of their scores, 0.05) (t = 1). The step moves p_u along
r_u / ||r_u||. A component of the step along p_u rescales all the scores of
the user by the same factor, so the part of h_u that can change the ranking is
the part orthogonal to p_u. For every user with validation items (the users
on which the curves are evaluated) the script computes

- ``cos_history_profile``: cos(h_u, p_u);
- ``orthogonal_share``: ||h_u - (h_u . p_u_hat) p_u_hat|| / ||h_u||, the share of
  the norm of h_u left after removing its component along p_u;
- ``cos_residual_negative``: cos(r_u, -m_u), how close the residual is to the
  control direction -m_u;
- ``cos_history_candidates`` and ``norm_ratio``: cos(h_u, m_u) and
  ||h_u|| / ||m_u||, which together fix cos(r_u, -m_u);
- ``cos_orthogonal``: the same cosine between r_u and -m_u after removing from
  both their component along p_u, i.e. between the parts that move the ranking;
- ``orthogonal_ratio``: ||h_u_perp|| / ||m_u_perp||, the size of the part of
  h_u that moves the ranking against that of m_u.

Each checkpoint stores the mean over its users. Candidates, masks and
temperature are those of ``ref_calib_residual_r3``; only validation is loaded.
"""

from __future__ import annotations

import argparse

from scripts.exposure.direction_checks import common  # noqa: I001 (sets threads)

import numpy as np
import pandas as pd
import torch

from scripts.exposure import harness
from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering import residual_stationarity as geometry

NAME = "9_history_alignment"
VALUES = (
    "cos_history_profile",
    "orthogonal_share",
    "cos_residual_negative",
    "cos_history_candidates",
    "norm_ratio",
    "cos_orthogonal",
    "orthogonal_ratio",
)


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a, b, dim=1)


@torch.no_grad()
def checkpoint(job: dict) -> dict:
    context, observed, target, _ = harness.load_context(job, common.PHASE)
    target_counts = np.diff(target.indptr)
    sums = dict.fromkeys(VALUES, 0.0)
    n_users = 0
    for start in range(0, len(context.users), harness.BATCH_SIZE):
        block = context.users[start : start + harness.BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        keep = target_counts[ids] > 0
        if not keep.any():
            continue
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        rows, scores = ids[keep], scores[keep]
        top = scores.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 200 admissible candidates")
        users = context.users[rows].double()
        history = context.profile[rows].double()
        candidates = candidate_mean(top.values, context.items[top.indices], 1.0).double()
        residual = history - candidates
        unit = users / users.norm(dim=1, keepdim=True)
        orthogonal = history - (history * unit).sum(1, keepdim=True) * unit
        candidates_orthogonal = candidates - (candidates * unit).sum(1, keepdim=True) * unit
        values = {
            "cos_history_profile": cosine(history, users),
            "orthogonal_share": orthogonal.norm(dim=1) / history.norm(dim=1),
            "cos_residual_negative": cosine(residual, -candidates),
            "cos_history_candidates": cosine(history, candidates),
            "norm_ratio": history.norm(dim=1) / candidates.norm(dim=1),
            "cos_orthogonal": cosine(orthogonal - candidates_orthogonal, -candidates_orthogonal),
            "orthogonal_ratio": orthogonal.norm(dim=1) / candidates_orthogonal.norm(dim=1),
        }
        for name, value in values.items():
            if not value.isfinite().all():
                raise ValueError(f"{name}: non-finite value")
            sums[name] += float(value.sum())
        n_users += len(rows)
    row = {key: job[key] for key in common.KEY}
    row.update({name: total / n_users for name, total in sums.items()})
    row["n_users"] = n_users
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="*")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    common.initialize()
    rows = []
    for job in common.selected_jobs(args.groups, args.limit):
        rows.append(checkpoint(job))
        print(common.run_id(job), {k: round(v, 3) for k, v in rows[-1].items() if k in VALUES}, flush=True)
    frame = common.case_order(pd.DataFrame(rows))
    if args.groups or args.limit:
        print(frame.to_string(index=False))
        return
    common.write_tsv(frame, f"{NAME}_per_checkpoint.tsv")
    summary = common.case_order(common.seed_summary(frame, list(VALUES)))
    common.write_tsv(summary, f"{NAME}_summary.tsv")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
