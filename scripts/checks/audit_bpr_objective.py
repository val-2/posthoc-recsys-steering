#!/usr/bin/env python3
"""Reproduce the current external BPR shape issue without modifying WarpRec.

Run with warprec/.venv/bin/python. The output records current source hashes,
real dataloader/model shapes, a numerical example, and score-offset invariance.
This is evidence about the inspected implementation, not historical provenance.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "warprec"))
from warprec.data.entities.train_structures.interaction_structures import (
    ContrastiveDataset,
)
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.bpr import (
    BPR,
)
from warprec.recommenders.losses import BPRLoss


def main() -> None:
    torch.set_num_threads(2)
    params = dict(
        embedding_size=64,
        reg_weight=0.001,
        batch_size=2048,
        epochs=100,
        learning_rate=0.001,
    )
    model = BPR(params, dict(n_users=4, n_items=40), seed=42)
    u = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    i = torch.arange(8)
    matrix = sparse.csr_matrix((np.ones(8), (u.numpy(), i.numpy())), shape=(4, 40))
    dataset = ContrastiveDataset(u, i, matrix, 40, seed=42)
    bu, bi, bj = next(iter(DataLoader(dataset, batch_size=8, shuffle=False)))
    actual_pos, actual_neg = model(bu, bi), model(bu, bj)
    loss = BPRLoss()
    pos, neg = torch.tensor([2.0, -2.0]), torch.tensor([1.0, -1.0])
    offset = torch.tensor([3.0, -4.0])
    paired = lambda p, n: torch.nn.functional.softplus(n - p).mean()
    current_loss = float(loss(pos, neg))
    paired_loss = float(paired(pos, neg))
    source = Path(inspect.getfile(BPRLoss))
    model_source = Path(inspect.getfile(BPR))
    loader_source = Path(inspect.getfile(ContrastiveDataset))
    audit = {
        "scope": "current checkout and runtime; historical checkpoint provenance not established",
        "warp_git_commit": subprocess.check_output(
            ["git", "-C", str(ROOT / "warprec"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_hashes": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (source, model_source, loader_source)
        },
        "batch_shapes": [list(t.shape) for t in (bu, bi, bj)],
        "score_shapes": [list(actual_pos.shape), list(actual_neg.shape)],
        "broadcast_distance_shape": list((actual_pos.unsqueeze(1) - actual_neg).shape),
        "actual_batch_external_loss": float(loss(actual_pos, actual_neg).detach()),
        "actual_batch_paired_loss": float(paired(actual_pos, actual_neg).detach()),
        "toy_external_loss": current_loss,
        "toy_paired_loss": paired_loss,
        "toy_external_after_user_offsets": float(loss(pos + offset, neg + offset)),
        "toy_paired_after_user_offsets": float(paired(pos + offset, neg + offset)),
        "paired_invariant_to_user_offsets": bool(
            torch.equal(paired(pos, neg), paired(pos + offset, neg + offset))
        ),
    }
    assert audit["broadcast_distance_shape"] == [8, 8]
    assert audit["paired_invariant_to_user_offsets"]
    assert abs(audit["toy_external_after_user_offsets"] - current_loss) > 0.1
    destination = (
        ROOT / "experiments/steering/posthoc_discovery/bpr_objective_audit.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
