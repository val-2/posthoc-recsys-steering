"""Cache only invariant CPU inputs; preserve the reference training arithmetic.

One instance per sequential search worker reuses parsing, graph, validation
targets and mask coordinates. Loss, optimizer, sampling RNG and batch sizes are
unchanged. Test data are never read here.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.training import train_publication_backbones as reference


class PreparedData:
    def __init__(self, source: Path, model: str):
        self.source, self.model = source.resolve(), model
        self.manifest, self.frame, self.seen = reference.old.load_train(source)
        validation = pd.read_csv(source / "validation.tsv", sep="\t")
        self.context = reference.old.sparse_eval_context(
            validation, *self.seen.shape, top_k=10
        )
        self.graph = reference.graph_matrix(self.seen) if model == "lightgcn" else None
        self.masks = []
        for start in range(0, self.seen.shape[0], 256):
            coo = self.seen[start : start + 256].tocoo()
            self.masks.append(
                (
                    torch.from_numpy(coo.row.astype(np.int64)),
                    torch.from_numpy(coo.col.astype(np.int64)),
                )
            )
        n = len(self.context["valid"])
        self.rows = np.repeat(np.arange(n)[:, None], 10, axis=1)

    def check_source(self, source: Path, model: str) -> None:
        if source.resolve() != self.source or model != self.model:
            raise ValueError("CPU cache belongs to a different source or backbone")

    def rankings(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        if users.device.type != "cpu" or items.device.type != "cpu":
            raise ValueError("This experiment is CPU-only")
        result = []
        for batch, start in enumerate(range(0, len(users), 256)):
            scores = users[start : start + 256] @ items.T
            scores[self.masks[batch]] = -torch.inf
            top = scores.topk(20)
            if not torch.isfinite(top.values).all():
                raise ValueError("Not enough finite recommendations")
            result.append(top.indices)
        return torch.cat(result)

    def validation_score(self, users: torch.Tensor, items: torch.Tensor) -> float:
        recs = self.rankings(users, items)[self.context["valid"], :10].numpy().copy()
        values = self.context["target"][self.rows, recs]
        hits = (
            values.toarray()
            if reference.sparse.issparse(values)
            else np.asarray(values)
        ).reshape(recs.shape) > 0
        return float(
            np.mean((hits @ self.context["discounts"]) / self.context["binary_idcg"])
        )
