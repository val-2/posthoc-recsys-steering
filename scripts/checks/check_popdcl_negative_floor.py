"""Matched CPU control for the missing negative-score floor in WarpRec PopDCL.

Only this one formula difference is changed. Same initial weights, interaction
minibatches, optimizer, regularizer, validation schedule and scoring. This is a
mechanism check on ML100K, not a new baseline or hyperparameter search.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import hashlib
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from warprec.data.dataset import Dataset
from warprec.recommenders.collaborative_filtering_recommender.graph_based.popdcl import (
    PopDCL,
)

from scripts.checks.audit_popdcl import OLD, OUT, authors_method
from scripts.common import softmax_gpu_common as common


class AuthorsNegativeFloor(PopDCL):
    """Use the official negative-logit clamp in a stable algebraic form."""

    def _compute_popdcl_loss(self, user_emb, item_emb_batch, user_idx, pos_item_idx):
        scores = user_emb @ item_emb_batch.T
        positive = scores.diag()
        negative_mean = (scores.sum(1) - positive) / max(len(scores) - 1, 1)
        mplus = torch.sigmoid(
            self.item_pop[pos_item_idx]
            / self.user_pop_sum[user_idx].clamp_min(1.0)
            * negative_mean
        )
        omega = self.omega_plus[user_idx, None]
        minus = (
            omega
            / (1 - omega)
            * torch.exp((positive[:, None] - scores) / self.temperature)
        )
        logits = (scores.clamp_min(1e-7) - minus) / self.temperature
        logits = logits.masked_fill(
            torch.eye(len(scores), device=scores.device, dtype=torch.bool), -torch.inf
        )
        pos = (positive - mplus) / self.temperature
        return (torch.logsumexp(torch.cat([pos[:, None], logits], 1), 1) - pos).mean()


def fit(condition, frames, train, params, checkpoint_every=5):
    directory = OUT / "negative_floor_control" / condition
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "complete.json").exists():
        raise RuntimeError("Control already completed; inspect before rerunning")
    columns = ["uidx", "iidx", "rating"]
    rename = dict(uidx="user_id", iidx="item_id")
    data = Dataset(
        train_data=frames["train"][columns].assign(rating=1.0).rename(columns=rename),
        eval_data=frames["validation"][columns].rename(columns=rename),
        rating_type="explicit",
        rating_label="rating",
    )
    assert (data.train_set.get_sparse() != train).nnz == 0
    cls = PopDCL if condition == "native" else AuthorsNegativeFloor
    model = cls(params, data.info(), interactions=data.train_set, seed=42).to("cpu")
    initial = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    optimizer = model.configure_optimizers()
    loader = model.get_dataloader(data.train_set, None, seed=42, num_workers=0)
    context = common.validation_context(frames["validation"], train.shape, device="cpu")
    mask = common.SeenItems(train, "cpu")
    history, best, best_epoch = [], -np.inf, 0
    started = time.monotonic()
    for epoch in range(1, 301):
        model.train()
        total = 0.0
        for b, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_step(batch, b)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(
                p.grad is None or p.grad.isfinite().all() for p in model.parameters()
            )
            optimizer.step()
            total += float(loss.detach()) * len(batch[0]) / train.nnz
        if epoch % checkpoint_every == 0:
            model.eval()
            with torch.no_grad():
                u, i = model.forward()
                i = i[: train.shape[1]]
                val = common.validation_ndcg(
                    F.normalize(u, dim=1), F.normalize(i, dim=1), mask, context
                )
            history.append(
                dict(
                    epoch=epoch,
                    training_loss=total,
                    validation_ndcg=val,
                    seconds=time.monotonic() - started,
                    updates=epoch * len(loader),
                )
            )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            if val > best:
                best, best_epoch = val, epoch
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        params=params,
                        epoch=epoch,
                        validation_ndcg=val,
                    ),
                    directory / "checkpoint.pt",
                )
            print(
                condition,
                epoch,
                val,
                "seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )
            if epoch - best_epoch >= 60:
                break
    result = dict(
        passed=True,
        condition=condition,
        device="cpu",
        seed=42,
        initial_weights_sha256=initial,
        best_validation_ndcg=float(best),
        best_epoch=best_epoch,
        last_epoch=epoch,
        updates=epoch * len(loader),
        test_used=False,
        seconds=time.monotonic() - started,
        files={
            p.name: common.sha(p)
            for p in [directory / "training.tsv", directory / "checkpoint.pt"]
        },
    )
    common.save(directory / "complete.json", result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=["native", "authors_negative_floor"])
    args = parser.parse_args()
    manifest = common.read(OLD / "plan.json")
    plan = dict(next(p for p in manifest["plans"] if p["group"] == "ml100k_temporal"))
    plan["source"] = plan["source"].split("/workspace/", 1)[-1]
    frames, train = common.source_data(plan)
    params = {
        k: manifest["popdcl"][k]
        for k in (
            "embedding_size",
            "n_layers",
            "learning_rate",
            "reg_weight",
            "batch_size",
            "epochs",
        )
    }
    params["temperature"] = 0.27
    fit(args.condition, frames, train, params)
