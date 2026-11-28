"""One CPU validation control aligned with the official PopDCL core.

Reuses WarpRec graph, loss plumbing, regularization and Adam. The explicit
differences are last-layer output, normal(.1) initialization, user-uniform
positive sampling, the official omega and negative floor, and dot scoring.
Thesis split, tau=.27, cap and validation selection remain fixed: this is not
a replication of the paper's datasets or full 1600-epoch default protocol.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import hashlib
import random
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from warprec.data.dataset import Dataset

from scripts.checks.check_popdcl_negative_floor import AuthorsNegativeFloor
from scripts.checks.audit_popdcl import OLD, OUT
from scripts.common import softmax_gpu_common as common


class AuthorsCore(AuthorsNegativeFloor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.omega_plus.copy_((self.user_pop_sum - 1) / (self.user_pop.sum() - 1))
        # The authors' constructor uses normal std=.1 despite Xavier in paper.
        torch.nn.init.normal_(self.user_embedding.weight, std=0.1)
        torch.nn.init.normal_(self.item_embedding.weight, std=0.1)
        with torch.no_grad():
            self.item_embedding.weight[-1].zero_()

    def forward(self):
        current = self.get_ego_embeddings(self.user_embedding, self.item_embedding)
        for _ in range(self.n_layers):
            current = self.adj.matmul(current)
        return current.split([self.n_users, self.n_items + 1])


class AuthorsPairs(TorchDataset):
    def __init__(self, train):
        self.train = train

    def __len__(self):
        return self.train.nnz

    def __getitem__(self, index):
        user = index % self.train.shape[0]
        item = random.choice(self.train[user].indices)
        return user, int(item), 0  # Native loss ignores the third column.


def run():
    directory = OUT / "authors_core_control"
    directory.mkdir(exist_ok=True)
    if (directory / "complete.json").exists():
        raise RuntimeError("Control already complete; inspect before rerunning")
    manifest = common.read(OLD / "plan.json")
    plan = dict(next(p for p in manifest["plans"] if p["group"] == "ml100k_temporal"))
    plan["source"] = plan["source"].split("/workspace/", 1)[-1]
    frames, train = common.source_data(plan)
    rename = dict(uidx="user_id", iidx="item_id")
    cols = ["uidx", "iidx", "rating"]
    data = Dataset(
        train_data=frames["train"][cols].assign(rating=1.0).rename(columns=rename),
        eval_data=frames["validation"][cols].rename(columns=rename),
        rating_type="explicit",
        rating_label="rating",
    )
    assert (data.train_set.get_sparse() != train).nnz == 0
    config = manifest["popdcl"]
    params = {
        k: config[k]
        for k in ("embedding_size", "n_layers", "learning_rate", "batch_size", "epochs")
    }
    # Official lambda multiplies .5/B * sum of squared initial embeddings.
    params.update(reg_weight=1e-5, temperature=0.27)
    model = AuthorsCore(params, data.info(), interactions=data.train_set, seed=42)
    random.seed(42)
    loader = DataLoader(
        AuthorsPairs(train),
        batch_size=2048,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(42),
        num_workers=0,
    )
    optimizer = model.configure_optimizers()
    context = common.validation_context(frames["validation"], train.shape, device="cpu")
    seen = common.SeenItems(train, "cpu")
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
            total += float(loss.detach()) / len(loader)
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                u, i = model.forward()
                val = common.validation_ndcg(u, i[: train.shape[1]], seen, context)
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
                "authors_core",
                epoch,
                val,
                "seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )
            if epoch - best_epoch >= 60:
                break
    common.save(
        directory / "complete.json",
        dict(
            passed=True,
            seed=42,
            device="cpu",
            test_used=False,
            best_validation_ndcg=best,
            best_epoch=best_epoch,
            last_epoch=epoch,
            updates=epoch * len(loader),
            seconds=time.monotonic() - started,
            params=params,
            files={
                p.name: common.sha(p)
                for p in [directory / "training.tsv", directory / "checkpoint.pt"]
            },
            limitation="Single-seed core alignment, same thesis cap/selection; not full paper replication",
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")
    run()
