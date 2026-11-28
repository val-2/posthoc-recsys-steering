#!/usr/bin/env python3
"""Backbone tuning on validation and replication over five seeds.

BPR uses paired mini-batches. LightGCN uses the published normalized graph
propagation and layer average, with one full-batch gradient update per epoch so
that the graph is not recomputed at every mini-batch on CPU. This optimization
therefore differs from the one in the LightGCN paper.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn

from scripts.steering import run_posthoc_discovery as old

OUT = old.ROOT / "experiments/steering/publication_study/backbones"
SEEDS = (42, 123, 2026, 7, 99)
BPR_GRID = (
    {"dim": 64, "lr": 0.001, "reg": 0.001, "negative": "uniform"},
    {"dim": 64, "lr": 0.003, "reg": 0.001, "negative": "uniform"},
    {"dim": 64, "lr": 0.001, "reg": 0.0001, "negative": "uniform"},
    {"dim": 64, "lr": 0.003, "reg": 0.0001, "negative": "uniform"},
    {"dim": 32, "lr": 0.001, "reg": 0.001, "negative": "uniform"},
    {"dim": 32, "lr": 0.003, "reg": 0.0001, "negative": "uniform"},
    {"dim": 64, "lr": 0.001, "reg": 0.001, "negative": "pop075"},
)
GCN_GRID = tuple(
    {"dim": 64, "lr": lr, "reg": 0.0001, "negative": "uniform", "layers": 2}
    for lr in (0.01, 0.03)
)


def graph_matrix(seen):
    nu, ni = seen.shape
    coo = seen.tocoo()
    du = np.asarray(seen.sum(1)).ravel()
    di = np.asarray(seen.sum(0)).ravel()
    values = 1 / np.sqrt(du[coo.row] * di[coo.col])
    row = np.r_[coo.row, coo.col + nu]
    col = np.r_[coo.col + nu, coo.row]
    mat = sparse.csr_matrix(
        (np.r_[values, values], (row, col)), shape=(nu + ni, nu + ni)
    )
    return torch.sparse_csr_tensor(
        torch.from_numpy(mat.indptr.astype(np.int64)),
        torch.from_numpy(mat.indices.astype(np.int64)),
        torch.from_numpy(mat.data).float(),
        size=mat.shape,
    )


def propagate(users, items, graph, layers):
    value = torch.cat([users, items])
    total = value
    for _ in range(layers):
        value = torch.sparse.mm(graph, value)
        total = total + value
    final = total / (layers + 1)
    return final[: len(users)], final[len(users) :]


def validation_score(users, items, seen, context):
    # Own the NumPy buffer: SciPy's advanced-index broadcast adjusts WRITEABLE.
    recs = old.ranks(users, items, seen)[context["valid"], :10].numpy().copy()
    rows = np.repeat(np.arange(len(recs))[:, None], 10, axis=1)
    value = context["target"][rows, recs]
    hits = (value.toarray() if sparse.issparse(value) else np.asarray(value)).reshape(
        recs.shape
    ) > 0
    return float(np.mean((hits @ context["discounts"]) / context["binary_idcg"]))


def negative_samples(rng, us, seen, prob=None):
    neg = (
        rng.integers(0, seen.shape[1], len(us))
        if prob is None
        else rng.choice(seen.shape[1], len(us), p=prob)
    )
    bad = np.asarray(seen[us, neg]).ravel() > 0
    while bad.any():
        neg[bad] = (
            rng.integers(0, seen.shape[1], int(bad.sum()))
            if prob is None
            else rng.choice(seen.shape[1], int(bad.sum()), p=prob)
        )
        bad = np.asarray(seen[us, neg]).ravel() > 0
    return neg


def warprec_losses():
    """WarpRec's BPR loss and L2 penalty. The import happens when a fit starts,
    because the main environment, which imports this module, has no WarpRec."""
    from warprec.recommenders.losses import BPRLoss, EmbLoss

    return BPRLoss(), EmbLoss("mean")


def mf_batch_loss(losses, reg, ue, pe, ne):
    """BPR loss of one mini-batch of triples plus its L2 penalty."""
    bpr, l2 = losses
    return bpr((ue * pe).sum(1), (ue * ne).sum(1)) + reg * l2(ue, pe, ne)


def lightgcn_epoch_backward(
    losses, reg, um, im, graph, layers, us, ps, ns, chunk_size=8192
):
    """Accumulate the gradient of the whole epoch and return its loss.

    BPR is computed on the propagated embeddings and L2 on the layer-0
    embeddings. Each chunk is weighted by its share of the triples, so the sum
    is the loss of a single batch holding all of them.
    """
    bpr, l2 = losses
    eu, ei = propagate(um.weight, im.weight, graph, layers)
    live = torch.cat([eu, ei])
    leaf = live.detach().requires_grad_(True)
    total = 0.0
    for begin in range(0, len(us), chunk_size):
        u, p, n = (
            torch.from_numpy(x[begin : begin + chunk_size]) for x in (us, ps, ns)
        )
        share = len(u) / len(us)
        pos = (leaf[u] * leaf[len(eu) + p]).sum(1)
        neg = (leaf[u] * leaf[len(eu) + n]).sum(1)
        loss = (bpr(pos, neg) + reg * l2(um(u), im(p), im(n))) * share
        loss.backward()
        total += float(loss.detach())
    live.backward(leaf.grad)
    return total


def train(
    source, model, setting, index, seed, max_epochs, *, output_root=None, prepared=None
):
    name = f"{source.name}_tuned_{model}_g{index}_s{seed}"
    out = (OUT if output_root is None else Path(output_root)) / name
    out.mkdir(parents=True, exist_ok=True)
    hp = {
        **setting,
        "model": model,
        "seed": seed,
        "max_epochs": max_epochs,
        "source": source.name,
        "source_checkpoint": old.digest(source / "checkpoint.pt")
        if (source / "checkpoint.pt").exists()
        else None,
        "optimizer": "Adam",
        "gcn_optimizer_schedule": "one exact full-batch gradient per epoch",
    }
    if prepared is not None:
        prepared.check_source(source, model)
        hp["cpu_optimizations"] = (
            "cached train/validation/graph/masks; one topk per batch"
        )
    if (out / "checkpoint.pt").exists() and (out / "training_selection.json").exists():
        previous = json.loads((out / "hyperparameters.json").read_text())
        if previous != hp:
            raise ValueError("Existing backbone has different settings")
        return out, json.loads((out / "training_selection.json").read_text())[
            "validation_ndcg"
        ]
    original = json.loads((source / "manifest.json").read_text())
    manifest = copy.deepcopy(original)
    manifest.update(
        model=model,
        seed=seed,
        epochs=max_epochs,
        embedding_dim=setting["dim"],
        learning_rate=setting["lr"],
        reg_weight=setting["reg"],
        objective="paired",
        negative_sampler=setting["negative"],
        source_run=source.name,
    )
    old.save_json(out / "manifest.json", manifest)
    old.save_json(out / "hyperparameters.json", hp)
    for split in ("train", "validation", "test"):
        link = out / f"{split}.tsv"
        if not link.exists():
            os.symlink(os.path.relpath(source / f"{split}.tsv", out), link)
    if prepared is None:
        _, frame, seen = old.load_train(out)
        val = pd.read_csv(out / "validation.tsv", sep="\t")
        context = old.sparse_eval_context(val, *seen.shape, top_k=10)
    else:
        frame, seen, context = prepared.frame, prepared.seen, prepared.context
    losses = warprec_losses()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    um = nn.Embedding(seen.shape[0], setting["dim"])
    im = nn.Embedding(seen.shape[1], setting["dim"])
    nn.init.xavier_normal_(um.weight)
    nn.init.xavier_normal_(im.weight)
    optimizer = torch.optim.Adam([um.weight, im.weight], lr=setting["lr"])
    graph = (
        (prepared.graph if prepared is not None else graph_matrix(seen))
        if model == "lightgcn"
        else None
    )
    prob = (
        np.asarray(seen.sum(0)).ravel().astype(float) ** 0.75
        if setting["negative"] == "pop075"
        else None
    )
    if prob is not None:
        prob /= prob.sum()
    uu = frame.uidx.to_numpy()
    ii = frame.iidx.to_numpy()
    best = -np.inf
    best_epoch = 0
    state = None
    history = []
    start = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(frame))
        us = uu[order]
        ps = ii[order]
        ns = negative_samples(rng, us, seen, prob)
        loss_sum = 0.0
        if model == "lightgcn":
            optimizer.zero_grad(set_to_none=True)
            loss_sum = lightgcn_epoch_backward(
                losses, setting["reg"], um, im, graph, setting["layers"], us, ps, ns
            )
            optimizer.step()
        else:
            for begin in range(0, len(frame), 2048):
                u, p, n = (
                    torch.from_numpy(x[begin : begin + 2048]) for x in (us, ps, ns)
                )
                loss = mf_batch_loss(losses, setting["reg"], um(u), im(p), im(n))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite BPR training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(u) / len(frame)
        if epoch % 5 == 0 or epoch == max_epochs:
            with torch.no_grad():
                eu, ei = (
                    propagate(um.weight, im.weight, graph, setting["layers"])
                    if graph is not None
                    else (um.weight, im.weight)
                )
                score = (
                    validation_score(eu, ei, seen, context)
                    if prepared is None
                    else prepared.validation_score(eu, ei)
                )
            if not np.isfinite(score):
                raise FloatingPointError("Non-finite validation nDCG")
            history.append(
                {
                    "epoch": epoch,
                    "validation_ndcg": score,
                    "training_loss": loss_sum,
                    "seconds": time.monotonic() - start,
                }
            )
            if output_root is not None:
                pd.DataFrame(history).to_csv(
                    out / "training.tsv", sep="\t", index=False
                )
            if score > best:
                best = score
                best_epoch = epoch
                state = {
                    "users": eu.detach().clone(),
                    "items": ei.detach().clone(),
                    "epoch": epoch,
                    "validation_ndcg": score,
                    "objective": "paired",
                    "manifest": manifest,
                    "user_parameters": um.weight.detach().clone(),
                    "item_parameters": im.weight.detach().clone(),
                }
            if epoch % 50 == 0:
                print(
                    model,
                    source.name,
                    "g",
                    index,
                    "seed",
                    seed,
                    "epoch",
                    epoch,
                    "val",
                    round(score, 6),
                    flush=True,
                )
            if epoch >= setting.get(
                "min_epochs", 0
            ) and epoch - best_epoch >= setting.get("patience", 60):
                break
    if state is None:
        raise RuntimeError("No valid checkpoint")
    pd.DataFrame(history).to_csv(out / "training.tsv", sep="\t", index=False)
    torch.save(state, out / "checkpoint.pt")
    old.save_json(
        out / "training_selection.json",
        {
            "epoch": best_epoch,
            "validation_ndcg": best,
            "checkpoint_sha256": old.digest(out / "checkpoint.pt"),
            "test_used": False,
            "seconds": time.monotonic() - start,
            "trainer": "paired reference " + model,
        },
    )
    print("TRAINED", name, "best", round(best, 6), "epoch", best_epoch, flush=True)
    return out, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--model", choices=("bpr", "lightgcn"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    grid = BPR_GRID if args.model == "bpr" else GCN_GRID
    for name in args.source:
        source = Path(name) if Path(name).is_absolute() else old.OUT / name
        max_epochs = 300 if args.model == "lightgcn" or "100k" in source.name else 150
        spec = {
            "model": args.model,
            "grid": list(grid),
            "seeds": args.seeds,
            "max_epochs": max_epochs,
            "checkpoint_metric": "validation binary nDCG@10",
            "test_for_tuning": False,
        }
        old.save_json(OUT / f"{source.name}_{args.model}_plan.json", spec)
        rows = []
        for i, hp in enumerate(grid):
            path, score = train(source, args.model, hp, i, 42, max_epochs)
            rows.append(
                {"grid_index": i, "path": str(path), "validation_ndcg": score, **hp}
            )
        winner = max(rows, key=lambda x: x["validation_ndcg"])
        i = winner["grid_index"]
        old.save_json(
            OUT / f"{source.name}_{args.model}_selection.json",
            {"winner": winner, "all_candidates": rows, "test_used": False},
        )
        completed = [winner["path"]]
        for seed in args.seeds:
            if seed == 42:
                continue
            path, _ = train(source, args.model, grid[i], i, seed, max_epochs)
            completed.append(str(path))
        old.save_json(
            OUT / f"{source.name}_{args.model}_replicas.json",
            {"runs": completed, "hyperparameters": grid[i]},
        )


if __name__ == "__main__":
    main()
