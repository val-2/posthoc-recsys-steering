#!/usr/bin/env python3
"""Validation-selected 128/256 MF capacity pilot, using existing GPU fits only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from warprec.evaluation.metrics.bias.aplt import APLT
from warprec.evaluation.metrics.bias.arp import ARP

from scripts.common import softmax_gpu_common as common

OUT = common.ROOT / "experiments/steering/mf_softmax_capacity"
DENOMINATOR = 20000
MAX_TICK = 16000


def best_points(frame):
    return frame.sort_values(
        ["nDCG_binary", "APLT", "tick"], ascending=[False, False, True], kind="stable"
    )


class RankingStatistics:
    """WarpRec nDCG/APLT, plus thesis-specific train-history diagnostics."""

    def __init__(self, target, train, partition):
        self.context = common.validation_context(target, train.shape)
        self.target = torch.zeros(train.shape, dtype=torch.bool, device="cuda")
        self.target[target.uidx.to_numpy(), target.iidx.to_numpy()] = True
        self.train = torch.tensor(train.toarray(), device="cuda", dtype=torch.float64)
        self.counts = self.train.sum(0)
        self.tail = torch.zeros(train.shape[1], device="cuda", dtype=torch.bool)
        self.tail[partition["tail"]] = True
        self.aplt = APLT(k=10, num_users=train.shape[0], item_interactions=self.counts)
        self.aplt = self.aplt.set_dtype(torch.float64).to("cuda")
        self.aplt.set_dtype(torch.float64)
        self.aplt.long_tail = torch.tensor(partition["tail"], device="cuda")
        self.arp = ARP(k=10, num_users=train.shape[0], item_interactions=self.counts)
        self.arp = self.arp.set_dtype(torch.float64).to("cuda")
        self.arp.set_dtype(torch.float64)
        order = torch.argsort(self.counts, descending=True, stable=True)
        self.decile = torch.empty_like(order)
        for decile, ids in enumerate(torch.tensor_split(order, 10)):
            self.decile[ids] = decile
        self.history = torch.stack(
            [self.train[:, self.decile == d].sum(1) for d in range(10)], 1
        )
        self.history /= self.history.sum(1, keepdim=True)
        self.history_arp = (self.train @ self.counts) / self.train.sum(1)
        logpop = (self.train @ self.counts.log()) / self.train.sum(1)
        order = torch.argsort(logpop, stable=True)
        self.groups = torch.empty(train.shape[0], dtype=torch.long, device="cuda")
        for group, ids in enumerate(torch.tensor_split(order, 3)):
            self.groups[ids] = group

    def selection_metrics(self, rankings):
        ranks = rankings[:, :10]
        hits = self.target.gather(1, ranks).double()
        ideal = (
            torch.arange(10, device="cuda")[None, :] < self.context["counts"][:, None]
        ).double()
        ndcg = self.context["metric"].compute_scores(
            preds=hits, target=ideal, top_k_rel=hits
        )
        aplt = self.aplt.compute_scores(
            preds=hits,
            target=ideal,
            top_k_rel=hits,
            top_10_indices=ranks,
            top_10_values=torch.zeros_like(hits),
        )
        valid = self.context["counts"] > 0
        return dict(
            nDCG_binary=float(ndcg[valid].mean()), APLT=float(aplt[valid].mean())
        )

    def individual(self, rankings):
        ranks = rankings[:, :10]
        hits = self.target.gather(1, ranks)
        ideal = (
            torch.arange(10, device="cuda")[None, :] < self.context["counts"][:, None]
        ).double()
        ndcg = self.context["metric"].compute_scores(
            preds=hits.double(), target=ideal, top_k_rel=hits.double()
        )
        tail_count = (self.target & self.tail[None, :]).sum(1)
        tail_recall = (hits & self.tail[ranks]).sum(1).double() / tail_count
        exposure = torch.stack(
            [(self.decile[ranks] == d).double().mean(1) for d in range(10)], 1
        )
        blocks = dict(
            top_10_indices=ranks,
            top_10_values=torch.zeros_like(hits, dtype=torch.float64),
        )
        arp = self.arp.compute_scores(
            preds=hits, target=ideal, top_k_rel=hits, **blocks
        )
        aplt = self.aplt.compute_scores(
            preds=hits, target=ideal, top_k_rel=hits, **blocks
        )
        return dict(
            ndcg=ndcg,
            tail_recall=tail_recall,
            tail_targets=tail_count,
            aplt=aplt,
            arp=arp,
            arp_excess=arp - self.history_arp,
            personal_tv_pp=50 * (exposure - self.history).abs().sum(1),
            user_group=self.groups,
        )


@torch.no_grad()
def prepare_scoring(users, items, train, observed):
    """Keep the exact batch size and arithmetic of the published GPU curves."""
    device = users.device
    history = torch.sparse_csr_tensor(
        torch.tensor(train.indptr, device=device),
        torch.tensor(train.indices, dtype=torch.long, device=device),
        torch.ones(train.nnz, device=device),
        size=train.shape,
    )
    profile = (
        torch.sparse.mm(history, items)
        / torch.tensor(np.diff(train.indptr), device=device)[:, None]
    )
    mask = common.SeenItems(observed, device)
    batches = []
    for start in range(0, len(users), 128):
        ids = torch.arange(start, min(start + 128, len(users)), device=device)
        base = users[ids] @ items.T
        mask.mask(base, ids)
        top = base.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 200 eligible candidates")
        mean = common.candidate_mean(
            top.values, items[top.indices], common.TEMPERATURES["residual"]
        )
        step = common.six.discovery.unit_step(profile[ids] - mean, users[ids])
        batches.append((base, step))
    return batches


@torch.no_grad()
def rank(batches, items, tick):
    alpha = tick / DENOMINATOR
    return torch.cat(
        [
            (base if tick == 0 else base + (alpha * step) @ items.T).topk(20).indices
            for base, step in batches
        ]
    )


def search(batches, items, statistics):
    cache = {}
    ticks = range(0, MAX_TICK + 1, 100)
    for step, next_step in ((100, 10), (10, 1), (1, None)):
        for tick in sorted(set(ticks) - cache.keys()):
            cache[tick] = dict(
                tick=tick,
                alpha=tick / DENOMINATOR,
                **statistics.selection_metrics(rank(batches, items, tick)),
            )
        frame = pd.DataFrame(cache.values()).sort_values("tick")
        print("validation", step, "points", len(frame), flush=True)
        if next_step is not None:
            ticks = {
                t
                for tick in best_points(frame).tick.head(5)
                for t in range(
                    max(0, int(tick) - step),
                    min(MAX_TICK, int(tick) + step) + 1,
                    next_step,
                )
            }
    return frame, best_points(frame).iloc[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "run")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = common.gpu_runtime()
    plan = next(
        p
        for p in common.read(common.OUT / "plans.json")
        if (p["group"], p["model"]) == ("ml100k_temporal", "mf_softmax")
    )
    screening_path = common.OUT / "groups/ml100k_temporal/mf_softmax/screening.tsv"
    screening = pd.read_csv(screening_path, sep="\t")
    if len(screening) != 32 or set(screening.seed) != {42}:
        raise ValueError("Expected frozen seed42 grid32 screening")
    winners = (
        screening.sort_values(["validation_ndcg", "index"], ascending=[False, True])
        .groupby("dim")
        .head(1)
    )
    frames, train = common.source_data(plan)
    stats = RankingStatistics(frames["validation"], train, plan["partition"])
    selections, states, sources = (
        {},
        {},
        {str(screening_path): common.sha(screening_path)},
    )
    for winner in winners.sort_values("dim").itertuples(index=False):
        directory = common.ROOT / winner.path
        checkpoint = directory / "checkpoint.pt"
        audit = common.read(directory / "complete.json")
        if common.sha(checkpoint) != audit["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from original fit audit")
        for path in (checkpoint, directory / "complete.json"):
            sources[str(path.relative_to(common.ROOT))] = common.sha(path)
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        if state["setting"] != plan["settings"][winner.index] or state["seed"] != 42:
            raise ValueError("Checkpoint metadata differs")
        reproduced = common.validation_ndcg(
            state["users"],
            state["items"],
            common.SeenItems(train, "cuda"),
            stats.context,
        )
        np.testing.assert_allclose(
            reproduced, winner.validation_ndcg, rtol=1e-12, atol=1e-12
        )
        batches = prepare_scoring(state["users"], state["items"], train, train)
        frame, selected = search(batches, state["items"], stats)
        frame.to_csv(
            args.output / f"validation_d{winner.dim}.tsv", sep="\t", index=False
        )
        selections[str(winner.dim)] = dict(
            index=winner.index,
            setting=state["setting"],
            checkpoint_epoch=state["epoch"],
            training_validation_ndcg=reproduced,
            tick=int(selected.tick),
            alpha=float(selected.alpha),
            validation_ndcg=float(selected.nDCG_binary),
            validation_aplt=float(selected.APLT),
            baseline_validation=frame[frame.tick.eq(0)].iloc[0].to_dict(),
        )
        states[winner.dim] = state
    selection_path = args.output / "selections.json"
    common.save(selection_path, dict(test_loaded=False, policies=selections))
    selection_sha = common.sha(selection_path)
    # Only now open test labels; neither dimension nor alpha can respond to them.
    frames, train = common.source_data(plan, test=True)
    observed = train + common.matrix(frames["validation"], train.shape)
    stats = RankingStatistics(frames["test"], train, plan["partition"])
    evaluator = common.GPUListEvaluator(
        frames["train"], frames["test"], frames["validation"], plan["partition"]
    )
    rows, individuals, stored = [], [], {}
    for dim, state in sorted(states.items()):
        batches = prepare_scoring(state["users"], state["items"], train, observed)
        for stage, tick in (("before", 0), ("after", selections[str(dim)]["tick"])):
            ranks = rank(batches, state["items"], tick)
            metrics = next(r for r in evaluator.evaluate(ranks) if r["top_k"] == 10)
            values = stats.individual(ranks)
            valid = stats.context["counts"] > 0
            np.testing.assert_allclose(
                float(values["ndcg"][valid].mean()),
                metrics["nDCG_binary"],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                float(values["aplt"][valid].mean()),
                metrics["APLT"],
                rtol=1e-12,
                atol=1e-12,
            )
            users = pd.DataFrame({k: v.cpu().numpy() for k, v in values.items()})
            users["user_index"] = np.arange(len(users))
            users["dim"], users["stage"] = dim, stage
            individuals.append(users)
            for name, selected_users in [
                ("all", valid),
                *[
                    (n, valid & stats.groups.eq(i))
                    for i, n in enumerate(("niche", "intermediate", "mainstream"))
                ],
            ]:
                tail_users = selected_users & values["tail_targets"].gt(0)
                row = dict(
                    dim=dim,
                    stage=stage,
                    cohort=name,
                    alpha=tick / DENOMINATOR,
                    n_users=int(selected_users.sum()),
                    n_tail_users=int(tail_users.sum()),
                    nDCG_binary=float(values["ndcg"][selected_users].mean()),
                    APLT=float(values["aplt"][selected_users].mean()),
                    ARP=float(values["arp"][selected_users].mean()),
                    tail_recall=float(values["tail_recall"][tail_users].mean()),
                    arp_excess=float(values["arp_excess"][selected_users].mean()),
                    personal_tv_pp=float(
                        values["personal_tv_pp"][selected_users].mean()
                    ),
                )
                if name == "all":
                    row.update(metrics)
                rows.append(row)
            stored[f"d{dim}_{stage}"] = ranks.cpu().numpy().astype(np.int32)
    pd.DataFrame(rows).to_csv(args.output / "metrics.tsv", sep="\t", index=False)
    pd.concat(individuals).to_csv(args.output / "users.tsv.gz", sep="\t", index=False)
    np.savez_compressed(args.output / "rankings.npz", **stored)
    if common.sha(selection_path) != selection_sha:
        raise ValueError("Selection changed after test access")
    for name, expected in sources.items():
        if common.sha(common.ROOT / name) != expected:
            raise ValueError("Source changed during analysis")
    common.save(
        args.output / "verification.json",
        dict(
            passed=True,
            runtime=runtime,
            source_sha256=sources,
            split_sha256=plan["inputs"],
            selection_sha256=selection_sha,
            code_sha256={
                Path(__file__).name: common.sha(__file__),
                Path(common.__file__).name: common.sha(common.__file__),
            },
            selections_frozen_before_test=True,
            new_training=False,
            dimensions=[128, 256],
            seed=42,
            full_evaluator_agrees=True,
            outputs={p.name: common.sha(p) for p in args.output.iterdir()},
        ),
    )
    print(
        pd.DataFrame(rows).query("cohort == 'all'").to_string(index=False), flush=True
    )


if __name__ == "__main__":
    with torch.no_grad():
        main()
