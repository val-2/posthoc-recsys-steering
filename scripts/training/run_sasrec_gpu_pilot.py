#!/usr/bin/env python3
"""SASRec loss pilot: WarpRec encoder/loaders/losses, CUDA training and metrics.

The thesis loop owns validation selection and equalizes the sampled embedding
penalty across losses; it does not reimplement the Transformer or any metric.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from warprec.data.dataset import Dataset
from warprec.recommenders.sequential_recommender.sasrec import SASRec

from scripts import script_path
from scripts.common import softmax_gpu_common as common
from scripts.analysis import analyze_mf_softmax_capacity as diagnostics
from scripts.common.residual_selection_rules import refinement_ticks, selections

ROOT = common.ROOT
OUT = ROOT / "experiments/steering/sasrec_gpu_pilot"
LOSSES = ("bpr", "softmax")
RUNTIME = None


def initialize():
    global RUNTIME
    plan = common.read(OUT / "plan.json")
    RUNTIME = common.gpu_runtime(plan["framework_commit"])
    if RUNTIME["commit"] != plan["framework_commit"]:
        raise ValueError("Framework differs from frozen plan")
    for name, expected in plan["sources"].items():
        if common.sha(script_path(name)) != expected:
            raise ValueError(f"Shared scientific source changed: {name}")


@lru_cache(maxsize=1)
def prepared():
    plan = common.read(OUT / "plan.json")
    frames, train = common.source_data(plan)
    columns = ["uidx", "iidx", "rating", "timestamp"]
    rename = dict(uidx="user_id", iidx="item_id")
    dataset = Dataset(
        train_data=frames["train"][columns].rename(columns=rename),
        eval_data=frames["validation"][columns].rename(columns=rename),
        rating_type="explicit",
        rating_label="rating",
        timestamp_label="timestamp",
        batch_size=128,
    )
    for key, size in zip(("user_mapping", "item_mapping"), train.shape):
        if dataset.info()[key] != dict(zip(range(size), range(size))):
            raise ValueError("WarpRec changed the frozen mapping")
    if not dataset.train_set.get_sparse().has_sorted_indices:
        raise ValueError("Sequential negative sampling requires sorted CSR indices")
    seq, lengths = dataset.train_session.get_user_history_sequences(
        list(range(train.shape[0])), plan["fixed"]["max_seq_len"]
    )
    if not lengths.gt(0).all():
        raise ValueError("This warm-start pilot requires nonempty train histories")
    rows = torch.arange(train.shape[0])[:, None].expand_as(seq)
    valid = seq.ne(train.shape[1])
    window = sparse.csr_matrix(
        (
            np.ones(int(valid.sum()), np.float32),
            (rows[valid].numpy(), seq[valid].numpy()),
        ),
        shape=train.shape,
    )
    return plan, frames, train, dataset, seq, lengths, window


def model_params(hp, loss, epochs):
    fixed = common.read(OUT / "plan.json")["fixed"]
    return dict(
        embedding_size=hp["dim"],
        n_layers=fixed["n_layers"],
        n_heads=fixed["n_heads"],
        inner_size=4 * hp["dim"],
        dropout_prob=hp["dropout"],
        attn_dropout_prob=hp["dropout"],
        # Apply the SAME sampled embedding penalty below for both losses.
        reg_weight=0.0,
        weight_decay=0.0,
        batch_size=fixed["batch_size"],
        learning_rate=hp["lr"],
        epochs=epochs,
        neg_samples=int(loss == "bpr"),
        max_seq_len=fixed["max_seq_len"],
    )


def training_objective(model, batch, loss_name, reg_weight, batch_index=0):
    """Native ranking objective and an identical embedding penalty per branch."""
    data = model.training_step(batch if loss_name == "bpr" else batch[:3], batch_index)
    penalty = reg_weight * model.reg_loss(
        model.item_embedding(batch[0]),
        model.item_embedding(batch[2]),
        model.item_embedding(batch[3]),
    )
    return data, penalty


@torch.no_grad()
def representations(model, seq, lengths):
    model.eval()
    users = torch.cat(
        [
            model(seq[i : i + 128].to("cuda"), lengths[i : i + 128].to("cuda"))
            for i in range(0, len(seq), 128)
        ]
    )
    items = model.item_embedding.weight[: model.n_items]
    if not users.isfinite().all() or not items.isfinite().all():
        raise FloatingPointError("Nonfinite encoder representations")
    return users, items


def fit(loss_name, index, smoke=False):
    plan, frames, train, data, seq, lengths, _ = prepared()
    hp = plan["settings"][index]
    directory = OUT / ("smoke" if smoke else "fits") / loss_name / f"g{index:02d}_s42"
    directory.mkdir(parents=True, exist_ok=True)
    cap = 2 if smoke else plan["fixed"]["epochs"]
    identity = dict(
        plan_sha256=common.sha(OUT / "plan.json"),
        code_sha256=common.sha(__file__),
        runtime=RUNTIME,
        loss=loss_name,
        index=index,
        epochs=cap,
    )
    complete = directory / "complete.json"
    if complete.exists():
        saved = common.read(complete)
        if saved["identity"] != identity:
            raise ValueError("Cached fit has a different specification")
        for name, expected in saved["outputs"].items():
            if common.sha(directory / name) != expected:
                raise ValueError("Cached fit output changed")
        return saved["row"]
    if (directory / "spec.json").exists() and common.read(
        directory / "spec.json"
    ) != identity:
        raise ValueError("Unfinished fit has a different specification")
    common.save(directory / "spec.json", identity)
    params = model_params(hp, loss_name, cap)
    model = SASRec(params, data.info(), seed=42).to("cuda")
    model.log = lambda *args, **kwargs: None  # Explicit loop logs below.
    optimizer = model.configure_optimizers()
    if any(group["weight_decay"] for group in optimizer.param_groups):
        raise ValueError("Unexpected optimizer weight decay")
    # Both losses receive identical prefix/target/negative and shuffle streams.
    # CE uses the sampled negative ONLY in the shared embedding penalty.
    loader = data.train_session.get_sequential_dataloader(
        max_seq_len=params["max_seq_len"],
        neg_samples=1,
        batch_size=params["batch_size"],
        seed=42,
        num_workers=0,
        pin_memory=True,
    )
    if len(loader.dataset) != len(frames["train"]) - train.shape[0]:
        raise ValueError(
            "Expected one target for every train interaction after the first"
        )
    context = common.validation_context(frames["validation"], train.shape)
    mask = common.SeenItems(train, "cuda")
    best, best_epoch, records = -float("inf"), 0, []
    started = time.monotonic()
    schedule = hashlib.sha256()
    for epoch in range(1, cap + 1):
        model.train()
        epoch_data = torch.zeros((), device="cuda")
        epoch_reg = torch.zeros_like(epoch_data)
        for batch_index, cpu_batch in enumerate(loader):
            for value in cpu_batch:
                schedule.update(value.numpy().astype("<i8", copy=False).tobytes())
            batch = tuple(value.to("cuda", non_blocking=True) for value in cpu_batch)
            optimizer.zero_grad(set_to_none=True)
            data_loss, reg = training_objective(
                model, batch, loss_name, hp["reg"], batch_index
            )
            objective = data_loss + reg
            if not objective.isfinite():
                raise FloatingPointError("Nonfinite training objective")
            objective.backward()
            optimizer.step()
            weight = len(batch[0]) / len(loader.dataset)
            epoch_data += data_loss.detach() * weight
            epoch_reg += reg.detach() * weight
        common.save(
            directory / "status.json",
            dict(
                epoch=epoch,
                cap=cap,
                best_epoch=best_epoch,
                best_validation_ndcg=best if best_epoch else None,
                seconds=time.monotonic() - started,
            ),
        )
        if epoch % 5 == 0 or epoch == cap:
            users, items = representations(model, seq, lengths)
            value = common.validation_ndcg(users, items, mask, context)
            records.append(
                dict(
                    epoch=epoch,
                    nDCG_binary=value,
                    data_loss=float(epoch_data),
                    regularization=float(epoch_reg),
                    seconds=time.monotonic() - started,
                    batch_schedule_sha256=schedule.hexdigest(),
                )
            )
            if value > best:
                best, best_epoch = value, epoch
                torch.save(
                    dict(
                        state={
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                        users=users.cpu(),
                        items=items.detach().cpu(),
                        params=params,
                        setting=hp,
                        loss=loss_name,
                        seed=42,
                        epoch=epoch,
                        validation_ndcg=value,
                    ),
                    directory / "checkpoint.pt",
                )
            pd.DataFrame(records).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            print(
                loss_name,
                index,
                epoch,
                round(value, 7),
                round(time.monotonic() - started, 1),
                flush=True,
            )
            if epoch - best_epoch >= plan["fixed"]["patience"]:
                break
    row = dict(
        loss=loss_name,
        index=index,
        validation_ndcg=best,
        best_epoch=best_epoch,
        last_epoch=epoch,
        seconds=time.monotonic() - started,
        path=str(directory.relative_to(ROOT)),
        n_parameters=sum(p.numel() for p in model.parameters()),
        **hp,
    )
    common.save(
        complete,
        dict(
            identity=identity,
            row=row,
            test_used=False,
            batch_schedule_sha256=schedule.hexdigest(),
            outputs={
                name: common.sha(directory / name)
                for name in ("checkpoint.pt", "training.tsv")
            },
        ),
    )
    del model, optimizer
    torch.cuda.empty_cache()
    return row


def search_validation(batches, items, stats):
    cache, ticks = {}, range(0, 16001, 100)
    for previous, following in ((100, 10), (10, 1), (1, None)):
        for tick in ticks:
            if tick not in cache:
                cache[tick] = dict(
                    tick=tick,
                    alpha=tick / 20000,
                    **stats.selection_metrics(diagnostics.rank(batches, items, tick)),
                )
        frame = pd.DataFrame(cache.values()).sort_values("tick")
        if following is not None:
            ticks = refinement_ticks(frame, previous, following)
    return frame, selections(frame)


@torch.no_grad()
def residual_ratios(users, items, window, observed):
    history = torch.tensor(window.toarray(), device="cuda")
    profile = (history @ items) / history.sum(1, keepdim=True)
    mask, result = common.SeenItems(observed, "cuda"), []
    for start in range(0, len(users), 128):
        ids = torch.arange(start, min(start + 128, len(users)), device="cuda")
        scores = users[ids] @ items.T
        mask.mask(scores, ids)
        top = scores.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 200 eligible candidates")
        mean = common.candidate_mean(
            top.values, items[top.indices], common.TEMPERATURES["residual"]
        )
        result.append(
            (profile[ids] - mean).norm(dim=1) / users[ids].norm(dim=1).clamp_min(1e-12)
        )
    return torch.cat(result)


@torch.no_grad()
def analyze():
    plan, frames, train, data, seq, lengths, window = prepared()
    analysis = OUT / "analysis"
    analysis.mkdir(exist_ok=True)
    selected = common.read(OUT / "selection.json")
    states, choices = {}, {}
    # Finish BOTH validation searches before opening either set of test labels.
    for loss in LOSSES:
        row = selected[loss]
        path = ROOT / row["path"]
        checkpoint = torch.load(
            path / "checkpoint.pt", map_location="cuda", weights_only=False
        )
        model = SASRec(checkpoint["params"], data.info(), seed=42).to("cuda")
        model.load_state_dict(checkpoint["state"])
        users, items = representations(model, seq, lengths)
        torch.testing.assert_close(users, checkpoint["users"], rtol=0, atol=0)
        torch.testing.assert_close(items, checkpoint["items"], rtol=0, atol=0)
        stats = diagnostics.RankingStatistics(
            frames["validation"], train, plan["partition"]
        )
        reproduced = common.validation_ndcg(
            users, items, common.SeenItems(train, "cuda"), stats.context
        )
        np.testing.assert_allclose(
            reproduced, row["validation_ndcg"], rtol=1e-12, atol=1e-12
        )
        batches = diagnostics.prepare_scoring(users, items, window, train)
        table, policies = search_validation(batches, items, stats)
        table.to_csv(analysis / f"validation_{loss}.tsv", sep="\t", index=False)
        choices[loss] = dict(
            policies=policies,
            checkpoint_sha256=common.sha(path / "checkpoint.pt"),
            baseline_validation_ndcg=reproduced,
            validation_sha256=common.sha(analysis / f"validation_{loss}.tsv"),
        )
        states[loss] = (users, items.detach().clone())
        del model
    common.save(analysis / "selections.json", dict(test_loaded=False, losses=choices))
    selection_sha = common.sha(analysis / "selections.json")
    frames, train = common.source_data(plan, test=True)
    observed = train + common.matrix(frames["validation"], train.shape)
    stats = diagnostics.RankingStatistics(frames["test"], train, plan["partition"])
    names = np.array(["niche", "intermediate", "mainstream"])
    profiles = pd.DataFrame(
        dict(user_index=np.arange(train.shape[0]), user_group=names[stats.groups.cpu()])
    )
    adapter = common.WarpRecRankingEvaluator(
        frames["train"],
        frames["test"],
        validation=frames["validation"],
        cohorts=profiles,
        partition=plan["partition"],
        cutoffs=(10, 20),
    )
    evaluator = common.GPUListEvaluator(
        frames["train"], frames["test"], frames["validation"], plan["partition"]
    )
    rows, individuals, ratio_rows, curves, stored = [], [], [], [], {}
    for loss, (users, items) in states.items():
        batches = diagnostics.prepare_scoring(users, items, window, observed)
        ratios = residual_ratios(users, items, window, observed)
        ratio_rows.append(
            pd.DataFrame(
                dict(
                    loss=loss,
                    user_index=np.arange(len(users)),
                    cohort=profiles.user_group,
                    residual_ratio=ratios.cpu().numpy(),
                )
            )
        )
        baseline_ranks = diagnostics.rank(batches, items, 0)
        baseline_values = stats.individual(baseline_ranks)
        for stage in ("baseline", "aplt", "ndcg"):
            tick = (
                0 if stage == "baseline" else choices[loss]["policies"][stage]["tick"]
            )
            ranks = diagnostics.rank(batches, items, tick)
            values = stats.individual(ranks)
            changed = 10 - (ranks[:, :10, None] == baseline_ranks[:, None, :10]).any(
                2
            ).sum(1)
            indiv = pd.DataFrame({k: v.cpu().numpy() for k, v in values.items()})
            indiv["loss"], indiv["stage"], indiv["user_index"] = (
                loss,
                stage,
                np.arange(len(users)),
            )
            indiv["ndcg_delta"] = (
                (values["ndcg"] - baseline_values["ndcg"]).cpu().numpy()
            )
            indiv["items_replaced"] = changed.cpu().numpy()
            individuals.append(indiv)
            for name, dataset in adapter.datasets.items():
                evaluator.dataset = dataset
                metrics = evaluator.evaluate(ranks)
                group = (
                    torch.ones(len(users), device="cuda", dtype=torch.bool)
                    if name == "all"
                    else torch.tensor(
                        profiles.user_group.eq(name).to_numpy(), device="cuda"
                    )
                )
                valid = group & stats.context["counts"].gt(0)
                tail_users = valid & values["tail_targets"].gt(0)
                for metric in metrics:
                    row = dict(
                        loss=loss,
                        stage=stage,
                        cohort=name,
                        alpha=tick / 20000,
                        n_users=int(valid.sum()),
                        **metric,
                    )
                    if metric["top_k"] == 10:
                        np.testing.assert_allclose(
                            metric["nDCG_binary"],
                            float(values["ndcg"][valid].mean()),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        delta = values["ndcg"][valid] - baseline_values["ndcg"][valid]
                        row.update(
                            tail_recall=float(values["tail_recall"][tail_users].mean()),
                            n_tail_users=int(tail_users.sum()),
                            personal_tv_pp=float(
                                values["personal_tv_pp"][valid].mean()
                            ),
                            arp_excess=float(values["arp_excess"][valid].mean()),
                            items_replaced=float(changed[valid].double().mean()),
                            improved_pct=100 * float(delta.gt(0).double().mean()),
                            worsened_pct=100 * float(delta.lt(0).double().mean()),
                        )
                    rows.append(row)
            stored[f"{loss}_{stage}"] = ranks.cpu().numpy().astype(np.int32)
        # Descriptive TEST curve, no selection from these points.
        evaluator.dataset = adapter.datasets["all"]
        for alpha in common.six.PROFILE:
            for metric in evaluator.evaluate(
                diagnostics.rank(batches, items, round(alpha * 20000))
            ):
                curves.append(dict(loss=loss, alpha=alpha, **metric))
    if common.sha(analysis / "selections.json") != selection_sha:
        raise ValueError("Selection changed after opening test labels")
    pd.DataFrame(rows).to_csv(analysis / "metrics.tsv", sep="\t", index=False)
    pd.concat(individuals).to_csv(analysis / "users.tsv.gz", sep="\t", index=False)
    pd.concat(ratio_rows).to_csv(
        analysis / "residual_ratios.tsv", sep="\t", index=False
    )
    pd.DataFrame(curves).to_csv(analysis / "curves.tsv", sep="\t", index=False)
    np.savez_compressed(analysis / "rankings.npz", **stored)
    common.save(
        analysis / "complete.json",
        dict(
            passed=True,
            runtime=RUNTIME,
            selection_frozen_before_test=True,
            selection_sha256=selection_sha,
            code_sha256=common.sha(__file__),
            plan_sha256=common.sha(OUT / "plan.json"),
            outputs={
                p.name: common.sha(p)
                for p in analysis.iterdir()
                if p.name != "complete.json"
            },
        ),
    )


def progress():
    fits = list((OUT / "fits").glob("*/g*/complete.json"))
    active = {}
    for status in (OUT / "fits").glob("*/g*/status.json"):
        if not (status.parent / "complete.json").exists():
            active[str(status.parent.relative_to(OUT))] = common.read(status)
    return dict(
        fits_complete=len(fits),
        fits_expected=64,
        analysis_complete=(OUT / "analysis/complete.json").exists(),
        run_complete=(OUT / "run_complete.json").exists(),
        active=active,
        failures=common.read(OUT / "failures.json")
        if (OUT / "failures.json").exists()
        else [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    if args.progress:
        import json

        print(json.dumps(progress(), indent=2))
        return
    lock = (OUT / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.monotonic()
    common.save(
        OUT / ("smoke_execution.json" if args.smoke else "execution.json"),
        dict(
            pid=os.getpid(),
            workers=args.workers,
            started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        ),
    )
    futures, failures, rows = {}, [], []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
    ) as pool:
        for index in [0] if args.smoke else range(32):
            for loss in LOSSES:
                futures[pool.submit(fit, loss, index, args.smoke)] = (loss, index)
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as error:
                import traceback

                failures.append(
                    dict(
                        job=futures[future],
                        error=repr(error),
                        traceback=traceback.format_exc(),
                    )
                )
                common.save(
                    OUT / ("smoke_failures.json" if args.smoke else "failures.json"),
                    failures,
                )
                print(failures[-1], flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} failed jobs; valid fits preserved")
    if args.smoke:
        common.save(
            OUT / "smoke_complete.json",
            dict(passed=True, rows=rows, seconds=time.monotonic() - started),
        )
        return
    table = pd.DataFrame(rows).sort_values(["loss", "index"])
    table.to_csv(OUT / "screening.tsv", sep="\t", index=False)
    selected = {
        loss: table[table.loss.eq(loss)]
        .sort_values(["validation_ndcg", "index"], ascending=[False, True])
        .iloc[0]
        .to_dict()
        for loss in LOSSES
    }
    common.save(OUT / "selection.json", selected)
    initialize()
    if not (OUT / "analysis/complete.json").exists():
        analyze()
    common.save(
        OUT / "run_complete.json",
        dict(
            passed=True,
            fits=64,
            analysis=True,
            seconds=time.monotonic() - started,
            plan_sha256=common.sha(OUT / "plan.json"),
        ),
    )


if __name__ == "__main__":
    main()
