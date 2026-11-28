#!/usr/bin/env python3
"""Nine-group softmax extension with the report's grid32 and validation protocol.

The experimental loop preserves MF minibatches and one exact full-batch
LightGCN update per epoch. WarpRec owns encoders, objective and final metrics.
Every scientific tensor operation runs on CUDA; loading/sampling/I/O use CPU.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import gc
import hashlib
import multiprocessing
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch
from warprec.data.dataset import Dataset
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.mf_softmax import (
    MFSoftmax,
)
from warprec.recommenders.collaborative_filtering_recommender.graph_based.lightgcn_softmax import (
    LightGCNSoftmax,
)

from scripts.training import train_publication_backbones as sampling
from scripts.common import softmax_gpu_common as common
from scripts.common.softmax_gpu_common import OUT, ROOT, SEEDS, sha, save, read

RUNTIME = None


def initialize():
    global RUNTIME
    RUNTIME = common.gpu_runtime()
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")


@lru_cache(maxsize=2)
def prepared(group, model):
    plan = next(
        p
        for p in read(OUT / "plans.json")
        if (p["group"], p["model"]) == (group, model)
    )
    frames, seen = common.source_data(plan)
    columns = ["uidx", "iidx", "rating"]
    data = Dataset(
        train_data=frames["train"][columns].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        ),
        eval_data=frames["validation"][columns].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        ),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    for key, size in zip(("user_mapping", "item_mapping"), seen.shape):
        if data.info()[key] != dict(zip(range(size), range(size))):
            raise ValueError("WarpRec changed mapping")
    return (
        plan,
        frames,
        seen,
        data,
        common.SeenItems(seen, "cuda"),
        common.validation_context(frames["validation"], seen.shape),
    )


def fit_directory(group, model, index, seed, smoke=False):
    return (
        OUT / ("smoke" if smoke else "fits") / group / model / f"g{index:02d}_s{seed}"
    )


def fit(group, model_name, index, seed, smoke=False):
    plan, frames, seen, data, mask, context = prepared(group, model_name)
    hp = plan["settings"][index]
    directory = fit_directory(group, model_name, index, seed, smoke)
    directory.mkdir(parents=True, exist_ok=True)
    epochs = 2 if smoke else plan["epochs"]
    spec = dict(
        plan_sha256=sha(OUT / "plans.json"),
        setting=hp,
        seed=seed,
        epochs=epochs,
        runtime=RUNTIME,
        training_code_sha256=sha(__file__),
        common_code_sha256=sha(common.__file__),
    )
    complete = directory / "complete.json"
    if complete.exists():
        previous = read(complete)
        if previous["spec"] != spec or previous["checkpoint_sha256"] != sha(
            directory / "checkpoint.pt"
        ):
            raise ValueError("Existing fit differs in source, runtime or checkpoint")
        return previous["row"]
    if (directory / "spec.json").exists() and read(directory / "spec.json") != spec:
        raise ValueError("Unfinished fit uses a different specification")
    save(directory / "spec.json", spec)
    params = dict(
        embedding_size=hp["dim"],
        learning_rate=hp["lr"],
        reg_weight=hp["reg"],
        batch_size=2048,
        epochs=epochs,
    )
    if model_name == "lightgcn_softmax":
        params["n_layers"] = hp["layers"]
    cls = MFSoftmax if model_name == "mf_softmax" else LightGCNSoftmax
    kwargs = (
        dict(interactions=data.train_set) if model_name == "lightgcn_softmax" else {}
    )
    model = cls(params, data.info(), seed=seed, **kwargs).to("cuda")
    optimizer = model.configure_optimizers()
    if any(p["weight_decay"] for p in optimizer.param_groups):
        raise ValueError("Extra weight decay")
    # The historical vectorized uniform sampler and its single per-seed stream
    # are retained, including the order in which shuffle consumes random draws.
    rng = np.random.default_rng(seed)
    uu, ii = frames["train"].uidx.to_numpy(), frames["train"].iidx.to_numpy()
    degree_u = torch.tensor(
        np.bincount(uu, minlength=seen.shape[0]), device="cuda", dtype=torch.float32
    )
    history = []
    best = -float("inf")
    best_epoch = 0
    started = time.monotonic()
    schedule = hashlib.sha256()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(uu))
        us, ps = uu[order], ii[order]
        ns = sampling.negative_samples(rng, us, seen)
        for values in (us, ps, ns):
            schedule.update(values.astype("<i8", copy=False).tobytes())
        u, p, n = (torch.from_numpy(values).to("cuda") for values in (us, ps, ns))
        model.train()
        epoch_loss = torch.zeros((), device="cuda")
        if model_name == "mf_softmax":
            for begin in range(0, len(u), 2048):
                batch = tuple(v[begin : begin + 2048] for v in (u, p, n))
                optimizer.zero_grad(set_to_none=True)
                loss = model.training_step(batch, begin // 2048)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.detach() * len(batch[0]) / len(u)
        else:
            # Exact full-epoch gradient, using the report's 8192-positive chunks.
            optimizer.zero_grad(set_to_none=True)
            eu, ei = model.forward()
            live = torch.cat([eu, ei])
            leaf = live.detach().requires_grad_(True)
            for begin in range(0, len(u), 8192):
                ids = u[begin : begin + 8192]
                positives = p[begin : begin + 8192]
                loss = (
                    model.data_loss(leaf[ids], leaf[len(eu) :], positives)
                    * len(ids)
                    / len(u)
                )
                loss.backward()
                epoch_loss += loss.detach()
            live.backward(leaf.grad)
            degree_i = torch.bincount(
                torch.cat([p, n]), minlength=seen.shape[1] + 1
            ).float()
            penalty = (
                0.5
                * hp["reg"]
                * (
                    (model.user_embedding.weight.square().sum(1) * degree_u).sum()
                    + (model.item_embedding.weight.square().sum(1) * degree_i).sum()
                )
                / len(u)
            )
            penalty.backward()
            optimizer.step()
            epoch_loss += penalty.detach()
            del eu, ei, live, leaf, penalty
        if not epoch_loss.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                if model_name == "lightgcn_softmax":
                    eu, ei = model.propagate_embeddings()
                    ei = ei[: seen.shape[1]]
                else:
                    eu, ei = (
                        model.user_embedding.weight,
                        model.item_embedding.weight[: seen.shape[1]],
                    )
                value = common.validation_ndcg(eu, ei, mask, context)
            history.append(
                dict(
                    epoch=epoch,
                    nDCG_binary=value,
                    training_loss=float(epoch_loss),
                    seconds=time.monotonic() - started,
                )
            )
            if value > best:
                best = value
                best_epoch = epoch
                torch.save(
                    dict(
                        users=eu.detach().cpu(),
                        items=ei.detach().cpu(),
                        epoch=epoch,
                        validation_ndcg=value,
                        model=model_name,
                        setting=hp,
                        seed=seed,
                    ),
                    directory / "checkpoint.pt",
                )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            if epoch % 50 == 0 or epoch == epochs:
                print(
                    group,
                    model_name,
                    index,
                    seed,
                    epoch,
                    round(value, 7),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
            if (
                not smoke
                and model_name == "lightgcn_softmax"
                and epoch - best_epoch >= 60
            ):
                break
    row = dict(
        index=index,
        seed=seed,
        validation_ndcg=best,
        best_epoch=best_epoch,
        last_epoch=epoch,
        seconds=time.monotonic() - started,
        path=str(directory.relative_to(ROOT)),
        **hp,
    )
    save(
        complete,
        dict(
            spec=spec,
            row=row,
            checkpoint_sha256=sha(directory / "checkpoint.pt"),
            batch_schedule_sha256=schedule.hexdigest(),
            test_used=False,
        ),
    )
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def analyze(group, model_name, seed):
    plan = next(
        p
        for p in read(OUT / "plans.json")
        if (p["group"], p["model"]) == (group, model_name)
    )
    selection = read(OUT / "groups" / group / model_name / "selection.json")
    # All five selected fits are required before this function loads test labels.
    for final_seed in SEEDS:
        if not (
            fit_directory(group, model_name, selection["index"], final_seed)
            / "complete.json"
        ).exists():
            raise ValueError("Test evaluation before five final fits")
    destination = OUT / "analysis" / group / model_name / f"s{seed}"
    checkpoint = (
        fit_directory(group, model_name, selection["index"], seed) / "checkpoint.pt"
    )
    identity = dict(
        checkpoint_sha256=sha(checkpoint),
        selection_sha256=sha(OUT / "groups" / group / model_name / "selection.json"),
        plans_sha256=sha(OUT / "plans.json"),
        common_code_sha256=sha(common.__file__),
        runtime=RUNTIME,
    )
    if (destination / "complete.json").exists():
        previous = read(destination / "complete.json")
        if previous["identity"] != identity:
            raise ValueError("Analysis identity changed")
        for name, expected in previous["files"].items():
            if sha(destination / name) != expected:
                raise ValueError("Analysis output changed")
        return str(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frames, train = common.source_data(plan, test=True)
    observed = train + common.matrix(frames["validation"], train.shape)
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    rankings, checks = common.generate_curves(
        state["users"], state["items"], train, observed, plan["partition"]
    )
    evaluator = common.GPUListEvaluator(
        frames["train"], frames["test"], frames["validation"], plan["partition"]
    )
    baseline = {r["top_k"]: r for r in evaluator.evaluate(rankings["baseline"])}
    cache = {"baseline": baseline}
    rows = []
    for family, methods, grids in (
        ("six", common.six.METHODS, common.six.GRIDS),
        (
            "temperature",
            tuple(common.TEMPERATURES),
            dict.fromkeys(common.TEMPERATURES, common.six.PROFILE),
        ),
    ):
        for method in methods:
            for alpha in grids[method]:
                key = "baseline" if not alpha else f"{family}/{method}:{alpha:g}"
                if key not in cache:
                    cache[key] = {
                        r["top_k"]: r for r in evaluator.evaluate(rankings[key])
                    }
                for cutoff, metrics in cache[key].items():
                    rows.append(
                        dict(
                            group=group,
                            model=model_name,
                            seed=seed,
                            epochs=plan["epochs"],
                            family=family,
                            method=method,
                            alpha=alpha,
                            **common.relative(metrics, baseline[cutoff]),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(destination / "results.tsv", sep="\t", index=False)
    pd.DataFrame(baseline.values()).to_csv(
        destination / "baseline.tsv", sep="\t", index=False
    )
    stored = OUT / "rankings" / group / model_name
    stored.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        stored / f"s{seed}.npz",
        **{
            key: value.cpu().numpy().astype(np.int32) for key, value in rankings.items()
        },
    )
    save(
        destination / "complete.json",
        dict(
            identity=identity,
            checks=checks,
            test_selection=False,
            checkpoint_epoch=state["epoch"],
            rows=len(table),
            ranking_sha256=sha(stored / f"s{seed}.npz"),
            files={
                name: sha(destination / name)
                for name in ("results.tsv", "baseline.tsv")
            },
        ),
    )
    del rankings, state, evaluator
    gc.collect()
    torch.cuda.empty_cache()
    return str(destination)


def coordinate(plan, pool):
    group, model = plan["group"], plan["model"]
    directory = OUT / "groups" / group / model
    directory.mkdir(parents=True, exist_ok=True)

    def batch(pairs, stage):
        futures = [pool.submit(fit, group, model, index, seed) for index, seed in pairs]
        results = []
        for future in as_completed(futures):
            results.append(future.result())
            save(
                directory / "status.json",
                dict(stage=stage, completed=len(results), total=len(futures)),
            )
        return results

    screening = batch([(i, 42) for i in range(32)], "screening")
    screening.sort(key=lambda row: row["index"])
    pd.DataFrame(screening).to_csv(directory / "screening.tsv", sep="\t", index=False)
    indices = [
        r["index"]
        for r in sorted(
            screening, key=lambda row: (-row["validation_ndcg"], row["index"])
        )[:3]
    ]
    save(directory / "shortlist.json", dict(indices=indices, test_used=False))
    finalists = [r for r in screening if r["index"] in indices] + batch(
        [(i, s) for i in indices for s in (123, 2026)], "finalists"
    )
    finalists.sort(key=lambda row: (row["index"], SEEDS.index(row["seed"])))
    pd.DataFrame(finalists).to_csv(directory / "finalists.tsv", sep="\t", index=False)
    means = [
        dict(
            index=i,
            validation_ndcg=float(
                np.mean([r["validation_ndcg"] for r in finalists if r["index"] == i])
            ),
        )
        for i in indices
    ]
    winner = sorted(means, key=lambda row: (-row["validation_ndcg"], row["index"]))[0]
    chosen = dict(
        **winner,
        setting=plan["settings"][winner["index"]],
        seeds=[42, 123, 2026],
        test_used=False,
    )
    selected = directory / "selection.json"
    if selected.exists() and read(selected) != chosen:
        raise ValueError("Validation selection changed")
    save(selected, chosen)
    final = [r for r in finalists if r["index"] == winner["index"]] + batch(
        [(winner["index"], s) for s in (7, 99)], "final_replicas"
    )
    final.sort(key=lambda row: SEEDS.index(row["seed"]))
    pd.DataFrame(final).to_csv(directory / "final_training.tsv", sep="\t", index=False)
    futures = [pool.submit(analyze, group, model, seed) for seed in SEEDS]
    for future in as_completed(futures):
        future.result()
    save(
        directory / "complete.json",
        dict(
            selection=chosen,
            final_seeds=list(SEEDS),
            analysis_complete=True,
            test_selection=False,
        ),
    )
    save(directory / "status.json", dict(stage="complete"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "smoke"))
    parser.add_argument("--group", default="ml100k_temporal")
    parser.add_argument(
        "--model",
        choices=("mf_softmax", "lightgcn_softmax"),
        default="lightgcn_softmax",
    )
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if args.phase == "smoke":
        initialize()
        print(fit(args.group, args.model, args.index, 42, True))
        return
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        with ProcessPoolExecutor(
            max_workers=4,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize,
        ) as pool:
            with ThreadPoolExecutor(max_workers=9) as coordinators:
                futures = {
                    coordinators.submit(coordinate, plan, pool): plan
                    for plan in read(OUT / "plans.json")
                }
                failures = []
                for future in as_completed(futures):
                    plan = futures[future]
                    try:
                        future.result()
                        print(
                            "GROUP COMPLETE", plan["group"], plan["model"], flush=True
                        )
                    except Exception as exc:
                        error = dict(
                            group=plan["group"], model=plan["model"], error=repr(exc)
                        )
                        failures.append(error)
                        save(OUT / "failures.json", failures)
        save(
            OUT / "run_complete.json",
            dict(
                passed=not failures,
                failures=failures,
                seconds=time.time() - started,
                groups=9,
            ),
        )
        if failures:
            raise RuntimeError(f"{len(failures)} group failures")


if __name__ == "__main__":
    main()
