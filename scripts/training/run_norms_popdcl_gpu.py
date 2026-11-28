#!/usr/bin/env python3
"""Complete frozen-checkpoint norm diagnostics and train native WarpRec PopDCL.

CUDA owns training, scoring, residuals and metrics. CPU owns input loading,
sampling, checkpoint persistence and plots. Existing experiments are read-only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import fcntl
import gc
import hashlib
import multiprocessing
from pathlib import Path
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

from scripts.common import softmax_gpu_common as common

OUT = common.ROOT / "experiments/steering/norms_popdcl_gpu_20261030"
RUNTIME = None


def initialize():
    global RUNTIME
    plan = common.read(OUT / "plan.json")
    RUNTIME = common.gpu_runtime(plan["framework_commit"])
    assert RUNTIME["commit"] == plan["framework_commit"]
    for name, expected in plan["source_hashes"].items():
        if common.sha(common.ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")


def identity():
    return dict(
        plan_sha256=common.sha(OUT / "plan.json"),
        code_sha256=common.sha(__file__),
        runtime=RUNTIME,
    )


def verified(directory, expected):
    path = directory / "complete.json"
    if not path.exists():
        return False
    saved = common.read(path)
    if saved["identity"] != expected:
        raise ValueError(f"Existing output has different provenance: {directory}")
    for name, digest in saved["files"].items():
        if common.sha(directory / name) != digest:
            raise ValueError(f"Existing output changed: {directory / name}")
    return True


@lru_cache(maxsize=2)
def prepared(group):
    plan = next(
        p for p in common.read(OUT / "plan.json")["plans"] if p["group"] == group
    )
    frames, train = common.source_data(plan)
    columns = ["uidx", "iidx", "rating"]
    # PopDCL defines popularity as binary degree. Explicit star magnitudes must
    # not become graph edge weights or popularity counts.
    data = Dataset(
        train_data=frames["train"][columns]
        .assign(rating=1.0)
        .rename(columns={"uidx": "user_id", "iidx": "item_id"}),
        eval_data=frames["validation"][columns].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        ),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    for key, size in zip(("user_mapping", "item_mapping"), train.shape):
        assert data.info()[key] == dict(zip(range(size), range(size)))
    # PopDCL popularity is degree, never a sum of explicit rating magnitudes.
    assert (data.train_set.get_sparse() != train).nnz == 0
    return plan, frames, train, data


def gpu_history(train, items):
    history = torch.sparse_csr_tensor(
        torch.tensor(train.indptr, dtype=torch.long, device="cuda"),
        torch.tensor(train.indices, dtype=torch.long, device="cuda"),
        torch.ones(train.nnz, device="cuda"),
        size=train.shape,
    )
    degree = torch.tensor(np.diff(train.indptr), device="cuda")
    if not degree.gt(0).all():
        raise ValueError("Empty training history")
    return torch.sparse.mm(history, items) / degree[:, None]


@torch.no_grad()
def norm_values(users, items, train, observed):
    """Raw r=h-m, before unit_step; original top-200 temperature and masking."""
    assert users.device.type == items.device.type == "cuda"
    profile = gpu_history(train, items)
    mask = common.SeenItems(observed, "cuda")
    values = []
    for begin in range(0, len(users), 128):
        ids = torch.arange(begin, min(begin + 128, len(users)), device="cuda")
        scores = users[ids] @ items.T
        mask.mask(scores, ids)
        candidates = scores.topk(200)
        assert candidates.values.isfinite().all()
        mean = common.candidate_mean(candidates.values, items[candidates.indices], 1.0)
        norm_u = users[ids].norm(dim=1)
        norm_r = (profile[ids] - mean).norm(dim=1)
        ratio = torch.where(norm_u.gt(0), norm_r / norm_u, torch.nan)
        values.append(torch.stack([norm_u, norm_r, ratio], 1))
    return torch.cat(values)


def summarize(values):
    valid = values[:, 2].isfinite()
    if not valid.any():
        raise ValueError("No defined residual ratios")
    ratios = values[valid, 2].double()
    quantiles = torch.quantile(
        ratios,
        torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device="cuda", dtype=torch.float64),
    )
    return dict(
        n_users=len(values),
        undefined=int((~valid).sum()),
        mean=float(ratios.mean()),
        user_norm_mean=float(values[:, 0].double().mean()),
        residual_norm_mean=float(values[:, 1].double().mean()),
        **dict(zip(("q05", "q25", "median", "q75", "q95"), quantiles.tolist())),
    )


def diagnostics():
    directory = OUT / "norms"
    directory.mkdir(exist_ok=True)
    signature = identity()
    if verified(directory, signature):
        return
    manifest = common.read(OUT / "plan.json")
    rows = []
    for record in manifest["diagnostics"]:
        checkpoint = Path(record["checkpoint"])
        assert common.sha(checkpoint) == record["checkpoint_sha256"]
        plan = next(
            p
            for p in manifest["plans"]
            if p["group"] == record["group"] and p["base_model"] == record["model"]
        )
        frames, train = common.source_data(plan)
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        users, items = state["users"], state["items"]
        assert users.shape[0] == train.shape[0] and items.shape[0] == train.shape[1]
        for context in manifest["diagnostic_contexts"]:
            observed = (
                train
                if context == "validation"
                else train + common.matrix(frames["validation"], train.shape)
            )
            values = norm_values(users, items, train, observed)
            tags = {k: record[k] for k in ("group", "model", "loss", "seed")}
            tags["context"] = context
            name = f"{record['group']}-{record['model']}-{record['loss']}-s{record['seed']}-{context}.tsv.gz"
            frame = pd.DataFrame(
                values.cpu().numpy(), columns=["user_norm", "residual_norm", "ratio"]
            )
            frame.insert(0, "user_index", range(len(frame)))
            frame.to_csv(directory / name, sep="\t", index=False, compression="gzip")
            rows.append(
                dict(
                    **tags,
                    **summarize(values),
                    users_file=name,
                    checkpoint_sha256=record["checkpoint_sha256"],
                )
            )
        pd.DataFrame(rows).to_csv(directory / "summary.tsv", sep="\t", index=False)
        print(
            "NORMS",
            record["group"],
            record["model"],
            record["loss"],
            record["seed"],
            flush=True,
        )
        del state, users, items, values
        gc.collect()
        torch.cuda.empty_cache()
    assert len(rows) == 180
    names = ["summary.tsv", *(r["users_file"] for r in rows)]
    common.save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=signature,
            checkpoints=90,
            contexts=2,
            no_training=True,
            no_test_targets_loaded=True,
            raw_before_normalization=True,
            files={n: common.sha(directory / n) for n in names},
        ),
    )


def fit(group, index, seed, smoke=False):
    config = common.read(OUT / "plan.json")["popdcl"]
    directory = OUT / ("smoke" if smoke else "fits") / group / f"t{index:02d}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    signature = dict(
        **identity(), group=group, temperature_index=index, seed=seed, smoke=smoke
    )
    if verified(directory, signature):
        return common.read(directory / "complete.json")["row"]
    spec = directory / "spec.json"
    if spec.exists() and common.read(spec) != signature:
        raise ValueError("Partial fit has different specification")
    common.save(spec, signature)
    plan, frames, train, data = prepared(group)
    params = {
        k: config[k]
        for k in (
            "embedding_size",
            "n_layers",
            "learning_rate",
            "reg_weight",
            "batch_size",
            "epochs",
        )
    }
    params["temperature"] = config["temperatures"][index]
    model = PopDCL(params, data.info(), interactions=data.train_set, seed=seed).to(
        "cuda"
    )
    optimizer = model.configure_optimizers()
    assert all(not p["weight_decay"] for p in optimizer.param_groups)
    loader = model.get_dataloader(data.train_set, None, seed=seed, num_workers=0)
    context = common.validation_context(frames["validation"], train.shape)
    mask = common.SeenItems(train, "cuda")
    epochs = 2 if smoke else config["epochs"]
    every = 1 if smoke else config["validation_every"]
    history, best, best_epoch, first_epoch = [], -float("inf"), 0, 1
    elapsed = 0.0
    resume = directory / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cuda", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        loader.generator.set_state(saved["loader_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        history, best, best_epoch = saved["history"], saved["best"], saved["best_epoch"]
        first_epoch, elapsed = saved["epoch"] + 1, saved["seconds"]
    started = time.monotonic()
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda")
        for batch_index, batch in enumerate(loader):
            batch = tuple(v.to("cuda") for v in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_step(batch, batch_index)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite native PopDCL loss")
            loss.backward()
            if any(
                p.grad is not None and not p.grad.isfinite().all()
                for p in model.parameters()
            ):
                raise FloatingPointError("Nonfinite PopDCL gradient")
            optimizer.step()
            total += loss.detach() * len(batch[0]) / len(train.data)
        if epoch % every == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                raw_u, raw_i = model.forward()
                users = F.normalize(raw_u, dim=1)
                items = F.normalize(raw_i[: model.n_items], dim=1)
                score = common.validation_ndcg(users, items, mask, context)
            assert np.isfinite(score)
            seconds = elapsed + time.monotonic() - started
            history.append(
                dict(
                    epoch=epoch,
                    validation_ndcg=score,
                    training_loss=float(total),
                    seconds=seconds,
                )
            )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            if score > best:
                best, best_epoch = score, epoch
                state = dict(
                    users=users.cpu(),
                    items=items.cpu(),
                    epoch=epoch,
                    validation_ndcg=score,
                    seed=seed,
                    model="PopDCL",
                    params=params,
                    state_dict={
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                )
                torch.save(state, directory / "checkpoint.pt.tmp")
                (directory / "checkpoint.pt.tmp").replace(directory / "checkpoint.pt")
            stopped = not smoke and epoch - best_epoch >= config["patience"]
            if epoch < epochs and not stopped:
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        loader_rng=loader.generator.get_state(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),
                        epoch=epoch,
                        history=history,
                        best=best,
                        best_epoch=best_epoch,
                        seconds=seconds,
                    ),
                    directory / "resume.pt.tmp",
                )
                (directory / "resume.pt.tmp").replace(resume)
            print(
                "FIT",
                group,
                params["temperature"],
                seed,
                epoch,
                score,
                round(seconds, 1),
                flush=True,
            )
            del raw_u, raw_i, users, items
            if stopped:
                break
    row = dict(
        group=group,
        index=index,
        temperature=params["temperature"],
        seed=seed,
        validation_ndcg=best,
        best_epoch=best_epoch,
        last_epoch=history[-1]["epoch"],
        seconds=elapsed + time.monotonic() - started,
        path=str(directory.relative_to(common.ROOT)),
    )
    common.save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=signature,
            row=row,
            test_used=False,
            files={
                n: common.sha(directory / n)
                for n in ("checkpoint.pt", "training.tsv", "spec.json")
            },
        ),
    )
    resume.unlink(missing_ok=True)
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return row


@torch.no_grad()
def analyze(group, seed):
    selection = common.read(OUT / "groups" / group / "selection.json")
    config = common.read(OUT / "plan.json")["popdcl"]
    for final_seed in config["final_seeds"]:
        assert (
            OUT
            / "fits"
            / group
            / f"t{selection['index']:02d}_s{final_seed}"
            / "complete.json"
        ).exists()
    directory = OUT / "analysis" / group / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = (
        OUT / "fits" / group / f"t{selection['index']:02d}_s{seed}" / "checkpoint.pt"
    )
    signature = dict(
        **identity(),
        checkpoint_sha256=common.sha(checkpoint),
        selection_sha256=common.sha(OUT / "groups" / group / "selection.json"),
    )
    if verified(directory, signature):
        return
    plan, _, train, _ = prepared(group)
    frames, _ = common.source_data(plan, test=True)
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    observed = train + common.matrix(frames["validation"], train.shape)
    rankings, checks = common.generate_curves(
        state["users"], state["items"], train, observed, plan["partition"]
    )
    evaluator = common.GPUListEvaluator(
        frames["train"], frames["test"], frames["validation"], plan["partition"]
    )
    baseline = {r["top_k"]: r for r in evaluator.evaluate(rankings["baseline"])}
    cache, rows = {"baseline": baseline}, []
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
                for metrics in cache[key].values():
                    rows.append(
                        dict(
                            group=group,
                            model="popdcl",
                            seed=seed,
                            family=family,
                            method=method,
                            alpha=alpha,
                            **common.relative(metrics, baseline[metrics["top_k"]]),
                        )
                    )
    pd.DataFrame(rows).to_csv(directory / "results.tsv", sep="\t", index=False)
    pd.DataFrame(baseline.values()).to_csv(
        directory / "baseline.tsv", sep="\t", index=False
    )
    values = norm_values(state["users"], state["items"], train, observed)
    pd.DataFrame(
        values.cpu().numpy(), columns=["user_norm", "residual_norm", "ratio"]
    ).to_csv(
        directory / "norms.tsv.gz",
        sep="\t",
        index_label="user_index",
        compression="gzip",
    )
    common.save(directory / "norms_summary.json", summarize(values))
    # Raw rankings stay remote, preserving reproduction without inflating collection.
    np.savez_compressed(
        directory / "rankings.npz",
        **{k: v.cpu().numpy().astype(np.int32) for k, v in rankings.items()},
    )
    names = ("results.tsv", "baseline.tsv", "norms.tsv.gz", "norms_summary.json")
    common.save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=signature,
            checks=checks,
            rows=len(rows),
            test_selection=False,
            inference_embeddings="unit-normalized native cosine representation",
            ranking_sha256=common.sha(directory / "rankings.npz"),
            files={n: common.sha(directory / n) for n in names},
        ),
    )
    print("ANALYSIS COMPLETE", group, seed, flush=True)
    del rankings, state, evaluator
    gc.collect()
    torch.cuda.empty_cache()


def smoke():
    """Small independent equation/gradient check, then real native fit/reload."""
    plan, frames, train, data = prepared("ml100k_temporal")
    config = common.read(OUT / "plan.json")["popdcl"]
    params = {
        k: config[k]
        for k in (
            "embedding_size",
            "n_layers",
            "learning_rate",
            "reg_weight",
            "batch_size",
            "epochs",
        )
    }
    params["temperature"] = 0.2
    model = PopDCL(params, data.info(), interactions=data.train_set, seed=42).to("cuda")
    u = F.normalize(
        torch.tensor(
            [[0.2, 0.4], [0.5, -0.1], [-0.4, 0.3]], device="cuda", dtype=torch.float64
        ),
        dim=1,
    ).requires_grad_()
    i = F.normalize(
        torch.tensor(
            [[0.1, 0.6], [-0.2, 0.5], [0.7, -0.3]], device="cuda", dtype=torch.float64
        ),
        dim=1,
    ).requires_grad_()
    ids = torch.tensor([0, 1, 2], device="cuda")
    native = model._compute_popdcl_loss(u, i, ids, ids)
    terms = []
    for b in range(3):
        positive = u[b].dot(i[b])
        negatives = [u[b].dot(i[j]) for j in range(3) if j != b]
        mplus = torch.sigmoid(
            model.item_pop[b] / model.user_pop_sum[b] * sum(negatives) / 2
        )
        omega = model.omega_plus[b]
        terms.append(
            torch.log1p(
                sum(
                    torch.exp(
                        (
                            score
                            - omega / (1 - omega) * torch.exp((positive - score) / 0.2)
                            - positive
                            + mplus
                        )
                        / 0.2
                    )
                    for score in negatives
                )
            )
        )
    reference = torch.stack(terms).mean()
    torch.testing.assert_close(native, reference, rtol=1e-7, atol=1e-9)
    for a, b in zip(
        torch.autograd.grad(native, (u, i), retain_graph=True),
        torch.autograd.grad(reference, (u, i)),
    ):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)
    del model
    index = config["temperatures"].index(0.2)
    row = fit("ml100k_temporal", index, 42, smoke=True)
    state = torch.load(
        common.ROOT / row["path"] / "checkpoint.pt",
        map_location="cuda",
        weights_only=False,
    )
    model = PopDCL(
        state["params"], data.info(), interactions=data.train_set, seed=42
    ).to("cuda")
    model.load_state_dict(state["state_dict"])
    model.eval()
    with torch.no_grad():
        raw_u, raw_i = model.forward()
        assert all(
            torch.equal(model.state_dict()[k], v)
            for k, v in state["state_dict"].items()
        )
        # torch_sparse's CUDA reduction is not bitwise repeatable (measured
        # max absolute difference 5.96e-8 even on repeated unchanged forwards).
        # Check exact parameters and exact validation metric separately.
        replay_u, replay_i = (
            F.normalize(raw_u, dim=1),
            F.normalize(raw_i[: model.n_items], dim=1),
        )
        replay_error = max(
            float((replay_u - state["users"]).abs().max()),
            float((replay_i - state["items"]).abs().max()),
        )
        torch.testing.assert_close(replay_u, state["users"], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(replay_i, state["items"], rtol=1e-6, atol=1e-7)
        score = common.validation_ndcg(
            state["users"],
            state["items"],
            common.SeenItems(train, "cuda"),
            common.validation_context(frames["validation"], train.shape),
        )
        assert score == state["validation_ndcg"]
        ids = torch.arange(4, device="cuda")
        torch.testing.assert_close(
            model.predict(ids),
            state["users"][ids] @ state["items"].T,
            rtol=1e-6,
            atol=1e-7,
        )
        # Independent explicit train/candidate calculation for the first user.
        values = norm_values(state["users"], state["items"], train, train)
        scores = state["users"][:1] @ state["items"].T
        common.SeenItems(train, "cuda").mask(
            scores, torch.zeros(1, device="cuda", dtype=torch.long)
        )
        top = scores.topk(200)
        weights = torch.softmax(
            top.values.double()
            / top.values.double().std(1, unbiased=False).clamp_min(0.05)[:, None],
            1,
        )
        h = (
            state["items"][torch.tensor(train[0].indices, device="cuda")]
            .double()
            .mean(0)
        )
        m = (weights[:, :, None] * state["items"][top.indices].double()).sum(1)[0]
        expected = (h - m).norm() / state["users"][0].double().norm()
        torch.testing.assert_close(
            values[0, 2].double(), expected, rtol=1e-5, atol=1e-6
        )
    common.save(
        OUT / "smoke_passed.json",
        dict(
            passed=True,
            identity=identity(),
            native_equations_and_gradients=True,
            exact_checkpoint_parameters=True,
            max_forward_replay_error=replay_error,
            exact_validation_metric=True,
            native_cosine_predictions=True,
            independent_norm_check=True,
            validation_only=True,
            smoke=row,
        ),
    )


def run():
    if common.read(OUT / "smoke_passed.json")["identity"] != identity():
        raise ValueError("Run requires current smoke verification")
    started = time.time()
    diagnostics()
    config = common.read(OUT / "plan.json")["popdcl"]
    groups = common.read(OUT / "plan.json")["popdcl_groups"]
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
    ) as pool:

        def batch(jobs):
            futures = [pool.submit(fit, *job) for job in jobs]
            return [future.result() for future in as_completed(futures)]

        # Finish each group's validation before any test evaluation for that group.
        for group in groups:
            directory = OUT / "groups" / group
            directory.mkdir(parents=True, exist_ok=True)
            rows = batch(
                [(group, index, 42) for index in range(len(config["temperatures"]))]
            )
            rows.sort(key=lambda r: r["index"])
            pd.DataFrame(rows).to_csv(
                directory / "screening.tsv", sep="\t", index=False
            )
            indices = [
                r["index"]
                for r in sorted(
                    rows, key=lambda r: (-r["validation_ndcg"], r["index"])
                )[:3]
            ]
            finalists = [r for r in rows if r["index"] in indices] + batch(
                [(group, index, seed) for index in indices for seed in (123, 2026)]
            )
            pd.DataFrame(finalists).to_csv(
                directory / "finalists.tsv", sep="\t", index=False
            )
            means = [
                dict(
                    index=index,
                    validation_ndcg=float(
                        np.mean(
                            [
                                r["validation_ndcg"]
                                for r in finalists
                                if r["index"] == index
                            ]
                        )
                    ),
                )
                for index in indices
            ]
            winner = sorted(means, key=lambda r: (-r["validation_ndcg"], r["index"]))[0]
            selected = dict(
                **winner,
                temperature=config["temperatures"][winner["index"]],
                selection_seeds=[42, 123, 2026],
                test_used=False,
            )
            selection_path = directory / "selection.json"
            if selection_path.exists() and common.read(selection_path) != selected:
                raise ValueError("Previously frozen validation selection changed")
            common.save(selection_path, selected)
            final = [r for r in finalists if r["index"] == winner["index"]] + batch(
                [(group, winner["index"], seed) for seed in (7, 99)]
            )
            pd.DataFrame(final).to_csv(
                directory / "final_training.tsv", sep="\t", index=False
            )
            for future in as_completed(
                [pool.submit(analyze, group, seed) for seed in config["final_seeds"]]
            ):
                future.result()
            common.save(
                directory / "complete.json",
                dict(
                    passed=True, selection=selected, final_seeds=config["final_seeds"]
                ),
            )
    common.save(
        OUT / "run_complete.json",
        dict(
            passed=True,
            identity=identity(),
            groups=4,
            diagnostic_checkpoints=90,
            production_fits=116,
            selected_checkpoints=20,
            all_gpu_phases_complete=True,
            seconds=time.time() - started,
            completed_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        ),
    )
    print("ALL GPU PHASES COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "run", "norms"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize()
        common.save(
            OUT / "execution.json",
            dict(
                pid=os.getpid(),
                phase=args.phase,
                identity=identity(),
                started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
            ),
        )
        try:
            {"smoke": smoke, "run": run, "norms": diagnostics}[args.phase]()
        except Exception as exc:
            import traceback

            common.save(
                OUT / "failure.json",
                dict(
                    phase=args.phase,
                    error=repr(exc),
                    traceback=traceback.format_exc(),
                    failed_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                ),
            )
            raise


if __name__ == "__main__":
    main()
