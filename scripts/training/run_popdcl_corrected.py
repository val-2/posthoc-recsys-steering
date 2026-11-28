"""Fresh validation-selected PopDCL training and complete frozen steering grids.

The corrected native WarpRec model owns loss/encoder/sampler/optimizer. This
runner owns the declared thesis selection, resumable evidence and evaluation.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import fcntl
import gc
import json
import multiprocessing
from pathlib import Path
import random
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
import warprec
from warprec.data.dataset import Dataset
from warprec.recommenders.collaborative_filtering_recommender.graph_based.popdcl import (
    PopDCL,
)
from scripts.common import softmax_gpu_common as common
from scripts.steering.run_softmax_retuned_report import NativeLists
from scripts.common.statistics import canonical

ROOT = common.ROOT
OUT = ROOT / "experiments/steering/popdcl_corrected_20261109"
SEEDS = [42, 123, 2026, 7, 99]
read, save, sha = common.read, common.save, common.sha


def identity():
    return dict(
        plan_sha256=sha(OUT / "plan.json"),
        code_sha256=sha(__file__),
        implementation_version=2,
    )


def verify_sources():
    plan = read(OUT / "plan.json")
    for name, digest in plan["sources"].items():
        assert sha(ROOT / name) == digest, name
    framework = Path(warprec.__file__).resolve().parent
    assert {
        p.relative_to(framework).as_posix(): sha(p) for p in framework.rglob("*.py")
    } == plan["framework_source_hashes"]
    assert sha(OUT / "plans.json") == plan["plans_sha256"]
    return plan


def initialize():
    verify_sources()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    warnings.filterwarnings("ignore", message="You are trying to `self.log.*")
    save(
        OUT / "workers" / f"{os.getpid()}.json",
        dict(pid=os.getpid(), parent=os.getppid(), identity=identity()),
    )


def completed(directory, signature):
    if not (directory / "complete.json").exists():
        return None
    done = read(directory / "complete.json")
    assert done["passed"] and done["identity"] == signature
    for n, h in done["files"].items():
        assert sha(directory / n) == h, (directory, n)
    return done


@lru_cache(maxsize=1)
def prepared(group):
    plan = next(p for p in read(OUT / "plans.json") if p["group"] == group)
    frames, train = common.source_data(plan)
    rename = lambda f: f[["uidx", "iidx", "rating"]].rename(
        columns={"uidx": "user_id", "iidx": "item_id"}
    )
    data = Dataset(
        train_data=rename(frames["train"]),
        eval_data=rename(frames["validation"]),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    for key, size in zip(("user_mapping", "item_mapping"), train.shape):
        assert data.info()[key] == dict(zip(range(size), range(size)))
    return plan, frames, train, data


def fit(group, index, seed):
    config = read(OUT / "plan.json")["recipe"]
    directory = OUT / "fits" / group / f"t{index:02d}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    signature = dict(**identity(), group=group, index=index, seed=seed)
    done = completed(directory, signature)
    if done:
        return done["row"]
    spec = directory / "spec.json"
    if spec.exists():
        assert read(spec) == signature
    else:
        save(spec, signature)
    with (directory / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        model = PopDCL(params, data.info(), data.train_set, seed=seed).to("cuda")
        assert int(model.implementation_version) == 2
        optimizer = model.configure_optimizers()
        assert all(not p["weight_decay"] for p in optimizer.param_groups)
        loader = model.get_dataloader(data.train_set, None, seed=seed, num_workers=0)
        assert (
            loader.drop_last
            and len(loader) == train.nnz // config["batch_size"]
            and len(loader) > 0
        )
        context = common.validation_context(frames["validation"], train.shape)
        mask = common.SeenItems(train, "cuda")
        history = []
        best = -np.inf
        best_epoch = 0
        first = 1
        elapsed = 0.0
        resume = directory / "resume.pt"
        if resume.exists():
            state = torch.load(resume, map_location="cpu", weights_only=False)
            assert state["spec"] == signature
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            loader.generator.set_state(state["loader_rng"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            history, best, best_epoch, first, elapsed = (
                state["history"],
                state["best"],
                state["best_epoch"],
                state["epoch"] + 1,
                state["seconds"],
            )
        started = time.monotonic()
        for epoch in range(first, config["epochs"] + 1):
            model.train()
            total = torch.zeros((), device="cuda")
            for batch_index, batch in enumerate(loader):
                batch = tuple(x.to("cuda") for x in batch)
                optimizer.zero_grad(set_to_none=True)
                loss = model.training_step(batch, batch_index)
                assert torch.isfinite(loss)
                loss.backward()
                assert all(
                    p.grad is None or p.grad.isfinite().all()
                    for p in model.parameters()
                )
                optimizer.step()
                total += loss.detach() / len(loader)
            if epoch % config["validation_every"] and epoch != config["epochs"]:
                continue
            model.eval()
            with torch.no_grad():
                users, items = model.forward()
                items = items[: model.n_items]
                val = common.validation_ndcg(users, items, mask, context)
            assert np.isfinite(val)
            seconds = elapsed + time.monotonic() - started
            history.append(
                dict(
                    epoch=epoch,
                    training_loss=float(total),
                    validation_ndcg=val,
                    seconds=seconds,
                    updates=epoch * len(loader),
                )
            )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            payload = dict(
                spec=signature,
                params=params,
                epoch=epoch,
                validation_ndcg=val,
                state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                users=users.detach().cpu(),
                items=items.detach().cpu(),
            )
            torch.save(payload, directory / "last.pt.tmp")
            (directory / "last.pt.tmp").replace(directory / "last.pt")
            if val > best:
                best, best_epoch = val, epoch
                torch.save(payload, directory / "best.pt.tmp")
                (directory / "best.pt.tmp").replace(directory / "best.pt")
            stopped = epoch - best_epoch >= config["patience"]
            if epoch < config["epochs"] and not stopped:
                torch.save(
                    dict(
                        spec=signature,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        epoch=epoch,
                        history=history,
                        best=best,
                        best_epoch=best_epoch,
                        seconds=seconds,
                        loader_rng=loader.generator.get_state(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(),
                        python_rng=random.getstate(),
                        numpy_rng=np.random.get_state(),
                    ),
                    directory / "resume.pt.tmp",
                )
                (directory / "resume.pt.tmp").replace(resume)
            print("FIT", group, index, seed, epoch, val, round(seconds, 1), flush=True)
            del users, items, payload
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
            updates=history[-1]["updates"],
            path=str(directory.relative_to(ROOT)),
        )
        save(
            directory / "complete.json",
            dict(
                passed=True,
                identity=signature,
                row=row,
                test_used=False,
                training_dtype="float32",
                metric_dtype="float64",
                device="cuda",
                files={
                    n: sha(directory / n)
                    for n in ("spec.json", "training.tsv", "best.pt", "last.pt")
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
    chosen = read(OUT / "groups" / group / "selection.json")
    checkpoint = OUT / "fits" / group / f"t{chosen['index']:02d}_s{seed}" / "best.pt"
    signature = dict(
        **identity(), group=group, seed=seed, checkpoint_sha256=sha(checkpoint)
    )
    directory = OUT / "analysis" / group / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    if completed(directory, signature):
        return
    plan = next(p for p in read(OUT / "plans.json") if p["group"] == group)
    frames, train = common.source_data(plan, test=True)
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    _, _, _, data = prepared(group)
    model = (
        PopDCL(state["params"], data.info(), data.train_set, seed=seed)
        .to("cuda")
        .eval()
    )
    model.load_state_dict(state["state_dict"])
    users, items = model.forward()
    items = items[: model.n_items]
    torch.testing.assert_close(users, state["users"], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(items, state["items"], rtol=1e-6, atol=1e-7)
    # Use the saved scoring vectors and check exactly the selected validation.
    users, items = state["users"], state["items"]
    val = common.validation_ndcg(
        users,
        items,
        common.SeenItems(train, "cuda"),
        common.validation_context(frames["validation"], train.shape),
    )
    assert val == state["validation_ndcg"]
    ids = torch.arange(min(32, len(users)), device="cuda")
    torch.testing.assert_close(
        model.predict(ids), users[ids] @ items.T, rtol=1e-6, atol=1e-7
    )
    observed = train + common.matrix(frames["validation"], train.shape)
    rankings, checks = common.generate_curves(
        users, items, train, observed, plan["partition"]
    )
    evaluator = NativeLists(
        frames["train"],
        frames["test"],
        frames["validation"],
        plan["partition"],
        plan["shape"],
    )
    baseline, individual_base = evaluator.direct(rankings["baseline"])
    full = evaluator.evaluate(rankings["baseline"])
    for a, b in zip(baseline, full):
        for metric in common.METRICS:
            np.testing.assert_allclose(a[metric], b[metric], rtol=1e-12, atol=1e-12)
    base = {r["top_k"]: r for r in baseline}
    cache = {"baseline": base}
    individual = {"baseline": individual_base}
    rows = []
    for family, methods, grids in [
        ("six", common.six.METHODS, common.six.GRIDS),
        (
            "temperature",
            tuple(common.TEMPERATURES),
            dict.fromkeys(common.TEMPERATURES, common.six.PROFILE),
        ),
    ]:
        for method in methods:
            for alpha in grids[method]:
                canon = canonical(method, alpha)
                key = "baseline" if not alpha else f"{family}/{method}:{alpha:g}"
                if canon not in individual:
                    values, ind = evaluator.direct(rankings[key])
                    individual[canon] = ind
                    cache[canon] = {r["top_k"]: r for r in values}
                for cutoff, metrics in cache[canon].items():
                    rows.append(
                        dict(
                            group=group,
                            model="popdcl",
                            seed=seed,
                            family=family,
                            method=method,
                            alpha=alpha,
                            **common.relative(metrics, base[cutoff]),
                        )
                    )
    assert len(rows) == 352
    pd.DataFrame(rows).to_csv(directory / "results.tsv", sep="\t", index=False)
    pd.DataFrame(baseline).to_csv(directory / "baseline.tsv", sep="\t", index=False)
    np.savez_compressed(directory / "users.npz", **individual)
    np.savez_compressed(
        directory / "rankings.npz",
        **{k: v.cpu().numpy().astype(np.int32) for k, v in rankings.items()},
    )
    save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=signature,
            rows=len(rows),
            validation_exact=True,
            native_metric_paths_agree=True,
            no_test_selection=True,
            checks=checks,
            files={
                n: sha(directory / n)
                for n in ("results.tsv", "baseline.tsv", "users.npz", "rankings.npz")
            },
        ),
    )
    print("ANALYZED", group, seed, flush=True)
    del model, state, rankings, evaluator, individual
    gc.collect()
    torch.cuda.empty_cache()


def run():
    plan = verify_sources()
    start = time.monotonic()
    integration = read(OUT / "cuda_integration.json")
    assert integration["passed"]
    assert (
        integration["native_source_sha256"]
        == plan["framework_source_hashes"][
            "recommenders/collaborative_filtering_recommender/graph_based/popdcl.py"
        ]
    )
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(
            OUT / "execution.json",
            dict(
                pid=os.getpid(),
                started_utc=datetime.now(timezone.utc).isoformat(),
                status="running",
                identity=identity(),
            ),
        )
        try:
            with ProcessPoolExecutor(
                max_workers=4,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize,
            ) as pool:

                def batch(jobs):
                    return [
                        future.result()
                        for future in as_completed([pool.submit(fit, *j) for j in jobs])
                    ]

                for group in plan["groups"]:
                    directory = OUT / "groups" / group
                    directory.mkdir(parents=True, exist_ok=True)
                    screen = sorted(
                        batch([(group, i, 42) for i in range(21)]),
                        key=lambda r: r["index"],
                    )
                    pd.DataFrame(screen).to_csv(
                        directory / "screening.tsv", sep="\t", index=False
                    )
                    indices = [
                        r["index"]
                        for r in sorted(
                            screen, key=lambda r: (-r["validation_ndcg"], r["index"])
                        )[:3]
                    ]
                    finalists = [r for r in screen if r["index"] in indices] + batch(
                        [(group, i, s) for i in indices for s in (123, 2026)]
                    )
                    finalists.sort(
                        key=lambda r: (r["index"], [42, 123, 2026].index(r["seed"]))
                    )
                    pd.DataFrame(finalists).to_csv(
                        directory / "finalists.tsv", sep="\t", index=False
                    )
                    means = [
                        dict(
                            index=i,
                            validation_ndcg=float(
                                np.mean(
                                    [
                                        next(
                                            r["validation_ndcg"]
                                            for r in finalists
                                            if r["index"] == i and r["seed"] == s
                                        )
                                        for s in [42, 123, 2026]
                                    ]
                                )
                            ),
                        )
                        for i in indices
                    ]
                    winner = sorted(
                        means, key=lambda r: (-r["validation_ndcg"], r["index"])
                    )[0]
                    selection = dict(
                        **winner,
                        temperature=plan["recipe"]["temperatures"][winner["index"]],
                        selection_seeds=[42, 123, 2026],
                        test_used=False,
                    )
                    if (directory / "selection.json").exists():
                        assert read(directory / "selection.json") == selection
                    else:
                        save(directory / "selection.json", selection)
                    final = [
                        r for r in finalists if r["index"] == winner["index"]
                    ] + batch([(group, winner["index"], s) for s in (7, 99)])
                    final.sort(key=lambda r: SEEDS.index(r["seed"]))
                    pd.DataFrame(final).to_csv(
                        directory / "final_training.tsv", sep="\t", index=False
                    )
                    for future in as_completed(
                        [pool.submit(analyze, group, s) for s in SEEDS]
                    ):
                        future.result()
            assert len(list((OUT / "fits").glob("*/*/complete.json"))) == 116
            assert len(list((OUT / "analysis").glob("*/*/complete.json"))) == 20
            save(
                OUT / "run_complete.json",
                dict(
                    passed=True,
                    identity=identity(),
                    fits=116,
                    groups=4,
                    selected_models=20,
                    analyses=20,
                    curve_rows=7040,
                    all_gpu_phases_complete=True,
                    test_used_for_selection=False,
                    completed_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=time.monotonic() - start,
                ),
            )
        except Exception:
            save(
                OUT / "failure.json",
                dict(
                    traceback=traceback.format_exc(),
                    utc=datetime.now(timezone.utc).isoformat(),
                ),
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["verify", "run"])
    args = parser.parse_args()
    if args.phase == "verify":
        verify_sources()
        print("FROZEN SOURCES VERIFIED")
    else:
        run()
