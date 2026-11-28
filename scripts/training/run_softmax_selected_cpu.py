"""Recreate only the 45 already selected softmax replicas on CPU.

The original trainer owns the scientific update. This adapter changes device,
output scope and orchestration, adds resumable CPU receipts, and never tunes
hyperparameters or reads test targets. Old CUDA evidence remains untouched.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import gc
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import warprec

from scripts.training import run_softmax_loss_tuning as original
from scripts.common.softmax_gpu_common import ROOT, SEEDS, read, save, sha

OUT = ROOT / "experiments/steering/softmax_selected_cpu_20261111"
SOURCE = ROOT / "experiments/steering/softmax_loss_tuning_20261107"
RUNTIME = None


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    if (OUT / "plan.json").exists():
        verify()
        return
    plans, jobs, sources = [], [], {}
    for p in read(SOURCE / "plans.json"):
        selected = SOURCE / "groups" / p["group"] / p["model"] / "selection.json"
        choice = read(selected)
        assert (
            not choice["test_used"]
            and p["settings"][choice["index"]] == choice["setting"]
        )
        case = {
            k: p[k]
            for k in (
                "group",
                "model",
                "source",
                "shape",
                "inputs",
                "epochs",
                "validation_every",
                "patience",
                "batch_size",
                "gradient_chunk_size",
            )
        }
        case.update(
            index=choice["index"],
            setting=choice["setting"],
            selection_source=str(selected.relative_to(ROOT)),
        )
        sources[str(selected.relative_to(ROOT))] = sha(selected)
        for split, digest in p["inputs"].items():
            assert sha(ROOT / p["source"] / f"{split}.tsv") == digest
        plans.append(case)
        jobs.extend(dict(group=p["group"], model=p["model"], seed=s) for s in SEEDS)
    jobs.sort(
        key=lambda j: (
            j["group"] != "ml100k_temporal",
            j["model"] != "mf_softmax",
            j["seed"] != 42,
            j["group"],
            j["model"],
            SEEDS.index(j["seed"]),
        )
    )
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if (
            path
            and ROOT / "scripts" in Path(path).resolve().parents
            and Path(path).suffix == ".py"
        ):
            sources[str(Path(path).resolve().relative_to(ROOT))] = sha(path)
    sources["scripts/training/run_softmax_selected_cpu.py"] = sha(__file__)
    for path in (SOURCE / "plan.json", SOURCE / "plans.json"):
        sources[str(path.relative_to(ROOT))] = sha(path)
    framework = Path(warprec.__file__).resolve().parent
    hashes = {str(p.relative_to(framework)): sha(p) for p in framework.rglob("*.py")}
    previous = read(SOURCE / "plan.json")["framework_source_hashes"]
    changed = [
        k for k in previous.keys() | hashes.keys() if previous.get(k) != hashes.get(k)
    ]
    assert set(changed) == {
        "recommenders/collaborative_filtering_recommender/graph_based/popdcl.py",
        "utils/config/recommender_model_config/collaborative_filtering_config/graph_based_config.py",
    }
    save(OUT / "plans.json", plans)
    save(
        OUT / "plan.json",
        dict(
            created_utc=now(),
            purpose=__doc__,
            execution_device="cpu",
            training_dtype="float32",
            metric_dtype="float64",
            workers=2,
            threads_per_fit=2,
            jobs=jobs,
            fits_expected=45,
            groups=9,
            seeds=SEEDS,
            new_hyperparameter_search=False,
            hyperparameters_selected_on_prior_CUDA_validation=True,
            CPU_CUDA_equivalence_claimed=False,
            test_used=False,
            plans_sha256=sha(OUT / "plans.json"),
            source_hashes=sources,
            framework_source_hashes=hashes,
            framework_changes_since_CUDA=changed,
            framework_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=framework.parent, text=True
            ).strip(),
        ),
    )


def verify():
    plan = read(OUT / "plan.json")
    assert sha(OUT / "plans.json") == plan["plans_sha256"]
    for name, digest in plan["source_hashes"].items():
        assert sha(ROOT / name) == digest, name
    framework = Path(warprec.__file__).resolve().parent
    assert {
        str(p.relative_to(framework)): sha(p) for p in framework.rglob("*.py")
    } == plan["framework_source_hashes"]
    return plan


def initialize():
    global RUNTIME
    verify()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RUNTIME = dict(
        device="cpu",
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        python=platform.python_version(),
        training_dtype="float32",
        metric_dtype="float64",
        threads=2,
    )


@lru_cache(maxsize=1)
def prepared(group, model):
    p = next(
        p
        for p in read(OUT / "plans.json")
        if (p["group"], p["model"]) == (group, model)
    )
    frames, seen = original.common.source_data(p)
    rename = lambda f: f[["uidx", "iidx", "rating"]].rename(
        columns={"uidx": "user_id", "iidx": "item_id"}
    )
    data = original.Dataset(
        train_data=rename(frames["train"]),
        eval_data=rename(frames["validation"]),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    for key, size in zip(("user_mapping", "item_mapping"), seen.shape):
        assert data.info()[key] == dict(zip(range(size), range(size)))
    return (
        p,
        frames,
        seen,
        data,
        original.common.SeenItems(seen, "cpu"),
        original.common.validation_context(
            frames["validation"], seen.shape, device="cpu"
        ),
    )


def checkpoint(path, model, optimizer, rng, **metadata):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            warprec=model.get_state(),
            optimizer=optimizer.state_dict(),
            numpy_rng=rng.bit_generator.state,
            numpy_global_rng=np.random.get_state(),
            python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),
            **metadata,
        ),
        temporary,
    )
    temporary.replace(path)


def restore(saved, cls, data=None):
    kwargs = (
        dict(interactions=data.train_set)
        if data is not None and cls is original.LightGCNSoftmax
        else {}
    )
    model = cls.from_checkpoint(saved["warprec"], **kwargs).cpu()
    optimizer = model.configure_optimizers()
    optimizer.load_state_dict(saved["optimizer"])
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["numpy_rng"]
    np.random.set_state(saved["numpy_global_rng"])
    random.setstate(saved["python_rng"])
    torch.set_rng_state(saved["torch_rng"])
    return model, optimizer, rng


def fit(job):
    verify()
    group, name, seed = (job[k] for k in ("group", "model", "seed"))
    p, frames, seen, data, mask, context = prepared(group, name)
    hp = p["setting"]
    directory = OUT / "fits" / group / name / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(
        plan_sha256=sha(OUT / "plan.json"), job=job, setting=hp, runtime=RUNTIME
    )
    with (directory / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "complete.json").exists():
            old = read(directory / "complete.json")
            assert old["spec"] == spec and all(
                sha(directory / n) == h for n, h in old["files"].items()
            )
            return old["row"]
        if (directory / "spec.json").exists():
            assert read(directory / "spec.json") == spec, (
                "Preserved incompatible partial fit"
            )
        save(directory / "spec.json", spec)
        cls = original.MFSoftmax if name == "mf_softmax" else original.LightGCNSoftmax
        params = dict(
            embedding_size=hp["dim"],
            learning_rate=hp["lr"],
            reg_weight=hp["reg"],
            temperature=hp["temperature"],
            batch_size=p["batch_size"],
            epochs=p["epochs"],
        )
        kwargs = {}
        if name == "lightgcn_softmax":
            params["n_layers"] = hp["layers"]
            kwargs["interactions"] = data.train_set
        model = cls(params, data.info(), seed=seed, **kwargs).cpu()
        optimizer, rng = model.configure_optimizers(), np.random.default_rng(seed)
        best, best_epoch, history, first, elapsed, schedules = (
            -float("inf"),
            0,
            [],
            1,
            0.0,
            [],
        )
        if (directory / "resume.pt").exists():
            saved = torch.load(
                directory / "resume.pt", map_location="cpu", weights_only=False
            )
            assert saved["spec"] == spec
            model, optimizer, rng = restore(saved, cls, data)
            best, best_epoch, history = (
                saved["best"],
                saved["best_epoch"],
                saved["history"],
            )
            first, elapsed, schedules = (
                saved["epoch"] + 1,
                saved["seconds"],
                saved["schedules"],
            )
        assert all(g["weight_decay"] == 0 for g in optimizer.param_groups)
        uu, ii = frames["train"].uidx.to_numpy(), frames["train"].iidx.to_numpy()
        started = time.monotonic()
        for epoch in range(first, p["epochs"] + 1):
            if p["patience"] is not None and epoch - 1 - best_epoch >= p["patience"]:
                break
            order = rng.permutation(len(uu))
            us, ps = uu[order], ii[order]
            ns = original.sampling.negative_samples(rng, us, seen)
            digest = hashlib.sha256()
            for a in (us, ps, ns):
                digest.update(a.astype("<i8", copy=False).tobytes())
            schedules.append(digest.hexdigest())
            loss = original.training_epoch(
                model,
                optimizer,
                *(torch.from_numpy(a) for a in (us, ps, ns)),
                chunk_size=p["gradient_chunk_size"],
            )
            if epoch % p["validation_every"] == 0 or epoch == p["epochs"]:
                model.eval()
                with torch.no_grad():
                    eu, ei = (
                        model.propagate_embeddings()
                        if name == "lightgcn_softmax"
                        else (model.user_embedding.weight, model.item_embedding.weight)
                    )
                    value = original.common.validation_ndcg(
                        eu, ei[: seen.shape[1]], mask, context
                    )
                assert np.isfinite(value)
                seconds = elapsed + time.monotonic() - started
                history.append(
                    dict(
                        epoch=epoch,
                        nDCG_binary=value,
                        training_loss=loss,
                        seconds=seconds,
                    )
                )
                if value > best:
                    best, best_epoch = value, epoch
                    checkpoint(
                        directory / "best.pt",
                        model,
                        optimizer,
                        rng,
                        spec=spec,
                        epoch=epoch,
                        validation_ndcg=value,
                    )
                pd.DataFrame(history).to_csv(
                    directory / "training.tsv", sep="\t", index=False
                )
                checkpoint(
                    directory / "resume.pt",
                    model,
                    optimizer,
                    rng,
                    spec=spec,
                    epoch=epoch,
                    validation_ndcg=value,
                    best=best,
                    best_epoch=best_epoch,
                    history=history,
                    seconds=seconds,
                    schedules=schedules,
                )
                save(
                    directory / "progress.json",
                    dict(
                        pid=os.getpid(),
                        epoch=epoch,
                        cap=p["epochs"],
                        best_epoch=best_epoch,
                        validation_ndcg=value,
                        seconds=seconds,
                        checked_utc=now(),
                    ),
                )
                print(
                    "EPOCH",
                    group,
                    name,
                    seed,
                    epoch,
                    value,
                    round(seconds, 1),
                    flush=True,
                )
        # Resume may already be at a stopping boundary; use its last saved epoch.
        final_epoch, value = history[-1]["epoch"], history[-1]["nDCG_binary"]
        checkpoint(
            directory / "last.pt",
            model,
            optimizer,
            rng,
            spec=spec,
            epoch=final_epoch,
            validation_ndcg=value,
            best_epoch=best_epoch,
            history=history,
            schedules=schedules,
        )
        row = dict(
            **job,
            index=p["index"],
            validation_ndcg=best,
            best_epoch=best_epoch,
            last_epoch=final_epoch,
            seconds=elapsed + time.monotonic() - started,
            **hp,
        )
        # Real native checkpoint round trip, evaluated on validation only.
        saved = torch.load(
            directory / "best.pt", map_location="cpu", weights_only=False
        )
        reloaded = cls.from_checkpoint(saved["warprec"], **kwargs).cpu().eval()
        with torch.no_grad():
            eu, ei = (
                reloaded.propagate_embeddings()
                if name == "lightgcn_softmax"
                else (reloaded.user_embedding.weight, reloaded.item_embedding.weight)
            )
            replay = original.common.validation_ndcg(
                eu, ei[: seen.shape[1]], mask, context
            )
        assert replay == best == saved["validation_ndcg"]
        save(
            directory / "complete.json",
            dict(
                passed=True,
                spec=spec,
                row=row,
                test_used=False,
                native_checkpoint_validation_exact=True,
                files={
                    n: sha(directory / n)
                    for n in ("best.pt", "last.pt", "training.tsv")
                },
            ),
        )
        print("COMPLETE", group, name, seed, round(row["seconds"], 1), flush=True)
        del model, reloaded, saved, optimizer
        gc.collect()
        return row


def run():
    plan = verify()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert read(OUT / "integration_verified.json")["passed"]
        save(
            OUT / "execution.json",
            dict(
                status="running",
                pid=os.getpid(),
                started_utc=now(),
                workers=2,
                fits_expected=45,
            ),
        )
        try:
            with ProcessPoolExecutor(
                max_workers=2,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize,
            ) as pool:
                # The first real fit must pass native checkpoint replay before expansion.
                rows = [pool.submit(fit, plan["jobs"][0]).result()]
                save(
                    OUT / "pilot_verified.json",
                    dict(
                        passed=True,
                        row=rows[0],
                        checked_utc=now(),
                        CPU_CUDA_equivalence_claimed=False,
                    ),
                )
                for future in as_completed(
                    [pool.submit(fit, j) for j in plan["jobs"][1:]]
                ):
                    rows.append(future.result())
                    save(
                        OUT / "progress.json",
                        dict(completed=len(rows), expected=45, checked_utc=now()),
                    )
            assert len(rows) == 45
            pd.DataFrame(rows).to_csv(
                OUT / "selected_validation.tsv", sep="\t", index=False
            )
            save(
                OUT / "run_complete.json",
                dict(
                    passed=True,
                    completed_utc=now(),
                    fits=45,
                    groups=9,
                    execution_device="cpu",
                    test_used=False,
                    native_checkpoint_replay_exact=True,
                ),
            )
            save(
                OUT / "execution.json",
                dict(
                    status="training_complete",
                    pid=os.getpid(),
                    completed_utc=now(),
                    fits=45,
                ),
            )
        except BaseException:
            save(
                OUT / "failure.json", dict(utc=now(), traceback=traceback.format_exc())
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    prepare() if args.phase == "prepare" else run()
