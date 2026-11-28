"""Train the backbones of the transfer check with frozen recipes.

The new split copies, model by model, the hyperparameters, the epoch cap,
the validation schedule and the stopping rule of the original dataset:
MovieLens100K random takes those of MovieLens100K temporal. Nothing is tuned. The five seeds are the seeds of
the original checkpoints and the kept epoch is the one with the best
validation binary nDCG@10 among the epochs checked every five.

MF-BPR and LightGCN-BPR go through ``train_publication_backbones.train``, the
trainer of the grid32 checkpoints, with the CPU cache of that search.
MF-softmax and LightGCN-softmax repeat the loop of
``run_softmax_selected_cpu.fit`` with the WarpRec models, the sampler, the
epoch step and the validation of that runner; only paths, receipts and the
resumable state belong to this script. The test interactions are never read.

``plan`` writes the job list; ``run`` trains every job not yet complete and
can run in two processes at once, because each fit takes a file lock;
``collect`` writes the evaluator plan with the checkpoints of every dataset
whose 20 fits are complete, keeping a partition already frozen in it.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import fcntl
import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.exposure import harness
from scripts.exposure.transfer import common
from scripts.training import run_softmax_selected_cpu as cpu
from scripts.training import train_publication_backbones as backbone
from scripts.training.cpu_backbone_cache import PreparedData

PLAN = common.STORE / "training_plan.json"
FITS = common.STORE / "fits"
# Hyperparameter selections of the thesis checkpoints (BPR grid search, softmax retraining).
GRID32 = harness.ARTIFACTS / "training/grid32_backbone_search"
SOFTMAX = harness.ARTIFACTS / "training/softmax_selected"
THREADS = 2


def template_job(group: str, model: str) -> dict:
    return next(
        j
        for j in harness.manifest_jobs((group,))
        if (j["group"], j["model"], j["seed"]) == (group, model, 42)
    )


def recipe_for(group: str, model: str) -> dict:
    """Frozen training recipe of ``model`` on the template of ``group``."""
    template = common.TEMPLATE[group]
    job = template_job(template, model)
    source = common.SOURCES[group]
    manifest = common.read_json(source / "manifest.json")
    inputs = {n: manifest["split_sha256"][n] for n in ("train", "validation")}
    base = dict(
        group=group,
        model=model,
        template=template,
        source=str(source),
        shape=[manifest["n_users"], manifest["n_items"]],
        inputs=inputs,
        loss=job["loss"],
        tau=job["tau"],
        rho=job["rho"],
        setting=job["setting"],
    )
    if job["loss"] == "bpr":
        folder = GRID32 / template / model
        policy = common.read_json(folder / "plan.json")["historical_policy"]
        selection = common.read_json(folder / "selection.json")
        if selection["hyperparameters"] != job["setting"]:
            raise ValueError("Template checkpoint differs from the grid32 selection")
        return dict(
            base,
            index=selection["index"],
            epochs=policy["epoch_budget"],
            patience=policy["patience"],
            min_epochs=policy["min_epochs"],
            validation_every=5,
        )
    plan = next(
        p
        for p in common.read_json(SOFTMAX / "plans.json")
        if (p["group"], p["model"]) == (template, model)
    )
    if plan["setting"] != job["setting"]:
        raise ValueError("Template checkpoint differs from the softmax selection")
    return dict(
        base,
        index=plan["index"],
        epochs=plan["epochs"],
        patience=plan["patience"],
        validation_every=plan["validation_every"],
        batch_size=plan["batch_size"],
        gradient_chunk_size=plan["gradient_chunk_size"],
    )


def make_plan(groups: list[str]) -> None:
    recipes = [recipe_for(g, m) for g in groups for m in common.MODELS]
    jobs = [
        dict(group=r["group"], model=r["model"], seed=s)
        for r in recipes
        for s in common.SEEDS
    ]
    plan = dict(recipes=recipes, jobs=jobs, threads=THREADS, test_used=False)
    if PLAN.exists() and common.read_json(PLAN) != plan:
        raise ValueError("Refusing to change the frozen training plan")
    harness.write_json(PLAN, plan)
    print(f"{len(jobs)} fits planned", flush=True)


def recipe(group: str, model: str) -> dict:
    return next(
        r
        for r in common.read_json(PLAN)["recipes"]
        if (r["group"], r["model"]) == (group, model)
    )


# --------------------------------------------------------------------------
# BPR backbones


def fit_bpr(spec: dict, job: dict, directory: Path) -> dict:
    torch.use_deterministic_algorithms(False)
    source = Path(spec["source"])
    hp = dict(
        spec["setting"], patience=spec["patience"], min_epochs=spec["min_epochs"]
    )
    path, value = backbone.train(
        source,
        spec["model"],
        hp,
        spec["index"],
        job["seed"],
        spec["epochs"],
        output_root=directory,
        prepared=PreparedData(source, spec["model"]),
    )
    selected = common.read_json(path / "training_selection.json")
    history = pd.read_csv(path / "training.tsv", sep="\t")
    return dict(
        **job,
        checkpoint=str(path / "checkpoint.pt"),
        checkpoint_sha256=selected["checkpoint_sha256"],
        validation_ndcg=value,
        best_epoch=int(selected["epoch"]),
        last_epoch=int(history.epoch.iloc[-1]),
        seconds=selected["seconds"],
    )


# --------------------------------------------------------------------------
# Softmax backbones


def softmax_inputs(spec: dict):
    original = cpu.original
    frames, seen = common.read_split(
        Path(spec["source"]), spec["inputs"], test=False
    )

    def renamed(frame):
        return frame[["uidx", "iidx", "rating"]].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        )

    data = original.Dataset(
        train_data=renamed(frames["train"]),
        eval_data=renamed(frames["validation"]),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    for key, size in zip(("user_mapping", "item_mapping"), seen.shape):
        if data.info()[key] != dict(zip(range(size), range(size))):
            raise ValueError("WarpRec changed the frozen ID mapping")
    return (
        frames,
        seen,
        data,
        original.common.SeenItems(seen, "cpu"),
        original.common.validation_context(
            frames["validation"], seen.shape, device="cpu"
        ),
    )


def embeddings(model, name):
    if name == "lightgcn_softmax":
        return model.propagate_embeddings()
    return model.user_embedding.weight, model.item_embedding.weight


def fit_softmax(spec: dict, job: dict, directory: Path) -> dict:
    """The loop of run_softmax_selected_cpu.fit with this script's paths."""
    torch.use_deterministic_algorithms(True)
    original = cpu.original
    name, seed, hp = spec["model"], job["seed"], spec["setting"]
    frames, seen, data, mask, context = softmax_inputs(spec)
    directory.mkdir(parents=True, exist_ok=True)
    marker = dict(spec=spec, job=job, threads=THREADS)
    if (directory / "spec.json").exists():
        if common.read_json(directory / "spec.json") != marker:
            raise ValueError("Preserved incompatible partial fit")
    harness.write_json(directory / "spec.json", marker)
    cls = original.MFSoftmax if name == "mf_softmax" else original.LightGCNSoftmax
    params = dict(
        embedding_size=hp["dim"],
        learning_rate=hp["lr"],
        reg_weight=hp["reg"],
        temperature=hp["temperature"],
        batch_size=spec["batch_size"],
        epochs=spec["epochs"],
    )
    kwargs = {}
    if name == "lightgcn_softmax":
        params["n_layers"] = hp["layers"]
        kwargs["interactions"] = data.train_set
    model = cls(params, data.info(), seed=seed, **kwargs).cpu()
    optimizer, rng = model.configure_optimizers(), np.random.default_rng(seed)
    best, best_epoch, history, first, elapsed = -float("inf"), 0, [], 1, 0.0
    if (directory / "resume.pt").exists():
        saved = torch.load(
            directory / "resume.pt", map_location="cpu", weights_only=False
        )
        if saved["spec"] != marker:
            raise ValueError("Resume state belongs to another fit")
        model, optimizer, rng = cpu.restore(saved, cls, data)
        best, best_epoch, history = saved["best"], saved["best_epoch"], saved["history"]
        first, elapsed = saved["epoch"] + 1, saved["seconds"]
    if any(g["weight_decay"] != 0 for g in optimizer.param_groups):
        raise ValueError("The L2 penalty must stay in the loss")
    uu, ii = frames["train"].uidx.to_numpy(), frames["train"].iidx.to_numpy()
    started = time.monotonic()
    for epoch in range(first, spec["epochs"] + 1):
        if spec["patience"] is not None and epoch - 1 - best_epoch >= spec["patience"]:
            break
        order = rng.permutation(len(uu))
        us, ps = uu[order], ii[order]
        ns = original.sampling.negative_samples(rng, us, seen)
        loss = original.training_epoch(
            model,
            optimizer,
            *(torch.from_numpy(a) for a in (us, ps, ns)),
            chunk_size=spec["gradient_chunk_size"],
        )
        if epoch % spec["validation_every"] == 0 or epoch == spec["epochs"]:
            model.eval()
            with torch.no_grad():
                eu, ei = embeddings(model, name)
                value = original.common.validation_ndcg(
                    eu, ei[: seen.shape[1]], mask, context
                )
            if not np.isfinite(value):
                raise FloatingPointError("Non-finite validation nDCG")
            seconds = elapsed + time.monotonic() - started
            history.append(
                dict(epoch=epoch, nDCG_binary=value, training_loss=loss, seconds=seconds)
            )
            if value > best:
                best, best_epoch = value, epoch
                cpu.checkpoint(
                    directory / "best.pt",
                    model,
                    optimizer,
                    rng,
                    spec=marker,
                    epoch=epoch,
                    validation_ndcg=value,
                )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            cpu.checkpoint(
                directory / "resume.pt",
                model,
                optimizer,
                rng,
                spec=marker,
                epoch=epoch,
                validation_ndcg=value,
                best=best,
                best_epoch=best_epoch,
                history=history,
                seconds=seconds,
                schedules=[],
            )
            print("EPOCH", job, epoch, round(value, 6), round(seconds, 1), flush=True)
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    reloaded = cls.from_checkpoint(saved["warprec"], **kwargs).cpu().eval()
    with torch.no_grad():
        eu, ei = embeddings(reloaded, name)
        replay = original.common.validation_ndcg(eu, ei[: seen.shape[1]], mask, context)
    if not replay == best == saved["validation_ndcg"]:
        raise ValueError("The saved checkpoint does not replay its validation nDCG")
    (directory / "resume.pt").unlink()
    return dict(
        **job,
        checkpoint=str(directory / "best.pt"),
        checkpoint_sha256=harness.sha(directory / "best.pt"),
        validation_ndcg=best,
        best_epoch=best_epoch,
        last_epoch=history[-1]["epoch"],
        seconds=history[-1]["seconds"],
    )


# --------------------------------------------------------------------------
# Queue


def fit(job: dict) -> dict | None:
    spec = recipe(job["group"], job["model"])
    folder = FITS / job["group"] / job["model"] / f"s{job['seed']}"
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "complete.json"
    if receipt.exists():
        return common.read_json(receipt)
    with (folder / "fit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if receipt.exists():
            return common.read_json(receipt)
        print("START", job, flush=True)
        if spec["loss"] == "bpr":
            row = fit_bpr(spec, job, folder)
        else:
            row = fit_softmax(spec, job, folder)
        if harness.sha(Path(row["checkpoint"])) != row["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after training")
        harness.write_json(receipt, dict(row, test_used=False))
        print("COMPLETE", row, flush=True)
        gc.collect()
        return row


def run(groups: list[str] | None) -> None:
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    jobs = common.read_json(PLAN)["jobs"]
    if groups:
        jobs = [j for j in jobs if j["group"] in groups]
    for job in jobs:
        fit(job)


def collect() -> None:
    """Write the evaluator plan of the completed fits."""
    plan = common.read_json(PLAN)
    complete = {
        group
        for group in dict.fromkeys(j["group"] for j in plan["jobs"])
        if all(
            (FITS / j["group"] / j["model"] / f"s{j['seed']}" / "complete.json").exists()
            for j in plan["jobs"]
            if j["group"] == group
        )
    }
    jobs = []
    for job in plan["jobs"]:
        if job["group"] not in complete:
            continue
        spec = recipe(job["group"], job["model"])
        folder = FITS / job["group"] / job["model"] / f"s{job['seed']}"
        row = common.read_json(folder / "complete.json")
        jobs.append(
            dict(
                group=job["group"],
                model=job["model"],
                seed=job["seed"],
                loss=spec["loss"],
                tau=spec["tau"],
                rho=spec["rho"],
                setting=spec["setting"],
                checkpoint=row["checkpoint"],
                checkpoint_sha256=row["checkpoint_sha256"],
                best_epoch=row["best_epoch"],
                last_epoch=row["last_epoch"],
                validation_ndcg=row["validation_ndcg"],
                seconds=row["seconds"],
            )
        )
    path = common.STORE / "evaluation_plan.json"
    previous = common.read_json(path)["groups"] if path.exists() else {}
    groups = {}
    for group in dict.fromkeys(j["group"] for j in jobs):
        source = Path(common.SOURCES[group])
        manifest = common.read_json(source / "manifest.json")
        groups[group] = dict(
            source=str(source),
            shape=[manifest["n_users"], manifest["n_items"]],
            inputs=manifest["split_sha256"],
            template=common.TEMPLATE[group],
        )
        # A partition frozen by evaluate.py freeze is kept across collections.
        if "partition" in previous.get(group, {}):
            groups[group]["partition"] = previous[group]["partition"]
    harness.write_json(path, dict(groups=groups, jobs=jobs))
    table = pd.DataFrame(jobs).drop(columns=["setting", "checkpoint"])
    harness.write_table(table, common.OUT / "training_summary.tsv")
    print(table.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("plan", "run", "collect"))
    parser.add_argument("--groups", nargs="*")
    args = parser.parse_args()
    if args.step == "plan":
        make_plan(args.groups or [common.ML_GROUP])
    elif args.step == "run":
        run(args.groups)
    else:
        collect()


if __name__ == "__main__":
    main()
