#!/usr/bin/env python3
"""Prepare or run the tau x L2 grid at the previous best softmax recipes.

Preparation is local and never trains. Production requires an empty CUDA GPU;
WarpRec owns models, loss, L2, optimizer, masking and validation nDCG. Historical
MF minibatches and exact full-epoch LightGCN updates are preserved. No test
labels, post-hoc sweeps or report publication are part of this runner.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import gc
import hashlib
from itertools import product
import math
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import warprec
from warprec.data.dataset import Dataset
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.mf_softmax import (
    MFSoftmax,
)
from warprec.recommenders.collaborative_filtering_recommender.graph_based.lightgcn_softmax import (
    LightGCNSoftmax,
)
from scripts.common import softmax_gpu_common as common
from scripts.common.softmax_gpu_common import ROOT, SEEDS, read, save, sha
from scripts.training import train_publication_backbones as sampling

OUT = ROOT / "experiments/steering/softmax_loss_tuning_20261107"
ORIGIN = ROOT / "experiments/steering/softmax_grid32_gpu"
TAUS = (0.1, 0.2, 0.5, 1.0)
RHOS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
RUNTIME = None


def now():
    return datetime.now(timezone.utc).isoformat()


def ranked(rows):
    """Historical deterministic tie-break; refuse non-finite validation."""
    if any(not math.isfinite(row["validation_ndcg"]) for row in rows):
        raise ValueError("Non-finite validation nDCG")
    return sorted(rows, key=lambda row: (-row["validation_ndcg"], row["index"]))


def prepare():
    """Verify the old validation selections and freeze a separate new plan."""
    if (OUT / "plan.json").exists():
        verify_sources(read(OUT / "plan.json"))
        return read(OUT / "plan.json")
    templates = read(ORIGIN / "plans.json")
    if len(templates) != 9:
        raise ValueError("Expected the nine existing softmax cases")
    sources = {
        str((ORIGIN / "plans.json").relative_to(ROOT)): sha(ORIGIN / "plans.json")
    }
    plans, recipes = [], []
    for template in templates:
        folder = ORIGIN / "groups" / template["group"] / template["model"]
        chosen = read(folder / "selection.json")
        screening = pd.read_csv(
            folder / "screening.tsv", sep="\t", float_precision="round_trip"
        ).to_dict("records")
        finalists = pd.read_csv(
            folder / "finalists.tsv", sep="\t", float_precision="round_trip"
        ).to_dict("records")
        indices = [row["index"] for row in ranked(screening)[:3]]
        if (
            len(screening) != 32
            or {r["index"] for r in screening} != set(range(32))
            or {(r["index"], r["seed"]) for r in finalists}
            != set(product(indices, SEEDS[:3]))
            or len(finalists) != 9
            or chosen["test_used"]
            or chosen["seeds"] != list(SEEDS[:3])
        ):
            raise ValueError("Historical validation selection is incomplete")
        winner = ranked(
            [
                dict(
                    index=i,
                    validation_ndcg=float(
                        np.mean(
                            [r["validation_ndcg"] for r in finalists if r["index"] == i]
                        )
                    ),
                )
                for i in indices
            ]
        )[0]
        if (
            chosen["index"] != winner["index"]
            or chosen["validation_ndcg"] != winner["validation_ndcg"]
        ):
            raise ValueError("Historical softmax winner differs from validation")
        if template["settings"][chosen["index"]] != chosen["setting"]:
            raise ValueError("Historical setting differs from its grid")
        for name in ("selection.json", "screening.tsv", "finalists.tsv"):
            sources[str((folder / name).relative_to(ROOT))] = sha(folder / name)
        plan = {
            key: deepcopy(template[key])
            for key in (
                "group",
                "model",
                "source",
                "shape",
                "inputs",
                "epochs",
                "validation_every",
            )
        }
        for split, digest in plan["inputs"].items():
            path = ROOT / plan["source"] / f"{split}.tsv"
            if sha(path) != digest:
                raise ValueError(f"Frozen input changed: {path}")
        fixed = {k: v for k, v in chosen["setting"].items() if k != "reg"}
        plan.update(
            reference_selection=str((folder / "selection.json").relative_to(ROOT)),
            reference_setting=chosen["setting"],
            fixed_hyperparameters=fixed,
            settings=[
                dict(**fixed, temperature=tau, reg=rho)
                for tau, rho in product(TAUS, RHOS)
            ],
            patience=60 if template["model"] == "lightgcn_softmax" else None,
            batch_size=2048,
            gradient_chunk_size=8192,
        )
        plans.append(plan)
        recipes.append(
            dict(
                group=plan["group"],
                model=plan["model"],
                epochs=plan["epochs"],
                reference_reg=chosen["setting"]["reg"],
                **fixed,
            )
        )
    # Pin the thesis modules actually imported by this path, including helpers.
    for module in tuple(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if (
            file
            and ROOT / "scripts" in Path(file).resolve().parents
            and Path(file).suffix == ".py"
        ):
            path = Path(file).resolve()
            sources[str(path.relative_to(ROOT))] = sha(path)
    framework = Path(warprec.__file__).resolve().parent
    framework_files = {
        str(p.relative_to(framework)): sha(p) for p in sorted(framework.rglob("*.py"))
    }
    save(OUT / "plans.json", plans)
    result = dict(
        schema_version=1,
        purpose="Softmax loss tuning at best softmax fixed recipes",
        created_utc=now(),
        reference_loss="softmax",
        taus=TAUS,
        rhos=RHOS,
        cases=9,
        configurations_per_case=24,
        fits_per_case=32,
        fits_expected=288,
        reused_historical_fits=0,
        screening_seeds=[42],
        finalists=3,
        selection_seeds=SEEDS[:3],
        final_seeds=SEEDS,
        selection_metric="validation binary nDCG@10",
        tie_break="lowest grid index; earliest best epoch",
        boundary_handling="accept winner; record boundary; no expansion",
        test_used=False,
        penalty="WarpRec EmbLoss(initial user, positive, sampled negative)",
        additional_weight_decay=0.0,
        similarity="dot",
        plans_sha256=sha(OUT / "plans.json"),
        source_hashes=dict(sorted(sources.items())),
        framework_source_hashes=framework_files,
        framework_base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=framework.parent, text=True
        ).strip(),
    )
    pd.DataFrame(recipes).to_csv(
        OUT / "softmax_reference_recipes.tsv", sep="\t", index=False
    )
    save(OUT / "plan.json", result)
    return result


def verify_sources(plan):
    if sha(OUT / "plans.json") != plan["plans_sha256"]:
        raise ValueError("New plans changed")
    for name, digest in plan["source_hashes"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Thesis source changed: {name}")
    framework = Path(warprec.__file__).resolve().parent
    actual = {str(p.relative_to(framework)): sha(p) for p in framework.rglob("*.py")}
    if actual != plan["framework_source_hashes"]:
        raise ValueError("Imported WarpRec differs from the frozen source manifest")


def preflight():
    """Check once that the GPU is free before launching the workers."""
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    resources = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if processes or len(resources) != 1:
        raise RuntimeError(
            "GPU occupied by another process or more than one GPU visible"
        )
    free, utilization = map(int, resources[0].split(","))
    # Conservative operational gate for the planned four-worker A6000 run.
    if free < 36864 or utilization > 10:
        raise RuntimeError("Not enough free GPU memory or the GPU is busy")
    return dict(
        checked_utc=now(),
        processes=processes,
        free_mib=free,
        utilization_pct=utilization,
    )


def initialize():
    global RUNTIME
    plan = read(OUT / "plan.json")
    verify_sources(plan)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    RUNTIME = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        numpy=np.__version__,
        pandas=pd.__version__,
        python=platform.python_version(),
        device="cuda",
        gpu=torch.cuda.get_device_name(),
        training_dtype="float32",
        metric_dtype="float64",
        amp=False,
        tf32=False,
    )


@lru_cache(maxsize=2)
def prepared(group, model_name):
    plan = next(
        p
        for p in read(OUT / "plans.json")
        if (p["group"], p["model"]) == (group, model_name)
    )
    frames, seen = common.source_data(plan)  # Never loads test labels.

    def renamed(frame):
        return frame[["uidx", "iidx", "rating"]].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        )

    data = Dataset(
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
        plan,
        frames,
        seen,
        data,
        common.SeenItems(seen, "cuda"),
        common.validation_context(frames["validation"], seen.shape),
    )


def training_epoch(model, optimizer, users, positives, negatives, *, chunk_size=8192):
    """Native MF step or exact LightGCN full-epoch gradient and native EmbLoss."""
    model.train()
    loss_sum = next(model.parameters()).new_zeros(())
    if isinstance(model, MFSoftmax):
        for start in range(0, len(users), model.batch_size):
            batch = tuple(
                v[start : start + model.batch_size]
                for v in (users, positives, negatives)
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_step(batch, start // model.batch_size)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(batch[0]) / len(users)
    else:
        optimizer.zero_grad(set_to_none=True)
        eu, ei = model.forward()
        live = torch.cat([eu, ei])
        leaf = live.detach().requires_grad_(True)
        for start in range(0, len(users), chunk_size):
            ids, pos = (
                users[start : start + chunk_size],
                positives[start : start + chunk_size],
            )
            loss = (
                model.data_loss(leaf[ids], leaf[len(eu) :], pos) * len(ids) / len(users)
            )
            loss.backward()
            loss_sum += loss.detach()
        live.backward(leaf.grad)
        # Chunked native EmbLoss avoids duplicating its formula or materializing
        # all interaction embeddings at once. Every triple keeps its weight.
        for start in range(0, len(users), chunk_size):
            u, p, n = (
                v[start : start + chunk_size] for v in (users, positives, negatives)
            )
            penalty = (
                model.reg_weight
                * model.reg_loss(
                    model.user_embedding(u),
                    model.item_embedding(p),
                    model.item_embedding(n),
                )
                * len(u)
                / len(users)
            )
            penalty.backward()
            loss_sum += penalty.detach()
        optimizer.step()
    if not torch.isfinite(loss_sum):
        raise FloatingPointError("Non-finite training objective")
    return float(loss_sum)


def checkpoint(path, model, optimizer, rng, **metadata):
    """Retain native full model state, initial embeddings and resume inputs."""
    temp = path.with_suffix(".tmp")
    torch.save(
        dict(
            warprec=model.get_state(),
            optimizer=optimizer.state_dict(),
            numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
            **metadata,
        ),
        temp,
    )
    temp.replace(path)


def fit(group, model_name, index, seed):
    plan, frames, seen, data, mask, context = prepared(group, model_name)
    hp = plan["settings"][index]
    directory = OUT / "fits" / group / model_name / f"g{index:02d}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    spec = dict(
        plan_sha256=sha(OUT / "plan.json"), setting=hp, seed=seed, runtime=RUNTIME
    )
    with (directory / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = directory / "complete.json"
        if complete.exists():
            previous = read(complete)
            if previous["spec"] != spec or any(
                sha(directory / k) != v for k, v in previous["files"].items()
            ):
                raise ValueError("Completed fit changed; preserved without reuse")
            return previous["row"]
        if (directory / "spec.json").exists() and read(directory / "spec.json") != spec:
            raise ValueError(
                "Partial fit specification changed; preserved without overwrite"
            )
        save(directory / "spec.json", spec)
        params = dict(
            embedding_size=hp["dim"],
            learning_rate=hp["lr"],
            reg_weight=hp["reg"],
            temperature=hp["temperature"],
            batch_size=plan["batch_size"],
            epochs=plan["epochs"],
        )
        cls = MFSoftmax
        kwargs = {}
        if model_name == "lightgcn_softmax":
            cls = LightGCNSoftmax
            params["n_layers"] = hp["layers"]
            kwargs["interactions"] = data.train_set
        model = cls(params, data.info(), seed=seed, **kwargs).to("cuda")
        optimizer = model.configure_optimizers()
        if any(group["weight_decay"] for group in optimizer.param_groups):
            raise ValueError("Unexpected additional optimizer weight decay")
        # Partial fits restart deterministically from the same seed; only complete
        # receipts are cache hits. Last checkpoints retain state for later audit.
        rng = np.random.default_rng(seed)
        uu, ii = frames["train"].uidx.to_numpy(), frames["train"].iidx.to_numpy()
        best, best_epoch, history = -math.inf, 0, []
        started, schedule = time.monotonic(), hashlib.sha256()
        for epoch in range(1, plan["epochs"] + 1):
            order = rng.permutation(len(uu))
            us, ps = uu[order], ii[order]
            ns = sampling.negative_samples(rng, us, seen)
            for array in (us, ps, ns):
                schedule.update(array.astype("<i8", copy=False).tobytes())
            u, p, n = (torch.from_numpy(a).to("cuda") for a in (us, ps, ns))
            loss = training_epoch(
                model, optimizer, u, p, n, chunk_size=plan["gradient_chunk_size"]
            )
            if epoch % plan["validation_every"] == 0 or epoch == plan["epochs"]:
                model.eval()
                with torch.no_grad():
                    if model_name == "lightgcn_softmax":
                        eu, ei = model.propagate_embeddings()
                    else:
                        eu, ei = (
                            model.user_embedding.weight,
                            model.item_embedding.weight,
                        )
                    value = common.validation_ndcg(
                        eu, ei[: seen.shape[1]], mask, context
                    )
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite validation nDCG")
                history.append(
                    dict(
                        epoch=epoch,
                        nDCG_binary=value,
                        training_loss=loss,
                        seconds=time.monotonic() - started,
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
                print(group, model_name, index, seed, epoch, value, flush=True)
                if (
                    plan["patience"] is not None
                    and epoch - best_epoch >= plan["patience"]
                ):
                    break
        checkpoint(
            directory / "last.pt",
            model,
            optimizer,
            rng,
            spec=spec,
            epoch=epoch,
            validation_ndcg=value,
            best_epoch=best_epoch,
            history=history,
            batch_schedule_sha256=schedule.hexdigest(),
        )
        row = dict(
            index=index,
            seed=seed,
            validation_ndcg=best,
            best_epoch=best_epoch,
            last_epoch=epoch,
            seconds=time.monotonic() - started,
            **hp,
        )
        save(
            complete,
            dict(
                spec=spec,
                row=row,
                test_used=False,
                batch_schedule_sha256=schedule.hexdigest(),
                files={
                    name: sha(directory / name)
                    for name in ("best.pt", "last.pt", "training.tsv")
                },
            ),
        )
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        return row


def coordinate(plan, pool):
    directory = OUT / "groups" / plan["group"] / plan["model"]
    directory.mkdir(parents=True, exist_ok=True)

    def batch(pairs, stage):
        futures = [
            pool.submit(fit, plan["group"], plan["model"], i, s) for i, s in pairs
        ]
        rows = []
        for future in as_completed(futures):
            rows.append(future.result())
            save(
                directory / "status.json",
                dict(stage=stage, completed=len(rows), total=len(futures)),
            )
        return rows

    screening = batch(product(range(len(plan["settings"])), [42]), "screening")
    indices = [r["index"] for r in ranked(screening)[:3]]
    save(
        directory / "shortlist.json", dict(indices=indices, seeds=[42], test_used=False)
    )
    finalists = [r for r in screening if r["index"] in indices] + batch(
        product(indices, SEEDS[1:3]), "finalists"
    )
    finalists.sort(key=lambda row: (row["index"], SEEDS.index(row["seed"])))
    winner = ranked(
        [
            dict(
                index=i,
                validation_ndcg=float(
                    np.mean(
                        [r["validation_ndcg"] for r in finalists if r["index"] == i]
                    )
                ),
            )
            for i in indices
        ]
    )[0]
    chosen_hp = plan["settings"][winner["index"]]
    chosen = dict(
        **winner,
        setting=chosen_hp,
        seeds=list(SEEDS[:3]),
        test_used=False,
        boundary={
            "temperature": chosen_hp["temperature"] in (TAUS[0], TAUS[-1]),
            "reg": chosen_hp["reg"] in (RHOS[0], RHOS[-1]),
        },
    )
    selected = directory / "selection.json"
    if selected.exists() and read(selected) != chosen:
        raise ValueError("Frozen validation selection changed")
    save(selected, chosen)
    final = [r for r in finalists if r["index"] == winner["index"]] + batch(
        product([winner["index"]], SEEDS[3:]), "final_replicas"
    )
    for name, rows in (
        ("screening", screening),
        ("finalists", finalists),
        ("final_training", final),
    ):
        pd.DataFrame(
            sorted(rows, key=lambda r: (r["index"], SEEDS.index(r["seed"])))
        ).to_csv(directory / f"{name}.tsv", sep="\t", index=False)
    save(
        directory / "complete.json",
        dict(
            passed=True, selection=chosen, fits=32, final_seeds=SEEDS, test_used=False
        ),
    )


def run():
    plan = read(OUT / "plan.json")
    verify_sources(plan)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "run_complete.json").exists():
            raise RuntimeError("Run already complete; do not launch another production")
        resources = preflight()
        if (OUT / "failure.json").exists():
            archive = OUT / "failures" / f"{time.time_ns()}.json"
            archive.parent.mkdir(exist_ok=True)
            (OUT / "failure.json").replace(archive)
        save(
            OUT / "execution.json",
            dict(
                status="running",
                pid=os.getpid(),
                launched_utc=now(),
                workers=4,
                fits_expected=288,
                resource_check=resources,
            ),
        )
        started, failures = time.monotonic(), []
        with ProcessPoolExecutor(
            max_workers=4,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize,
        ) as pool:
            with ThreadPoolExecutor(max_workers=9) as coordinators:
                futures = {
                    coordinators.submit(coordinate, p, pool): p
                    for p in read(OUT / "plans.json")
                }
                for future in as_completed(futures):
                    p = futures[future]
                    try:
                        future.result()
                    except Exception as error:
                        failures.append(
                            dict(
                                group=p["group"],
                                model=p["model"],
                                error=repr(error),
                                traceback=traceback.format_exc(),
                            )
                        )
                        save(OUT / "failure.json", failures)
        if failures:
            save(
                OUT / "execution.json",
                dict(status="failed", failed_utc=now(), failures=failures),
            )
            raise RuntimeError("Failures recorded; completed fits preserved")
        save(
            OUT / "run_complete.json",
            dict(
                passed=True,
                completed_utc=now(),
                fits=288,
                selected_models=45,
                groups=9,
                all_tuning_gpu_phases_complete=True,
                test_used=False,
                seconds=time.monotonic() - started,
                plan_sha256=sha(OUT / "plan.json"),
            ),
        )
        save(
            OUT / "execution.json",
            dict(status="tuning_complete", completed_utc=now(), fits=288),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare()
        print(
            f"Prepared {result['cases']} cases, {result['fits_expected']} planned fits; no training executed"
        )
    else:
        run()
