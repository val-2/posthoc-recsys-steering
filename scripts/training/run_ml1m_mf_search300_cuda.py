"""MovieLens 1M MF searches with a 300-epoch cap on a CUDA GPU (MF-softmax) and on CPU (MF-BPR).

Same searches, grids, seeds, sampling, losses, selection rule and resumable
fit loop as scripts/training/run_ml1m_mf_search300_cpu.py. The only change is
where the arithmetic runs: MF-softmax trains on CUDA (FP32, deterministic
algorithms, TF32 off) and is validated on CPU copies of the embeddings, as in
the CPU runner; MF-BPR keeps the original CPU trainer. Every fit of a search
runs on one platform: plan.json freezes the GPU model and library versions,
and a session on another GPU stops at verify(). Test labels are never read.
On a new machine, create a fresh plan with `prepare` before `run`.

    python -m scripts.training.run_ml1m_mf_search300_cuda prepare
    python -m scripts.training.run_ml1m_mf_search300_cuda smoke --epochs 10
    python -m scripts.training.run_ml1m_mf_search300_cuda run --gpu-workers 4 --cpu-workers 3
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# run_grid32_backbone_search hides the GPU at import (CPU runner); restored below.
_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")

import argparse
import fcntl
import hashlib
import multiprocessing
import platform
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd
import torch

from scripts.common.softmax_gpu_common import ROOT, SEEDS, read, save, sha
from scripts.training import run_ml1m_mf_search300_cpu as cpu
from scripts.training.run_softmax_selected_cpu import checkpoint

# CUDA reads the variable at its lazy initialization, after these imports.
if _VISIBLE is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _VISIBLE

original = cpu.original
OUT = ROOT / os.environ.get(
    "ML1M_SEARCH_OUT", "experiments/steering/ml1m_mf_search300_cuda_20261126"
)
# "cpu" only for the local check that this loop reproduces the CPU runner.
DEVICE = os.environ.get("ML1M_SEARCH_DEVICE", "cuda")
CAP, THREADS, TOTAL_FITS, ORDER = cpu.CAP, cpu.THREADS, cpu.TOTAL_FITS, cpu.ORDER
RUNTIME = None


def runtime():
    cuda = DEVICE == "cuda"
    return {
        "softmax_device": DEVICE,
        "bpr_device": "cpu",
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "training_dtype": "float32",
        "metric_dtype": "float64",
        "tf32": False,
        "deterministic": True,
        "threads": THREADS,
    }


def initialize(parent_pid):
    """Pool worker: exit with the coordinator, then the per-process settings."""
    Thread(target=cpu.exit_if_orphaned, args=(parent_pid,), daemon=True).start()
    setup()


def setup():
    global RUNTIME
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    RUNTIME = runtime()


def prepare():
    """Freeze the plan once; later launches must find the same sources and GPU."""
    if (OUT / "plan.json").exists():
        return verify()
    cpu.OUT = OUT
    recipe = cpu.softmax_recipe()
    bpr = read(cpu.BPR_PLAN)
    grid = cpu.grid32.grid_settings("bpr")
    stage1 = cpu.mf_plan(cpu.STAGE1)
    assert cpu.base.source_path(cpu.GROUP) == ROOT / recipe["source"]
    assert bpr["source"] == stage1["source"] == recipe["source"]
    assert bpr["settings"] == stage1["settings"] == grid
    assert bpr["inputs"] == recipe["inputs"]
    assert all(stage1["inputs"][k] == v for k, v in recipe["inputs"].items())
    assert bpr["manifest_sha256"] == stage1["source_manifest_sha256"]
    plan = {
        "created_utc": cpu.now(),
        "purpose": __doc__,
        "group": cpu.GROUP,
        "cap": CAP,
        "validation_every": 5,
        "early_stopping": False,
        "seeds": SEEDS,
        "screening_seed": 42,
        "finalists": 3,
        "selection_seeds": list(SEEDS[:3]),
        "selection_metric": "mean validation binary nDCG@10 on seeds 42/123/2026",
        "tie_break": "lowest grid index; earliest best epoch",
        "final_replicas": {
            "bpr_grid32": [7, 99],
            "softmax_grid32": [],
            "softmax_tau_l2": [7, 99],
        },
        "bpr_settings": grid,
        "softmax_recipe": recipe,
        "manifest_sha256": bpr["manifest_sha256"],
        "softmax_grid32_settings": cpu.stage1_settings(),
        "taus": original.TAUS,
        "rhos": original.RHOS,
        "softmax_device": DEVICE,
        "bpr_device": "cpu",
        "training_dtype": "float32",
        "metric_dtype": "float64",
        "threads_per_fit": THREADS,
        "fits": TOTAL_FITS,
        "runtime": runtime(),
        "test_used": False,
        "source_hashes": cpu.source_hashes(),
        "framework_source_hashes": cpu.framework_hashes(),
    }
    cpu.verify_inputs(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "plan.json", plan)
    return plan


def verify():
    plan = read(OUT / "plan.json")
    for name, digest in plan["source_hashes"].items():
        assert sha(ROOT / name) == digest, f"source changed: {name}"
    assert cpu.framework_hashes() == plan["framework_source_hashes"], "WarpRec changed"
    assert runtime() == plan["runtime"], f"runtime changed: {runtime()}"
    cpu.verify_inputs(plan)
    return plan


def validate(model, seen, mask, context):
    """Validation on CPU copies, as in the CPU runner (mask and context are on CPU)."""
    model.eval()
    with torch.no_grad():
        return original.common.validation_ndcg(
            model.user_embedding.weight.detach().cpu(),
            model.item_embedding.weight[: seen.shape[1]].detach().cpu(),
            mask,
            context,
        )


def restore(saved):
    """CPU runner restore, then the model and the Adam state move to the device."""
    model, _, rng = cpu.restore(saved, original.MFSoftmax)
    model = model.to(DEVICE)
    optimizer = model.configure_optimizers()
    optimizer.load_state_dict(saved["optimizer"])  # casts state to the parameters' device
    if DEVICE == "cuda" and "torch_cuda_rng" in saved:
        torch.cuda.set_rng_state_all(saved["torch_cuda_rng"])
    return model, optimizer, rng


def save_state(path, model, optimizer, rng, **metadata):
    if DEVICE == "cuda":
        metadata["torch_cuda_rng"] = torch.cuda.get_rng_state_all()
    checkpoint(path, model, optimizer, rng, **metadata)


def fit_softmax(search, index, seed, setting, out=None, cap=CAP):
    """fit_softmax of the CPU runner with the training arithmetic on DEVICE."""
    out = OUT if out is None else out
    frames, seen, data, mask, context = cpu.softmax_data()
    directory = out / search / "fits" / f"g{index:02d}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    spec = {
        "search": search,
        "index": index,
        "seed": seed,
        "setting": setting,
        "cap": cap,
        "runtime": RUNTIME,
    }
    best_path = directory / "best.pt"
    pending_best = directory / "best_pending.pt"
    resume_path = directory / "resume.pt"
    history_path = directory / "training.tsv"
    with (directory / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "complete.json").exists():
            old = read(directory / "complete.json")
            assert old["spec"] == spec and all(
                sha(directory / n) == h for n, h in old["files"].items()
            ), "completed fit changed"
            resume_path.unlink(missing_ok=True)
            return old["row"]
        if (directory / "spec.json").exists():
            assert read(directory / "spec.json") == spec, "incompatible partial fit"
        save(directory / "spec.json", spec)
        params = {
            "embedding_size": setting["dim"],
            "learning_rate": setting["lr"],
            "reg_weight": setting["reg"],
            "temperature": setting["temperature"],
            "batch_size": 2048,
            "epochs": cap,
        }
        # Built on CPU as in the CPU runner, then moved: same initial weights.
        model = original.MFSoftmax(params, data.info(), seed=seed).cpu().to(DEVICE)
        optimizer, rng = model.configure_optimizers(), np.random.default_rng(seed)
        best, best_epoch, history, first, elapsed, schedules = (
            -np.inf, 0, [], 1, 0.0, [],
        )
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            assert saved["spec"] == spec
            model, optimizer, rng = restore(saved)
            best, best_epoch, history = saved["best"], saved["best_epoch"], saved["history"]
            first, elapsed, schedules = saved["epoch"] + 1, saved["seconds"], saved["schedules"]
            del saved
            cpu.write_table(history_path, history)
            print(f"RESUME {search} g{index} s{seed} epoch {first}", flush=True)
        # resume.pt is the commit point. Recover a new best only if that epoch committed.
        if pending_best.exists():
            staged = torch.load(pending_best, map_location="cpu", weights_only=False)
            if staged["epoch"] == best_epoch:
                pending_best.replace(best_path)
            else:
                pending_best.unlink()
            del staged
        assert all(g["weight_decay"] == 0 for g in optimizer.param_groups)
        uu, ii = frames["train"].uidx.to_numpy(), frames["train"].iidx.to_numpy()
        started = time.monotonic()
        for epoch in range(first, cap + 1):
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
                *(torch.from_numpy(a).to(DEVICE) for a in (us, ps, ns)),
                chunk_size=8192,
            )
            if epoch % 5 == 0 or epoch == cap:
                value = validate(model, seen, mask, context)
                assert np.isfinite(value)
                seconds = elapsed + time.monotonic() - started
                history.append(
                    {"epoch": epoch, "nDCG_binary": value, "training_loss": loss,
                     "seconds": seconds}
                )
                improved = value > best
                if improved:
                    best, best_epoch = value, epoch
                    save_state(pending_best, model, optimizer, rng, spec=spec,
                               epoch=epoch, validation_ndcg=value)
                save_state(resume_path, model, optimizer, rng, spec=spec, epoch=epoch,
                           validation_ndcg=value, best=best, best_epoch=best_epoch,
                           history=history, seconds=seconds, schedules=schedules)
                if improved:
                    pending_best.replace(best_path)
                cpu.write_table(history_path, history)
                if epoch % 50 == 0:
                    print(f"EPOCH {search} g{index} s{seed} {epoch} val={value:.7f}",
                          flush=True)
        final_epoch = history[-1]["epoch"]
        assert [row["epoch"] for row in history] == [*range(5, cap, 5), cap]
        # Native checkpoint round trip, validation only.
        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        replay = validate(
            original.MFSoftmax.from_checkpoint(saved["warprec"]).cpu(), seen, mask, context
        )
        assert replay == best == saved["validation_ndcg"]
        row = dict(
            index=index, seed=seed, **setting, validation_ndcg=best,
            best_epoch=best_epoch, last_epoch=final_epoch, max_epochs=cap,
            seconds=elapsed + time.monotonic() - started, cap_censored=False,
            path=str(directory.relative_to(ROOT)),
        )
        # last.pt and resume.pt are the same state. Keep resume until complete.json commits.
        last_path = directory / "last.pt"
        last_path.unlink(missing_ok=True)
        os.link(resume_path, last_path)
        save(directory / "complete.json", {
            "passed": True, "spec": spec, "row": row, "test_used": False,
            "native_checkpoint_validation_exact": True,
            "files": {n: sha(directory / n) for n in ("best.pt", "last.pt", "training.tsv")},
        })
        resume_path.unlink()
        return row


def fit(job):
    search, index, seed, setting = job
    if search == "bpr_grid32":
        return search, cpu.fit_bpr(index, seed, setting, out=OUT)
    return search, fit_softmax(search, index, seed, setting)


def coordinate(gpu_workers, cpu_workers, plan):
    cpu.OUT = OUT  # Search writes its tables under cpu.OUT
    searches = {
        "bpr_grid32": cpu.Search("bpr_grid32", plan["bpr_settings"], (7, 99)),
        "softmax_grid32": cpu.Search("softmax_grid32", plan["softmax_grid32_settings"], ()),
        "softmax_tau_l2": cpu.Search("softmax_tau_l2", None, (7, 99)),
    }

    def start_tuning(chosen):
        searches["softmax_tau_l2"].settings = cpu.stage2_settings(chosen)

    searches["softmax_grid32"].on_selection = start_tuning
    kind = lambda name: "cpu" if name == "bpr_grid32" else "gpu"
    limits = {"gpu": gpu_workers, "cpu": cpu_workers}
    context = multiprocessing.get_context("spawn")
    pools = {
        k: ProcessPoolExecutor(max_workers=n, mp_context=context,
                               initializer=initialize, initargs=(os.getpid(),))
        for k, n in limits.items()
    }
    done_fits, started, inflight = 0, time.monotonic(), {}
    try:
        while True:
            for name in ORDER:
                k = kind(name)
                for key in searches[name].pending():
                    if sum(kind(n) == k for n, _ in inflight.values()) >= limits[k]:
                        break
                    inflight[pools[k].submit(fit, searches[name].job(key))] = (name, key)
                    print(f"DISPATCH {name} g{key[0]} s{key[1]}", flush=True)
            save(OUT / "progress.json", {
                "pid": os.getpid(), "fits_done": done_fits, "fits_total": TOTAL_FITS,
                "stages": {n: s.stage for n, s in searches.items()},
                "running": sorted(f"{n} g{k[0]} s{k[1]}" for n, k in inflight.values()),
                "hours": round((time.monotonic() - started) / 3600, 2),
                "checked_utc": cpu.now(),
            })
            if not inflight:
                break
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                inflight.pop(future)
                name, row = future.result()
                searches[name].record(row)
                done_fits += 1
                print(f"FIT {name} g{row['index']} s{row['seed']} best_epoch={row['best_epoch']} "
                      f"val={row['validation_ndcg']:.7f} seconds={row['seconds']:.0f}", flush=True)
    finally:
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
    assert done_fits == TOTAL_FITS and all(s.stage == "done" for s in searches.values())
    save(OUT / "run_complete.json",
         {"passed": True, "completed_utc": cpu.now(), "fits": done_fits, "test_used": False})


def run(gpu_workers, cpu_workers):
    setup()
    plan = prepare()
    receipt = {
        "pid": os.getpid(), "started_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv), "cwd": str(ROOT), "gpu_workers": gpu_workers,
        "cpu_workers": cpu_workers, "threads_per_fit": THREADS, "runtime": runtime(),
    }
    print(f"START {receipt['started_at']} PID {os.getpid()} gpu={gpu_workers} "
          f"cpu={cpu_workers} {runtime()['gpu']}", flush=True)
    save(OUT / "execution.json", dict(receipt, status="running"))
    (OUT / "failure.json").unlink(missing_ok=True)
    try:
        coordinate(gpu_workers, cpu_workers, plan)
        save(OUT / "execution.json", dict(receipt, status="complete", completed_utc=cpu.now()))
    except BaseException:
        save(OUT / "failure.json", {"utc": cpu.now(), "traceback": traceback.format_exc()})
        save(OUT / "execution.json", dict(receipt, status="failed", failed_utc=cpu.now()))
        raise


def smoke(epochs):
    """Softmax smoke of the CPU runner (dim 256, tau 0.5, L2 0.1) on DEVICE."""
    setup()
    setting = {"dim": 256, "lr": 0.0001, "negative": "uniform", "temperature": 0.5, "reg": 0.1}
    out = OUT / "smoke" / f"{DEVICE}_e{epochs}"
    row = fit_softmax("softmax", 17, 42, setting, out=out, cap=epochs)
    history = pd.read_csv(out / "softmax/fits/g17_s42/training.tsv", sep="\t",
                          float_precision="round_trip")
    values = dict(zip(history.epoch.astype(str), history.nDCG_binary))
    expected = {"5": 0.0671340583727234, "10": 0.07735970910913616}  # CPU runner smoke
    exact = all(values.get(e) == v for e, v in expected.items() if int(e) <= epochs)
    result = {"device": DEVICE, "runtime": runtime(), "epochs": epochs, "values": values,
              "cpu_reference": expected, "equal_to_cpu_reference": exact,
              "seconds_per_epoch": row["seconds"] / epochs}
    save(out / "results.json", result)
    print("SMOKE", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "run"))
    parser.add_argument("--gpu-workers", type=int, default=4)
    parser.add_argument("--cpu-workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if DEVICE == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable"
    if args.phase == "smoke":
        return smoke(args.epochs)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another process holds the experiment lock.\n")
        if args.phase == "prepare":
            setup()
            prepare()
        else:
            run(args.gpu_workers, args.cpu_workers)


if __name__ == "__main__":
    main()
