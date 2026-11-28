"""MovieLens 1M MF searches again, with a 300-epoch cap, on the local CPU.

On MovieLens 1M the three validation searches of the MF models stopped at 150
epochs, while every other case used 300; all cases now use 300.
This runner repeats them with cap 300: the BPR grid32, the softmax grid32 at
tau = 1 and the tau x L2 tuning of softmax at the recipe chosen by the second.
Grids, selection seeds, batches, sampling, losses and the selection rule are
those of the original searches. The first softmax winner feeds the second
search directly. Test labels are never read.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import platform
import shlex
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from datetime import UTC, datetime
from functools import lru_cache
from itertools import product
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd
import torch

import warprec
from scripts.common.softmax_gpu_common import ROOT, SEEDS, read, save, sha
from scripts.training import run_extended_backbone_search as base
from scripts.training import run_grid32_backbone_search as grid32
from scripts.training import run_softmax_loss_tuning as original
from scripts.training.cpu_backbone_cache import PreparedData
from scripts.training.run_softmax_selected_cpu import checkpoint, restore

OUT = ROOT / "experiments/steering/ml1m_mf_search300_20261123"
CAP = 300
THREADS = 2
GROUP = "ml1m_temporal"
STAGE1 = ROOT / "experiments/steering/softmax_grid32_gpu"
STAGE2 = ROOT / "experiments/steering/softmax_loss_tuning_20261107"
BPR_PLAN = grid32.OUT / GROUP / "bpr" / "plan.json"
TOTAL_FITS = 110
# Scheduling priority: the softmax chain is the critical path.
ORDER = ("softmax_tau_l2", "softmax_grid32", "bpr_grid32")
RUNTIME = None


def now():
    return datetime.now(UTC).isoformat()


def mf_plan(directory):
    return next(
        p
        for p in read(directory / "plans.json")
        if (p["group"], p["model"]) == (GROUP, "mf_softmax")
    )


def softmax_recipe():
    plan = mf_plan(STAGE2)
    keys = ("group", "model", "source", "shape", "validation_every")
    recipe = {k: plan[k] for k in keys}
    recipe["inputs"] = {k: plan["inputs"][k] for k in ("train", "validation")}
    assert (plan["batch_size"], plan["patience"], plan["validation_every"]) == (
        2048,
        None,
        5,
    )
    return recipe


def stage1_settings():
    plan = mf_plan(STAGE1)
    assert len(plan["settings"]) == 32
    # Temperature 1 is the default of MFSoftmax, i.e. the loss of the first stage.
    return [dict(s, temperature=1.0) for s in plan["settings"]]


def stage2_settings(chosen):
    fixed = {k: chosen[k] for k in ("dim", "lr", "negative")}
    return [
        dict(fixed, temperature=t, reg=r)
        for t, r in product(original.TAUS, original.RHOS)
    ]


def source_hashes():
    sources = {}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if (
            path
            and ROOT / "scripts" in Path(path).resolve().parents
            and path.endswith(".py")
        ):
            sources[str(Path(path).resolve().relative_to(ROOT))] = sha(path)
    for path in (STAGE1 / "plans.json", STAGE2 / "plans.json", BPR_PLAN, grid32.GRID):
        sources[str(path.relative_to(ROOT))] = sha(path)
    return dict(sorted(sources.items()))


def framework_hashes():
    framework = Path(warprec.__file__).resolve().parent
    return {
        str(p.relative_to(framework)): sha(p) for p in sorted(framework.rglob("*.py"))
    }


def prepare():
    """Freeze the plan once; later launches must find the same sources."""
    if (OUT / "plan.json").exists():
        return verify()
    recipe = softmax_recipe()
    bpr = read(BPR_PLAN)
    grid = grid32.grid_settings("bpr")
    stage1 = mf_plan(STAGE1)
    assert base.source_path(GROUP) == ROOT / recipe["source"]
    assert bpr["source"] == stage1["source"] == recipe["source"]
    assert bpr["settings"] == stage1["settings"] == grid
    assert bpr["inputs"] == recipe["inputs"]
    assert all(stage1["inputs"][k] == v for k, v in recipe["inputs"].items())
    assert bpr["manifest_sha256"] == stage1["source_manifest_sha256"]
    plan = {
        "created_utc": now(),
        "purpose": __doc__,
        "group": GROUP,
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
        "softmax_grid32_settings": stage1_settings(),
        "taus": original.TAUS,
        "rhos": original.RHOS,
        "device": "cpu",
        "training_dtype": "float32",
        "metric_dtype": "float64",
        "threads_per_fit": THREADS,
        "fits": TOTAL_FITS,
        "runtime": runtime(),
        "test_used": False,
        "source_hashes": source_hashes(),
        "framework_source_hashes": framework_hashes(),
    }
    verify_inputs(plan)
    save(OUT / "plan.json", plan)
    return plan


def verify():
    plan = read(OUT / "plan.json")
    for name, digest in plan["source_hashes"].items():
        assert sha(ROOT / name) == digest, f"source changed: {name}"
    assert framework_hashes() == plan["framework_source_hashes"], "WarpRec changed"
    assert runtime() == plan["runtime"], "CPU runtime changed"
    verify_inputs(plan)
    return plan


def verify_inputs(plan):
    recipe = plan["softmax_recipe"]
    source = ROOT / recipe["source"]
    for split in ("train", "validation"):
        assert sha(source / f"{split}.tsv") == recipe["inputs"][split], split
    assert sha(source / "manifest.json") == plan["manifest_sha256"], "manifest changed"


def runtime():
    return {
        "device": "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "training_dtype": "float32",
        "metric_dtype": "float64",
        "threads": THREADS,
    }


def exit_if_orphaned(parent_pid):
    while os.getppid() == parent_pid:
        time.sleep(1)
    os._exit(1)


def initialize(parent_pid):
    global RUNTIME
    Thread(target=exit_if_orphaned, args=(parent_pid,), daemon=True).start()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    RUNTIME = runtime()


def write_table(path, rows):
    temporary = path.with_suffix(".tsv.tmp")
    pd.DataFrame(rows).to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


# ---------------------------------------------------------------- BPR fits


@lru_cache(maxsize=1)
def bpr_data():
    return PreparedData(base.source_path(GROUP), "bpr")


def fit_bpr(index, seed, setting, out=OUT, cap=CAP):
    source = base.source_path(GROUP)
    fits = out / "bpr_grid32" / "fits"
    directory = fits / f"{source.name}_tuned_bpr_g{index}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return train_bpr(index, seed, setting, cap, source, fits, directory)


def train_bpr(index, seed, setting, cap, source, fits, directory):
    # The original trainer writes selection last. A torn selection is incomplete.
    selection = directory / "training_selection.json"
    if selection.exists():
        try:
            selected = read(selection)
        except json.JSONDecodeError:
            selection.unlink()
        else:
            checkpoint_path = directory / "checkpoint.pt"
            if sha(checkpoint_path) != selected["checkpoint_sha256"]:
                raise ValueError(f"BPR checkpoint changed: {checkpoint_path}")
    # Same trainer and stopping policy as the grid32 search.
    hp = dict(setting, patience=cap + 1, min_epochs=0)
    path, value = base.backbone.train(
        source,
        "bpr",
        hp,
        index,
        seed,
        cap,
        output_root=fits,
        prepared=bpr_data(),
    )
    selected = read(selection)
    history = pd.read_csv(path / "training.tsv", sep="\t", float_precision="round_trip")
    best, last = int(selected["epoch"]), int(history.epoch.iloc[-1])
    assert 0 <= value <= 1 and 1 <= best <= last == cap
    assert history.epoch.tolist() == [*range(5, cap, 5), cap]
    highest = history.loc[history.validation_ndcg.idxmax()]
    assert highest.epoch == best and highest.validation_ndcg == value
    return dict(
        index=index,
        seed=seed,
        **setting,
        validation_ndcg=value,
        best_epoch=best,
        last_epoch=last,
        max_epochs=cap,
        seconds=selected["seconds"],
        cap_censored=False,
        path=str(path.relative_to(ROOT)),
    )


# ------------------------------------------------------------ softmax fits


@lru_cache(maxsize=1)
def softmax_data():
    recipe = softmax_recipe()
    frames, seen = original.common.source_data(recipe)  # never loads test labels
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
    mask = original.common.SeenItems(seen, "cpu")
    context = original.common.validation_context(
        frames["validation"], seen.shape, device="cpu"
    )
    return frames, seen, data, mask, context


def validate(model, seen, mask, context):
    model.eval()
    with torch.no_grad():
        return original.common.validation_ndcg(
            model.user_embedding.weight,
            model.item_embedding.weight[: seen.shape[1]],
            mask,
            context,
        )


def fit_softmax(search, index, seed, setting, out=OUT, cap=CAP):
    """Training loop of the softmax tuning on CPU, resumable every 5 epochs."""
    frames, seen, data, mask, context = softmax_data()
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
        model = original.MFSoftmax(params, data.info(), seed=seed).cpu()
        optimizer, rng = model.configure_optimizers(), np.random.default_rng(seed)
        best, best_epoch, history, first, elapsed, schedules = (
            -np.inf,
            0,
            [],
            1,
            0.0,
            [],
        )
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            assert saved["spec"] == spec
            model, optimizer, rng = restore(saved, original.MFSoftmax)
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
            del saved
            write_table(history_path, history)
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
                *(torch.from_numpy(a) for a in (us, ps, ns)),
                chunk_size=8192,
            )
            if epoch % 5 == 0 or epoch == cap:
                value = validate(model, seen, mask, context)
                assert np.isfinite(value)
                seconds = elapsed + time.monotonic() - started
                history.append(
                    {
                        "epoch": epoch,
                        "nDCG_binary": value,
                        "training_loss": loss,
                        "seconds": seconds,
                    }
                )
                improved = value > best
                if improved:
                    best, best_epoch = value, epoch
                    checkpoint(
                        pending_best,
                        model,
                        optimizer,
                        rng,
                        spec=spec,
                        epoch=epoch,
                        validation_ndcg=value,
                    )
                checkpoint(
                    resume_path,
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
                if improved:
                    pending_best.replace(best_path)
                write_table(history_path, history)
                if epoch % 50 == 0:
                    print(
                        f"EPOCH {search} g{index} s{seed} {epoch} val={value:.7f}",
                        flush=True,
                    )
        final_epoch = history[-1]["epoch"]
        assert [row["epoch"] for row in history] == [*range(5, cap, 5), cap]
        # Native checkpoint round trip, validation only.
        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        replay = validate(
            original.MFSoftmax.from_checkpoint(saved["warprec"]).cpu(),
            seen,
            mask,
            context,
        )
        assert replay == best == saved["validation_ndcg"]
        row = dict(
            index=index,
            seed=seed,
            **setting,
            validation_ndcg=best,
            best_epoch=best_epoch,
            last_epoch=final_epoch,
            max_epochs=cap,
            seconds=elapsed + time.monotonic() - started,
            cap_censored=False,
            path=str(directory.relative_to(ROOT)),
        )
        # last.pt and resume.pt are the same state. Keep resume until complete.json commits.
        last_path = directory / "last.pt"
        last_path.unlink(missing_ok=True)
        os.link(resume_path, last_path)
        save(
            directory / "complete.json",
            {
                "passed": True,
                "spec": spec,
                "row": row,
                "test_used": False,
                "native_checkpoint_validation_exact": True,
                "files": {
                    n: sha(directory / n)
                    for n in ("best.pt", "last.pt", "training.tsv")
                },
            },
        )
        resume_path.unlink()
        return row


def fit(job):
    search, index, seed, setting = job
    if search == "bpr_grid32":
        return search, fit_bpr(index, seed, setting)
    return search, fit_softmax(search, index, seed, setting)


# --------------------------------------------------------------- searches


class Search:
    """Screening on seed 42, three finalists on 42/123/2026, winner on 7/99."""

    def __init__(self, name, settings, replicas):
        self.name, self.settings, self.replicas = name, settings, replicas
        self.dir = OUT / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows, self.submitted = {}, set()
        self.stage, self.shortlist, self.winner = "screening", None, None
        self.on_selection = None

    def keys(self):
        if self.settings is None or self.stage == "done":
            return []
        if self.stage == "screening":
            return [(i, 42) for i in range(len(self.settings))]
        if self.stage == "finalists":
            return [(i, s) for i in self.shortlist for s in SEEDS[1:3]]
        return [(self.winner, s) for s in self.replicas]

    def pending(self):
        return [k for k in self.keys() if k not in self.submitted]

    def job(self, key):
        self.submitted.add(key)
        return (self.name, key[0], key[1], self.settings[key[0]])

    def table(self, name, keys):
        rows = sorted(
            (self.rows[k] for k in keys),
            key=lambda r: (r["index"], SEEDS.index(r["seed"])),
        )
        write_table(self.dir / f"{name}.tsv", rows)
        return rows

    def record(self, row):
        self.rows[(row["index"], row["seed"])] = row
        while self.stage != "done" and all(k in self.rows for k in self.keys()):
            self.advance()

    def advance(self):
        if self.stage == "screening":
            screened = self.table("screening", self.keys())
            self.shortlist = base.shortlist(screened)
            save(
                self.dir / "shortlist.json",
                {"indices": self.shortlist, "seeds": [42], "test_used": False},
            )
            self.stage = "finalists"
            return
        if self.stage == "finalists":
            keys = [(i, s) for i in self.shortlist for s in SEEDS[:3]]
            finalists = self.table("finalists", keys)
            self.winner, summary = base.select_finalist(finalists, self.shortlist)
            write_table(self.dir / "finalist_summary.tsv", summary)
            setting = self.settings[self.winner]
            chosen = {
                "index": self.winner,
                "setting": setting,
                "validation_ndcg": next(
                    r["mean_validation_ndcg"]
                    for r in summary
                    if r["index"] == self.winner
                ),
                "seeds": list(SEEDS[:3]),
                "cap": CAP,
                "test_used": False,
            }
            if self.name == "softmax_tau_l2":
                chosen["boundary"] = {
                    "temperature": setting["temperature"]
                    in (original.TAUS[0], original.TAUS[-1]),
                    "reg": setting["reg"] in (original.RHOS[0], original.RHOS[-1]),
                }
            if (self.dir / "selection.json").exists():
                assert read(self.dir / "selection.json") == chosen, "selection changed"
            save(self.dir / "selection.json", chosen)
            if self.on_selection:
                self.on_selection(setting)
            self.stage = "final"
            return
        keys = [(self.winner, s) for s in SEEDS[:3]] + [
            (self.winner, s) for s in self.replicas
        ]
        self.table("final_training", keys)
        save(
            self.dir / "complete.json",
            {"passed": True, "winner": self.winner, "cap": CAP, "test_used": False},
        )
        self.stage = "done"


def coordinate(workers, plan):
    searches = {
        "bpr_grid32": Search("bpr_grid32", plan["bpr_settings"], (7, 99)),
        "softmax_grid32": Search("softmax_grid32", plan["softmax_grid32_settings"], ()),
        "softmax_tau_l2": Search("softmax_tau_l2", None, (7, 99)),
    }

    def start_tuning(chosen):
        searches["softmax_tau_l2"].settings = stage2_settings(chosen)

    searches["softmax_grid32"].on_selection = start_tuning
    done_fits, started = 0, time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(os.getpid(),),
    ) as pool:
        inflight = {}
        while True:
            for name in ORDER:
                for key in searches[name].pending():
                    if len(inflight) >= workers:
                        break
                    inflight[pool.submit(fit, searches[name].job(key))] = (name, key)
                    print(f"DISPATCH {name} g{key[0]} s{key[1]}", flush=True)
            save(
                OUT / "progress.json",
                {
                    "pid": os.getpid(),
                    "fits_done": done_fits,
                    "fits_total": TOTAL_FITS,
                    "stages": {n: s.stage for n, s in searches.items()},
                    "running": sorted(
                        f"{n} g{k[0]} s{k[1]}" for n, k in inflight.values()
                    ),
                    "hours": round((time.monotonic() - started) / 3600, 2),
                    "checked_utc": now(),
                },
            )
            if not inflight:
                break
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                inflight.pop(future)
                name, row = future.result()
                searches[name].record(row)
                done_fits += 1
                print(
                    f"FIT {name} g{row['index']} s{row['seed']} best_epoch={row['best_epoch']} val={row['validation_ndcg']:.7f} seconds={row['seconds']:.0f}",
                    flush=True,
                )
    assert done_fits == TOTAL_FITS and all(s.stage == "done" for s in searches.values())
    save(
        OUT / "run_complete.json",
        {"passed": True, "completed_utc": now(), "fits": done_fits, "test_used": False},
    )


def command(phase, workers):
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.training.run_ml1m_mf_search300_cpu",
        phase,
        "--workers",
        str(workers),
    ]


def launch(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "run.log"
    with log_path.open("a") as log:
        runner = subprocess.Popen(
            command("run", workers),
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    receipt_path = OUT / "launch_receipt.json"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if runner.poll() is not None:
            raise RuntimeError(
                f"Runner exited with {runner.returncode}. See {log_path}"
            )
        if receipt_path.exists():
            receipt = read(receipt_path)
            if receipt["pid"] == runner.pid:
                print(json.dumps(receipt, indent=2), flush=True)
                return
        time.sleep(0.2)
    raise RuntimeError(f"PID {runner.pid} has not written a receipt. Check {log_path}")


def run(workers):
    plan = prepare()
    caffeine_command = ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())]
    with subprocess.Popen(caffeine_command, stdin=subprocess.DEVNULL) as caffeine:
        receipt = {
            "pid": os.getpid(),
            "caffeinate_pid": caffeine.pid,
            "started_at": datetime.now().astimezone().isoformat(),
            "command": shlex.join(command("run", workers)),
            "resume_command": shlex.join(command("launch", workers)),
            "caffeinate_command": shlex.join(caffeine_command),
            "cwd": str(ROOT),
            "log": str(OUT / "run.log"),
            "workers": workers,
            "threads_per_fit": THREADS,
        }
        save(OUT / "launch_receipt.json", receipt)
        print(
            f"START {receipt['started_at']} PID {os.getpid()} workers={workers} threads={THREADS}",
            flush=True,
        )
        save(OUT / "execution.json", dict(receipt, status="running"))
        (OUT / "failure.json").unlink(missing_ok=True)
        try:
            coordinate(workers, plan)
            save(
                OUT / "execution.json",
                dict(receipt, status="complete", completed_utc=now()),
            )
        except BaseException:
            save(
                OUT / "failure.json",
                {"utc": now(), "traceback": traceback.format_exc()},
            )
            save(
                OUT / "execution.json", dict(receipt, status="failed", failed_utc=now())
            )
            raise
        finally:
            caffeine.terminate()


def smoke_fit(kind, dim, out, epochs):
    """Measure the original fit arithmetic with concurrent BPR and softmax jobs."""
    softmax = {
        "dim": 256,
        "lr": 0.0001,
        "negative": "uniform",
        "temperature": 0.5,
        "reg": 0.1,
    }
    if kind == "softmax":
        index = 17 if dim == 256 else 1
        path = out / "softmax" / "fits" / f"g{index:02d}_s42" / "training.tsv"
        row = fit_softmax(
            "softmax", index, 42, dict(softmax, dim=dim), out=out, cap=epochs
        )
    else:
        index = 26 if dim == 256 else 10
        row = fit_bpr(
            index, 42, grid32.grid_settings("bpr")[index], out=out, cap=epochs
        )
        path = ROOT / row["path"] / "training.tsv"
    history = pd.read_csv(path, sep="\t", float_precision="round_trip")
    values = history["nDCG_binary" if kind == "softmax" else "validation_ndcg"]
    return {
        "kind": kind,
        "dim": dim,
        "values": dict(zip(history.epoch.astype(str), values)),
        "seconds_per_epoch": history.seconds.iloc[-1] / epochs,
    }


def smoke(epochs, workers, all_softmax):
    label = "softmax" if all_softmax else "mixed"
    out = OUT / "smoke" / f"{label}_w{workers}_e{epochs}"
    kinds = ["softmax"] * workers if all_softmax else ["softmax", "bpr"] * 2
    dims = [256, 128, 128, 256] if all_softmax else [256, 256, 128, 128]
    jobs = list(zip(kinds[:workers], dims[:workers], strict=True))
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(os.getpid(),),
    ) as pool:
        futures = {
            pool.submit(smoke_fit, kind, dim, out / f"slot{slot}", epochs): slot
            for slot, (kind, dim) in enumerate(jobs)
        }
        results = {}
        for future in as_completed(futures):
            row = future.result()
            results[futures[future]] = row
            print("SMOKE", row, flush=True)
    rows = [results[slot] for slot in range(len(jobs))]
    expected = {"5": 0.0671340583727234, "10": 0.07735970910913616}
    observed = rows[0]["values"]
    exact = all(
        observed.get(epoch) == value
        for epoch, value in expected.items()
        if int(epoch) <= epochs
    )
    save(
        out / "results.json",
        {
            "workers": workers,
            "threads": THREADS,
            "epochs": epochs,
            "softmax_exact": exact,
            "rows": rows,
        },
    )
    if not exact:
        raise ValueError(f"Softmax reference mismatch: {observed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "launch", "run"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--all-softmax", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.phase == "smoke":
        if args.workers > 4 or args.epochs < 5:
            parser.error("smoke supports at most 4 workers and needs at least 5 epochs")
        smoke(args.epochs, args.workers, args.all_softmax)
    elif args.phase == "launch":
        launch(args.workers)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, "Another process holds the experiment lock.\n")
            if args.phase == "prepare":
                prepare()
            else:
                run(args.workers)


if __name__ == "__main__":
    main()
