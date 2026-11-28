"""Evaluate the already selected temperature/L2 softmax checkpoints; never train.

Reuse frozen steering kernels and native WarpRec metrics. New results, rankings,
per-user statistics and descriptive norms are separate from historical studies.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import gc
import multiprocessing
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch
import warprec
from warprec.data.dataset import Dataset
from warprec.evaluation import Evaluator
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.mf_softmax import (
    MFSoftmax,
)
from warprec.recommenders.collaborative_filtering_recommender.graph_based.lightgcn_softmax import (
    LightGCNSoftmax,
)

from scripts.common import softmax_gpu_common as common
from scripts.common.softmax_gpu_common import ROOT, SEEDS, read, save, sha
from scripts.training.run_norms_popdcl_gpu import norm_values, summarize
from scripts.common.statistics import (
    canonical,
    METRICS as INDIVIDUAL,
)

OUT = ROOT / "experiments/steering/softmax_retuned_report_20261109"
TUNING = ROOT / "experiments/steering/softmax_loss_tuning_20261107"


class NativeLists(common.GPUListEvaluator):
    """Native evaluator with explicit source identity, instead of a Git-only gate.

    The installed package has the frozen temperature feature as source files;
    verify_sources checks every file. No historical provenance check is changed.
    """

    def __init__(self, train, target, validation, partition, shape):
        rename = lambda f: f[["uidx", "iidx", "rating"]].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        )
        self.dataset = Dataset(
            train_data=rename(train),
            eval_data=rename(target),
            rating_type="explicit",
            rating_label="rating",
            batch_size=256,
        )
        self.shape = tuple(shape)
        self.device = "cuda"
        for key, size in zip(("user_mapping", "item_mapping"), shape):
            assert self.dataset.info()[key] == dict(zip(range(size), range(size)))
        self.seen = common.SeenItems(
            common.matrix(train, shape) + common.matrix(validation, shape), "cuda"
        )
        self.evaluator = Evaluator(
            list(common.METRICS.values()),
            [10, 20],
            train_set=self.dataset.train_set.get_sparse(),
        )
        for metrics in self.evaluator.metrics.values():
            for metric in metrics:
                for attr, key in [("short_head", "head"), ("long_tail", "tail")]:
                    if hasattr(metric, attr):
                        setattr(
                            metric, attr, torch.tensor(partition[key], dtype=torch.long)
                        )
                metric.set_dtype(torch.float64)
        self.evaluator.metrics_to("cuda")
        counts = torch.tensor(
            np.bincount(target.uidx, minlength=shape[0]), device="cuda"
        )
        self.valid = counts > 0
        # PopREO requires relevance in original item coordinates to count
        # head/tail opportunities; a compact ideal-DCG target is insufficient.
        self.ground = torch.zeros(shape, device="cuda", dtype=torch.float64)
        self.ground[
            torch.tensor(target.uidx.to_numpy(), device="cuda"),
            torch.tensor(target.iidx.to_numpy(), device="cuda"),
        ] = 1
        self.ids = torch.arange(shape[0], device="cuda")
        self.keys = torch.tensor(
            np.sort(target.uidx.to_numpy() * shape[1] + target.iidx.to_numpy()),
            device="cuda",
        )

    @torch.no_grad()
    def direct(self, ranks):
        """Native public metric update on top-k blocks, without dense proxy scores."""
        assert ranks.shape == (self.shape[0], 20) and ranks.device.type == "cuda"
        assert ranks.min() >= 0 and ranks.max() < self.shape[1]
        assert not (ranks.sort(1).values.diff(1) == 0).any()
        query = self.ids[:, None] * self.shape[1] + ranks
        positions = torch.searchsorted(self.keys, query).clamp_max(len(self.keys) - 1)
        hits = self.keys[positions].eq(query).double()
        self.evaluator.reset_metrics()
        # The native evaluation loader visits only users with test targets.
        # Aggregate coverage/fairness must exclude the other users as well.
        selected = self.valid
        for k, metrics in self.evaluator.metrics.items():
            preds = -torch.arange(k, device="cuda", dtype=torch.float64).expand(
                int(selected.sum()), -1
            )
            blocks = dict(
                binary_relevance=self.ground[selected],
                valid_users=self.valid[selected],
                user_indices=self.ids[selected],
                **{
                    f"top_{k}_indices": ranks[selected, :k],
                    f"top_{k}_values": preds,
                    f"top_{k}_binary_relevance": hits[selected, :k],
                },
            )
            for metric in metrics:
                metric.update(preds, **blocks)
        result = self.evaluator.compute_results()
        rows = [
            dict(
                top_k=k,
                **{
                    name: float(result[k][native].double().nanmean())
                    if isinstance(result[k][native], torch.Tensor)
                    else float(result[k][native])
                    for name, native in common.METRICS.items()
                },
            )
            for k in (10, 20)
        ]
        arrays = np.stack(
            [
                [
                    result[k][common.METRICS[name]].detach().cpu().numpy()
                    for name in INDIVIDUAL
                ]
                for k in (10, 20)
            ]
        )
        assert np.isfinite(arrays[:, :, self.valid.cpu().numpy()]).all()
        return rows, arrays


def verify_sources():
    plan = read(OUT / "plan.json")
    for name, digest in plan["sources"].items():
        assert sha(ROOT / name) == digest, name
    framework = Path(warprec.__file__).resolve().parent
    assert {
        p.relative_to(framework).as_posix(): sha(p) for p in framework.rglob("*.py")
    } == read(TUNING / "plan.json")["framework_source_hashes"]
    return plan


def initialize():
    verify_sources()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def analyze(job):
    group, name, seed = (job[k] for k in ("group", "model", "seed"))
    directory = OUT / "analysis" / group / name / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    p = next(
        p for p in read(OUT / "plans.json") if (p["group"], p["model"]) == (group, name)
    )
    identity = dict(
        job=job, plan_sha256=sha(OUT / "plan.json"), code_sha256=sha(__file__)
    )
    if (directory / "complete.json").exists():
        old = read(directory / "complete.json")
        if old["identity"] != identity:
            compatible = read(OUT / "plan.json")["compatible_completed_identity"]
            assert old["identity"] == dict(job=job, **compatible)
            frames, _ = common.source_data(p, test=True)
            assert frames["test"].uidx.nunique() == p["shape"][0], (
                "Metric correction requires re-evaluation of this incomplete case"
            )
        assert all(sha(directory / n) == h for n, h in old["files"].items())
        return str(directory)
    chosen = read(TUNING / "groups" / group / name / "selection.json")
    checkpoint = (
        TUNING / "fits" / group / name / f"g{chosen['index']:02d}_s{seed}" / "best.pt"
    )
    assert sha(checkpoint) == job["checkpoint_sha256"]
    frames, train = common.source_data(p, test=True)
    rename = lambda f: f[["uidx", "iidx", "rating"]].rename(
        columns={"uidx": "user_id", "iidx": "item_id"}
    )
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    assert (
        state["spec"]["seed"] == seed and state["spec"]["setting"] == chosen["setting"]
    )
    cls = MFSoftmax if name == "mf_softmax" else LightGCNSoftmax
    model = cls.from_checkpoint(state["warprec"]).to("cuda").eval()
    if name == "lightgcn_softmax":
        users, items = model.propagate_embeddings()
    else:
        users, items = model.user_embedding.weight, model.item_embedding.weight
    items = items[: train.shape[1]]
    val = common.validation_ndcg(
        users,
        items,
        common.SeenItems(train, "cuda"),
        common.validation_context(frames["validation"], train.shape),
    )
    assert val == state["validation_ndcg"] == job["validation_ndcg"], (
        group,
        name,
        seed,
        val,
        job["validation_ndcg"],
    )
    observed = train + common.matrix(frames["validation"], train.shape)
    rankings, checks = common.generate_curves(
        users, items, train, observed, p["partition"]
    )
    evaluator = NativeLists(
        frames["train"],
        frames["test"],
        frames["validation"],
        p["partition"],
        p["shape"],
    )
    baseline, base_users = evaluator.direct(rankings["baseline"])
    reference = evaluator.evaluate(rankings["baseline"])
    for row, other in zip(baseline, reference):
        for metric in common.METRICS:
            np.testing.assert_allclose(
                row[metric], other[metric], rtol=1e-12, atol=1e-12, err_msg=metric
            )
    base = {r["top_k"]: r for r in baseline}
    cache = {"baseline": base}
    individual = {"baseline": base_users}
    results = []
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
                key = "baseline" if not alpha else f"{family}/{method}:{alpha:g}"
                canon = canonical(method, alpha)
                if canon not in individual:
                    rows, values = evaluator.direct(rankings[key])
                    individual[canon] = values
                    cache[canon] = {r["top_k"]: r for r in rows}
                for cutoff, metrics in cache[canon].items():
                    results.append(
                        dict(
                            group=group,
                            model=name,
                            seed=seed,
                            epochs=p["epochs"],
                            family=family,
                            method=method,
                            alpha=alpha,
                            **common.relative(metrics, base[cutoff]),
                        )
                    )
    pd.DataFrame(results).to_csv(directory / "results.tsv", sep="\t", index=False)
    pd.DataFrame(baseline).to_csv(directory / "baseline.tsv", sep="\t", index=False)
    np.savez_compressed(
        directory / "rankings.npz",
        **{
            key: value.cpu().numpy().astype(np.int32) for key, value in rankings.items()
        },
    )
    np.savez_compressed(directory / "users.npz", **individual)
    norm_rows = []
    for context, seen in [("validation", train), ("test", observed)]:
        values = norm_values(users, items, train, seen)
        fname = f"norms-{context}.tsv.gz"
        frame = pd.DataFrame(
            values.cpu().numpy(), columns=["user_norm", "residual_norm", "ratio"]
        )
        frame.insert(0, "user_index", range(len(frame)))
        frame.to_csv(directory / fname, sep="\t", index=False, compression="gzip")
        norm_rows.append(
            dict(
                group=group,
                model=p["base_model"],
                loss="softmax",
                seed=seed,
                context=context,
                **summarize(values),
                users_file=str((directory / fname).relative_to(OUT)),
                checkpoint_sha256=job["checkpoint_sha256"],
            )
        )
    pd.DataFrame(norm_rows).to_csv(
        directory / "norm_summary.tsv", sep="\t", index=False
    )
    names = [
        "results.tsv",
        "baseline.tsv",
        "rankings.npz",
        "users.npz",
        "norm_summary.tsv",
        "norms-validation.tsv.gz",
        "norms-test.tsv.gz",
    ]
    save(
        directory / "complete.json",
        dict(
            passed=True,
            identity=identity,
            checks=checks,
            validation_exact=True,
            native_metric_paths_agree=True,
            checkpoint_epoch=state["epoch"],
            rows=len(results),
            no_training=True,
            no_test_selection=True,
            files={n: sha(directory / n) for n in names},
        ),
    )
    print("COMPLETE", group, name, seed, len(results), flush=True)
    del model, state, rankings, individual, evaluator
    gc.collect()
    torch.cuda.empty_cache()
    return str(directory)


def run(limit=None):
    plan = verify_sources()
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = (
            os.popen(
                "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader"
            )
            .read()
            .strip()
        )
        resources = (
            os.popen(
                "nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits"
            )
            .read()
            .strip()
        )
        assert not processes and len(resources.splitlines()) == 1, (
            "GPU occupied: no launch"
        )
        free, util = map(int, resources.split(","))
        assert free >= 36864 and util <= 10
        save(
            OUT / "execution.json",
            dict(
                pid=os.getpid(),
                started_utc=datetime.now(timezone.utc).isoformat(),
                status="running",
                resource_gate=dict(processes=processes, resources=resources),
            ),
        )
        jobs = plan["jobs"][:limit] if limit else plan["jobs"]
        start = time.monotonic()
        try:
            with ProcessPoolExecutor(
                max_workers=min(4, len(jobs)),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize,
            ) as pool:
                futures = [pool.submit(analyze, j) for j in jobs]
                for f in as_completed(futures):
                    f.result()
        except Exception:
            save(OUT / "failure.json", dict(traceback=traceback.format_exc()))
            raise
        if not limit:
            paths = list((OUT / "analysis").glob("*/*/s*/complete.json"))
            assert len(paths) == 45
            save(
                OUT / "run_complete.json",
                dict(
                    passed=True,
                    analyses=45,
                    norm_contexts=90,
                    no_training=True,
                    no_test_selection=True,
                    all_gpu_phases_complete=True,
                    completed_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=time.monotonic() - start,
                    plan_sha256=sha(OUT / "plan.json"),
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.limit)
