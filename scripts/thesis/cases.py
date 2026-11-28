"""Shared inputs, kernels and checks of the final thesis analyses (chapters 4 and 5).

Every analysis block of this package runs on the jobs of a manifest (`config/thesis/jobs.json`):
one trained model (MF-BPR, MF-softmax, LightGCN-BPR or LightGCN-softmax) on one dataset
(MovieLens 100K, MovieLens 1M, Amazon Video Games, LastFM) with one seed. Paths in the manifest
are relative to an artifact root that holds the splits, the checkpoints and the top-20 lists of
the model without intervention.

All blocks of one run write into one run directory, one subfolder per block; a block reads the
tables of the blocks it depends on from the same run directory. A block refuses to write into a
non-empty subfolder, so every run starts from a fresh directory. Checks kept in every block:
sha256 of splits and checkpoints, and equality of the recomputed top-20 lists of the model
without intervention with the saved ones.

The residual variants R0-R3 (`residual_block`) and the unit step are those of
`scripts.steering.residual_stationarity` and `scripts.steering.run_posthoc_discovery`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts.analysis import run_popularity_decile_exposure as groups
from scripts.analysis.analyze_residual_user_variability import APLT, nDCGRendle2020
from scripts.common import warprec_evaluation_adapter as adapter
from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering import residual_stationarity as geometry

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "config/thesis/jobs.json"
DATASETS = ["ml100k_temporal", "ml1m_temporal", "amazon_temporal", "lastfm_provided"]
MODELS = ["bpr", "mf_softmax", "lightgcn", "lightgcn_softmax"]
SEEDS = [42, 123, 2026, 7, 99]
COHORTS = list(groups.USER_GROUPS)
KEYS = ["group", "model", "seed", "phase", "top_k", "method", "alpha"]
FAST_METRICS = ["nDCG_binary", "APLT"]
# Strength grids of R0-R3: 44 values up to 0.8 for every variant, 36 more up to 8 for R0 and R1.
LOW = sorted(set(geometry.GRID) | {round(i * 0.02, 2) for i in range(1, 41)})
HIGH = [round(1 + i * 0.2, 1) for i in range(36)]
GRIDS = {m: LOW + (HIGH if m in ("R0", "R1") else []) for m in geometry.VARIANTS}
RESIDUAL_GRID = LOW  # 0, 0.01, 0.025, 0.05 and 0.02..0.8 step 0.02 (44 values)
assert len(LOW) == 44 and len(HIGH) == 36


# ---------------------------------------------------------------- files


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def read_tsv(path, **kwargs):
    return pd.read_csv(path, sep="\t", float_precision="round_trip", **kwargs)


def write_tsv(frame, path):
    frame.to_csv(path, sep="\t", index=False)


# ---------------------------------------------------------------- run context


@dataclass(frozen=True)
class Context:
    """What a worker needs besides its job: manifest, artifact root and run directory."""

    manifest: dict
    artifacts: Path
    run: Path

    def dataset(self, group):
        return self.manifest["datasets"][group]

    def path(self, relative):
        return self.artifacts / relative

    def block(self, name):
        return self.run / name

    def upstream(self, name, file):
        path = self.run / name / file
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run the block '{name}' first in the same run directory")
        return path


def parser(description, datasets=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--jobs", type=Path, default=MANIFEST, help="job manifest (default config/thesis/jobs.json)")
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts",
                   help="root of the paths in the manifest (default artifacts/)")
    p.add_argument("--run", type=Path, required=True, help="run directory shared by all blocks")
    if datasets:
        p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--workers", type=int, default=2)
    return p


def setup(args, block, models=None):
    """Context, selected jobs and a fresh output folder for `block`."""
    manifest = read_json(args.jobs)
    context = Context(manifest=manifest, artifacts=args.artifacts.resolve(), run=args.run.resolve())
    chosen = getattr(args, "datasets", DATASETS)
    jobs = [j for j in manifest["jobs"] if j["group"] in chosen and (models is None or j["model"] in models)]
    if not jobs:
        raise SystemExit("no job matches the selected datasets")
    out = context.block(block)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: use a fresh run directory or remove the folder")
    out.mkdir(parents=True, exist_ok=True)
    return context, jobs, out


def require_all_datasets(frame, column="group"):
    missing = set(DATASETS) - set(frame[column])
    if missing:
        raise SystemExit(f"missing datasets {sorted(missing)}: this step needs the four datasets")


def initialize(threads=2):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_jobs(function, context, jobs, workers=2):
    """`function(context, job)` on every job, in worker processes, results in job order."""
    if workers <= 1:
        initialize()
        return [function(context, job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as executor:
        return list(executor.map(function, [context] * len(jobs), jobs))


def job_key(job):
    return dict(group=job["group"], model=job["model"], seed=job["seed"])


def select(frame, job):
    return frame[frame.group.eq(job["group"]) & frame.model.eq(job["model"]) & frame.seed.eq(job["seed"])]


# ---------------------------------------------------------------- data and models


def matrix(frame, shape):
    """Binary user-item matrix from a split with columns uidx and iidx."""
    values = np.ones(len(frame), dtype=np.float32)
    return sparse.csr_matrix((values, (frame.uidx.to_numpy(), frame.iidx.to_numpy())), shape=shape)


def load_split(context, group, phases=("train", "validation", "test")):
    """Frames of the frozen split (hash checked) and the binary train matrix."""
    spec = context.dataset(group)
    source = context.path(spec["split"])
    frames = {}
    for phase in phases:
        path = source / f"{phase}.tsv"
        if sha(path) != spec["split_sha256"][phase]:
            raise ValueError(f"split file changed: {path}")
        frames[phase] = pd.read_csv(path, sep="\t")
    shape = tuple(spec["shape"])
    train = matrix(frames["train"], shape)
    if train.nnz != len(frames["train"]):
        raise ValueError("duplicate train pair")
    return frames, train


def load_embeddings(context, job, checkpoint="checkpoint"):
    """User and item embeddings of a checkpoint (hash checked); LightGCN ones after propagation."""
    path = context.path(job[checkpoint])
    if sha(path) != job[f"{checkpoint}_sha256"]:
        raise ValueError(f"checkpoint changed: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if job["loss"] == "softmax":
        from scripts.training import run_softmax_loss_tuning as softmax

        cls = softmax.MFSoftmax if job["model"] == "mf_softmax" else softmax.LightGCNSoftmax
        model = cls.from_checkpoint(state["warprec"]).cpu().eval()
        assert model.temperature == job["tau"] and model.reg_weight == job["rho"]
        with torch.no_grad():
            users, items = (model.propagate_embeddings() if job["model"] == "lightgcn_softmax"
                            else (model.user_embedding.weight, model.item_embedding.weight))
        items = items[: model.n_items]
    else:
        users, items = state["users"], state["items"]
    return users.detach().float().contiguous(), items.detach().float().contiguous()


def baseline_lists(context, job, phase):
    """Saved top-20 lists of the model without intervention for `phase`."""
    path = context.run / "baseline_lists" / job["group"] / job["model"] / f"s{job['seed']}" / "selected_rankings.npz"
    if not path.is_file():
        path = context.path(job["baseline_lists"])
    with np.load(path, allow_pickle=False) as archived:
        return archived[f"{phase}_baseline"]


class Case:
    """Everything a block needs for one checkpoint in one phase (test by default).

    History from train; in the test phase train and validation items are excluded from the lists.
    """

    def __init__(self, context, job, phase="test"):
        self.job = job
        self.phase = phase
        self.spec = context.dataset(job["group"])
        self.frames, self.train = load_split(context, job["group"])
        self.users, self.items = load_embeddings(context, job)
        geometry.validate_vectors(self.users, self.items, self.train, job["tau"])
        self.profile = geometry.history_mean(self.train, self.items)
        self.observed = self.train if phase == "validation" else self.train + matrix(self.frames["validation"], self.train.shape)
        self.target = matrix(self.frames[phase], self.train.shape)
        assert not self.observed.multiply(self.target).nnz
        self.counts_np = np.asarray(self.train.sum(0)).ravel().astype(np.int64)
        self.counts = torch.from_numpy(self.counts_np)
        self.valid = np.flatnonzero(np.diff(self.target.indptr))
        self.head = torch.tensor(self.spec["partition"]["head"], dtype=torch.long)
        self.tail = torch.tensor(self.spec["partition"]["tail"], dtype=torch.long)
        assert len(self.head) + len(self.tail) == self.items.shape[0]
        self.n_users = self.users.shape[0]
        self.baseline_reference = baseline_lists(context, job, phase)

    @property
    def partition(self):
        return self.spec["partition"]

    def blocks(self, size=128):
        """Masked scores, the frozen top-200 candidates and the baseline top-20, per user batch."""
        for begin in range(0, self.n_users, size):
            u = self.users[begin:begin + size]
            ids = np.arange(begin, begin + len(u))
            eligible = u @ self.items.T
            geometry.mask_scores(eligible, self.observed, begin)
            top = eligible.topk(200)
            assert top.values.isfinite().all()
            baseline = eligible.topk(20).indices
            np.testing.assert_array_equal(baseline.numpy(), self.baseline_reference[ids])
            yield begin, ids, u, eligible, top, baseline

    def evaluator(self, cohorts=None):
        """WarpRec evaluator of the six metrics, globally and per cohort."""
        validation = dict(validation=self.frames["validation"]) if self.phase == "test" else {}
        return adapter.WarpRecRankingEvaluator(self.frames["train"], self.frames[self.phase], cohorts=cohorts,
                                               partition=self.partition, **validation)

    def fast_metrics(self, lists):
        """nDCG@10 and APLT@10 with the WarpRec metric classes, averaged over users with a target."""
        counts = np.diff(self.target.indptr)
        ids = self.valid
        lists = np.asarray(lists)[ids, :10]
        ideal = torch.from_numpy((np.arange(10)[None, :] < counts[ids, None]).astype(np.float64))
        hits = torch.from_numpy(self.target[ids[:, None], lists].toarray().astype(np.float64))
        ndcg = nDCGRendle2020(k=10, num_users=self.n_users).set_dtype(torch.float64)
        aplt = APLT(k=10, num_users=self.n_users,
                    item_interactions=torch.from_numpy(self.counts_np).double()).set_dtype(torch.float64)
        aplt.long_tail = self.tail.clone()
        blocks = {"top_10_indices": torch.from_numpy(lists), "top_10_values": torch.zeros_like(hits)}
        n = ndcg.compute_scores(preds=hits, target=ideal, top_k_rel=hits).numpy()
        a = aplt.compute_scores(preds=hits, target=ideal, top_k_rel=hits, **blocks).numpy()
        return dict(nDCG_binary=float(n.mean()), APLT=float(a.mean()))

    def residual_delta(self, ids, u, top, t=1.0):
        """Score change per unit strength of the personal residual R3 with temperature multiplier t."""
        step = geometry.unit_step(self.profile[ids] - candidate_mean(top.values, self.items[top.indices], t), u)
        return step @ self.items.T

    def cohorts(self):
        """Niche / intermediate / mainstream users of sec. 4 (depend only on the dataset)."""
        tail_mask = np.zeros(self.items.shape[0], dtype=bool)
        tail_mask[self.tail.numpy()] = True
        return groups.user_profile_groups(self.frames["train"], self.counts_np, self.valid, tail_mask)

    def tv_function(self):
        """Personal total variation between the popularity deciles of history and of a top-10 list."""
        deciles, _ = groups.popularity_deciles(self.counts_np)
        history = np.zeros((self.n_users, 10))
        train = self.frames["train"]
        np.add.at(history, (train.uidx.to_numpy(), deciles[train.iidx.to_numpy()] - 1), 1)
        history = history / history.sum(1, keepdims=True)

        def tv(lists):
            share = np.zeros((self.n_users, 10))
            np.add.at(share, (np.repeat(np.arange(self.n_users), 10), deciles[lists.ravel()] - 1), 1)
            return 0.5 * np.abs(history - share / 10).sum(1)

        return tv


def check_lists(case, lists):
    lists = np.asarray(lists)
    assert lists.shape == (case.n_users, 10)
    assert (np.sort(lists, 1)[:, 1:] != np.sort(lists, 1)[:, :-1]).all(), "duplicate item"
    assert float(case.observed[np.repeat(np.arange(case.n_users), 10), lists.ravel()].sum()) == 0


def replaced_share(case, lists, base10):
    kept = (lists[:, :, None] == base10[:, None, :]).any(-1).sum(1)
    return float(((10 - kept) / 10)[case.valid].mean())


def dense_rows(context, job, phase="test", methods=("R3",)):
    """Rows of the dense R0-R3 grid of this run for one checkpoint (nDCG@10 and APLT@10)."""
    frame = read_tsv(context.upstream("dense_grid", "curves_per_seed.tsv"))
    return select(frame, job)[lambda f: f.phase.eq(phase) & f.method.isin(methods)]


def means(frame, keys, values, path):
    out = frame.groupby(keys, as_index=False)[values].mean()
    write_tsv(out, path)
    return out



@torch.no_grad()
def residual_test_lists(context, job):
    """Test top-10 lists of R0-R3 at every point of the dense grid, per user batch.

    Yields (ids, base10, lists) where lists[i] are the top-10 lists of point i of `points`.
    """
    frames, train = load_split(context, job["group"])
    users, items = load_embeddings(context, job)
    geometry.validate_vectors(users, items, train, job["tau"])
    profile = geometry.history_mean(train, items)
    observed = train + matrix(frames["validation"], train.shape)
    target = matrix(frames["test"], train.shape)
    assert not observed.multiply(target).nnz
    reference = baseline_lists(context, job, "test")
    points = [(m, a) for m in geometry.VARIANTS for a in GRIDS[m]]
    for begin in range(0, len(users), 128):
        u = users[begin:begin + 128]
        ids = np.arange(begin, begin + len(u))
        eligible, residuals = geometry.residual_block(u, items, profile[ids], observed, begin, job["tau"])
        baseline = eligible.topk(20).indices
        np.testing.assert_array_equal(baseline.numpy(), reference[ids])
        base10 = baseline[:, :10]
        deltas = {m: geometry.unit_step(r, u) @ items.T for m, r in residuals.items()}
        lists = [base10 if alpha == 0 else (eligible + alpha * deltas[method]).topk(20).indices[:, :10]
                 for method, alpha in points]
        yield ids, base10, lists


def grid_points():
    return [(m, a) for m in geometry.VARIANTS for a in GRIDS[m]]
