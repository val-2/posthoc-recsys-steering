"""Who receives the long-tail and which long-tail items enter, at equal nDCG loss.

nDCG@10 and APLT@10 do not say which users receive the long-tail or which
long-tail items enter the lists. This script recomputes the validation top-10
lists of the ablation of the audience step, and of its references, on the 60
fixed checkpoints of the harness and describes them by user cohort.

Methods. The baseline (strength zero), A0 the uniform long-tail bonus (x063),
A1 the raw additive (ref_item_additive_raw), A2 the audience step with unit
user weights (x069), A3 the audience step with weight (1 - P_u)/P_u (x068), A4
the audience step with weight (1 - P_u)/P_u^2 (x067), the residual R3
(ref_calib_residual_r3) and the user-side ascent of the long-tail share
(x001).

Points. For each checkpoint and method the saved harness curve gives the
relative nDCG@10 loss of every grid point. For a budget b (1% and 5%) the
bracket is the first grid segment whose right end has a loss of at least b.
The lists are recomputed only at the two ends of each bracket and at strength
zero, with the context, masks and ranking arithmetic of the harness
(block_delta with ranked_chunks, or block_scores with mask_rows). Every metric
is interpolated linearly with the weight that brings the nDCG@10 loss exactly
to b. When no grid point reaches b, the last grid point is used and the row is
flagged. The recomputed nDCG@10, APLT@10 and replaced share are compared with
the saved curve at every recomputed grid point.

Users. Evaluated users have at least one validation interaction. The cohorts
are those of Chapter 4: users sorted by the mean log train popularity of their
history, ties broken by user index, split into three almost equal groups
(niche, intermediate, mainstream). The popularity deciles sort the items by
decreasing train popularity, ties broken by item index, into ten groups of
equal size.

Metrics of a list point, means over the evaluated users unless stated:

- ``ndcg``, ``aplt``: WarpRec nDCG@10 (binary) and APLT@10, also per cohort;
- ``lt_hits``: long-tail items of the top-10 that are validation
  interactions, also per cohort;
- ``lt_distinct``: long-tail items in the top-10 of at least one evaluated
  user, and ``lt_distinct_share`` their fraction of the long-tail catalog;
- ``replaced``: fraction of the top-10 that was not in the baseline top-10;
- ``tv``: half the L1 distance between the decile shares of the train history
  and of the top-10 list of each user, also per cohort;
- ``corr_tail``: Pearson correlation over the evaluated users between the
  long-tail share of the list and that of the train history.

Item exposure of a list point, from the appearances of every item in the
top-10 lists of the evaluated users:

- ``coverage``: fraction of the catalog recommended at least once, and
  ``lt_distinct_share`` the same fraction within the long-tail;
- ``gini``: Gini index of the appearances over the whole catalog, with the
  formula of the WarpRec ``Gini`` metric (items never recommended count as
  zeros);
- ``lt_top10_share``, ``lt_top100_share``: fraction of the long-tail
  appearances that goes to the 10 and to the 100 most recommended long-tail
  items;
- ``lt_boundary_share``: fraction of the long-tail appearances that goes to the
  tenth of the long-tail items with the highest train popularity, the items
  closest to the short-head.

Methods of the final list. On the three original datasets the methods are
those of ``registry.FINAL_METHODS``, the list of the final test: the seven
above plus the norm-preserving attenuation (ref_attenuation_norm_preserve),
Dense Steering (ref_user_dense), the oracle short-head decorrelation (x048), its
composition with the audience step (x057) and the -m_u control of the residual
(x082). The figures keep the eight lists of the ablation.

Addendum. ``registry.ADDENDUM`` holds one method evaluated on the test after
the final list was fixed: x084, A4 with uniform weights on the 200
candidates instead of the softmax. ``--addendum`` computes it alone, in
validation or on the test, and writes under ``cohort_metrics/addendum/<phase>``.
Its strength-zero lists must equal the published baseline at every checkpoint
and budget. Its means and steps are reported beside the published baseline, A0
and A4, read from the files of the final list, which stay untouched.

Controls. ``--control <method>`` computes one validation control of the
addendum that is in neither final list, such as x086 (x084 with p_u/||p_u||
inside the direction), and writes under
``cohort_metrics/controls/<method>/validation``. Its strength-zero lists must
equal the published baseline, and its means and steps are reported beside the
published A4 and x084. The test phase is refused, except for the methods of
``registry.TEST_CONTROLS``, which the harness evaluated on the test.

Phases. Validation is the default. The test phase reads the test curves the
final evaluation already saved, with the harness context of the test phase
(train and validation masked). It chooses no parameter, because the points are the brackets of the saved test curves.
Cohorts, deciles and histories stay those of the train in both phases. Every
recomputed nDCG@10 and APLT@10 must equal the saved curve, otherwise the run
stops before writing anything for that checkpoint.

Sources. ``original`` is the checkpoint inventory of the harness on its three
datasets. A transfer group (``--transfer ml100k_random``) takes its checkpoints
and split from the transfer evaluation plan, its context from
``transfer.evaluate.load_context`` and its curves from the transfer runs. A
method without a transfer curve gets one from ``transfer.evaluate.evaluate_job``
written under this folder, so the transfer files stay untouched.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT

from scripts.analysis.run_popularity_decile_exposure import (
    popularity_deciles,
    user_profile_groups,
)
from scripts.exposure import harness, registry
from scripts.exposure.transfer import common, evaluate
from scripts.steering import residual_stationarity as geometry

PHASES = ("validation", "test")
ABLATION = registry.COHORT_ABLATION
FINAL = registry.COHORT_FINAL
ADDENDUM = registry.COHORT_ADDENDUM
# The addendum is compared with these published methods.
REFERENCES = ("A0", "A4")
# The figures keep the eight lists of the ablation.
LABELS = ("baseline", *(label for label, _ in ABLATION))
BUDGETS = (1.0, 5.0)
COHORTS = ("niche", "intermediate", "mainstream")
STEPS = (
    ("A0", "A1"),
    ("A1", "A2"),
    ("A2", "A3"),
    ("A3", "A4"),
    ("A2", "A4"),
    ("A0", "A2"),
    ("A1", "A4"),
)
ADDENDUM_STEPS = (("A0", "x084"), ("A4", "x084"))
# A validation control is compared with the addendum and with A4.
CONTROL_REFERENCES = ("x084", "A4")
GROUPS = ("ml100k_temporal", "lastfm_provided", "amazon_temporal")
MODELS = ("bpr", "mf_softmax", "lightgcn", "lightgcn_softmax")
GROUP_LABELS = {
    "ml100k_temporal": "MovieLens100K",
    "lastfm_provided": "LastFM",
    "amazon_temporal": "Amazon Video Games",
    common.ML_GROUP: "MovieLens100K, random split",
}
MODEL_LABELS = {
    "bpr": "MF-BPR",
    "mf_softmax": "MF-softmax",
    "lightgcn": "LightGCN-BPR",
    "lightgcn_softmax": "LightGCN-softmax",
}
COHORT_LABELS = {
    "niche": "niche users",
    "intermediate": "intermediate users",
    "mainstream": "mainstream users",
}
COLORS = {
    "baseline": "#9ca3af",
    "A0": "#ca8a04",
    "A1": "#ea580c",
    "A2": "#16a34a",
    "A3": "#0891b2",
    "A4": "#2563eb",
    "R3": "#9333ea",
    "user": "#db2777",
}
PER_USER = ("ndcg", "aplt", "lt_hits", "tv", "replaced", "list_tail")
METRICS = (
    "ndcg",
    "aplt",
    *(f"{name}_{cohort}" for name in ("ndcg", "aplt") for cohort in COHORTS),
    "lt_hits",
    *(f"lt_hits_{cohort}" for cohort in COHORTS),
    "lt_distinct",
    "lt_distinct_share",
    "replaced",
    "tv",
    *(f"tv_{cohort}" for cohort in COHORTS),
    "corr_tail",
    "coverage",
    "gini",
    "lt_top10_share",
    "lt_top100_share",
    "lt_boundary_share",
)
OUT = harness.OUT / "cohort_metrics"
TRANSFER = OUT / "transfer"
PLAN = common.STORE / "evaluation_plan.json"


@dataclass(frozen=True)
class Source:
    """The checkpoints, saved curves and outputs of one set of groups."""

    key: str
    groups: tuple
    phase: str = "validation"
    addendum: bool = False
    control: str | None = None

    @property
    def transfer(self) -> bool:
        return self.key != "original"

    @property
    def out(self) -> Path:
        if self.transfer:
            return TRANSFER / self.key
        if self.control:
            return OUT / "controls" / self.control / self.phase
        if self.addendum:
            return OUT / "addendum" / self.phase
        return OUT if self.phase == "validation" else OUT / self.phase

    @property
    def main(self) -> Source:
        """The source of the final list with the same groups and phase."""
        return replace(self, addendum=False, control=None)

    @property
    def references(self) -> tuple:
        """Published sources and labels the computed methods are compared with."""
        if self.control:
            addendum = replace(self, addendum=True, control=None)
            return ((addendum, ("x084",)), (self.main, ("A4",)))
        if self.addendum:
            return ((self.main, REFERENCES),)
        return ()

    @property
    def methods(self) -> tuple:
        """The final list on the original datasets, the ablation elsewhere."""
        if self.transfer:
            return ABLATION
        if self.control:
            listed = {name for _, name in (*FINAL, *ADDENDUM)}
            if self.control in listed:
                raise ValueError(f"{self.control} is in a final list, not a control")
            if not harness.method_file(self.control).exists():
                raise ValueError(f"{self.control}: no such method")
            return ((self.control.split("_")[0], self.control),)
        registry.check()
        return ADDENDUM if self.addendum else FINAL

    @property
    def reported(self) -> tuple:
        """Labels of the means and of the phase comparison."""
        own = tuple(label for label, _ in self.methods)
        others = tuple(label for _, labels in self.references for label in labels)
        return ("baseline", *others, *own)

    @property
    def steps(self) -> tuple:
        if self.control:
            label = self.methods[0][0]
            return tuple((reference, label) for reference in CONTROL_REFERENCES)
        return ADDENDUM_STEPS if self.addendum else STEPS

    def jobs(self) -> list[dict]:
        if not self.transfer:
            return [job for job in harness.jobs() if job["group"] in self.groups]
        return [job for job in common.read_json(PLAN)["jobs"] if job["group"] == self.key]

    def spec(self) -> dict:
        return common.read_json(PLAN)["groups"][self.key]

    def curve_path(self, name: str, job: dict) -> Path:
        """The harness curve, or the transfer curve, or the one written here."""
        if not self.transfer:
            return harness.output_path(name, self.phase, job)
        shared = evaluate.output_path(common.OUT, name, self.phase, job)
        if shared.exists():
            return shared
        return evaluate.output_path(TRANSFER, name, self.phase, job)

    def context(self, job: dict):
        if not self.transfer:
            return harness.load_context(job, self.phase)
        return evaluate.load_context(self.spec(), job, self.phase)


def test_controls() -> tuple:
    """The controls that are also evaluated on the test."""
    return registry.TEST_CONTROLS


def source_for(
    transfer: str | None,
    groups: tuple = GROUPS,
    phase: str = "validation",
    addendum: bool = False,
    control: str | None = None,
) -> Source:
    if transfer:
        if phase != "validation" or addendum or control:
            raise ValueError("The transfer groups are read only in validation")
        return Source(transfer, (transfer,))
    if control and addendum:
        raise ValueError("A control is read apart from the addendum")
    if control and phase != "validation" and control not in test_controls():
        raise ValueError(f"{control} is not a control evaluated on the test")
    return Source("original", groups, phase, addendum, control)


def checkpoint_name(job: dict) -> str:
    return f"{job['group']}__{job['model']}__s{job['seed']}"


def saved_curve(
    source: Source, name: str, job: dict, grid: tuple
) -> tuple[pd.DataFrame, str]:
    """The saved curve of a method on a checkpoint, checked against its receipt."""
    path = source.curve_path(name, job)
    receipt = harness.read_json(path.with_suffix(".json"))
    if receipt["sha256"] != harness.sha(path):
        raise ValueError(f"{path}: the curve differs from its receipt")
    if receipt["method_sha256"] != harness.sha(harness.method_file(name)):
        raise ValueError(f"{name}: the method changed after its curve was saved")
    if receipt["checkpoint_sha256"] != job["checkpoint_sha256"]:
        raise ValueError(f"{path}: the curve belongs to another checkpoint")
    curve = pd.read_csv(path, sep="\t", float_precision="round_trip")
    if not np.array_equal(curve["alpha"].to_numpy(), np.asarray(grid)):
        raise ValueError(f"{path}: the saved alphas differ from the method grid")
    return curve, receipt["sha256"]


def bracket(curve: pd.DataFrame, budget: float) -> dict:
    """First grid segment whose right end loses at least ``budget`` percent nDCG.

    The weight interpolates linearly between the two ends so that the nDCG@10
    loss equals the budget. Without such a segment the last grid point is used.
    """
    ndcg = curve["nDCG_binary"].to_numpy()
    loss = 100 * (1 - ndcg / ndcg[0])
    above = np.flatnonzero(loss >= budget)
    if len(above) == 0:
        last = len(loss) - 1
        return {
            "lo": last,
            "hi": last,
            "weight": 1.0,
            "reached": False,
            "loss_lo": float(loss[last]),
            "loss_hi": float(loss[last]),
            "max_loss": float(loss.max()),
        }
    hi = int(above[0])
    lo = hi - 1
    return {
        "lo": lo,
        "hi": hi,
        "weight": float((budget - loss[lo]) / (loss[hi] - loss[lo])),
        "reached": True,
        "loss_lo": float(loss[lo]),
        "loss_hi": float(loss[hi]),
        "max_loss": float(loss.max()),
    }


def user_tables(context, valid: np.ndarray):
    """Cohorts, decile shares and long-tail share of the train histories."""
    coo = context.train.tocoo()
    counts = context.counts.numpy()
    tail = context.tail_mask.numpy()
    profiles = user_profile_groups(
        pd.DataFrame({"uidx": coo.row, "iidx": coo.col}), counts, valid, tail
    )
    if not np.array_equal(profiles["user_index"].to_numpy(), valid):
        raise ValueError("The cohort table must follow the evaluated users")
    deciles, _ = popularity_deciles(counts)
    history = np.zeros((len(context.users), 10))
    np.add.at(history, (coo.row, deciles[coo.col] - 1), 1)
    history = history[valid] / history[valid].sum(1, keepdims=True)
    return (
        profiles["user_group"].to_numpy(),
        deciles - 1,
        history,
        profiles["train_long_tail_share"].to_numpy(),
    )


def gini(counts: np.ndarray) -> float:
    """Gini index of item appearances with the formula of WarpRec ``Gini``."""
    n = len(counts)
    recommended = np.sort(counts[counts > 0]).astype(np.float64)
    offset = n - len(recommended)
    j = np.arange(len(recommended))
    weights = 2 * (j + offset + 1) - n - 1
    return float((weights * recommended / counts.sum()).sum() / (n - 1))


def exposure_metrics(counts: np.ndarray, tail: np.ndarray, boundary: np.ndarray):
    """Coverage and concentration of the item appearances of one list point."""
    tail_counts = counts[tail]
    total = tail_counts.sum()
    ranked = np.sort(tail_counts)[::-1]
    return {
        "coverage": float((counts > 0).mean()),
        "lt_distinct": int((tail_counts > 0).sum()),
        "lt_distinct_share": float((tail_counts > 0).mean()),
        "gini": gini(counts),
        "lt_top10_share": float(ranked[:10].sum() / total) if total else np.nan,
        "lt_top100_share": float(ranked[:100].sum() / total) if total else np.nan,
        "lt_boundary_share": float(counts[boundary].sum() / total) if total else np.nan,
    }


def boundary_items(context) -> np.ndarray:
    """The tenth of the long-tail items with the highest train popularity."""
    tail = context.tail.numpy()
    counts = context.counts.numpy()[tail]
    order = np.lexsort((tail, -counts))
    return tail[order[: math.ceil(len(tail) / 10)]]


@torch.no_grad()
def compute_checkpoint(source: Source, job: dict) -> pd.DataFrame:
    """Recompute the lists at the bracket ends and at zero for every method."""
    started = time.monotonic()
    methods = source.methods
    modules = {label: harness.load_method(name) for label, name in methods}
    curves, digests, brackets, needed = {}, {}, {}, {}
    for label, name in methods:
        curves[label], digests[label] = saved_curve(
            source, name, job, modules[label][1]
        )
        brackets[label] = {b: bracket(curves[label], b) for b in BUDGETS}
        ends = {end for b in brackets[label].values() for end in (b["lo"], b["hi"])}
        needed[label] = sorted({0} | ends)
    context, observed, target, reference = source.context(job)
    states = {label: module.prepare(context) for label, (module, _) in modules.items()}
    target_counts = np.diff(target.indptr)
    valid = np.flatnonzero(target_counts > 0)
    n_users = len(context.users)
    ndcg = nDCGRendle2020(k=harness.TOP_K, num_users=n_users).set_dtype(torch.float64)
    aplt = APLT(
        k=harness.TOP_K, num_users=n_users, item_interactions=context.counts
    ).set_dtype(torch.float64)
    aplt.long_tail = context.tail
    cohort, deciles, history, history_tail = user_tables(context, valid)
    tail = context.tail_mask.numpy()
    boundary = boundary_items(context)
    store = {
        label: np.empty((len(needed[label]), len(valid), len(PER_USER)))
        for label in modules
    }
    appearances = {
        label: np.zeros((len(needed[label]), len(context.items)), dtype=np.int64)
        for label in modules
    }
    changed = {label: np.zeros(len(needed[label])) for label in modules}
    cursor = 0
    for start in range(0, n_users, harness.BATCH_SIZE):
        block = context.users[start : start + harness.BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        top = scores.topk(20)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 20 admissible items")
        baseline = top.indices
        if reference is not None:
            np.testing.assert_array_equal(baseline.numpy(), reference[ids])
        keep = target_counts[ids] > 0
        if not keep.any():
            continue
        rows, base, baseline = ids[keep], scores[keep], baseline[keep]
        span = slice(cursor, cursor + len(rows))
        ideal = torch.from_numpy(
            (np.arange(10)[None, :] < target_counts[rows, None]).astype(np.float64)
        )
        for label, (module, grid) in modules.items():
            state = states[label]
            strengths = [grid[j] for j in needed[label] if j > 0]
            if module.LINEAR:
                delta = module.block_delta(context, state, rows, base.clone())
                if delta.shape != base.shape or not delta.isfinite().all():
                    raise ValueError(f"{label}: invalid block_delta")
                steered = list(harness.ranked_chunks(base, delta.float(), strengths))
            else:
                steered = []
                for strength in strengths:
                    modified = module.block_scores(
                        context, state, rows, base.clone(), strength
                    )
                    if modified.shape != base.shape or not modified.isfinite().all():
                        raise ValueError(f"{label}: invalid block_scores")
                    modified = modified.float()
                    harness.mask_rows(modified, observed, rows)
                    steered.append(modified.topk(20).indices)
            ranks = torch.stack([baseline, *steered])
            lists = ranks[..., :10].numpy()
            flat_rows = np.broadcast_to(rows[None, :, None], lists.shape).ravel()
            seen = observed[flat_rows, lists.ravel()]
            if seen.nnz if sparse.issparse(seen) else np.any(seen):
                raise ValueError(f"{label}: observed item in a ranking")
            values, overlap = harness.block_metrics(
                ranks, baseline, rows, ideal, target, ndcg, aplt
            )
            hits = np.asarray(target[flat_rows, lists.ravel()]).reshape(lists.shape) > 0
            in_tail = tail[lists]
            shared = (lists[..., None] == baseline.numpy()[None, :, None, :10]).any(-1)
            shares = np.eye(10)[deciles[lists]].mean(2)
            data = store[label]
            data[:, span, 0:2] = values
            data[:, span, 2] = (hits & in_tail).sum(-1)
            data[:, span, 3] = 0.5 * np.abs(history[None, span] - shares).sum(-1)
            data[:, span, 4] = 1 - shared.mean(-1)
            data[:, span, 5] = in_tail.mean(-1)
            for point in range(len(lists)):
                appearances[label][point] += np.bincount(
                    lists[point].ravel(), minlength=len(context.items)
                )
            changed[label] += overlap
        cursor += len(rows)
    if cursor != len(valid):
        raise ValueError("Not every user with validation items was evaluated")
    records = []
    for label, name in methods:
        grid = modules[label][1]
        curve = curves[label]
        data = store[label]
        means = np.ascontiguousarray(data[:, :, 0:2]).mean(axis=1)
        for point, index in enumerate(needed[label]):
            users = data[point]
            if not np.allclose(users[:, 1], users[:, 5], rtol=0, atol=1e-12):
                raise ValueError(f"{label}: APLT@10 differs from the list share")
            record = {
                "group": job["group"],
                "model": job["model"],
                "seed": int(job["seed"]),
                "method": label,
                "name": name,
                "grid_index": index,
                "alpha": grid[index],
                "ndcg": means[point, 0],
                "aplt": means[point, 1],
                "saved_ndcg": curve["nDCG_binary"].iloc[index],
                "saved_aplt": curve["APLT"].iloc[index],
                "saved_changed": curve["changed_top10"].iloc[index],
                "harness_changed": changed[label][point] / len(valid),
            }
            for cohort_name in COHORTS:
                mask = cohort == cohort_name
                record[f"ndcg_{cohort_name}"] = users[mask, 0].mean()
                record[f"aplt_{cohort_name}"] = users[mask, 1].mean()
                record[f"lt_hits_{cohort_name}"] = users[mask, 2].mean()
                record[f"tv_{cohort_name}"] = users[mask, 3].mean()
            record["lt_hits"] = users[:, 2].mean()
            counts = appearances[label][point]
            if counts.sum() != harness.TOP_K * len(valid):
                raise ValueError(f"{label}: missing appearances")
            record.update(exposure_metrics(counts, tail, boundary))
            record["replaced"] = users[:, 4].mean()
            record["tv"] = users[:, 3].mean()
            record["corr_tail"] = float(np.corrcoef(users[:, 1], history_tail)[0, 1])
            records.append(record)
    frame = pd.DataFrame(records)
    zero = frame[frame["grid_index"] == 0][list(METRICS)]
    if not (zero.to_numpy() == zero.iloc[[0]].to_numpy()).all():
        raise ValueError("The strength-zero lists differ across methods")
    differs = frame[
        (frame["ndcg"] != frame["saved_ndcg"]) | (frame["aplt"] != frame["saved_aplt"])
    ]
    if len(differs):
        raise ValueError(
            f"{checkpoint_name(job)}: recomputed nDCG@10 or APLT@10 differ from the "
            f"saved {source.phase} curve at\n"
            + differs[["method", "grid_index", "alpha"]].to_string(index=False)
        )
    path = source.out / "checkpoints" / f"{checkpoint_name(job)}.tsv"
    harness.write_table(frame, path)
    harness.write_json(
        path.with_suffix(".json"),
        {
            "source": source.key,
            "phase": source.phase,
            "baseline_checked_against_saved_rankings": reference is not None,
            "checkpoint_sha256": job["checkpoint_sha256"],
            "harness_sha256": harness.sha(Path(harness.__file__)),
            "curve_sha256": digests,
            "method_sha256": {
                label: harness.sha(harness.method_file(name)) for label, name in methods
            },
            "brackets": {
                label: {str(b): value for b, value in brackets[label].items()}
                for label in brackets
            },
            "users": int(len(valid)),
            "cohort_sizes": {c: int((cohort == c).sum()) for c in COHORTS},
            "long_tail_items": int(len(context.tail)),
            "boundary_items": int(len(boundary)),
            "seconds": round(time.monotonic() - started, 1),
            "sha256": harness.sha(path),
        },
    )
    return frame


def is_current(source: Source, job: dict) -> bool:
    """Whether the saved points of a checkpoint hold every metric of this code."""
    path = source.out / "checkpoints" / f"{checkpoint_name(job)}.tsv"
    receipt = path.with_suffix(".json")
    if not path.exists() or not receipt.exists():
        return False
    saved = harness.read_json(receipt)
    expected = {
        label: harness.sha(harness.method_file(name)) for label, name in source.methods
    }
    with path.open() as handle:
        columns = set(handle.readline().rstrip("\n").split("\t"))
    return (
        saved.get("sha256") == harness.sha(path)
        and saved.get("checkpoint_sha256") == job["checkpoint_sha256"]
        and saved.get("method_sha256") == expected
        and set(METRICS) <= columns
    )


def ensure_curves(source: Source) -> None:
    """Write the transfer curves of the methods the transfer did not evaluate."""
    if not source.transfer:
        return
    spec = source.spec()
    for job in source.jobs():
        missing = [
            name
            for _, name in source.methods
            if not evaluate.output_path(common.OUT, name, source.phase, job).exists()
        ]
        if missing:
            result = evaluate.evaluate_job(spec, job, source.phase, missing, TRANSFER)
            if result["evaluated"]:
                print(f"curves {checkpoint_name(job)} {result['evaluated']}", flush=True)


def compute(source: Source) -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    harness.check_ranking_kernel()
    ensure_curves(source)
    todo = [job for job in source.jobs() if not is_current(source, job)]
    for done, job in enumerate(todo, 1):
        started = time.monotonic()
        compute_checkpoint(source, job)
        print(
            f"[{done}/{len(todo)}] {checkpoint_name(job)} "
            f"{time.monotonic() - started:.1f}s",
            flush=True,
        )


# --------------------------------------------------------------------------
# Summaries


def load_points(source: Source) -> tuple[pd.DataFrame, dict]:
    frames, receipts = [], {}
    for job in source.jobs():
        if not is_current(source, job):
            raise ValueError(f"{checkpoint_name(job)} is missing or stale")
        path = source.out / "checkpoints" / f"{checkpoint_name(job)}.tsv"
        frames.append(pd.read_csv(path, sep="\t", float_precision="round_trip"))
        receipts[checkpoint_name(job)] = harness.read_json(path.with_suffix(".json"))
    return pd.concat(frames, ignore_index=True), receipts


def verification(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, name), frame in points.groupby(["method", "name"], sort=False):
        rows.append(
            {
                "method": label,
                "name": name,
                "grid_points": len(frame),
                "max_abs_ndcg": (frame["ndcg"] - frame["saved_ndcg"]).abs().max(),
                "exact_ndcg": int((frame["ndcg"] == frame["saved_ndcg"]).sum()),
                "max_abs_aplt": (frame["aplt"] - frame["saved_aplt"]).abs().max(),
                "exact_aplt": int((frame["aplt"] == frame["saved_aplt"]).sum()),
                "max_abs_changed": (
                    frame["harness_changed"] - frame["saved_changed"]
                ).abs().max(),
                "max_abs_replaced": (frame["replaced"] - frame["saved_changed"])
                .abs()
                .max(),
            }
        )
    return pd.DataFrame(rows)


def interpolate(
    points: pd.DataFrame, receipts: dict, jobs: list, methods: tuple
) -> pd.DataFrame:
    """Metrics at exactly 1% and 5% nDCG loss, and the baseline at zero."""
    records = []
    indexed = points.set_index(["group", "model", "seed", "method", "grid_index"])
    for job in jobs:
        key = (job["group"], job["model"], int(job["seed"]))
        receipt = receipts[checkpoint_name(job)]
        # Strength zero is the baseline, the same for every method.
        zero = indexed.loc[(*key, methods[0][0], 0)]
        for budget in BUDGETS:
            base = {
                "group": key[0],
                "model": key[1],
                "seed": key[2],
                "budget": budget,
            }
            records.append(
                {
                    **base,
                    "method": "baseline",
                    "reached": True,
                    "alpha": 0.0,
                    "ndcg_loss": 0.0,
                    **{m: zero[m] for m in METRICS},
                }
            )
            for label, _ in methods:
                info = receipt["brackets"][label][str(budget)]
                lo = indexed.loc[(*key, label, info["lo"])]
                hi = indexed.loc[(*key, label, info["hi"])]
                weight = info["weight"]
                row = {
                    **base,
                    "method": label,
                    "reached": info["reached"],
                    "alpha_lo": lo["alpha"],
                    "alpha_hi": hi["alpha"],
                    "weight": weight,
                    "alpha": (1 - weight) * lo["alpha"] + weight * hi["alpha"],
                    "max_loss": info["max_loss"],
                    **{m: (1 - weight) * lo[m] + weight * hi[m] for m in METRICS},
                }
                row["ndcg_loss"] = 100 * (1 - row["ndcg"] / zero["ndcg"])
                if info["reached"] and abs(row["ndcg_loss"] - budget) > 1e-9:
                    raise ValueError(f"{key} {label}: interpolation misses {budget}%")
                records.append(row)
            for row in records[-(len(methods) + 1) :]:
                slots = {c: receipt["cohort_sizes"][c] * row[f"aplt_{c}"] for c in COHORTS}
                total = sum(slots.values())
                for c in COHORTS:
                    row[f"slots_{c}"] = slots[c] / total if total > 0 else np.nan
    frame = pd.DataFrame(records)
    frame["aplt_gap"] = frame["aplt_niche"] - frame["aplt_mainstream"]
    frame["lt_precision"] = frame["lt_hits"] / (harness.TOP_K * frame["aplt"])
    return frame


def summary_metrics() -> tuple:
    """Point metrics and the summaries derived from the interpolated values.

    ``aplt_gap`` is the niche minus the mainstream APLT@10. ``slots_<cohort>``
    is the fraction of all the long-tail positions of the top-10 lists that
    goes to the users of the cohort, computed from the interpolated cohort
    APLT@10 and the cohort sizes: it describes who receives the long-tail
    whatever its total amount. ``lt_precision`` is the fraction of the
    long-tail positions that are validation hits, the long-tail hits divided
    by the long-tail positions: it describes how good the long-tail items that
    enter are whatever their number.
    """
    return (*METRICS, "aplt_gap", *(f"slots_{c}" for c in COHORTS), "lt_precision")


def case_means(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Seed means over the checkpoints that reach the budget."""
    reached = frame[frame["reached"]]
    means = reached.groupby(keys, sort=False)[list(summary_metrics())].mean()
    counts = frame.groupby(keys, sort=False)["reached"].agg(["sum", "size"])
    means["reached_checkpoints"] = counts["sum"].astype(int)
    means["checkpoints"] = counts["size"].astype(int)
    return means.reset_index()


def steps(
    frame: pd.DataFrame, pairs: tuple = STEPS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """On how many checkpoints each metric grows along each ablation step."""
    wide = frame.set_index(["budget", "group", "model", "seed", "method"])
    cases, datasets = [], []
    for before, after in pairs:
        a = wide.xs(before, level="method")
        b = wide.xs(after, level="method")
        both = a["reached"] & b["reached"]
        # nDCG@10 is equal by construction at the budget, so it is not compared.
        for metric in (m for m in summary_metrics() if m != "ndcg"):
            grows = (b[metric] > a[metric]) & both
            delta = (b[metric] - a[metric]).where(both)
            table = pd.DataFrame({"grows": grows, "both": both, "delta": delta})
            for (budget, group, model), part in table.groupby(
                level=["budget", "group", "model"], sort=False
            ):
                cases.append(
                    {
                        "step": f"{before}->{after}",
                        "budget": budget,
                        "group": group,
                        "model": model,
                        "metric": metric,
                        "grows": int(part["grows"].sum()),
                        "compared": int(part["both"].sum()),
                        "mean_delta": part["delta"].mean(),
                    }
                )
            for (budget, group), part in table.groupby(
                level=["budget", "group"], sort=False
            ):
                datasets.append(
                    {
                        "step": f"{before}->{after}",
                        "budget": budget,
                        "group": group,
                        "metric": metric,
                        "grows": int(part["grows"].sum()),
                        "compared": int(part["both"].sum()),
                        "mean_delta": part["delta"].mean(),
                    }
                )
    return pd.DataFrame(cases), pd.DataFrame(datasets)


# --------------------------------------------------------------------------
# Figures


def bar_panel(ax, means: pd.DataFrame, group: str, metric: str, scale: float) -> None:
    width = 0.8 / len(LABELS)
    for offset, label in enumerate(LABELS):
        values = []
        for model in MODELS:
            row = means[
                (means["group"] == group)
                & (means["model"] == model)
                & (means["method"] == label)
                & (means["reached_checkpoints"] > 0)
            ]
            values.append(scale * row[metric].iloc[0] if len(row) else np.nan)
        positions = np.arange(len(MODELS)) - 0.4 + (offset + 0.5) * width
        ax.bar(positions, values, width, color=COLORS[label], label=label)
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def figure(
    means: pd.DataFrame,
    groups: tuple,
    phase: str,
    budget: float,
    rows: list,
    ylabel: str,
    path: Path,
):
    """One column per dataset, one row per entry of ``rows`` (metric, title)."""
    height = 3.6 * len(rows) + 0.8
    width = max(5 * len(groups), 9)
    fig, axes = plt.subplots(
        len(rows), len(groups), figsize=(width, height), squeeze=False
    )
    data = means[means["budget"] == budget]
    for r, (metric, title, scale) in enumerate(rows):
        for c, group in enumerate(groups):
            ax = axes[r, c]
            bar_panel(ax, data, group, metric, scale)
            ax.set_title(f"{GROUP_LABELS[group]}{title}", fontsize=10)
            if c == 0:
                ax.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        f"{phase.capitalize()}, nDCG@10 loss {budget:g}%: "
        "means over the seeds that reach it",
        y=1 - 0.2 / height,
        fontsize=11,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.45 / height),
        ncol=len(LABELS) if len(groups) > 1 else 4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.65 / height))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figures(means: pd.DataFrame, source: Source) -> list[Path]:
    paths = []
    for budget in BUDGETS:
        tag = f"b{budget:g}"
        specs = (
            (
                "aplt_cohorts",
                [(f"aplt_{c}", f", {COHORT_LABELS[c]}", 1) for c in COHORTS],
                "APLT@10",
            ),
            (
                "lt_hits",
                [
                    ("lt_hits", ", long-tail hits in the top-10 per user", 1),
                    ("lt_precision", ", hits per long-tail position (%)", 100),
                ],
                "Long-tail hits",
            ),
            (
                "lt_distinct",
                [("lt_distinct_share", "", 100)],
                "Distinct long-tail items (% of long-tail)",
            ),
            (
                "lt_slots",
                [(f"slots_{c}", f", {COHORT_LABELS[c]}", 100) for c in COHORTS],
                "Share of the long-tail positions (%)",
            ),
            ("tv", [("tv", "", 1)], "Personal TV (history vs top-10)"),
            (
                "corr_tail",
                [("corr_tail", "", 1)],
                "Corr(list LT share, history LT share)",
            ),
            (
                "coverage",
                [
                    ("coverage", ", catalog coverage", 100),
                    ("lt_distinct_share", ", long-tail coverage", 100),
                ],
                "Items recommended at least once (%)",
            ),
            ("gini", [("gini", "", 1)], "Gini index of item exposure"),
            (
                "lt_concentration",
                [
                    ("lt_top10_share", ", 10 most recommended long-tail items", 100),
                    ("lt_top100_share", ", 100 most recommended long-tail items", 100),
                    ("lt_boundary_share", ", most popular tenth of the long-tail", 100),
                ],
                "Share of the long-tail appearances (%)",
            ),
        )
        for name, rows, ylabel in specs:
            path = source.out / "figures" / f"{name}_{tag}.png"
            figure(means, source.groups, source.phase, budget, rows, ylabel, path)
            paths.append(path)
    return paths


def compare_phases(test: Source) -> None:
    """Validation and test side by side, for the dataset means and the steps."""
    validation = replace(test, phase="validation")
    keys = ["budget", "group", "method"]
    sides = {}
    for source in (validation, test):
        means = pd.read_csv(source.out / "dataset_means.tsv", sep="\t")
        means = means[means["method"].isin(test.reported)]
        sides[source.phase] = means.melt(
            id_vars=keys, value_vars=list(summary_metrics()), var_name="metric"
        )
    both = sides["validation"].merge(
        sides["test"], on=[*keys, "metric"], suffixes=("_validation", "_test")
    )
    harness.write_table(both, test.out / "phase_means.tsv")
    columns = ["budget", "group", "step", "metric"]
    steps_by_phase = [
        pd.read_csv(source.out / "steps_datasets.tsv", sep="\t")[
            [*columns, "grows", "compared", "mean_delta"]
        ]
        for source in (validation, test)
    ]
    merged = steps_by_phase[0].merge(
        steps_by_phase[1], on=columns, suffixes=("_validation", "_test")
    )
    harness.write_table(merged, test.out / "phase_steps.tsv")


def with_references(source: Source, frame: pd.DataFrame) -> pd.DataFrame:
    """The computed points beside the published baseline and references.

    The published points come from the final list, or from the addendum, of
    the same phase. The baseline of the computed method, its strength-zero
    lists, must equal the published one in every metric, checkpoint and budget.
    """
    published = pd.read_csv(
        source.main.out / "budget_points.tsv", sep="\t", float_precision="round_trip"
    )
    keys = ["group", "model", "seed", "budget"]
    metrics = list(summary_metrics())
    own = frame[frame["method"] == "baseline"].set_index(keys)[metrics].sort_index()
    base = published[published["method"] == "baseline"]
    theirs = base.set_index(keys)[metrics].sort_index()
    if not own.index.equals(theirs.index) or not np.array_equal(
        own.to_numpy(), theirs.to_numpy(), equal_nan=True
    ):
        raise ValueError("The computed baseline differs from the published baseline")
    parts = [base]
    for reference, labels in source.references:
        points = (
            published
            if reference == source.main
            else pd.read_csv(
                reference.out / "budget_points.tsv",
                sep="\t",
                float_precision="round_trip",
            )
        )
        parts.append(points[points["method"].isin(labels)])
    parts.append(frame[frame["method"] != "baseline"])
    return pd.concat(parts, ignore_index=True)


def summarize(source: Source) -> None:
    out = source.out
    points, receipts = load_points(source)
    harness.write_table(verification(points), out / "verification.tsv")
    frame = interpolate(points, receipts, source.jobs(), source.methods)
    harness.write_table(frame, out / "budget_points.tsv")
    harness.write_table(
        frame[~frame["reached"]][
            ["group", "model", "seed", "budget", "method", "alpha", "max_loss"]
        ],
        out / "unreached.tsv",
    )
    compared = with_references(source, frame) if source.references else frame
    cases = case_means(compared, ["budget", "group", "model", "method"])
    harness.write_table(cases, out / "case_means.tsv")
    harness.write_table(
        case_means(compared, ["budget", "group", "method"]), out / "dataset_means.tsv"
    )
    step_cases, step_datasets = steps(compared, source.steps)
    harness.write_table(step_cases, out / "steps_cases.tsv")
    harness.write_table(step_datasets, out / "steps_datasets.tsv")
    if not source.references:
        figures(cases, source)
    sizes = pd.DataFrame(
        [
            {"checkpoint": name, **receipt["cohort_sizes"], "users": receipt["users"]}
            for name, receipt in receipts.items()
        ]
    )
    harness.write_table(sizes, out / "cohort_sizes.tsv")
    if source.phase == "test":
        compare_phases(source)
    print(verification(points).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument(
        "--transfer",
        choices=(common.ML_GROUP,),
        help="evaluate a transfer group instead of the three original datasets",
    )
    parser.add_argument("--phase", choices=PHASES, default="validation")
    parser.add_argument(
        "--addendum",
        action="store_true",
        help="compute only the method of registry.ADDENDUM",
    )
    parser.add_argument(
        "--control",
        metavar="METHOD",
        help="compute one control that is in neither final list",
    )
    parser.add_argument("--skip-compute", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()
    if args.phase == "test" and args.transfer:
        parser.error("The test phase is read only on the three original datasets")
    if args.addendum and args.transfer:
        parser.error("The addendum is read only on the three original datasets")
    if args.control and (args.transfer or args.addendum):
        parser.error("A control is read alone on the three original datasets")
    try:
        source = source_for(
            args.transfer, tuple(args.groups), args.phase, args.addendum, args.control
        )
        source.methods
    except ValueError as error:
        parser.error(str(error))
    if not args.skip_compute:
        compute(source)
    if not args.skip_summary:
        summarize(source)


if __name__ == "__main__":
    main()
