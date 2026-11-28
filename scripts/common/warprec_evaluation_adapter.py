"""Evaluate saved top-k lists with the WarpRec fork pinned in config/warprec.

Users and items use the contiguous uidx/iidx indices of the training split, so
row u of a ranking belongs to user u. This module passes the lists to WarpRec,
checks them against the observed items and can reuse a fixed head/tail
partition. WarpRec computes all the metrics.
"""

import json
import re
from importlib.metadata import distribution, version
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import warprec
from warprec.data.dataset import Dataset
from warprec.data.ranking import rank_top_k
from warprec.evaluation import Evaluator
from warprec.recommenders.proxy import ProxyRecommender

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "config/warprec/fork_reference.json"
METRICS = {
    "nDCG_binary": "nDCGRendle2020",
    "APLT": "APLT",
    "ARP": "ARP",
    "ItemCoverage": "ItemCoverage",
    "Gini": "Gini",
    "PopREO": "PopREO",
}


def pinned_runtime(reference=REFERENCE):
    """Reject an unverified or locally modified framework installation.

    ``reference`` is a fork reference JSON file or a full 40-character commit;
    commands that replay an earlier plan pass the commit recorded in that plan.
    """
    if isinstance(reference, str) and re.fullmatch(r"[0-9a-f]{40}", reference):
        expected = reference
    else:
        expected = json.loads(Path(reference).read_text())["commit"]
    checkout = Path(warprec.__file__).resolve().parents[1]
    if (checkout / ".git").exists():
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        for args in (("diff", "--quiet"), ("diff", "--cached", "--quiet")):
            if subprocess.run(["git", *args], cwd=checkout).returncode:
                raise RuntimeError("WarpRec has uncommitted tracked changes")
    else:
        direct = json.loads(
            distribution("warprec").read_text("direct_url.json") or "{}"
        )
        actual = direct.get("vcs_info", {}).get("commit_id")
    if actual != expected:
        raise RuntimeError(
            f"WarpRec commit mismatch: expected {expected}, found {actual}"
        )
    return dict(
        commit=actual,
        version=version("warprec"),
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        accumulators="float64",
        evaluation_profile="binary-ranking-float64-v1",
        missing_policy="unavailable",
    )


def _interactions(frame, name):
    required = ["uidx", "iidx", "rating"]
    if not set(required).issubset(frame):
        raise ValueError(f"{name} requires {required}")
    frame = frame[required].copy()
    if frame.empty or frame.duplicated(["uidx", "iidx"]).any():
        raise ValueError(f"{name} must contain unique, nonempty user-item pairs")
    if any(not pd.api.types.is_integer_dtype(frame[key]) for key in ("uidx", "iidx")):
        raise ValueError(f"{name} indices must be integers")
    if (
        (frame[["uidx", "iidx"]] < 0).any().any()
        or not np.isfinite(frame.rating).all()
        or not frame.rating.gt(0).all()
    ):
        raise ValueError(f"{name} requires nonnegative IDs and finite positive ratings")
    return frame


class WarpRecRankingEvaluator:
    """Reuse the full training catalogue and its popularity across all cohorts."""

    def __init__(
        self,
        train,
        target,
        *,
        validation=None,
        cohorts=None,
        partition=None,
        cutoffs=(10,),
        batch_size=256,
        reference=REFERENCE,
    ):
        self.runtime = pinned_runtime(reference)
        self.train = _interactions(train, "train")
        self.target = _interactions(target, "target")
        self.shape = tuple(int(self.train[key].max()) + 1 for key in ("uidx", "iidx"))
        for axis, key in enumerate(("uidx", "iidx")):
            if not np.array_equal(
                np.sort(self.train[key].unique()), np.arange(self.shape[axis])
            ):
                raise ValueError(
                    "Train must use the existing contiguous uidx/iidx mapping"
                )
        observed = self.train
        if validation is not None:
            validation = _interactions(validation, "validation")
            observed = pd.concat([observed, validation], ignore_index=True)
        for name, frame in (("observed", observed), ("target", self.target)):
            if frame.uidx.ge(self.shape[0]).any() or frame.iidx.ge(self.shape[1]).any():
                raise ValueError(f"{name} contains IDs outside the training mapping")
        if self.target.merge(observed, on=["uidx", "iidx"]).shape[0]:
            raise ValueError("Target overlaps the observed-item mask")
        self.seen = sparse.csr_matrix(
            (np.ones(len(observed)), (observed.uidx, observed.iidx)), shape=self.shape
        )
        self.cutoffs = tuple(cutoffs)
        if (
            not self.cutoffs
            or any(not isinstance(k, int) or k <= 0 for k in self.cutoffs)
            or len(set(self.cutoffs)) != len(self.cutoffs)
        ):
            raise ValueError("Cutoffs must be distinct positive integers")
        self.partition = None
        if partition is not None:
            head, tail = (
                np.asarray(partition[key], dtype=np.int64) for key in ("head", "tail")
            )
            counts = np.bincount(self.train.iidx, minlength=self.shape[1])
            order = np.concatenate([head, tail])
            if not np.array_equal(np.sort(order), np.arange(self.shape[1])):
                raise ValueError(
                    "Frozen popularity groups must partition the whole catalogue"
                )
            if (
                len(head) == 0
                or (np.diff(counts[order]) > 0).any()
                or counts[head].sum() <= 0.8 * counts.sum()
                or counts[head[:-1]].sum() > 0.8 * counts.sum()
            ):
                raise ValueError(
                    "Frozen groups violate the strict train-only 80% cutoff"
                )
            self.partition = head, tail
        scopes = {"all": self.target}
        if cohorts is not None:
            profiles = cohorts[["user_index", "user_group"]]
            if (
                profiles.user_index.duplicated().any()
                or profiles.user_group.isna().any()
                or profiles.user_group.eq("all").any()
            ):
                raise ValueError(
                    "Each cohort user needs one nonempty, nonreserved label"
                )
            labels = profiles.set_index("user_index").user_group
            if not self.target.uidx.isin(labels.index).all():
                raise ValueError("Cohorts do not cover every evaluated user")
            for name in labels.unique():
                subset = self.target[
                    self.target.uidx.isin(labels[labels.eq(name)].index)
                ]
                if subset.empty:
                    raise ValueError(f"Cohort {name} has no evaluated users")
                scopes[str(name)] = subset
        data = self.train.rename(columns={"uidx": "user_id", "iidx": "item_id"})
        self.datasets = {}
        for name, frame in scopes.items():
            dataset = Dataset(
                train_data=data,
                eval_data=frame.rename(columns={"uidx": "user_id", "iidx": "item_id"}),
                rating_type="explicit",
                rating_label="rating",
                batch_size=batch_size,
            )
            info = dataset.info()
            if any(
                info[key] != dict(zip(range(size), range(size)))
                for key, size in (
                    ("user_mapping", self.shape[0]),
                    ("item_mapping", self.shape[1]),
                )
            ):
                raise ValueError("WarpRec changed the existing ID mapping")
            self.datasets[name] = dataset
        self.batch_size = batch_size

    def evaluate(self, rankings, *, return_users=False):
        """Return six metrics and list coverage for each cutoff and cohort.

        Optional -1 padding must be a suffix. Seen items, duplicate valid IDs
        and unknown IDs are rejected, never silently filtered or reordered.
        With return_users, also return WarpRec's binary nDCG for each target
        user, before averaging. Cohort gains must use these same scores.
        """
        rankings = np.asarray(rankings)
        if (
            rankings.ndim != 2
            or rankings.shape[0] != self.shape[0]
            or rankings.shape[1] == 0
            or not np.issubdtype(rankings.dtype, np.integer)
        ):
            raise ValueError(
                "Rankings must be an integer matrix with one row per mapped user"
            )
        valid = rankings != -1
        if (
            ((~valid[:, :-1]) & valid[:, 1:]).any()
            or (rankings[valid] < 0).any()
            or (rankings[valid] >= self.shape[1]).any()
        ):
            raise ValueError("Unknown item ID or nonsuffix padding")
        rows, columns = np.nonzero(valid)
        items = rankings[rows, columns]
        if any(len(np.unique(row[row != -1])) != (row != -1).sum() for row in rankings):
            raise ValueError("Duplicate recommendation")
        if len(rows) and np.asarray(self.seen[rows, items]).any():
            raise ValueError("Observed item in saved rankings")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "recommendations.tsv"
            pd.DataFrame(dict(user_id=rows, item_id=items, rating=-columns)).to_csv(
                path, sep="\t", index=False
            )
            proxy = ProxyRecommender(
                dict(
                    recommendation_file=str(path),
                    separator="\t",
                    header=True,
                    missing_policy="unavailable",
                ),
                self.datasets["all"].info(),
            )
            for start in range(0, self.shape[0], self.batch_size):
                ids = torch.arange(start, min(start + self.batch_size, self.shape[0]))
                values, indices = rank_top_k(
                    proxy.predict(ids),
                    min(rankings.shape[1], self.shape[1]),
                    torch.Generator().manual_seed(42),
                    ids,
                )
                for offset, user in enumerate(ids.tolist()):
                    expected = rankings[user, valid[user]]
                    if torch.isfinite(values[offset]).sum().item() != len(expected):
                        raise ValueError("Imported list length differs")
                    np.testing.assert_array_equal(
                        indices[offset, : len(expected)].numpy(), expected
                    )
            results, users = [], []
            for name, dataset in self.datasets.items():
                evaluator = Evaluator(
                    [*METRICS.values(), "NumRetrieved", "UserCoverage"],
                    list(self.cutoffs),
                    train_set=dataset.train_set.get_sparse(),
                )
                for metrics in evaluator.metrics.values():
                    for metric in metrics:
                        if self.partition is not None:
                            for attr, values in zip(
                                ("short_head", "long_tail"), self.partition
                            ):
                                if hasattr(metric, attr):
                                    setattr(
                                        metric, attr, torch.from_numpy(values.copy())
                                    )
                        metric.set_dtype(torch.float64)
                evaluator.evaluate(
                    proxy, dataset.get_evaluation_dataloader(), "full", dataset
                )
                for k, metrics in evaluator.compute_results().items():
                    if return_users and name == "all":
                        scores = metrics["nDCGRendle2020"].reshape(-1).numpy()
                        ids = np.flatnonzero(np.isfinite(scores))
                        users.append(
                            pd.DataFrame(
                                dict(user_index=ids, top_k=k, nDCG_binary=scores[ids])
                            )
                        )
                    record = dict(
                        cohort=name,
                        top_k=k,
                        n_users=int(torch.isfinite(metrics["nDCGRendle2020"]).sum()),
                    )
                    for label, library_name in {
                        **METRICS,
                        "mean_list_length": "NumRetrieved",
                        "n_recommended_users": "UserCoverage",
                    }.items():
                        value = metrics[library_name]
                        record[label] = (
                            float(value.double().nanmean())
                            if isinstance(value, torch.Tensor) and value.ndim
                            else float(value)
                        )
                    results.append(record)
            frame = pd.DataFrame(results)
            return (
                (frame, pd.concat(users, ignore_index=True)) if return_users else frame
            )
