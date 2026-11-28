#!/usr/bin/env python3
"""Check a frozen checkpoint and two saved lists against WarpRec, without training.

Run with the fork's isolated Python. The reference metric functions are compiled
unchanged from the thesis source; no plotting dependencies or old kernels are
modified. Both evaluators receive the same train-only popularity partition.
"""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from warprec.data.dataset import Dataset
from warprec.data.ranking import SeenItems, rank_top_k
from warprec.evaluation import Evaluator
from warprec.recommenders.collaborative_filtering_recommender.latent_factor.bpr import (
    BPR,
)
from warprec.recommenders.proxy import ProxyRecommender
from scripts import script_path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "experiments/steering/posthoc_discovery/movielens_100k_temporal_split20261006_seed42_paired"
)
OUT = ROOT / "experiments/framework/warprec_fork_audit/integration_2026-10-26.json"
NAMES = {
    "nDCG_binary": "nDCGRendle2020",
    "APLT": "APLT",
    "ARP": "ARP",
    "ItemCoverage": "ItemCoverage",
    "Gini": "Gini",
    "PopREO": "PopREO",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_functions():
    namespace = dict(
        np=np, pd=pd, torch=torch, sparse=sparse, steering=SimpleNamespace(K=10)
    )
    for filename, names in [
        (
            "run_covariance_aware_attenuation.py",
            {"sparse_eval_context", "corrected_metrics_sparse"},
        ),
        ("run_posthoc_discovery.py", {"mask_scores", "ranks"}),
    ]:
        path = script_path(filename)
        nodes = [
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        assert len(nodes) == len(names)
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
            namespace,
        )
    return namespace


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    protected = [
        SOURCE / name
        for name in (
            "checkpoint.pt",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
            "selected.json",
            "test_recommendations.npz",
        )
    ]
    protected += [
        script_path(name)
        for name in ("run_covariance_aware_attenuation.py", "run_posthoc_discovery.py")
    ]
    before = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    reference = reference_functions()
    frames = {
        name: pd.read_csv(SOURCE / f"{name}.tsv", sep="\t")
        for name in ("train", "validation", "test")
    }

    def data(frame):
        return frame[["uidx", "iidx", "rating"]].rename(
            columns={"uidx": "user_id", "iidx": "item_id"}
        )

    dataset = Dataset(
        train_data=data(frames["train"]),
        eval_data=data(frames["test"]),
        rating_type="explicit",
        rating_label="rating",
        batch_size=256,
    )
    info = dataset.info()
    nu, ni = info["n_users"], info["n_items"]
    assert info["user_mapping"] == dict(zip(range(nu), range(nu)))
    assert info["item_mapping"] == dict(zip(range(ni), range(ni)))
    observed = pd.concat([frames["train"], frames["validation"]]).drop_duplicates(
        ["uidx", "iidx"]
    )
    seen = sparse.csr_matrix(
        (np.ones(len(observed), dtype=np.float32), (observed.uidx, observed.iidx)),
        shape=(nu, ni),
    )
    state = torch.load(SOURCE / "checkpoint.pt", map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    params = dict(
        embedding_size=items.shape[1],
        reg_weight=0.001,
        batch_size=2048,
        epochs=100,
        learning_rate=0.001,
    )
    backbone = BPR(params, info)
    with torch.no_grad():
        backbone.user_embedding.weight.copy_(users)
        backbone.item_embedding.weight[:ni].copy_(items)
        backbone.item_embedding.weight[ni].zero_()
    backbone.eval()
    mask = SeenItems(seen, "cpu")
    checkpoint_ranks, seeded_ranks = [], []
    score_error = 0.0
    with torch.inference_mode():
        for start in range(0, nu, 256):
            ids = torch.arange(start, min(start + 256, nu))
            scores = backbone.predict(ids)
            score_error = max(
                score_error, float((scores - users[ids] @ items.T).abs().max())
            )
            mask.mask(scores, ids)
            checkpoint_ranks.append(rank_top_k(scores, 20)[1].numpy())
            seeded_ranks.append(
                rank_top_k(scores, 20, torch.Generator().manual_seed(42), ids)[
                    1
                ].numpy()
            )
    checkpoint_ranks = np.concatenate(checkpoint_ranks)
    expected_ranks = reference["ranks"](users, items, seen).numpy()
    np.testing.assert_array_equal(checkpoint_ranks, expected_ranks)
    results = []
    with (
        np.load(SOURCE / "test_recommendations.npz", allow_pickle=False) as saved,
        TemporaryDirectory() as temporary,
    ):
        for label in ("baseline", "profile_euclidean:0.2"):
            ranks = saved[label]
            assert ranks.shape == (nu, 20)
            assert not np.asarray(
                seen[np.repeat(np.arange(nu), 20), ranks.ravel()]
            ).any()
            file = Path(temporary) / "recommendations.tsv"
            # Unique ordinal scores exercise both listed zero and negative
            # scores, preserving the frozen list without reselecting anything.
            pd.DataFrame(
                dict(
                    user_id=np.repeat(np.arange(nu), 20),
                    item_id=ranks.ravel(),
                    rating=np.tile(-np.arange(20), nu),
                )
            ).to_csv(file, sep="\t", index=False)
            proxy = ProxyRecommender(
                dict(
                    recommendation_file=str(file),
                    separator="\t",
                    header=True,
                    missing_policy="unavailable",
                ),
                info,
            )
            for start in range(0, nu, 256):
                ids = torch.arange(start, min(start + 256, nu))
                got = rank_top_k(
                    proxy.predict(ids), 20, torch.Generator().manual_seed(42), ids
                )[1].numpy()
                np.testing.assert_array_equal(got, ranks[start : start + len(ids)])
            evaluator = Evaluator(
                [*NAMES.values(), "NumRetrieved", "UserCoverage"],
                [10, 20],
                train_set=dataset.train_set.get_sparse(),
            )
            partition_metric = next(
                metric for metric in evaluator.metrics[10] if metric.name == "PopREO"
            )
            head, tail = (
                partition_metric.short_head.clone().long(),
                partition_metric.long_tail.clone().long(),
            )
            counts = torch.from_numpy(
                dataset.train_set.get_sparse().getnnz(axis=0)
            ).float()
            # Float64 accumulation avoids an extra rounding at the user mean;
            # scores and relevance retain their framework implementation types.
            for metrics in evaluator.metrics.values():
                for metric in metrics:
                    metric.set_dtype(torch.float64)
            evaluator.evaluate(
                proxy, dataset.get_evaluation_dataloader(), "full", dataset
            )
            actual = evaluator.compute_results()
            for cutoff in (10, 20):
                context = reference["sparse_eval_context"](
                    frames["test"], nu, ni, top_k=cutoff
                )
                expected = reference["corrected_metrics_sparse"](
                    torch.from_numpy(ranks[context["valid"], :cutoff].astype(np.int64)),
                    context,
                    counts,
                    head,
                    tail,
                    nu,
                    ni,
                )
                measured = {}
                for thesis_name, library_name in NAMES.items():
                    value = actual[cutoff][library_name]
                    measured[thesis_name] = (
                        float(value[context["valid"]].double().mean())
                        if isinstance(value, torch.Tensor) and value.ndim
                        else float(value)
                    )
                    np.testing.assert_allclose(
                        measured[thesis_name],
                        expected[thesis_name],
                        rtol=1e-7,
                        atol=1e-10,
                        equal_nan=True,
                    )
                results.append(
                    dict(
                        list=label,
                        cutoff=cutoff,
                        ranking_exact=True,
                        thesis={key: expected[key] for key in NAMES},
                        warprec=measured,
                    )
                )
        archived_baseline_match = bool(
            np.array_equal(checkpoint_ranks, saved["baseline"])
        )
    assert {str(path.relative_to(ROOT)): digest(path) for path in protected} == before
    import warprec

    fork = Path(warprec.__file__).resolve().parents[1]
    output = dict(
        source=str(SOURCE.relative_to(ROOT)),
        checkpoint_rankings_match_current_reference=True,
        checkpoint_rankings_match_archived_baseline=archived_baseline_match,
        default_seeded_ranking_matches_legacy=bool(
            np.array_equal(np.concatenate(seeded_ranks), expected_ranks)
        ),
        checkpoint_score_max_abs_error=score_error,
        cases=results,
        tolerances=dict(rtol=1e-7, atol=1e-10),
        metric_accumulators="float64",
        partition="Same fork stable train-count partition supplied to both evaluators; no published partition changed.",
        fork_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=fork, text=True
        ).strip(),
        protected_inputs_sha256=before,
        protected_inputs_unchanged=True,
        new_training=False,
        parameter_search=False,
        inference_scope="One existing checkpoint; two already selected saved lists.",
    )
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                passed=True,
                cases=len(results),
                checkpoint_ranking_exact=True,
                archived_baseline_match=archived_baseline_match,
                seeded_ranking_match=output["default_seeded_ranking_matches_legacy"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
