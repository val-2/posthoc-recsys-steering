#!/usr/bin/env python3
"""Replay metrics, source hashes and historical residuals for the four PNGs."""

import json

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.plots import plot_posthoc_competitor_methods as comparison


def main():
    torch.set_num_threads(2)
    old = comparison.old
    records = []
    for directory in sorted((comparison.OUT / "runs").iterdir()):
        if not (directory / "complete.json").exists():
            continue
        saved = json.loads((directory / "complete.json").read_text())
        source = old.OUT / directory.name
        for name, expected in saved["sources"]["inputs"].items():
            assert old.digest(source / name) == expected, (source, name)
        manifest, _, seen = old.load_train(source)
        assert manifest["objective"] == "paired" and manifest["epochs"] == 100
        val = pd.read_csv(source / "validation.tsv", sep="\t")
        test = pd.read_csv(source / "test.tsv", sep="\t")
        counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel()).float()
        head, tail = old.original.compute_head_tail(counts, 0.8)
        seen = seen + sparse.csr_matrix(
            (np.ones(len(val)), (val.uidx, val.iidx)), shape=seen.shape
        )
        context = comparison.publication.sparse_eval_context(
            test, *seen.shape, top_k=10
        )
        rows = pd.read_csv(directory / "results.tsv", sep="\t")
        assert len(rows) == 44 and not rows.duplicated(["method", "alpha"]).any()
        assert set(rows.method) == set(comparison.METHODS)
        frozen = json.loads((directory / "frozen_parameters.json").read_text())
        assert frozen["test_used"] is False
        validation = pd.read_csv(directory / "validation_metrics.tsv", sep="\t")
        assert comparison.fixed_parameters(validation) == frozen["parameters"]
        assert (
            old.digest(directory / "validation_metrics.tsv")
            == frozen["validation_sha256"]
        )
        configs = json.loads((directory / "curve_configs.json").read_text())
        error, checked = 0.0, 0
        with np.load(directory / "test_recommendations.npz") as rankings:
            for key in rankings.files:
                recs = rankings[key]
                assert recs.shape == (seen.shape[0], 20)
                assert not (np.diff(np.sort(recs, axis=1), axis=1) == 0).any()
                assert not np.asarray(
                    seen[np.repeat(np.arange(len(recs)), 20), recs.ravel()]
                ).sum()
                metrics = comparison.publication.corrected_metrics_sparse(
                    torch.from_numpy(recs[context["valid"], :10].astype(np.int64)),
                    context,
                    counts,
                    head,
                    tail,
                    *seen.shape,
                )
                if key == "baseline":
                    target = rows[
                        (rows.method == "profile_euclidean") & (rows.alpha == 0)
                    ].iloc[0]
                else:
                    method = configs[key]["method"]
                    method = "profile_euclidean" if method == "residual" else method
                    target = rows[
                        (rows.method == method) & (rows.alpha == configs[key]["alpha"])
                    ].iloc[0]
                for metric in old.RELATIVE:
                    assert np.isclose(
                        metrics[metric], target[metric], rtol=1e-7, atol=1e-10
                    ), (key, metric)
                    error = max(error, abs(metrics[metric] - target[metric]))
                    checked += 1
        historical = comparison.six.OUT / "runs" / source.name / "results.tsv"
        if historical.exists():
            assert old.digest(historical) == saved["sources"]["historical_curve"]
            previous = pd.read_csv(historical, sep="\t")
            previous = previous[previous.method == "profile_euclidean"].sort_values(
                "alpha"
            )
            current = rows[rows.method == "profile_euclidean"].sort_values("alpha")
            columns = ["alpha", *old.RELATIVE, *old.RELATIVE.values()]
            np.testing.assert_array_equal(
                current[columns].to_numpy(), previous[columns].to_numpy()
            )
        records.append(
            {
                "run": source.name,
                "replayed_metric_values": checked,
                "max_absolute_error": error,
                "historical_curve_exact": historical.exists(),
                "source_hashes_unchanged": True,
                "rankings_valid": True,
                "validation_selection_replayed": True,
            }
        )
    assert len(records) == 7
    assert len(list((comparison.OUT / "figures").glob("*.png"))) == 4
    old.save_json(
        comparison.OUT / "audit.json", {"runs": records, "all_checks_passed": True}
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
