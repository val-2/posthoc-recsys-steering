#!/usr/bin/env python3
"""Plot only history/candidate direction ablations on the reported checkpoint.

Replace the selected-point table with a descriptive alpha sweep. Reuse the
residual runner, evaluator and plotting; never rewrite historical selections.
See posthoc_discovery/direction_ablation_tradeoffs/README.md for the protocol.
"""

from __future__ import annotations

import argparse

import torch

from scripts.plots import plot_posthoc_residual_variants as curves

OUT = curves.discovery.OUT / "direction_ablation_tradeoffs"
RUN = "movielens_100k_temporal_split20261006_seed42_paired_epochs300"
METHODS = (
    "profile_euclidean",
    "profile_centroid",
    "negative_only",
    "profile_catalog_residual",
    "profile_shuffled",
    "profile_global_history",
)
LABELS = {
    "profile_euclidean": "personal history - candidates",
    "profile_centroid": "personal history only",
    "negative_only": "away from candidates only",
    "profile_catalog_residual": "personal history - catalog mean",
    "profile_shuffled": "shuffled history - candidates",
    "profile_global_history": "mean user history - candidates",
}
COLORS = {
    "profile_euclidean": "#7c3aed",
    "profile_centroid": "#2563eb",
    "negative_only": "#d97706",
    "profile_catalog_residual": "#0f766e",
    "profile_shuffled": "#c23b62",
    "profile_global_history": "#64748b",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    directory = curves.discovery.OUT / RUN
    data = curves.run_curve(
        directory,
        args.skip_compute,
        methods=METHODS,
        output_dir=OUT,
        reference_dir=directory / "ablation",
        expected_case=("movielens_100k", "temporal", 300),
    )
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    curves.six.LABELS.update(LABELS)
    curves.six.COLORS.update(COLORS)
    figure = curves.six.plot_group(
        data,
        "movielens_100k",
        "temporal",
        300,
        methods=METHODS,
        output_dir=OUT,
        suffix="direction_ablation_seed42",
        show_notes=False,
        title="MovieLens 100K - history-candidate direction ablation",
    )
    print(figure, flush=True)


if __name__ == "__main__":
    main()
