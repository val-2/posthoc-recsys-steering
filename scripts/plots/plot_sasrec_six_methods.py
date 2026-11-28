#!/usr/bin/env python3
"""Render the saved SASRec six-method comparison as a separate static PNG."""

from scripts.common import softmax_gpu_common as common
from scripts.plots import plot_available_temperatures as plot

OUT = plot.ROOT / "experiments/steering/sasrec_gpu_pilot/six_method_sweep"


def main():
    audit = common.read(OUT / "complete.json")
    path = OUT / "results.tsv"
    assert audit["passed"] and audit["no_training"] and audit["no_selection"]
    assert common.sha(path) == audit["outputs"]["results.tsv"]
    frame = common.table(path)
    pair = [
        frame[frame.loss.eq(loss) & frame.top_k.eq(10)] for loss in ("bpr", "softmax")
    ]
    figure = plot.plot_pair(
        *pair, "ml100k_temporal", "SASRec", family="six", output_dir=OUT
    )
    common.save(
        OUT / "figure.json",
        dict(
            passed=True,
            figure=figure,
            source_sha256=common.sha(path),
            separate_output=True,
        ),
    )
    print(figure["path"])


if __name__ == "__main__":
    main()
