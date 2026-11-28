"""The list measures of coverage_curves.py against WarpRec.

ARP@10, PopREO@10 and, where the WarpRec values are saved, the Gini index and
the Item Coverage of the whole catalog. Three comparisons, written to ``coverage_curves/warprec_check.tsv``:

- the strength-zero points of the 60 checkpoints, validation and test, against
  the values the WarpRec evaluator gave for the same models without
  intervention (``results/thesis/exposure/thesis_baselines.tsv``);
- the raw additive and the residual R3 at the strengths of these points against
  the WarpRec values of the test curves of the thesis, where the strength is
  shared (``results/thesis/curves/curves_per_seed.tsv``);
- on one checkpoint per group, random split included, and phase, the WarpRec
  metric classes run on the full masked scores of the model without
  intervention, with the frozen short-head and long-tail.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from warprec.evaluation.metrics.bias.arp import ARP
from warprec.evaluation.metrics.bias.pop_reo import PopREO

from scripts.exposure import coverage_curves, harness
from scripts.steering import residual_stationarity as geometry

RESULTS = harness.ROOT / "results/thesis"
BASELINES = RESULTS / "exposure/thesis_baselines.tsv"
CURVES = RESULTS / "curves/curves_per_seed.tsv"
KEY = ["group", "model", "seed"]
MEASURES = (("arp", "ARP"), ("popreo", "PopREO"), ("gini", "Gini"), ("distinct", "ItemCoverage"))
VALUES = [theirs for _, theirs in MEASURES]
THESIS_LABELS = {"additive_raw": "A1", "residual": "R3"}


def record(kind: str, phase: str, frame: pd.DataFrame) -> list[dict]:
    rows = []
    for ours, theirs in MEASURES:
        if theirs not in frame:
            continue
        difference = (frame[ours] - frame[theirs]).abs()
        rows.append(
            {
                "check": kind,
                "phase": phase,
                "metric": theirs,
                "points": len(frame),
                "max_abs_difference": difference.max(),
                "max_relative_difference": (difference / frame[theirs].abs()).max(),
            }
        )
    return rows


@torch.no_grad()
def direct(group: str, phase: str) -> dict:
    source = coverage_curves.source_for(group, phase)
    job = source.jobs()[0]
    context, observed, target, _ = source.context(job)
    users = len(context.users)
    arp = ARP(k=10, num_users=users, item_interactions=context.counts).set_dtype(torch.float64)
    reo = PopREO(k=10, item_interactions=context.counts).set_dtype(torch.float64)
    reo.short_head, reo.long_tail = context.head, context.tail
    for start in range(0, users, harness.BATCH_SIZE):
        block = context.users[start : start + harness.BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        relevance = torch.from_numpy(target[ids].toarray()).double()
        relevance = (relevance > 0).double()
        values, indices = scores.topk(10)
        blocks = {
            "binary_relevance": relevance,
            "valid_users": relevance.any(1).double(),
            "top_10_indices": indices,
            "top_10_values": values,
            "top_10_binary_relevance": relevance.gather(1, indices),
            "user_indices": torch.from_numpy(ids),
            "ground": relevance,
        }
        arp.update(scores, **blocks)
        reo.update(scores, **blocks)
    value = arp.compute()["ARP"]
    value = float(value.double().nanmean()) if isinstance(value, torch.Tensor) else float(value)
    return {**{k: job[k] for k in KEY}, "ARP": value, "PopREO": reo.compute()["PopREO"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    points = coverage_curves.load()
    # WarpRec reports the number of distinct items, the points their share.
    catalog = {}
    for group in coverage_curves.GROUPS:
        source = coverage_curves.source_for(group, "validation")
        catalog[group] = len(source.context(source.jobs()[0])[0].items)
    points["distinct"] = points.coverage * points.group.map(catalog)
    zero = points[points.grid_index == 0].drop_duplicates(["phase", *KEY])
    baseline = pd.read_csv(BASELINES, sep="\t", float_precision="round_trip")
    baseline = baseline[baseline.top_k == 10]
    rows = []
    for phase in coverage_curves.PHASES:
        merged = zero[zero.phase == phase].merge(
            baseline[baseline.phase == phase][[*KEY, *VALUES]], on=KEY, validate="one_to_one"
        )
        rows += record("baseline, thesis values", phase, merged)
    curves = pd.read_csv(CURVES, sep="\t", float_precision="round_trip")
    curves["method"] = curves["method"].map(THESIS_LABELS)
    curves = curves.dropna(subset=["method"]).rename(columns={"param": "alpha"})
    for label, part in points[(points.phase == "test") & (points.alpha > 0)].groupby("method"):
        if label not in THESIS_LABELS.values():
            continue
        merged = part.merge(
            curves[curves.method == label][[*KEY, "alpha", *VALUES]], on=[*KEY, "alpha"]
        )
        if len(merged):
            rows += record(f"{label}, thesis test curve", "test", merged)
    for phase in coverage_curves.PHASES:
        theirs = pd.DataFrame([direct(group, phase) for group in coverage_curves.GROUPS])
        merged = zero[zero.phase == phase].merge(theirs, on=KEY, validate="one_to_one")
        rows += record("baseline, WarpRec classes on the full scores", phase, merged)
    table = pd.DataFrame(rows)
    harness.write_table(table, coverage_curves.OUT / "warprec_check.tsv")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
