"""Compare the baseline of the exposure-search evaluator with the baseline stored by the thesis analysis.

For every validation curve of the audience step (x084), the point at strength 0 must match the
validation nDCG@10 and APLT@10 of the model without intervention in ``--selection``.

    PYTHONPATH=. python -m scripts.exposure.document_check_baseline
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scripts.exposure import harness

STUDY = harness.OUT
SELECTION = harness.ROOT / "results/thesis/selection_cohorts/selection_per_seed.tsv"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=STUDY, help="folder of the exposure search (runs/)")
    parser.add_argument("--selection", type=Path, default=SELECTION,
                        help="per-seed selection table of the thesis analysis")
    args = parser.parse_args(argv)
    thesis = {}
    with open(args.selection) as handle:
        for r in csv.DictReader(handle, delimiter="\t"):
            thesis[(r["group"], r["model"], r["seed"])] = (float(r["validation_nDCG_baseline"]),
                                                           float(r["validation_APLT_baseline"]))
    worst, n = 0.0, 0
    for f in sorted((args.study / "runs/x084_fair_audience_uniform_candidates/validation").glob("*.tsv")):
        with open(f) as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        r0 = [r for r in rows if float(r["alpha"]) == 0.0][0]
        k = (r0["group"], r0["model"], r0["seed"])
        if k not in thesis:
            print("missing", k)
            continue
        d = max(abs(float(r0["nDCG_binary"]) - thesis[k][0]), abs(float(r0["APLT"]) - thesis[k][1]))
        worst, n = max(worst, d), n + 1
    print("checkpoints compared", n, "of", len(thesis), "max abs difference", worst)


if __name__ == "__main__":
    main()
