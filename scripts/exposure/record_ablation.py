"""Record ablation steps and controls in results.tsv without the keep rule.

The exposure search records a method with ``keep_*`` or ``discard`` by
comparing it with the best values so far. The steps of the ablation of the
audience step and their controls are not candidates of the search: they are
evaluated with ``harness.py --no-record`` and recorded here from their saved
validation curves, with status ``ablation`` (a step of the ladder A0-A4 or a
variant of a step), ``control`` (one change to a step) or ``comparison`` (a
simpler method the step is compared with). These statuses do
not enter the comparison bar of the harness, which only reads ``reference``
and ``keep_*`` rows. The description is prefixed with the role of the method.
"""

import argparse

from scripts.exposure import harness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", choices=("ablation", "control", "comparison"))
    parser.add_argument("role", help="prefix of the description, e.g. 'A4 step'")
    parser.add_argument("method")
    args = parser.parse_args()
    if args.method in set(harness.results()["method"]):
        parser.error(f"{args.method} is already in results.tsv")
    module, _ = harness.load_method(args.method)
    table, summary = harness.summarize(args.method, "validation")
    harness.write_table(
        table, harness.OUT / "runs" / args.method / "validation_summary.tsv"
    )
    harness.append_result(
        {
            "timestamp": harness.now(),
            "commit": harness.git_commit(),
            "method": args.method,
            "family": module.FAMILY,
            "S0": round(summary["S0"], 4),
            "S5": round(summary["S5"], 4),
            "cases_reaching_5": summary["cases_reaching_5"],
            "status": args.status,
            "description": f"{args.role}: {module.DESCRIPTION}",
        }
    )
    print(
        f"{args.method}: S0 {summary['S0']:.4f} S5 {summary['S5']:.4f} "
        f"cases_reaching_5 {summary['cases_reaching_5']}/12 status {args.status}"
    )


if __name__ == "__main__":
    main()
