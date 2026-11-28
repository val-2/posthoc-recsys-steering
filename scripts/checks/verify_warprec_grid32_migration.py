#!/usr/bin/env python3
"""Verify frozen cohort runs through WarpRec, reusing valid migration audits.

One fresh process per run bounds memory and keeps the existing thread policy.
This launcher never calls ranking generation, validation search or training.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from scripts import script_path
from scripts.analysis import analyze_residual_cohort_objectives as analysis
from scripts.common.warprec_evaluation_adapter import pinned_runtime

ROOT = analysis.ROOT
OUT = ROOT / "experiments/framework/warprec_grid32_migration"


def reusable(directory, runtime):
    """A cache is usable only with unchanged code, inputs, outputs and fork."""
    path = directory / "verification.json"
    if not path.exists():
        return False
    audit = json.loads(path.read_text())
    if (
        not audit.get("passed")
        or audit.get("runtime") != runtime
        or audit.get("mode") != "historical_replay"
        or audit.get("historical_replay_passed") is not True
    ):
        return False
    for name, sha in audit["code_sha256"].items():
        if analysis.frozen.old.digest(script_path(name)) != sha:
            return False
    for name, sha in audit["source_sha256"].items():
        if analysis.frozen.old.digest(ROOT / name) != sha:
            return False
    return all(
        (directory / name).exists()
        and analysis.frozen.old.digest(directory / name) == sha
        for name, sha in audit["outputs"].items()
    )


def merge_lastfm_rankings(name):
    """Join native Mac item controls and native Linux residuals, preserving order."""
    import numpy as np

    a = OUT / "rankings_mac_final" / (name + ".npz")
    b = OUT / "rankings_linux" / (name + ".npz")
    target = OUT / "rankings_merged" / (name + ".npz")
    if target.exists():
        metadata = json.loads(target.with_suffix(".json").read_text())
        if analysis.frozen.old.digest(target) != metadata[
            "rankings_sha256"
        ] or metadata["component_sha256"] != {
            str(p.relative_to(ROOT)): analysis.frozen.old.digest(p) for p in (a, b)
        }:
            raise ValueError("Merged ranking archive changed")
        return target
    left, right = (json.loads(p.with_suffix(".json").read_text()) for p in (a, b))
    if (
        left["source_sha256"] != right["source_sha256"]
        or left["partition"] != right["partition"]
    ):
        raise ValueError(
            "Cannot merge rankings with different checkpoint/split/partition"
        )
    for p, metadata in ((a, left), (b, right)):
        if analysis.frozen.old.digest(p) != metadata["rankings_sha256"]:
            raise ValueError("Native ranking archive changed")
    with np.load(a, allow_pickle=False) as aa, np.load(b, allow_pickle=False) as bb:
        np.testing.assert_array_equal(aa["baseline"], bb["baseline"])
        if set(aa.files) & set(bb.files) != {"baseline"}:
            raise ValueError("Unexpected overlapping grid configurations")
        ranks = {**{k: aa[k] for k in aa.files}, **{k: bb[k] for k in bb.files}}
    target.parent.mkdir(exist_ok=True)
    np.savez_compressed(target, **ranks)
    analysis.save_json(
        target.with_suffix(".json"),
        dict(
            source_sha256=left["source_sha256"],
            partition=left["partition"],
            rankings_sha256=analysis.frozen.old.digest(target),
            component_runtimes=[left["runtime"], right["runtime"]],
            component_sha256={
                str(p.relative_to(ROOT)): analysis.frozen.old.digest(p) for p in (a, b)
            },
            exact_common_baseline=True,
        ),
    )
    return target


def verify_six_cases(args, runtime):
    jobs = [
        (g, m, args.seed or 42)
        for g, m in analysis.frozen.GROUPS
        if g != "ml100k_global"
        and (not args.group or args.group == g)
        and (not args.model or args.model == m)
    ]

    def run(job):
        group, model, seed = job
        name = f"{group}_{model}_s{seed}"
        output = OUT / "six_methods" / name
        if reusable(output, runtime):
            return dict(
                run=name, passed=True, reused=True, output=str(output.relative_to(ROOT))
            )
        ranking = (
            merge_lastfm_rankings(name)
            if group == "lastfm_provided"
            else OUT / "rankings_linux" / (name + ".npz")
        )
        log_path = OUT / "logs" / (name + "_six_methods.log")
        with log_path.open("w") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.steering.evaluate_six_methods_warprec",
                    "--replay-historical",
                    "--grid32",
                    group,
                    model,
                    str(seed),
                    "--rankings",
                    str(ranking),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        row = dict(
            run=name,
            passed=result.returncode == 0,
            reused=False,
            output=str(output.relative_to(ROOT)),
            log=str(log_path.relative_to(ROOT)),
        )
        if not row["passed"]:
            row["error"] = "\n".join(log_path.read_text().splitlines()[-16:])
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(pending):
            row = future.result()
            rows.append(row)
            analysis.save_json(
                OUT / "six_method_verification.json",
                dict(
                    runtime=runtime,
                    rows=rows,
                    passed=all(r["passed"] for r in rows),
                    checked=len(rows),
                    new_training=False,
                    new_selection=False,
                    new_scoring=False,
                ),
            )
            print(
                "SIX METHODS",
                len(rows),
                row["run"],
                "PASS" if row["passed"] else "FAIL",
                flush=True,
            )
    if not rows or not all(r["passed"] for r in rows):
        raise SystemExit(
            "Some full-grid replays failed; see six_method_verification.json"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group")
    parser.add_argument("--model", choices=("bpr", "lightgcn"))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--six-methods",
        action="store_true",
        help="Verify one saved full grid per dataset/model, default seed42",
    )
    args = parser.parse_args()
    runtime = pinned_runtime()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    if args.six_methods:
        verify_six_cases(args, runtime)
        return
    rows = []
    for source in sorted((analysis.OUT / "runs").glob("*/complete.json")):
        run = source.parent
        meta = json.loads(source.read_text())["identity"]["meta"]
        if any(
            value is not None and meta[key] != value
            for key, value in (
                (k, getattr(args, k)) for k in ("group", "model", "seed")
            )
        ):
            continue
        destination = OUT / "cohorts" / run.name
        candidates = (destination, analysis.MIGRATION_OUT / "cohorts" / run.name)
        cached = next((p for p in candidates if reusable(p, runtime)), None)
        if cached:
            row = dict(
                run=run.name,
                passed=True,
                reused=True,
                output=str(cached.relative_to(ROOT)),
            )
        else:
            log_path = OUT / "logs" / (run.name + ".log")
            with log_path.open("w") as log:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        analysis.__name__,
                        "--replay-historical",
                        "--evaluate-saved",
                        str(run),
                        "--output",
                        str(destination),
                    ],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            row = dict(
                run=run.name,
                passed=result.returncode == 0,
                reused=False,
                output=str(destination.relative_to(ROOT)),
                log=str(log_path.relative_to(ROOT)),
            )
            if not row["passed"]:
                row["error"] = "\n".join(log_path.read_text().splitlines()[-12:])
        rows.append(row)
        analysis.save_json(
            OUT / "cohort_verification.json",
            dict(
                runtime=runtime,
                rows=rows,
                passed=all(r["passed"] for r in rows),
                checked=len(rows),
                new_training=False,
                new_sweep=False,
                new_scoring=False,
                new_selection=False,
            ),
        )
        print(
            "COHORT",
            len(rows),
            run.name,
            "PASS" if row["passed"] else "FAIL",
            flush=True,
        )
    if not rows:
        raise ValueError("No frozen cohort runs match the requested filters")
    if not all(row["passed"] for row in rows):
        raise SystemExit("Some cohort replays failed; see cohort_verification.json")


if __name__ == "__main__":
    main()
