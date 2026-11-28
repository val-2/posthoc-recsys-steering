"""Replace corrected PopDCL cases and recorrect globally.

Unchanged current BPR/SASRec/retuned-softmax raw tests are reused by hash. No recommendations,
test-selected parameters, or training are introduced by this CPU-only stage.
"""

import os
import argparse

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.common import statistics as native

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/steering/popdcl_corrected_20261109"
PREVIOUS = ROOT / "experiments/steering/softmax_retuned_report_20261109"
LEGACY = ROOT / "experiments/steering/paired_statistics_20261101"
SEEDS = native.SEEDS


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=OUT)
    OUT = parser.parse_args().study.resolve()
    torch.set_num_threads(2)
    for name, digest in native.read(OUT / "publication_sources.json").items():
        assert native.sha(ROOT / name) == digest, name
    destination = OUT / "statistics"
    destination.mkdir(exist_ok=True)
    plan = native.read(OUT / "plan.json")
    old = native.read(LEGACY / "plan.json")
    scope = (
        native.read(OUT / "scope_reduction.json")
        if (OUT / "scope_reduction.json").exists()
        else None
    )
    included = scope["retained_groups"] if scope else plan["groups"]
    assert native.read(OUT / "collection_verified.json")["passed"]
    rows = []
    main_rows = []
    sources = {}
    changed = 0
    groups = {}
    for job in old["jobs"]:
        groups.setdefault(tuple(job[k] for k in ("group", "model", "loss")), []).append(
            job
        )
    assert len(groups) == 24
    skipped = []
    for (group, model, loss), jobs in sorted(groups.items()):
        if loss == "popdcl" and group not in included:
            skipped.append((group, model, loss))
            continue
        if loss != "popdcl":
            folder = (
                PREVIOUS / "statistics"
                if loss == "softmax" and model != "sasrec"
                else LEGACY / "raw_cases"
            )
            cache = folder / f"{group}_{model}_{loss}"
            audit = native.read(cache.with_suffix(".json"))
            for suffix, digest in audit["outputs"].items():
                assert native.sha(cache.with_suffix(suffix)) == digest
                sources[str(cache.with_suffix(suffix).relative_to(ROOT))] = digest
            rows.extend(
                native.table(cache.with_suffix(".checkpoint.tsv")).to_dict("records")
            )
            main_rows.extend(
                native.table(cache.with_suffix(".mean.tsv")).to_dict("records")
            )
            continue
        changed += 1
        cache = destination / f"{group}_{model}_{loss}"
        directories = [OUT / "analysis" / group / f"s{s}" for s in SEEDS]
        inputs = {
            str(d.relative_to(OUT)): native.read(d / "complete.json")["files"][
                "users.npz"
            ]
            for d in directories
        }
        if cache.with_suffix(".json").exists():
            done = native.read(cache.with_suffix(".json"))
            assert done["inputs"] == inputs
            for suffix, digest in done["outputs"].items():
                assert native.sha(cache.with_suffix(suffix)) == digest
            rows.extend(
                native.table(cache.with_suffix(".checkpoint.tsv")).to_dict("records")
            )
            main_rows.extend(
                native.table(cache.with_suffix(".mean.tsv")).to_dict("records")
            )
            continue
        start_rows, start_main = len(rows), len(main_rows)
        sums = {}
        effects = {}
        for seed, directory in zip(SEEDS, directories):
            receipt = native.read(directory / "complete.json")
            assert receipt["passed"] and receipt["no_test_selection"]
            assert native.sha(directory / "users.npz") == receipt["files"]["users.npz"]
            reference = native.table(directory / "results.tsv")
            reference["config"] = [
                native.canonical(m, a)
                for m, a in zip(reference.method, reference.alpha)
            ]
            reference = reference.drop_duplicates(["config", "top_k"]).set_index(
                ["config", "top_k"]
            )
            with np.load(directory / "users.npz", allow_pickle=False) as arrays:
                configs = sorted(set(arrays.files) - {"baseline"})
                assert configs == jobs[0]["configs"]
                for config in ["baseline", *configs]:
                    for i, k in enumerate(native.K):
                        np.testing.assert_allclose(
                            np.nanmean(arrays[config][i], axis=1),
                            reference.loc[(config, k), native.METRICS].to_numpy(float),
                            rtol=1e-12,
                            atol=1e-12,
                        )
                    sums[config] = sums.get(config, 0) + arrays[config]
                    if config == "baseline":
                        continue
                    method, alpha = config.split(":")
                    current = native.paired_rows(
                        arrays["baseline"],
                        arrays[config],
                        dict(
                            group=group,
                            model=model,
                            loss=loss,
                            seed=seed,
                            config=config,
                            method=method,
                            alpha=float(alpha),
                        ),
                    )
                    rows.extend(current)
                    effects.setdefault(config, []).append(
                        [r["benefit"] for r in current]
                    )
        for config in configs:
            method, alpha = config.split(":")
            current = native.paired_rows(
                sums["baseline"] / 5,
                sums[config] / 5,
                dict(
                    group=group,
                    model=model,
                    loss=loss,
                    seeds=5,
                    config=config,
                    method=method,
                    alpha=float(alpha),
                ),
            )
            effect = np.array(effects[config])
            for i, row in enumerate(current):
                row.update(
                    seeds_positive=int((effect[:, i] > 0).sum()),
                    seed_delta_min=float(effect[:, i].min()),
                    seed_delta_max=float(effect[:, i].max()),
                )
                main_rows.append(row)
        outputs = {
            ".checkpoint.tsv": pd.DataFrame(rows[start_rows:]),
            ".mean.tsv": pd.DataFrame(main_rows[start_main:]),
        }
        for suffix, frame in outputs.items():
            frame.to_csv(cache.with_suffix(suffix), sep="\t", index=False)
        native.save(
            cache.with_suffix(".json"),
            dict(
                inputs=inputs,
                code_sha256=native.sha(__file__),
                outputs={s: native.sha(cache.with_suffix(s)) for s in outputs},
            ),
        )
        print("TESTED", group, model, flush=True)
    assert changed == len(included)
    checkpoint = native.correct(pd.DataFrame(rows))
    primary = native.correct(pd.DataFrame(main_rows))
    old_done = native.read(LEGACY / "complete.json")
    removed_primary = sum(
        len(native.table((LEGACY / "raw_cases" / ("_".join(key) + ".mean.tsv"))))
        for key in skipped
    )
    removed_checkpoint = sum(
        len(native.table((LEGACY / "raw_cases" / ("_".join(key) + ".checkpoint.tsv"))))
        for key in skipped
    )
    assert len(primary) == old_done["primary_tests"] - removed_primary
    assert len(checkpoint) == old_done["checkpoint_tests"] - removed_checkpoint
    for group, model, loss in skipped:
        assert not (
            primary.group.eq(group) & primary.loss.eq(loss) & primary.model.eq(model)
        ).any()
    primary.to_csv(destination / "seed_mean_tests.tsv", sep="\t", index=False)
    checkpoint.to_csv(destination / "per_checkpoint_tests.tsv", sep="\t", index=False)
    native.save(
        destination / "complete.json",
        dict(
            passed=True,
            cases=24 - len(skipped),
            checkpoints=112 - 5 * len(skipped),
            changed_cases=changed,
            excluded_cases=skipped,
            scope_sha256=native.sha(OUT / "scope_reduction.json") if scope else None,
            primary_tests=len(primary),
            checkpoint_tests=len(checkpoint),
            no_training=True,
            no_test_selection=True,
            statistics_code_sha256=native.sha(__file__),
            native_statistics_code_sha256=native.sha(native.__file__),
            sources=sources,
            outputs={
                n: native.sha(destination / n)
                for n in ["seed_mean_tests.tsv", "per_checkpoint_tests.tsv"]
            },
        ),
    )
    print("GLOBAL CORRECTION COMPLETE", len(primary), len(checkpoint), flush=True)


if __name__ == "__main__":
    main()
