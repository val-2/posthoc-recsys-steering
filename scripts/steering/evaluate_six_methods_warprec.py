#!/usr/bin/env python3
"""Curves of the six main methods over their strength grids, evaluated by WarpRec.

The lists come from ``thesis_six_method_rankings.generate_rankings`` and are
saved, so later runs can evaluate them again without scoring.
``--replay-historical`` also checks that the metrics match the earlier runs.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts import script_path
from scripts.plots import plot_posthoc_six_methods as six
from scripts.common.warprec_evaluation_adapter import (
    METRICS,
    ROOT,
    WarpRecRankingEvaluator,
)
from scripts.steering.thesis_six_method_rankings import generate_rankings

discovery, covariance = six.discovery, six.covariance
popularity_axis, attenuate_axis = six.popularity_axis, six.attenuate_axis
LAMBDAS, ADDITIVE, GRIDS, METHODS = six.LAMBDAS, six.ADDITIVE, six.GRIDS, six.METHODS
OUT = ROOT / "experiments/framework/warprec_analysis_migration/six_methods"
EVALUATION_OUT = ROOT / "experiments/framework/warprec_evaluation/six_methods"


def evaluate_curve(
    directory,
    output,
    *,
    selection_dir=None,
    reference=None,
    saved_rankings=None,
    replay_historical=False,
):
    """Evaluate every original grid point; write only a separate new result set."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    selection_dir = (
        directory if selection_dir is None else Path(selection_dir).resolve()
    )
    saved_rankings = None if saved_rankings is None else Path(saved_rankings).resolve()
    reference = (
        six.OUT / "runs" / directory.name / "results.tsv"
        if reference is None
        else Path(reference).resolve()
    )
    protected_roots = (
        directory,
        selection_dir,
        six.OUT,
        ROOT / "experiments/steering",
    )
    if any(output.is_relative_to(root.resolve()) for root in protected_roots):
        raise ValueError("Use a separate framework output directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    protected = [
        directory / name
        for name in (
            "checkpoint.pt",
            "manifest.json",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
        )
    ]
    protected.extend(
        selection_dir / name
        for name in ("selected.json", "test_metrics.tsv", "test_recommendations.npz")
    )
    protected.extend((reference, Path(six.__file__)))
    if saved_rankings is not None:
        protected.extend(
            (Path(saved_rankings), Path(saved_rankings).with_suffix(".json"))
        )
    hashes = {p: discovery.digest(p) for p in protected}
    selection = json.loads((selection_dir / "selected.json").read_text())
    if selection["checkpoint_sha256"] != hashes[directory / "checkpoint.pt"]:
        raise ValueError("Checkpoint differs from frozen selection")
    original = pd.read_csv(reference, sep="\t")
    if (
        original.run_id.nunique() != 1
        or original.run_id.iloc[0] != directory.name
        or not original.top_k.eq(10).all()
    ):
        raise ValueError("Expected one complete top10 six-method reference curve")
    expected = {(method, float(alpha)) for method in METHODS for alpha in GRIDS[method]}
    if set(zip(original.method, original.alpha)) != expected or len(original) != len(
        expected
    ):
        raise ValueError("Reference must cover the full original six-method grids")
    # The historical producer records its ranking batch size. Changing it can
    # change FP32 rankings, so replay uses the recorded value rather than a guess.
    checks_path = reference.with_name("checks.json")
    checks = json.loads(checks_path.read_text())
    hashes[checks_path] = discovery.digest(checks_path)
    if checks["source_sha256"]["checkpoint.pt"] != hashes[directory / "checkpoint.pt"]:
        raise ValueError("Reference uses another checkpoint")
    for name in ("train.tsv", "validation.tsv", "test.tsv"):
        if checks["source_sha256"][name] != hashes[directory / name]:
            raise ValueError(f"Reference split differs: {name}")
    batch_size = checks["ranking_batch_size"]
    if saved_rankings is None:
        ranks, partition = generate_rankings(directory, selection_dir, batch_size)
    else:
        with np.load(saved_rankings, allow_pickle=False) as archive:
            ranks = {key: archive[key] for key in archive.files}
        metadata = json.loads(Path(saved_rankings).with_suffix(".json").read_text())
        if metadata["source_sha256"] != {
            name: hashes[directory / name]
            for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        }:
            raise ValueError("Saved rankings use another model or split")
        if metadata["rankings_sha256"] != hashes[Path(saved_rankings)]:
            raise ValueError("Saved ranking archive changed")
        partition = metadata["partition"]
    expected_keys = {
        "baseline",
        *(f"{method}:{alpha:g}" for method, alpha in expected if alpha != 0),
    }
    if set(ranks) != expected_keys:
        raise ValueError("Saved rankings do not cover the entire original grid")
    replayed = []
    with np.load(
        selection_dir / "test_recommendations.npz", allow_pickle=False
    ) as frozen:
        for key in set(frozen.files) & set(ranks):
            np.testing.assert_array_equal(ranks[key], frozen[key][:, :10])
            replayed.append(key)
    if "baseline" not in replayed:
        raise ValueError("Baseline exact replay is mandatory")
    frames = {
        name: pd.read_csv(directory / f"{name}.tsv", sep="\t")
        for name in ("train", "validation", "test")
    }
    adapter = WarpRecRankingEvaluator(
        frames["train"],
        frames["test"],
        validation=frames["validation"],
        partition=partition,
        cutoffs=(10,),
    )
    base = adapter.evaluate(ranks["baseline"]).iloc[0]
    manifest = json.loads((directory / "manifest.json").read_text())
    rows, comparisons = [], []
    for method in METHODS:
        for alpha in GRIDS[method]:
            key = "baseline" if alpha == 0 else f"{method}:{alpha:g}"
            metrics = base if alpha == 0 else adapter.evaluate(ranks[key]).iloc[0]
            if replay_historical:
                old = original[
                    (original.method == method) & (original.alpha == alpha)
                ].iloc[0]
                for metric in METRICS:
                    comparisons.append(
                        dict(
                            method=method,
                            alpha=alpha,
                            metric=metric,
                            reference=float(old[metric]),
                            warprec=float(metrics[metric]),
                            passed=bool(
                                np.isclose(
                                    metrics[metric],
                                    old[metric],
                                    rtol=1e-7,
                                    atol=1e-10,
                                    equal_nan=True,
                                )
                            ),
                        )
                    )
            row = dict(
                run_id=directory.name,
                dataset=manifest["dataset"],
                split=manifest["split"],
                seed=manifest["seed"],
                model=manifest.get("model", "bpr"),
                epochs=manifest["epochs"],
                method=method,
                alpha=alpha,
                top_k=10,
                n_users=int(metrics.n_users),
                **{m: float(metrics[m]) for m in METRICS},
            )
            for metric, label in discovery.RELATIVE.items():
                sign = -1 if label.endswith("reduction_pct") else 1
                row[label] = (
                    sign * 100 * (metrics[metric] / base[metric] - 1)
                    if base[metric]
                    else np.nan
                )
            row["ndcg_binary_loss_pct"] = -row["ndcg_gain_pct"]
            rows.append(row)
    comparison = pd.DataFrame(comparisons)
    if replay_historical:
        check_historical_metrics(comparison, output)
    for p, sha in hashes.items():
        if discovery.digest(p) != sha:
            raise ValueError(f"Input changed during evaluation: {p}")
    output.mkdir(parents=True, exist_ok=False)
    data = pd.DataFrame(rows)
    data.to_csv(output / "results.tsv", sep="\t", index=False)
    if replay_historical:
        comparison.to_csv(output / "comparison.tsv", sep="\t", index=False)
    np.savez_compressed(output / "rankings.npz", **ranks)
    discovery.save_json(
        output / "rankings.json",
        dict(
            partition=partition,
            source_sha256={
                name: hashes[directory / name]
                for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
            },
            rankings_sha256=discovery.digest(output / "rankings.npz"),
            grids=GRIDS,
            ranking_batch_size=batch_size,
        ),
    )
    discovery.save_json(
        output / "verification.json",
        dict(
            passed=True,
            mode="historical_replay" if replay_historical else "evaluation",
            historical_replay_passed=True if replay_historical else None,
            runtime=adapter.runtime,
            source=str(directory.relative_to(ROOT)),
            reference=str(reference.relative_to(ROOT)),
            methods=list(METHODS),
            grid_points=len(data),
            metric_comparisons=len(comparison),
            **(dict(rtol=1e-7, atol=1e-10) if replay_historical else {}),
            ranking_batch_size=batch_size,
            exact_imported_rankings=True,
            archived_exact_replays=sorted(replayed),
            ranking_generation=saved_rankings is None,
            new_training=False,
            new_selection=False,
            new_parameter_grid=False,
            sources_unchanged=True,
            source_sha256={str(p.relative_to(ROOT)): sha for p, sha in hashes.items()},
            code_sha256={
                p.name: discovery.digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).resolve().parents[1]
                    / "common"
                    / "warprec_evaluation_adapter.py",
                    Path(__file__).with_name("thesis_six_method_rankings.py"),
                )
            },
            outputs={p.name: discovery.digest(p) for p in output.iterdir()},
        ),
    )
    print(
        "WarpRec SIX METHODS",
        "REPLAY PASSED" if replay_historical else "EVALUATED",
        directory.name,
        len(data),
        "points",
        flush=True,
    )
    return data


def check_historical_metrics(comparison, output):
    """Keep replay failures and tolerances separate from new evaluations."""
    if not comparison.passed.all():
        discovery.save_json(
            output.with_suffix(".failure.json"),
            dict(
                status="failed",
                mode="historical_replay",
                stage="metric_replay",
                failed_comparisons=comparison[~comparison.passed].to_dict("records"),
                tolerance=dict(rtol=1e-7, atol=1e-10),
                original_results_unchanged=True,
            ),
        )
        raise AssertionError(comparison[~comparison.passed].to_string(index=False))


def evaluate_grid32_curve(
    group, model, seed, output, *, saved_rankings=None, replay_historical=False
):
    """Read current grid32/LastFM tables without changing their producers.

    LastFM's residual is Linux and its added item controls are native Mac.
    Keep that provenance explicit. Only historical replay compares metric values.
    """
    from scripts.steering import refresh_grid32_report_curves as grid32

    root = ROOT / "experiments/steering/grid32_report_curves_linux"
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    if output.is_relative_to((ROOT / "experiments/steering").resolve()):
        raise ValueError("Use a separate framework output directory")
    source, meta = grid32.source_for(group, model, seed)
    name = f"{group}_{model}_s{seed}"
    reference_dir = (
        root / "lastfm_six_methods_extension/new_mac" / name
        if group == "lastfm_provided"
        else root / "runs" / name
    )
    reference_path = reference_dir / "results.tsv"
    audit = json.loads((reference_dir / "complete.json").read_text())
    table = pd.read_csv(reference_path, sep="\t")
    table = table[table.family.eq("six_methods") & table.top_k.eq(10)].copy()
    expected = {
        ("baseline", 0.0),
        *(
            (("residual" if method == "profile_euclidean" else method), float(alpha))
            for method in METHODS
            for alpha in GRIDS[method]
        ),
    }
    if len(table) != len(expected) or set(zip(table.method, table.alpha)) != expected:
        raise ValueError("No complete original six-method grid for this protocol")
    files = [
        source / n
        for n in (
            "checkpoint.pt",
            "manifest.json",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
        )
    ]
    files += [
        reference_path,
        reference_dir / "complete.json",
        root / "train_partitions.json",
        root / "runs" / name / "baseline_recommendations.npz",
        root / "cohorts/runs" / name / "rankings.npz",
        root / "cohorts/runs" / name / "selection.json",
    ]
    hashes = {p: discovery.digest(p) for p in files}
    inputs = audit["identity"].get("source", audit["identity"].get("inputs"))
    for filename in (
        "checkpoint.pt",
        "manifest.json",
        "train.tsv",
        "validation.tsv",
        "test.tsv",
    ):
        if inputs[filename] != hashes[source / filename]:
            raise ValueError(f"Frozen curve input changed: {filename}")
    if audit["outputs"]["results.tsv"] != hashes[reference_path]:
        raise ValueError("Frozen curve table changed")
    for filename, sha in audit["identity"]["code"].items():
        if discovery.digest(script_path(filename)) != sha:
            raise ValueError(f"Frozen curve kernel changed: {filename}")
    partition = json.loads((root / "train_partitions.json").read_text())["partitions"][
        group
    ]
    if partition["train_sha256"] != hashes[source / "train.tsv"]:
        raise ValueError("Frozen partition uses another train")
    frames = {
        n: pd.read_csv(source / f"{n}.tsv", sep="\t")
        for n in ("train", "validation", "test")
    }
    adapter = WarpRecRankingEvaluator(
        frames["train"],
        frames["test"],
        validation=frames["validation"],
        partition=partition,
        cutoffs=(10,),
    )
    if saved_rankings is None:
        # First gate scoring on the exact saved top10. Do not generate a full
        # grid on a runtime that already fails the baseline replay.
        _, _, seen = discovery.load_train(source)
        seen += sparse.csr_matrix(
            (
                np.ones(len(frames["validation"]), dtype=np.float32),
                (frames["validation"].uidx, frames["validation"].iidx),
            ),
            shape=seen.shape,
        )
        state = torch.load(
            source / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        with torch.no_grad():
            baseline = discovery.ranks(
                state["users"].float(), state["items"].float(), seen
            ).numpy()
        with np.load(
            root / "runs" / name / "baseline_recommendations.npz", allow_pickle=False
        ) as saved:
            np.testing.assert_array_equal(baseline[:, :10], saved["baseline"][:, :10])
        if replay_historical:
            base_metrics = adapter.evaluate(baseline).iloc[0]
            old_base = table[table.method.eq("baseline")].iloc[0]
            np.testing.assert_allclose(
                base_metrics[list(METRICS)].astype(float),
                old_base[list(METRICS)].astype(float),
                rtol=1e-7,
                atol=1e-10,
                equal_nan=True,
            )
        # This selection directory identifies the publication arithmetic path:
        # train-count profile, top500 call sliced to 200, alpha before matmul.
        ranks, _ = generate_rankings(
            source, root / "cohorts/runs" / name, 256, partition
        )
    else:
        saved_rankings = Path(saved_rankings).resolve()
        metadata = json.loads(saved_rankings.with_suffix(".json").read_text())
        if metadata["source_sha256"] != {
            n: hashes[source / n]
            for n in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        }:
            raise ValueError("Saved grid rankings use another checkpoint or split")
        if (
            metadata["rankings_sha256"] != discovery.digest(saved_rankings)
            or metadata["partition"] != partition
        ):
            raise ValueError("Saved ranking archive or partition changed")
        with np.load(saved_rankings, allow_pickle=False) as saved:
            ranks = {key: saved[key] for key in saved.files}
        hashes[saved_rankings] = discovery.digest(saved_rankings)
        hashes[saved_rankings.with_suffix(".json")] = discovery.digest(
            saved_rankings.with_suffix(".json")
        )
    expected_keys = {
        "baseline",
        *(
            f"{method}:{alpha:g}"
            for method in METHODS
            for alpha in GRIDS[method]
            if alpha
        ),
    }
    if set(ranks) != expected_keys:
        raise ValueError("Incomplete saved ranking grid")
    with np.load(
        root / "runs" / name / "baseline_recommendations.npz", allow_pickle=False
    ) as saved:
        np.testing.assert_array_equal(ranks["baseline"], saved["baseline"][:, :10])
    choice = json.loads((root / "cohorts/runs" / name / "selection.json").read_text())
    spec = next(v for key, v in choice["configs"].items() if key != "baseline")
    selected_key = (
        "baseline" if spec["alpha"] == 0 else f"profile_euclidean:{spec['alpha']:g}"
    )
    with np.load(
        root / "cohorts/runs" / name / "rankings.npz", allow_pickle=False
    ) as saved:
        np.testing.assert_array_equal(ranks[selected_key], saved["steered"][:, :10])
    evaluated = {key: adapter.evaluate(rec).iloc[0] for key, rec in ranks.items()}
    rows, comparisons = [], []
    base = evaluated["baseline"]
    for old in table.to_dict("records"):
        method = "profile_euclidean" if old["method"] == "residual" else old["method"]
        key = "baseline" if old["alpha"] == 0 else f"{method}:{old['alpha']:g}"
        current = evaluated[key]
        assert current.n_users == old["n_users"]
        if replay_historical:
            for metric in METRICS:
                comparisons.append(
                    dict(
                        method=old["method"],
                        alpha=old["alpha"],
                        metric=metric,
                        reference=old[metric],
                        warprec=float(current[metric]),
                        passed=bool(
                            np.isclose(
                                current[metric],
                                old[metric],
                                rtol=1e-7,
                                atol=1e-10,
                                equal_nan=True,
                            )
                        ),
                    )
                )
        row = {
            k: old[k]
            for k in (
                "config",
                "method",
                "alpha",
                "top_k",
                "n_users",
                "family",
                "group",
                "model",
                "seed",
                "dataset",
                "split",
                "epoch_budget",
                "epochs",
                "checkpoint_epoch",
            )
            if k in old
        }
        row.update({m: float(current[m]) for m in METRICS})
        for metric, label in discovery.RELATIVE.items():
            sign = -1 if label.endswith("reduction_pct") else 1
            row[label] = (
                sign * 100 * (current[metric] / base[metric] - 1)
                if base[metric]
                else np.nan
            )
        row["ndcg_binary_loss_pct"] = -row["ndcg_gain_pct"]
        rows.append(row)
    comparison = pd.DataFrame(comparisons)
    if replay_historical:
        check_historical_metrics(comparison, output)
    for p, sha in hashes.items():
        if discovery.digest(p) != sha:
            raise ValueError(f"Frozen input changed: {p}")
    output.mkdir(parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.tsv", sep="\t", index=False)
    if replay_historical:
        comparison.to_csv(output / "comparison.tsv", sep="\t", index=False)
    np.savez_compressed(output / "rankings.npz", **ranks)
    discovery.save_json(
        output / "rankings.json",
        dict(
            partition=partition,
            source_sha256={
                n: hashes[source / n]
                for n in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
            },
            rankings_sha256=discovery.digest(output / "rankings.npz"),
            grids=GRIDS,
            ranking_batch_size=256,
        ),
    )
    discovery.save_json(
        output / "verification.json",
        dict(
            passed=True,
            mode="historical_replay" if replay_historical else "evaluation",
            historical_replay_passed=True if replay_historical else None,
            meta=meta,
            runtime=adapter.runtime,
            format="grid32_lastfm_mac_items"
            if group == "lastfm_provided"
            else "grid32_linux",
            grid_points=len(frame),
            metric_comparisons=len(comparison),
            **(dict(rtol=1e-7, atol=1e-10) if replay_historical else {}),
            exact_imported_rankings=True,
            baseline_top10_exact=True,
            selected_residual_top10_exact=True,
            original_runtime=audit["identity"]["runtime"],
            ranking_generation=saved_rankings is None,
            new_training=False,
            new_selection=False,
            new_parameter_grid=False,
            sources_unchanged=True,
            source_sha256={str(p.relative_to(ROOT)): sha for p, sha in hashes.items()},
            code_sha256={
                p.name: discovery.digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).resolve().parents[1]
                    / "common"
                    / "warprec_evaluation_adapter.py",
                )
            },
            outputs={p.name: discovery.digest(p) for p in output.iterdir()},
        ),
    )
    print(
        "WarpRec GRID32",
        "REPLAY PASSED" if replay_historical else "EVALUATED",
        name,
        len(frame),
        "points",
        flush=True,
    )
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--grid32", nargs=3, metavar=("GROUP", "MODEL", "SEED"))
    parser.add_argument("--selection-dir", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--rankings",
        type=Path,
        help="Reuse an audited ranking archive and its JSON sidecar",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--replay-historical",
        action="store_true",
        help="Also require strict agreement with historical metric values",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.grid32:
        group, model, seed = args.grid32
        evaluate_grid32_curve(
            group,
            model,
            int(seed),
            args.output
            or (
                ROOT / "experiments/framework/warprec_grid32_migration/six_methods"
                if args.replay_historical
                else EVALUATION_OUT
            )
            / f"{group}_{model}_s{seed}",
            saved_rankings=args.rankings,
            replay_historical=args.replay_historical,
        )
        return
    evaluate_curve(
        args.source,
        args.output
        or (OUT if args.replay_historical else EVALUATION_OUT) / args.source.name,
        selection_dir=args.selection_dir,
        reference=args.reference,
        saved_rankings=args.rankings,
        replay_historical=args.replay_historical,
    )


if __name__ == "__main__":
    main()
