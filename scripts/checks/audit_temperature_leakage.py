#!/usr/bin/env python3
"""Audit test-label isolation in the residual temperature study.

Check all 45 frozen split/checkpoint/selection lineages. On the five ML100K
per-user temporal BPR runs, mutate or hide test labels and deny test-data reads
during inference. Reproduce one complete BPR training with test access denied.
This audits computational leakage, not independence of adaptive test exploration.
"""

from __future__ import annotations

import argparse
import builtins
import io
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.plots import plot_publication_temperature_tradeoffs as temp
from scripts.training import train_publication_backbones as trainer

OUT = temp.OUT / "leakage_audit"


def test_data_path(file):
    if isinstance(file, (str, bytes, Path)):
        name = Path(file.decode() if isinstance(file, bytes) else file).name
        return name == "test.tsv" or name.startswith("test_")
    return False


@contextmanager
def deny_test_reads():
    """Only bypass a provenance hash: it is not an input to the transform.

    Case hashes test.tsv even before scoring. Replace only that digest with a
    sentinel and forbid all actual test-data file reads, including Path.open.
    Checkpoints, train and validation are unchanged; no scoring API is patched.
    """
    skipped_hashes = []
    original_digest = temp.old.digest

    def digest(path):
        if Path(path).name == "test.tsv":
            skipped_hashes.append(str(path))
            return "test-provenance-hash-not-needed-for-scoring"
        return original_digest(path)

    def guarded(opener):
        def open_file(file, mode="r", *args, **kwargs):
            reads = "r" in mode or "+" in mode or not any(c in mode for c in "wax")
            if reads and test_data_path(file):
                raise RuntimeError(
                    f"Test-data read during isolated computation: {file}"
                )
            return opener(file, mode, *args, **kwargs)

        return open_file

    with (
        patch.object(temp.old, "digest", digest),
        patch.object(builtins, "open", guarded(builtins.open)),
        patch.object(io, "open", guarded(io.open)),
    ):
        yield skipped_hashes


def audit_split(frames, manifest):
    train = frames["train"]
    ni = manifest["n_items"]
    pairs = {}
    for phase, frame in frames.items():
        if frame.duplicated(["user_id", "item_id"]).any():
            raise ValueError(f"Duplicate original pair in {phase}")
        encoded = frame.uidx.to_numpy() * ni + frame.iidx.to_numpy()
        if len(np.unique(encoded)) != len(frame):
            raise ValueError(f"Duplicate indexed pair in {phase}")
        pairs[phase] = encoded
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if np.intersect1d(pairs[a], pairs[b]).size:
            raise ValueError(f"Interaction overlap: {a}/{b}")
    umap = dict(zip(sorted(train.user_id.unique()), range(manifest["n_users"])))
    imap = dict(zip(sorted(train.item_id.unique()), range(ni)))
    if len(umap) != manifest["n_users"] or len(imap) != ni:
        raise ValueError("Catalog or user mapping includes IDs absent from train")
    for phase, frame in frames.items():
        if not np.array_equal(
            frame.user_id.map(umap), frame.uidx
        ) or not np.array_equal(frame.item_id.map(imap), frame.iidx):
            raise ValueError(f"Non-train mapping in {phase}")
    result = {
        "pair_overlaps": 0,
        "duplicates": 0,
        "train_only_id_mapping": True,
        **{f"{name}_interactions": len(frame) for name, frame in frames.items()},
    }
    if manifest["split"] in ("temporal", "global_temporal"):
        ranges = {
            phase: frame.groupby("uidx").timestamp.agg(["min", "max"])
            for phase, frame in frames.items()
        }
        for a, b in (
            ("train", "validation"),
            ("validation", "test"),
            ("train", "test"),
        ):
            shared = ranges[a].index.intersection(ranges[b].index)
            if (ranges[a].loc[shared, "max"] > ranges[b].loc[shared, "min"]).any():
                raise ValueError(f"Per-user temporal inversion: {a}/{b}")
        global_order = bool(
            train.timestamp.max() <= frames["validation"].timestamp.min()
            and frames["validation"].timestamp.max() <= frames["test"].timestamp.min()
        )
        if manifest["split"] == "global_temporal" and not global_order:
            raise ValueError("Global temporal inversion")
        result["per_user_chronology"] = True
        result["global_chronology"] = global_order
        # Per-user holdout is not a simulation of one common calendar cutoff.
        test_times = frames["test"].timestamp.to_numpy()
        train_times = np.sort(train.timestamp.to_numpy())
        future = len(train_times) - np.searchsorted(
            train_times, test_times, side="right"
        )
        result["test_targets_with_later_train_interactions_pct"] = float(
            100 * (future > 0).mean()
        )
        result["median_later_train_interactions"] = float(np.median(future))
    return result


def audit_lineages(paths):
    rows, splits = [], {}
    for source in paths:
        manifest = json.loads((source / "manifest.json").read_text())
        signature = tuple(
            str((source / f"{phase}.tsv").resolve())
            for phase in ("train", "validation", "test")
        )
        if signature not in splits:
            frames = {
                phase: pd.read_csv(path, sep="\t")
                for phase, path in zip(("train", "validation", "test"), signature)
            }
            splits[signature] = audit_split(frames, manifest)
        for phase in ("train", "validation", "test"):
            if (
                temp.old.digest(source / f"{phase}.tsv")
                != manifest["split_sha256"][phase]
            ):
                raise ValueError("Split differs from frozen preparation manifest")
        state = torch.load(
            source / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        selected = json.loads((source / "training_selection.json").read_text())
        log = pd.read_csv(source / "training.tsv", sep="\t")
        best = log.sort_values(
            ["validation_ndcg", "epoch"], ascending=[False, True]
        ).iloc[0]
        if (
            selected["test_used"]
            or state["epoch"] != int(best.epoch)
            or abs(state["validation_ndcg"] - best.validation_ndcg) > 1e-12
        ):
            raise ValueError("Checkpoint selection does not replay validation maximum")
        if temp.old.digest(source / "checkpoint.pt") != selected["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        previous = temp.study.OUT / "runs" / source.name
        selection = json.loads((previous / "selected.json").read_text())
        grid = json.loads((previous / "grid.json").read_text())
        validation = pd.read_csv(
            previous / "validation_metrics.tsv", sep="\t", float_precision="round_trip"
        )
        configs, decisions = temp.study.select(validation, grid)
        if configs != selection["configs"] or decisions != selection["decisions"]:
            raise ValueError(
                "Steering selection does not replay validation-only criterion"
            )
        if selection["checkpoint_sha256"] != selected["checkpoint_sha256"] or selection[
            "validation_sha256"
        ] != temp.old.digest(previous / "validation_metrics.tsv"):
            raise ValueError("Steering selection source hash mismatch")
        rows.append(
            {
                "run_id": source.name,
                "dataset": manifest["dataset"],
                "split": manifest["split"],
                "model": manifest["model"],
                "seed": manifest["seed"],
                "checkpoint_epoch": state["epoch"],
                "validation_selection_replayed": True,
                **splits[signature],
            }
        )
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "lineages.tsv", sep="\t", index=False)
    return data


def predictions(source, out, kappa):
    case = temp.TemperatureCase(source)
    result = {}
    for phase in ("validation", "test"):
        case.make_context(phase, kappa)
        ranks, _, _ = temp.study.recommend(case, temp.curve_configs(), out, phase)
        result[phase] = {
            "ranks": ranks,
            "top": case.ctx["top"].numpy(),
            "means": {k: v.numpy() for k, v in case.ctx["means"].items()},
            "profile": case.profile.numpy(),
            "counts": case.counts.numpy(),
        }
    return result


def compare_predictions(expected, actual):
    positions = 0
    maximum = 0.0
    for phase in expected:
        a, b = expected[phase], actual[phase]
        positions += sum(
            int(np.count_nonzero(a["ranks"][key] != b["ranks"][key]))
            for key in a["ranks"]
        )
        if not np.array_equal(a["top"], b["top"]):
            raise ValueError("Test labels changed baseline candidates")
        for name in ("profile", "counts"):
            maximum = max(maximum, float(np.max(np.abs(a[name] - b[name]))))
        for key in a["means"]:
            maximum = max(
                maximum, float(np.max(np.abs(a["means"][key] - b["means"][key])))
            )
    if positions or maximum:
        raise ValueError("Test labels influence predictions or steering inputs")
    return positions, maximum


def intervention(source):
    selection = json.loads(
        (temp.study.OUT / "runs" / source.name / "selected.json").read_text()
    )
    rows = []
    with TemporaryDirectory(dir=OUT) as folder:
        folder = Path(folder)
        reference_out = folder / "reference"
        reference_out.mkdir()
        expected = predictions(source, reference_out, selection["kappa"])
        target = pd.read_csv(source / "test.tsv", sep="\t")
        fake = target.copy()
        fake["iidx"] = np.random.default_rng(8137).permutation(fake.iidx.to_numpy())
        fake["item_id"] = -1
        fake["rating"] = -100
        sandbox = folder / source.name
        sandbox.mkdir()
        for name in ("manifest.json", "checkpoint.pt", "train.tsv", "validation.tsv"):
            shutil.copyfile(source / name, sandbox / name)
        for mode in ("permuted", "empty", "missing"):
            path = sandbox / "test.tsv"
            if mode == "permuted":
                fake.to_csv(path, sep="\t", index=False)
            elif mode == "empty":
                fake.iloc[:0].to_csv(path, sep="\t", index=False)
            else:
                path.unlink()
            with deny_test_reads() as hashes:
                actual = predictions(sandbox, sandbox, selection["kappa"])
            positions, error = compare_predictions(expected, actual)
            rows.append(
                {
                    "run_id": source.name,
                    "seed": selection_seed(source),
                    "test_intervention": mode,
                    "configs_per_phase": len(temp.curve_configs()),
                    "phases": 2,
                    "changed_top20_positions": positions,
                    "max_input_difference": error,
                    "test_hashes_bypassed": len(hashes),
                    "test_data_reads_forbidden": True,
                }
            )
    return rows


def selection_seed(source):
    return json.loads((source / "manifest.json").read_text())["seed"]


def replay_training(source):
    hp = json.loads((source / "hyperparameters.json").read_text())
    parent = temp.old.OUT / hp["source"]
    setting = {key: hp[key] for key in ("dim", "lr", "reg", "negative", "patience")}
    with TemporaryDirectory(dir=OUT) as folder:
        folder = Path(folder)
        safe = folder / parent.name
        safe.mkdir()
        for name in ("manifest.json", "checkpoint.pt", "train.tsv", "validation.tsv"):
            shutil.copyfile(parent / name, safe / name)
        # There is no test file: the trainer may create a dangling provenance link.
        with patch.object(trainer, "OUT", folder / "training"), deny_test_reads():
            trained, score = trainer.train(
                safe, "bpr", setting, "locked", 42, hp["max_epochs"]
            )
        state = torch.load(
            trained / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        original = torch.load(
            source / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        errors = {
            key: float((state[key] - original[key]).abs().max())
            for key in ("users", "items", "user_parameters", "item_parameters")
        }
        exact = all(torch.equal(state[key], original[key]) for key in errors)
        if (
            not exact
            or state["epoch"] != original["epoch"]
            or score != original["validation_ndcg"]
        ):
            raise ValueError(
                f"Isolated full training failed to reproduce checkpoint: {errors}"
            )
        replay_log = pd.read_csv(
            trained / "training.tsv", sep="\t", float_precision="round_trip"
        )
        original_log = pd.read_csv(
            source / "training.tsv", sep="\t", float_precision="round_trip"
        )
        columns = ["epoch", "validation_ndcg", "training_loss"]
        if not np.array_equal(
            replay_log[columns].to_numpy(), original_log[columns].to_numpy()
        ):
            raise ValueError("Full training trajectory differs")
        replay_log.to_csv(OUT / "isolated_training.tsv", sep="\t", index=False)
        return {
            "run_id": source.name,
            "seed": 42,
            "max_epochs": hp["max_epochs"],
            "selected_epoch": state["epoch"],
            "validation_ndcg": score,
            "test_file_absent": True,
            "test_data_reads_forbidden": True,
            "weights_bitwise_equal": exact,
            "max_abs_errors": errors,
            "training_and_validation_trajectory_equal": True,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip the full seed-42 training replay",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = temp.curves.replicas()
    if len(paths) != 45:
        raise ValueError("Expected all 45 current frozen runs")
    protected = [temp.OUT / "all_results.tsv"]
    protected += [
        path / name
        for path in paths
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    ]
    hashes = {str(path): temp.old.digest(path) for path in protected}
    lineage = audit_lineages(paths)
    focal = [
        path
        for path in paths
        if path.name
        in set(
            lineage[
                lineage.dataset.eq("movielens_100k")
                & lineage.split.eq("temporal")
                & lineage.model.eq("bpr")
            ].run_id
        )
    ]
    if len(focal) != 5:
        raise ValueError("Expected the five focal BPR runs")
    interventions = []
    with torch.no_grad():
        for source in focal:
            interventions.extend(intervention(source))
            print("INVARIANT", source.name, flush=True)
    pd.DataFrame(interventions).to_csv(OUT / "interventions.tsv", sep="\t", index=False)
    training = (
        None
        if args.skip_training
        else replay_training(next(p for p in focal if selection_seed(p) == 42))
    )
    curves = pd.read_csv(temp.OUT / "all_results.tsv", sep="\t")
    comparison = curves[
        curves.dataset.eq("movielens_100k")
        & curves.model.eq("bpr")
        & curves.top_k.eq(10)
        & curves.alpha.isin([0.05, 0.4, 0.8])
        & curves.method.isin(["residual_t2", "residual_t4", "residual_uniform"])
    ]
    comparison.groupby(["split", "method", "alpha"])[
        ["ndcg_gain_pct", "aplt_gain_pct", "coverage_gain_pct", "arp_reduction_pct"]
    ].agg(["mean", "std"]).to_csv(OUT / "protocol_comparison.tsv", sep="\t")
    if any(temp.old.digest(Path(path)) != value for path, value in hashes.items()):
        raise ValueError("Official inputs or report changed during audit")
    temp.old.save_json(
        OUT / "checks.json",
        {
            "audit_code_sha256": temp.old.digest(Path(__file__)),
            "frozen_runs_audited": len(lineage),
            "intervention_runs": len(focal),
            "test_interventions": len(interventions),
            "changed_top20_positions": 0,
            "computational_test_label_leak_found": False,
            "isolated_training": training,
            "test_exploration_is_not_independent_confirmation": True,
            "official_inputs_and_report_unchanged": True,
            "protected_sha256": hashes,
        },
    )
    print("AUDIT PASSED", flush=True)


if __name__ == "__main__":
    main()
