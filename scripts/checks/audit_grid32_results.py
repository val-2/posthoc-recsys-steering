#!/usr/bin/env python3
"""Verify the completed grid32 search and emit a selective, hashed export.

Run read-only from the repository root on the training machine; redirect stdout
to the collection audit. Only compact results and the 45 selected fits are exported.
"""

import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scripts import script_path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def audit(root):
    output = root / "experiments/steering/grid32_backbone_search"
    execution = read(output / "execution_complete.json")
    progress = read(output / "progress.json")
    assert not execution["failures"] and progress["completed_groups"] == 9
    assert progress["failed_groups"] == 0 and execution["device"] == "cpu"
    grid_path = root / "config/backbone_grid32.json"
    grid = read(grid_path)["grids"]
    plans = sorted(output.glob("*/*/plan.json"))
    assert len(plans) == 9
    files, groups, partitions = {}, [], {}

    def include(path):
        key = str(path.relative_to(root))
        value = digest(path)
        if key in files:
            assert files[key] == value
        files[key] = value

    for path in output.iterdir():
        if path.is_file() and path.suffix in (".json", ".tsv"):
            include(path)
    for plan_path in plans:
        group = plan_path.parent
        plan = read(plan_path)
        case, model = plan["case"], plan["model"]
        cap = 150 if (case, model) == ("ml1m_temporal", "bpr") else 300
        settings = [
            dict(zip(grid[model], values))
            for values in itertools.product(*grid[model].values())
        ]
        assert plan["settings"] == settings and len(settings) == 32
        assert plan["grid_sha256"] == digest(grid_path)
        assert plan["epoch_budget"] == cap and plan["device"] == "cpu"
        assert plan["threads_per_worker"] == 4 and plan["validation_every_epochs"] == 5
        assert plan["historical_policy"]["patience"] == (
            cap + 1 if model == "bpr" else 60
        )
        assert not plan["test_used_for_selection"] and not plan["automatic_extensions"]
        for name, value in plan["implementation_sha256"].items():
            assert digest(script_path(name)) == value, name
        assert read(group / "status.json")["stage"] == "complete"
        complete, selection = (
            read(group / "complete.json"),
            read(group / "selection.json"),
        )
        assert complete["all_five_seeds"] and not complete["test_used_for_selection"]
        assert complete["selection"] == selection and not selection["test_used"]
        screened = rows(group / "screening.tsv")
        assert len(screened) == 32 and {int(r["index"]) for r in screened} == set(
            range(32)
        )
        assert {int(r["seed"]) for r in screened} == {42}
        indices = [
            int(r["index"])
            for r in sorted(
                screened, key=lambda r: (-float(r["validation_ndcg"]), int(r["index"]))
            )[:3]
        ]
        assert read(group / "shortlist.json") == dict(indices=indices, test_used=False)
        finalists = rows(group / "finalists.tsv")
        assert len(finalists) == 9
        assert {(int(r["index"]), int(r["seed"])) for r in finalists} == {
            (i, s) for i in indices for s in (42, 123, 2026)
        }
        means = {
            i: float(
                np.array(
                    [
                        float(
                            next(
                                r
                                for r in finalists
                                if int(r["index"]) == i and int(r["seed"]) == s
                            )["validation_ndcg"]
                        )
                        for s in (42, 123, 2026)
                    ]
                ).mean()
            )
            for i in indices
        }
        winner = min(indices, key=lambda i: (-means[i], i))
        assert (
            selection["index"] == winner
            and selection["hyperparameters"] == settings[winner]
        )
        assert selection["epoch_budget"] == cap and selection["selection_seeds"] == [
            42,
            123,
            2026,
        ]
        final = rows(group / "final_training.tsv")
        assert len(final) == 5 and [int(r["seed"]) for r in final] == [
            42,
            123,
            2026,
            7,
            99,
        ]
        assert {int(r["index"]) for r in final} == {winner}
        unique = {}
        for row in (*screened, *finalists, *final):
            key = int(row["index"]), int(row["seed"])
            if key in unique:
                assert unique[key] == row
            unique[key] = row
        assert len(unique) == 40
        for (index, seed), row in unique.items():
            fit = Path(row["path"])
            assert group in fit.parents
            hp, trained = (
                read(fit / "hyperparameters.json"),
                read(fit / "training_selection.json"),
            )
            expected = dict(
                settings[index],
                model=model,
                seed=seed,
                max_epochs=cap,
                patience=plan["historical_policy"]["patience"],
                min_epochs=0,
            )
            assert all(hp[k] == v for k, v in expected.items())
            assert not trained["test_used"] and row["cap_censored"] == "False"
            assert float(row["validation_ndcg"]) == trained["validation_ndcg"]
            assert (
                int(row["best_epoch"]) == trained["epoch"]
                and int(row["max_epochs"]) == cap
            )
            history = rows(fit / "training.tsv")
            assert int(history[-1]["epoch"]) == int(row["last_epoch"]) <= cap
            assert all(int(r["epoch"]) % 5 == 0 for r in history)
            assert trained["epoch"] == int(
                max(history, key=lambda r: float(r["validation_ndcg"]))["epoch"]
            )
            assert (
                float(
                    max(history, key=lambda r: float(r["validation_ndcg"]))[
                        "validation_ndcg"
                    ]
                )
                == trained["validation_ndcg"]
            )
            if model == "bpr":
                assert int(row["last_epoch"]) == cap
            assert digest(fit / "checkpoint.pt") == trained["checkpoint_sha256"]
            if index == winner:
                for name in (
                    "checkpoint.pt",
                    "hyperparameters.json",
                    "manifest.json",
                    "training_selection.json",
                    "training.tsv",
                    "train.tsv",
                    "validation.tsv",
                    "test.tsv",
                ):
                    include(fit / name)
                for part, value in plan["inputs"].items():
                    assert digest(fit / f"{part}.tsv") == value
                assert digest(fit / "test.tsv") == complete["test_sha256"]
                result = [r for r in complete["results"] if r["seed"] == seed]
                assert {r["top_k"] for r in result} == {10, 20} and len(result) == 2
                assert all(
                    r["checkpoint_sha256"] == trained["checkpoint_sha256"]
                    for r in result
                )
                if case not in partitions:
                    # Preserve the exact Linux tie order used by the official evaluator.
                    from scripts.training import run_extended_backbone_search as base
                    import torch

                    _, _, seen = base.backbone.old.load_train(fit)
                    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
                    head, tail = base.backbone.old.original.compute_head_tail(
                        counts, 0.8
                    )
                    partitions[case] = dict(
                        train_sha256=digest(fit / "train.tsv"),
                        head=head.tolist(),
                        tail=tail.tolist(),
                    )
        for path in group.iterdir():
            if path.is_file() and path.suffix in (".json", ".tsv"):
                include(path)
        groups.append(
            dict(
                case=case,
                model=model,
                winner=winner,
                cap=cap,
                hyperparameters=settings[winner],
                screening=32,
                finalists=9,
                final_seeds=[42, 123, 2026, 7, 99],
                all_40_fit_hashes_verified=True,
            )
        )
    assert sum(name.endswith("/checkpoint.pt") for name in files) == 45
    return dict(
        verified_at=time.time(),
        groups=groups,
        files=files,
        completed_at=execution["completed_at"],
        train_partitions=dict(test_used=False, pop_ratio=0.8, partitions=partitions),
        selection_validation_only=True,
        fits_verified=360,
        selected_checkpoints=45,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd()), indent=2))
