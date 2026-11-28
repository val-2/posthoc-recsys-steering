#!/usr/bin/env python3
"""Audit completed searches and export only selected fits for local steering.

Run on the training machine after training. Freeze the Linux train-only
popularity partition so CPU sort ties do not redefine the beyond-accuracy
metrics on another machine.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.training import run_extended_backbone_search as search

ROOT = search.ROOT
OUT = ROOT / "experiments/steering/matched_backbone_search"
EXPORT = OUT / "local_export"
SEEDS = {42, 123, 2026, 7, 99}
INPUTS = ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        result = list(csv.DictReader(stream, delimiter="\t"))
    for row in result:
        for key in ("seed", "index", "best_epoch", "last_epoch", "max_epochs"):
            if key in row:
                row[key] = int(row[key])
        row["validation_ndcg"] = float(row["validation_ndcg"])
        if "cap_censored" in row:
            row["cap_censored"] = row["cap_censored"].lower() == "true"
    return result


def main():
    assert read(OUT / "execution_complete.json")["failures"] == []
    execution = read(OUT / "execution_plan.json")
    assert execution["device"] == "cpu" and execution["groups"] == 9
    assert read(OUT / "progress.json")["completed_groups"] == 9
    files, audits, partitions = set(), [], {}
    specs = [
        (OUT, row["case"], row["model"], row["epoch_budget"])
        for row in execution["group_budgets"]
    ]
    specs += [
        (
            ROOT / "experiments/steering/max100_backbone_search",
            "ml100k_random",
            "bpr",
            100,
        )
    ]
    for root, group, model, cap in specs:
        directory = root / group / model
        plan, selection, complete = (
            read(directory / name)
            for name in ("plan.json", "selection.json", "complete.json")
        )
        assert complete["all_five_seeds"] and not complete["test_used_for_selection"]
        assert not selection["test_used"] and selection["selection_seeds"] == [
            42,
            123,
            2026,
        ]
        assert (
            len(plan["settings"])
            == len({json.dumps(s, sort_keys=True) for s in plan["settings"]})
            == 40
        )
        assert selection["epoch_budget"] == complete["epoch_budget"] == cap
        assert selection["hyperparameters"] == plan["settings"][selection["index"]]
        screened, finalists = (
            rows(directory / name) for name in ("screening.tsv", "finalists.tsv")
        )
        assert {r["index"] for r in screened} == set(range(40)) and len(screened) == 40
        indices = search.shortlist(screened)
        assert indices == read(directory / "shortlist.json")["indices"]
        assert search.select_finalist(finalists, indices)[0] == selection["index"]
        final = rows(directory / "final_training.tsv")
        assert len(final) == 5 and {r["seed"] for r in final} == SEEDS
        if root == OUT:
            assert (
                plan["epoch_budget"] == plan["historical_policy"]["epoch_budget"] == cap
            )
            assert plan["device"] == "cpu" and not plan["automatic_extensions"]
            assert plan["validation_every_epochs"] == 5
            assert all(
                r["max_epochs"] == cap
                and 1 <= r["best_epoch"] <= r["last_epoch"] <= cap
                for r in screened + finalists + final
            )
        assert read(directory / "status.json")["stage"] == "complete"
        official = pd.read_csv(directory / "test_baselines.tsv", sep="\t")
        assert len(official) == 10 and not official.duplicated(["seed", "top_k"]).any()
        fit_audits = []
        for row in final:
            path = Path(row["path"])
            hp, chosen = (
                read(path / "hyperparameters.json"),
                read(path / "training_selection.json"),
            )
            assert hp["max_epochs"] == row["max_epochs"] == cap
            assert 1 <= row["best_epoch"] == chosen["epoch"] <= row["last_epoch"] <= cap
            assert not chosen["test_used"] and row["index"] == selection["index"]
            assert all(hp[k] == v for k, v in selection["hyperparameters"].items())
            if root == OUT:
                patience = cap + 1 if model == "bpr" else 60
                assert (
                    hp["patience"] == plan["historical_policy"]["patience"] == patience
                )
                if model == "bpr":
                    assert row["last_epoch"] == cap
            hashes = {name: search.backbone.old.digest(path / name) for name in INPUTS}
            expected = next(
                r
                for r in complete["results"]
                if r["seed"] == row["seed"] and r["top_k"] == 10
            )
            assert (
                hashes["checkpoint.pt"]
                == chosen["checkpoint_sha256"]
                == expected["checkpoint_sha256"]
            )
            assert hashes["train.tsv"] == plan["inputs"]["train"]
            assert hashes["validation.tsv"] == plan["inputs"]["validation"]
            assert hashes["test.tsv"] == complete["test_sha256"]
            for file in path.iterdir():
                assert file.is_file()
                files.add(str(file.relative_to(ROOT)))
            fit_audits.append(
                dict(
                    seed=row["seed"],
                    path=str(path.relative_to(ROOT)),
                    hashes=hashes,
                    best_epoch=row["best_epoch"],
                    last_epoch=row["last_epoch"],
                    hp=hp,
                )
            )
        source = ROOT / plan["source"]
        _, _, train = search.backbone.old.load_train(source)
        counts = torch.from_numpy(np.asarray(train.sum(0)).ravel())
        head, tail = search.backbone.old.original.compute_head_tail(counts, 0.8)
        partition = dict(
            train_sha256=search.backbone.old.digest(source / "train.tsv"),
            head=head.tolist(),
            tail=tail.tolist(),
        )
        if group in partitions:
            assert partitions[group] == partition
        partitions[group] = partition
        for file in directory.iterdir():
            if file.is_file() and file.suffix in (".json", ".tsv"):
                files.add(str(file.relative_to(ROOT)))
        audits.append(
            dict(
                group=group,
                model=model,
                cap=cap,
                selected=selection,
                fits=fit_audits,
                matched=root == OUT,
            )
        )
        print("VERIFIED", group, model, cap, len(final), flush=True)
    for file in OUT.rglob("*"):
        if (
            file.is_file()
            and not file.is_symlink()
            and "attempts" not in file.parts
            and "local_export" not in file.parts
            and file.suffix in (".json", ".tsv", ".md")
        ):
            files.add(str(file.relative_to(ROOT)))
    EXPORT.mkdir(exist_ok=True)
    save = search.backbone.old.save_json
    save(
        EXPORT / "train_partitions.json",
        dict(test_used=False, pop_ratio=0.8, partitions=partitions),
    )
    save(
        EXPORT / "audit.json",
        dict(
            groups=audits,
            matched_groups=9,
            matched_checkpoints=45,
            additional_max100_checkpoints=5,
            all_selection_replayed=True,
            all_caps_verified=True,
            device="cpu",
            new_training=False,
        ),
    )
    for name in ("train_partitions.json", "audit.json"):
        files.add(str((EXPORT / name).relative_to(ROOT)))
    manifest = {
        name: dict(
            sha256=search.backbone.old.digest(ROOT / name),
            symlink=str((ROOT / name).readlink())
            if (ROOT / name).is_symlink()
            else None,
        )
        for name in sorted(files)
    }
    save(EXPORT / "files.json", manifest)
    files.add(str((EXPORT / "files.json").relative_to(ROOT)))
    (EXPORT / "files.txt").write_text("\n".join(sorted(files)) + "\n")
    print(
        "EXPORT",
        len(files),
        "files;",
        sum((ROOT / f).stat().st_size for f in files),
        "bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
