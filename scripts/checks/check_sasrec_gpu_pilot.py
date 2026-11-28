#!/usr/bin/env python3
"""One CUDA integration check on smoke checkpoints and VALIDATION labels only."""

import numpy as np
import pandas as pd
import torch

from scripts.training import run_sasrec_gpu_pilot as run


@torch.no_grad()
def main():
    run.initialize()
    plan, frames, train, data, seq, lengths, window = run.prepared()
    stats = run.diagnostics.RankingStatistics(
        frames["validation"], train, plan["partition"]
    )
    names = np.array(["niche", "intermediate", "mainstream"])
    profiles = pd.DataFrame(
        dict(user_index=np.arange(train.shape[0]), user_group=names[stats.groups.cpu()])
    )
    adapter = run.common.WarpRecRankingEvaluator(
        frames["train"],
        frames["validation"],
        cohorts=profiles,
        partition=plan["partition"],
        cutoffs=(10, 20),
    )
    evaluator = run.common.GPUListEvaluator(
        frames["train"], frames["validation"], None, plan["partition"]
    )
    rows = []
    for loss in run.LOSSES:
        path = run.OUT / "smoke" / loss / "g00_s42"
        saved = run.common.read(path / "complete.json")
        state = torch.load(
            path / "checkpoint.pt", map_location="cuda", weights_only=False
        )
        model = run.SASRec(state["params"], data.info(), seed=42).to("cuda")
        model.load_state_dict(state["state"])
        users, items = run.representations(model, seq, lengths)
        torch.testing.assert_close(users, state["users"], rtol=0, atol=0)
        value = run.common.validation_ndcg(
            users, items, run.common.SeenItems(train, "cuda"), stats.context
        )
        np.testing.assert_allclose(
            value, saved["row"]["validation_ndcg"], rtol=1e-12, atol=1e-12
        )
        batches = run.diagnostics.prepare_scoring(users, items, window, train)
        table, choices = run.search_validation(batches, items, stats)
        ratios = run.residual_ratios(users, items, window, train)
        assert ratios.isfinite().all()
        for stage, tick in [
            ("baseline", 0),
            *[(p, c["tick"]) for p, c in choices.items()],
        ]:
            ranks = run.diagnostics.rank(batches, items, tick)
            individual = stats.individual(ranks)
            for cohort, dataset in adapter.datasets.items():
                evaluator.dataset = dataset
                metrics = evaluator.evaluate(ranks)
                scope = (
                    torch.ones(len(users), device="cuda", dtype=torch.bool)
                    if cohort == "all"
                    else torch.tensor(
                        profiles.user_group.eq(cohort).to_numpy(), device="cuda"
                    )
                )
                actual = next(row for row in metrics if row["top_k"] == 10)
                for key, column in (
                    ("nDCG_binary", "ndcg"),
                    ("APLT", "aplt"),
                    ("ARP", "arp"),
                ):
                    np.testing.assert_allclose(
                        actual[key],
                        float(individual[column][scope].mean()),
                        rtol=1e-12,
                        atol=1e-12,
                    )
                rows.append(dict(loss=loss, stage=stage, cohort=cohort, **actual))
        assert np.isfinite(pd.DataFrame(rows)[list(run.common.METRICS)]).all().all()
    run.common.save(
        run.OUT / "smoke_validation_check.json",
        dict(
            passed=True,
            runtime=run.RUNTIME,
            validation_only=True,
            test_labels_loaded=False,
            scopes=len(rows),
            native_checkpoint_reload_exact=True,
            individual_metrics_match=True,
            code_sha256=run.common.sha(__file__),
            runner_sha256=run.common.sha(run.__file__),
        ),
    )
    print(
        "Smoke integration passed: CUDA checkpoints, searches, 24 cohort scopes; test unopened",
        flush=True,
    )


if __name__ == "__main__":
    main()
