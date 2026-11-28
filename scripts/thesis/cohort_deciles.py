"""Decile shares of the history and of the lists by user cohort at the selected points (RQ2).

Same checkpoints, lists, cohorts and deciles as `selection_cohorts`; the strength of R3 is read
from its selection table (nothing is selected here). For each user, H_d is the share of the
history in popularity decile d and R_d the share of the top-10 list in decile d. The block saves
their mean over the users of each cohort for the history, the model without intervention and R3
at the two selected strengths. The mean TV of each cohort is recomputed from the same shares and
must equal the one of `selection_cohorts`.

Inputs from the same run: selection_cohorts/selection_per_seed.tsv and cohorts_per_seed.tsv.
Outputs: cohort_deciles/deciles_per_seed.tsv and deciles_means.tsv.

    python -m scripts.thesis.cohort_deciles --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "cohort_deciles"


@torch.no_grad()
def evaluate(context, job):
    selection = C.select(C.read_tsv(context.upstream("selection_cohorts", "selection_per_seed.tsv")), job)
    reference = C.select(C.read_tsv(context.upstream("selection_cohorts", "cohorts_per_seed.tsv")), job)
    reference = reference.set_index(["rule", "cohort"])
    chosen = selection.set_index("rule").alpha.to_dict()
    assert len(chosen) == 2
    alphas = sorted(set(chosen.values()) - {0.0})
    case = C.Case(context, job)
    lists = {a: np.empty((case.n_users, 10), dtype=np.int32) for a in [0.0] + alphas}
    for begin, ids, u, eligible, top, baseline in case.blocks():
        lists[0.0][ids] = baseline[:, :10].numpy()
        delta = case.residual_delta(ids, u, top, 1.0)
        for a in alphas:
            lists[a][ids] = (eligible + a * delta).topk(20).indices[:, :10].numpy()
    profiles = case.cohorts()
    labels = profiles.set_index("user_index").user_group.reindex(case.valid).to_numpy()
    deciles, _ = C.groups.popularity_deciles(case.counts_np)
    train = case.frames["train"]
    history = np.zeros((case.n_users, 10))
    np.add.at(history, (train.uidx.to_numpy(), deciles[train.iidx.to_numpy()] - 1), 1)
    history = history / history.sum(1, keepdims=True)

    def share(value):
        out = np.zeros((case.n_users, 10))
        np.add.at(out, (np.repeat(np.arange(case.n_users), 10), deciles[value.ravel()] - 1), 1)
        return out / 10

    shares = {"history": history, "baseline": share(lists[0.0])}
    shares.update({rule: share(lists[a]) for rule, a in chosen.items()})
    rows = []
    for cohort in C.COHORTS:
        users = case.valid[labels == cohort]
        for config, value in shares.items():
            mean = value[users].mean(0)
            assert abs(mean.sum() - 1) < 1e-9
            tv = float(0.5 * np.abs(history[users] - value[users]).sum(1).mean())
            if config != "history":
                ref = reference.loc[("nDCG_rule" if config == "baseline" else config, cohort)]
                assert abs(tv - (ref.tv_baseline if config == "baseline" else ref.tv_residual)) <= 1e-12, (config, cohort)
            rows.append(dict(**C.job_key(job), cohort=cohort, config=config, users=len(users), tv=tv,
                             **{f"d{d + 1}": float(mean[d]) for d in range(10)}))
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return rows


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.DataFrame([r for rows in C.run_jobs(evaluate, context, jobs, args.workers) for r in rows])
    assert len(frame) == len(jobs) * 3 * 4
    C.write_tsv(frame, out / "deciles_per_seed.tsv")
    value = ["tv"] + [f"d{d}" for d in range(1, 11)]
    C.means(frame, ["group", "model", "cohort", "config"], value, out / "deciles_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
