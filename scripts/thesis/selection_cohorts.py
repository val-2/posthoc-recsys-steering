"""Validation selection of the residual (R3, t = 1) and user cohorts on test (RQ2).

For each checkpoint, alpha is chosen on the validation rows of the dense grid with the two rules
of chapter 4 (t = 1 fixed, so only alpha is chosen):
- nDCG rule: highest validation nDCG@10 (ties: higher APLT@10, then smaller alpha);
- APLT rule: highest validation APLT@10 among the points whose nDCG@10 is not below the model
  without intervention (ties: higher nDCG@10, then smaller alpha).
The test lists of the model without intervention and of R3 at the two chosen alphas go to the
WarpRec evaluator, globally and per cohort (niche / intermediate / mainstream users). The personal
TV is the total variation between the popularity deciles of the history and of the list.

Inputs from the same run: dense_grid/curves_per_seed.tsv and calibration_tv/tv_cohorts_per_seed.tsv
(the cohort TV computed here must equal the one of calibration_tv).
Outputs: selection_per_seed, global_per_seed, global_means, cohorts_per_seed, cohorts_means,
cohort_users (TSV).

    python -m scripts.thesis.selection_cohorts --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "selection_cohorts"
METRICS = list(C.adapter.METRICS)


def select(curves, job):
    """The two rules of chapter 4 on the validation curve of R3 (t = 1)."""
    v = C.select(curves, job)
    v = v[v.phase.eq("validation") & v.method.eq("R3")].copy()
    assert len(v) == len(C.RESIDUAL_GRID) and v.alpha.eq(0).sum() == 1
    base = v[v.alpha.eq(0)].iloc[0]
    ndcg = v.sort_values(["nDCG_binary", "APLT", "alpha"], ascending=[False, False, True]).iloc[0]
    ok = v[v.nDCG_binary.ge(base.nDCG_binary)]
    aplt = ok.sort_values(["APLT", "nDCG_binary", "alpha"], ascending=[False, False, True]).iloc[0]
    return {"nDCG_rule": ndcg, "APLT_rule": aplt}, base


@torch.no_grad()
def evaluate(context, job):
    curves = C.read_tsv(context.upstream("dense_grid", "curves_per_seed.tsv"))
    chosen, val_base = select(curves, job)
    alphas = sorted({float(row.alpha) for row in chosen.values()} - {0.0})
    case = C.Case(context, job)
    lists = {0.0: np.empty((case.n_users, 10), dtype=np.int32)}
    lists.update({a: np.empty((case.n_users, 10), dtype=np.int32) for a in alphas})
    for begin, ids, u, eligible, top, baseline in case.blocks():
        lists[0.0][ids] = baseline[:, :10].numpy()
        delta = case.residual_delta(ids, u, top, 1.0)
        for a in alphas:
            lists[a][ids] = (eligible + a * delta).topk(20).indices[:, :10].numpy()
    for value in lists.values():
        C.check_lists(case, value)
    profiles = case.cohorts()
    tv = case.tv_function()
    evaluator = case.evaluator(cohorts=profiles)
    results, per_user = {}, {}
    for a, value in lists.items():
        frame, users = evaluator.evaluate(value, return_users=True)
        results[a] = frame.set_index("cohort")
        per_user[a] = users.set_index("user_index").nDCG_binary.reindex(case.valid).to_numpy()
        assert np.isfinite(per_user[a]).all()
    labels = profiles.set_index("user_index").user_group.reindex(case.valid).to_numpy()
    tv_values = {a: tv(value)[case.valid] for a, value in lists.items()}
    # The selected points on test equal the dense-grid test rows (global nDCG and APLT).
    ref = C.dense_rows(context, job).set_index("alpha")
    calibration = C.select(C.read_tsv(context.upstream("calibration_tv", "tv_cohorts_per_seed.tsv")), job)
    calibration = calibration[calibration.method.eq("R3")].set_index(["cohort", "alpha"])
    key = C.job_key(job)
    selection_rows, global_rows, cohort_rows = [], [], []
    for rule, row in chosen.items():
        a = float(row.alpha)
        selection_rows.append(dict(**key, rule=rule, alpha=a,
                                   validation_nDCG=float(row.nDCG_binary), validation_APLT=float(row.APLT),
                                   validation_nDCG_baseline=float(val_base.nDCG_binary),
                                   validation_APLT_baseline=float(val_base.APLT)))
        for label, point in (("baseline", 0.0), ("residual", a)):
            g = results[point].loc["all"]
            for m in ("nDCG_binary", "APLT"):
                assert abs(g[m] - ref.loc[point, m]) <= 1e-12, (rule, label, m)
            global_rows.append(dict(**key, rule=rule, alpha=a, config=label,
                                    **{m: float(g[m]) for m in METRICS}, users=int(g.n_users)))
        for name in C.COHORTS:
            mask = labels == name
            before, after = per_user[0.0][mask], per_user[a][mask]
            b, s = results[0.0].loc[name], results[a].loc[name]
            assert int(b.n_users) == int(s.n_users) == mask.sum()
            assert abs(before.mean() - b.nDCG_binary) <= 1e-12 and abs(after.mean() - s.nDCG_binary) <= 1e-12
            tv_b, tv_a = tv_values[0.0][mask].mean(), tv_values[a][mask].mean()
            for point, value in ((0.0, tv_b), (a, tv_a)):
                c = calibration.loc[(name, point)]
                assert int(c.users) == mask.sum() and abs(c.tv - value) <= 1e-12, (name, point)
            cohort_rows.append(dict(**key, rule=rule, alpha=a, cohort=name, users=int(mask.sum()),
                                    nDCG_baseline=float(b.nDCG_binary), nDCG_residual=float(s.nDCG_binary),
                                    APLT_baseline=float(b.APLT), APLT_residual=float(s.APLT),
                                    share_up=float((after > before).mean()), share_same=float((after == before).mean()),
                                    share_down=float((after < before).mean()),
                                    tv_baseline=float(tv_b), tv_residual=float(tv_a)))
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return selection_rows, global_rows, cohort_rows, profiles.assign(group=job["group"])


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    results = C.run_jobs(evaluate, context, jobs, args.workers)
    users = pd.concat([r[3] for r in results])
    assert users.groupby(["group", "user_index"]).user_group.nunique().eq(1).all()
    C.write_tsv(users.drop_duplicates(["group", "user_index"]), out / "cohort_users.tsv")
    selection = pd.DataFrame([row for r in results for row in r[0]])
    glob = pd.DataFrame([row for r in results for row in r[1]])
    cohorts = pd.DataFrame([row for r in results for row in r[2]])
    assert len(selection) == 2 * len(jobs) and len(glob) == 4 * len(jobs) and len(cohorts) == 6 * len(jobs)
    C.write_tsv(selection, out / "selection_per_seed.tsv")
    C.write_tsv(glob, out / "global_per_seed.tsv")
    C.means(glob, ["group", "model", "rule", "config"], METRICS + ["alpha"], out / "global_means.tsv")
    C.write_tsv(cohorts, out / "cohorts_per_seed.tsv")
    value = [c for c in cohorts.columns if c not in ("group", "model", "seed", "rule", "cohort", "users")]
    C.means(cohorts, ["group", "model", "rule", "cohort"], value, out / "cohorts_means.tsv")
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
