"""Per-user changes of list, personal TV and nDCG@10 at the selected points (sec. 5.2).

Same lists, cohorts and personal TV as `selection_cohorts`, at the strengths of its selection
table (two rules, t = 1, test phase); nothing is selected here. For every checkpoint x rule x
cohort (niche, intermediate, mainstream, all):
- list_changed: share of users whose top-10 differs, as a set, from the one without intervention;
- tv_down/same/up: share with personal TV lower/equal/higher than without intervention
  (|difference| <= TOL counts as equal), also among the users with a changed list (*_changed);
- ndcg_up/same/down (exact comparison) and ndcg_zero_both (nDCG@10 = 0 before and after);
- tv_baseline, tv_residual: mean personal TV.

Why the TV can stay equal when the list changes (tv_same_deciles.tsv, runs with alpha > 0 only):
the users with equal TV are split into list unchanged (unchanged), list changed with the same item
counts per popularity decile (samedec), and list changed with different counts whose changes offset
each other in the TV sum (otherdec).

Inputs from the same run: selection_cohorts/selection_per_seed.tsv, cohorts_per_seed.tsv,
global_per_seed.tsv and calibration_tv/tv_per_seed.tsv (all must agree with the values here).
Outputs: user_shares/user_shares_per_seed.tsv, user_shares_means.tsv, tv_same_deciles.tsv.

    python -m scripts.thesis.user_shares --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "user_shares"
TOL = 1e-12


def shares(before, after, prefix, sign_tol):
    diff = after - before
    return {f"{prefix}_down": float((diff < -sign_tol).mean()) if len(diff) else np.nan,
            f"{prefix}_same": float((np.abs(diff) <= sign_tol).mean()) if len(diff) else np.nan,
            f"{prefix}_up": float((diff > sign_tol).mean()) if len(diff) else np.nan}


@torch.no_grad()
def evaluate(context, job):
    def upstream(block, name):
        return C.select(C.read_tsv(context.upstream(block, name)), job)

    chosen = upstream("selection_cohorts", "selection_per_seed.tsv").set_index("rule").alpha
    assert len(chosen) == 2
    alphas = sorted(set(chosen.astype(float)) - {0.0})
    case = C.Case(context, job)
    lists = {a: np.empty((case.n_users, 10), dtype=np.int32) for a in [0.0] + alphas}
    for begin, ids, u, eligible, top, baseline in case.blocks():
        lists[0.0][ids] = baseline[:, :10].numpy()
        delta = case.residual_delta(ids, u, top, 1.0)
        for a in alphas:
            lists[a][ids] = (eligible + a * delta).topk(20).indices[:, :10].numpy()
    for value in lists.values():
        C.check_lists(case, value)
    profiles = case.cohorts()
    deciles, _ = C.groups.popularity_deciles(case.counts_np)
    train = case.frames["train"]
    history = np.zeros((case.n_users, 10))
    np.add.at(history, (train.uidx.to_numpy(), deciles[train.iidx.to_numpy()] - 1), 1)
    history = history / history.sum(1, keepdims=True)

    def decile_counts(value):
        out = np.zeros((case.n_users, 10))
        np.add.at(out, (np.repeat(np.arange(case.n_users), 10), deciles[value.ravel()] - 1), 1)
        return out

    counts = {a: decile_counts(value) for a, value in lists.items()}
    tv_all = {a: 0.5 * np.abs(history - c / 10).sum(1) for a, c in counts.items()}
    evaluator = case.evaluator(cohorts=profiles)
    per_user, glob = {}, {}
    for a, value in lists.items():
        frame, users = evaluator.evaluate(value, return_users=True)
        glob[a] = float(frame.set_index("cohort").loc["all", "nDCG_binary"])
        per_user[a] = users.set_index("user_index").nDCG_binary.reindex(case.valid).to_numpy()
        assert np.isfinite(per_user[a]).all()
    labels = profiles.set_index("user_index").user_group.reindex(case.valid).to_numpy()
    assert set(labels) == set(C.COHORTS)
    tv_values = {a: tv[case.valid] for a, tv in tv_all.items()}
    changed = {a: np.array([set(x) != set(y) for x, y in zip(lists[a][case.valid], lists[0.0][case.valid])])
               for a in lists}
    cohort_ref = upstream("selection_cohorts", "cohorts_per_seed.tsv").set_index(["rule", "cohort"])
    global_ref = upstream("selection_cohorts", "global_per_seed.tsv").set_index(["rule", "config"])
    calibration = upstream("calibration_tv", "tv_per_seed.tsv")
    calibration = calibration[calibration.method.eq("R3")].set_index("alpha")
    key = C.job_key(job)
    rows, same_rows = [], []
    for rule, a in chosen.items():
        a = float(a)
        for name in C.COHORTS + ["all"]:
            mask = np.ones(len(labels), dtype=bool) if name == "all" else labels == name
            nb, na = per_user[0.0][mask], per_user[a][mask]
            tb, ta = tv_values[0.0][mask], tv_values[a][mask]
            ch = changed[a][mask]
            row = dict(**key, rule=rule, alpha=a, cohort=name,
                       users=int(mask.sum()), list_changed=float(ch.mean()), changed_users=int(ch.sum()),
                       **shares(tb, ta, "tv", TOL),
                       **{f"{k}_changed": v for k, v in shares(tb[ch], ta[ch], "tv", TOL).items()},
                       ndcg_up=float((na > nb).mean()), ndcg_same=float((na == nb).mean()),
                       ndcg_down=float((na < nb).mean()), ndcg_zero_both=float(((nb == 0) & (na == 0)).mean()),
                       nDCG_baseline=float(nb.mean()), nDCG_residual=float(na.mean()),
                       tv_baseline=float(tb.mean()), tv_residual=float(ta.mean()))
            assert abs(row["tv_down"] + row["tv_same"] + row["tv_up"] - 1) <= 1e-12, (rule, name)
            if ch.any():
                assert abs(row["tv_down_changed"] + row["tv_same_changed"] + row["tv_up_changed"] - 1) <= 1e-12
            assert np.all(np.abs(ta[~ch] - tb[~ch]) <= TOL)  # same set, same TV
            if a == 0:
                assert row["list_changed"] == 0 and row["tv_same"] == 1 and row["ndcg_same"] == 1, (rule, name)
            if name == "all":
                for label, point, value in (("baseline", 0.0, row["nDCG_baseline"]), ("residual", a, row["nDCG_residual"])):
                    assert abs(value - global_ref.loc[(rule, label), "nDCG_binary"]) <= 1e-12, (rule, label)
                    assert abs(value - glob[point]) <= 1e-12, (rule, label)
                for point, value in ((0.0, row["tv_baseline"]), (a, row["tv_residual"])):
                    c = calibration.loc[point]
                    assert int(c.users) == row["users"] and abs(c.tv - value) <= 1e-12, (rule, point)
            else:
                ref = cohort_ref.loc[(rule, name)]
                assert int(ref.users) == row["users"] and float(ref.alpha) == a
                for mine, theirs in (("ndcg_up", "share_up"), ("ndcg_same", "share_same"), ("ndcg_down", "share_down"),
                                     ("tv_baseline", "tv_baseline"), ("tv_residual", "tv_residual"),
                                     ("nDCG_baseline", "nDCG_baseline"), ("nDCG_residual", "nDCG_residual")):
                    assert abs(row[mine] - ref[theirs]) <= 1e-12, (rule, name, mine)
                if a > 0:
                    # Equal TV with a changed list: same decile counts or offsetting changes.
                    same = (np.abs(tv_all[a] - tv_all[0.0]) <= TOL)[case.valid][mask]
                    equal = (counts[a] == counts[0.0]).all(1)[case.valid][mask]
                    n = mask.sum()
                    same_rows.append(dict(**key, rule=rule, cohort=name, users=int(n), same=float(same.sum() / n),
                                          unchanged=float((~ch).sum() / n), samedec=float((ch & same & equal).sum() / n),
                                          otherdec=float((ch & same & ~equal).sum() / n)))
                    assert abs(same_rows[-1]["same"] - row["tv_same"]) <= 1e-12
                    assert abs(same_rows[-1]["unchanged"] - (1 - row["list_changed"])) <= 1e-12
            rows.append(row)
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return rows, same_rows


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    results = C.run_jobs(evaluate, context, jobs, args.workers)
    frame = pd.DataFrame([r for rows, _ in results for r in rows])
    assert len(frame) == len(jobs) * 2 * 4
    C.write_tsv(frame, out / "user_shares_per_seed.tsv")
    value = [c for c in frame.columns if c not in ("group", "model", "seed", "rule", "cohort", "users", "changed_users")]
    # *_changed columns: mean over the seeds that have at least one changed user (NaN otherwise).
    C.means(frame, ["group", "model", "rule", "cohort"], value, out / "user_shares_means.tsv")
    same = pd.DataFrame([r for _, rows in results for r in rows],
                        columns=["group", "model", "seed", "rule", "cohort", "users", "same", "unchanged", "samedec", "otherdec"])
    C.write_tsv(same, out / "tv_same_deciles.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
