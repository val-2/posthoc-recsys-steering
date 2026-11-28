"""Personal total variation (TV) of R0-R3 along the dense grid, test phase, global and per cohort.

The TV of chapter 4: items sorted by decreasing training count (ties by item index) in ten equal
deciles, H_d = share of the user's training history in decile d, R_d = share of the top-10 list in
decile d, TV = 1/2 sum_d |H_d - R_d|, averaged over the users with a test interaction. Deciles and
cohorts reuse popularity_deciles and user_profile_groups of
scripts/analysis/run_popularity_decile_exposure.py.

Input from the same run: list_changes/replaced_per_seed.tsv (same users).
Outputs: calibration_tv/tv_per_seed, tv_cohorts_per_seed, tv_means, tv_cohorts_means (TSV).

    python -m scripts.thesis.calibration_tv --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "calibration_tv"


def calibration(context, job):
    frames, train = C.load_split(context, job["group"])
    target = C.matrix(frames["test"], train.shape)
    valid = np.flatnonzero(np.diff(target.indptr))
    counts = np.asarray(train.sum(0)).ravel().astype(np.int64)
    deciles, _ = C.groups.popularity_deciles(counts)  # 1 = most popular
    history = np.zeros((train.shape[0], 10))
    np.add.at(history, (frames["train"].uidx.to_numpy(), deciles[frames["train"].iidx.to_numpy()] - 1), 1)
    assert (history.sum(1)[valid] > 0).all()
    history = history / history.sum(1, keepdims=True)
    tail = np.zeros(len(counts), dtype=bool)
    tail[context.dataset(job["group"])["partition"]["tail"]] = True
    profiles = C.groups.user_profile_groups(frames["train"], counts, valid, tail)
    np.testing.assert_array_equal(profiles.user_index.to_numpy(), valid)
    cohort_of = profiles.user_group.to_numpy()
    decile_t = torch.from_numpy(deciles - 1)
    points = C.grid_points()
    tv = np.full((len(points), train.shape[0]), np.nan)
    for ids, base10, lists in C.residual_test_lists(context, job):
        h = torch.from_numpy(history[ids])
        for i, value in enumerate(lists):
            r = torch.nn.functional.one_hot(decile_t[value], 10).sum(1).double() / 10
            tv[i, ids] = (0.5 * (h - r).abs().sum(1)).numpy()
    assert np.isfinite(tv[:, valid]).all() and tv[:, valid].min() >= 0 and tv[:, valid].max() <= 1 + 1e-12
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    rows, cohort_rows = [], []
    for i, (m, a) in enumerate(points):
        key = dict(**C.job_key(job), method=m, alpha=a)
        values = tv[i, valid]
        rows.append(key | dict(tv=float(values.mean()), users=len(valid)))
        for name in C.COHORTS:
            mask = cohort_of == name
            cohort_rows.append(key | dict(cohort=name, tv=float(values[mask].mean()), users=int(mask.sum())))
    return rows, cohort_rows, profiles[["user_index", "user_group"]].assign(group=job["group"])


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    results = C.run_jobs(calibration, context, jobs, args.workers)
    frame = pd.DataFrame([r for rows, _, _ in results for r in rows])
    cohorts = pd.DataFrame([r for _, rows, _ in results for r in rows])
    assert len(frame) == len(jobs) * sum(map(len, C.GRIDS.values())) and len(cohorts) == 3 * len(frame)
    assert frame.tv.between(0, 1).all()
    # Alpha 0 is the model without intervention: identical for the four variants.
    zero = frame[frame.alpha.eq(0)].groupby(["group", "model", "seed"]).tv
    assert zero.nunique().eq(1).all() and zero.size().eq(4).all()
    # Same users as the replaced-share analysis.
    replaced = C.read_tsv(context.upstream("list_changes", "replaced_per_seed.tsv"))
    check = frame.merge(replaced, on=["group", "model", "seed", "method", "alpha"], validate="one_to_one",
                        suffixes=("", "_replaced"))
    assert len(check) == len(frame) and check.users.eq(check.users_replaced).all()
    # Cohorts depend only on the dataset: same users for every model and seed.
    labels = pd.concat([p for _, _, p in results])
    assert labels.groupby(["group", "user_index"]).user_group.nunique().eq(1).all()
    C.write_tsv(frame, out / "tv_per_seed.tsv")
    C.write_tsv(cohorts, out / "tv_cohorts_per_seed.tsv")
    C.means(frame, ["group", "model", "method", "alpha"], ["tv"], out / "tv_means.tsv")
    C.means(cohorts, ["group", "model", "cohort", "method", "alpha"], ["tv"], out / "tv_cohorts_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
