"""Share of top-10 items replaced by R0-R3 along the dense grid, test phase.

For every user with a test target, the replaced share is the number of items of the top-10 list
of the model without intervention that leave the list, divided by 10: a change of order alone
counts as zero. Averaged over the users with a test target.

Outputs: list_changes/replaced_per_seed.tsv and replaced_means.tsv.

    python -m scripts.thesis.list_changes --run RUN [--datasets ...]
"""
import numpy as np

from scripts.thesis import cases as C

BLOCK = "list_changes"


def test_users(context, group):
    """Users with at least one test interaction."""
    frames, train = C.load_split(context, group)
    return np.flatnonzero(np.diff(C.matrix(frames["test"], train.shape).indptr))


def replaced(context, job):
    valid = test_users(context, job["group"])
    points = C.grid_points()
    share = np.zeros((len(points), context.dataset(job["group"])["shape"][0]))
    for ids, base10, lists in C.residual_test_lists(context, job):
        for i, value in enumerate(lists):
            kept = (value[:, :, None] == base10[:, None, :]).any(-1).sum(1).numpy()
            share[i, ids] = (10 - kept) / 10
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return [dict(**C.job_key(job), method=m, alpha=a, replaced_share=float(share[i, valid].mean()), users=len(valid))
            for i, (m, a) in enumerate(points)]


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = C.pd.DataFrame([r for rows in C.run_jobs(replaced, context, jobs, args.workers) for r in rows])
    assert len(frame) == len(jobs) * sum(map(len, C.GRIDS.values()))
    assert frame[frame.alpha.eq(0)].replaced_share.eq(0).all()
    C.write_tsv(frame, out / "replaced_per_seed.tsv")
    C.means(frame, ["group", "model", "method", "alpha"], ["replaced_share"], out / "replaced_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
