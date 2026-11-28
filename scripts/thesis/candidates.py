"""Residual R3 (t = 1) with 500 candidates instead of 200 (section 5.4.4), validation and test.

Only the candidate set changes: C_u are the top M eligible items by original score, and sigma_u
and m_u are computed on them (t = 1). History, step and the dense alpha grid are those of R3; the
final list is ranked over all eligible items. M = 200 is stored as the reference and must equal
the dense grid. Phases as in `temperature`. nDCG@10 and APLT@10 with the WarpRec metric classes
and the share of replaced top-10 items. No selection.

Input from the same run: dense_grid/curves_per_seed.tsv.
Outputs: candidates/curves_per_seed.tsv, curves_means.tsv.

    python -m scripts.thesis.candidates --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "candidates"
CANDIDATES = (200, 500)


@torch.no_grad()
def curves(context, job, phase):
    case = C.Case(context, job, phase)
    grid = C.RESIDUAL_GRID
    eligible_counts = case.items.shape[0] - np.diff(case.observed.tocsr().indptr)
    assert eligible_counts.min() >= max(CANDIDATES), (phase, int(eligible_counts.min()))
    lists = {(m, a): np.empty((case.n_users, 10), dtype=np.int32) for m in CANDIDATES for a in grid}
    # Case.blocks() fixes 200 candidates, so the batches are built here.
    for begin in range(0, case.n_users, 128):
        u = case.users[begin:begin + 128]
        ids = np.arange(begin, begin + len(u))
        eligible = u @ case.items.T
        C.geometry.mask_scores(eligible, case.observed, begin)
        baseline = eligible.topk(20).indices
        np.testing.assert_array_equal(baseline.numpy(), case.baseline_reference[ids])
        for m in CANDIDATES:
            top = eligible.topk(m)  # separate calls: topk(500)[:200] may order ties differently
            assert top.values.isfinite().all(), (phase, m)
            direction = case.profile[ids] - C.candidate_mean(top.values, case.items[top.indices], 1.0)
            delta = C.geometry.unit_step(direction, u) @ case.items.T
            for a in grid:
                value = baseline[:, :10] if a == 0 else (eligible + a * delta).topk(20).indices[:, :10]
                lists[(m, a)][ids] = value.numpy()
    base = lists[(200, 0.0)]
    rows = []
    for (m, a), value in lists.items():
        C.check_lists(case, value)
        rows.append(dict(**C.job_key(job), phase=phase, candidates=m, alpha=a, **case.fast_metrics(value),
                         replaced_share=C.replaced_share(case, value, base), users=len(case.valid)))
    frame = pd.DataFrame(rows)
    ref = C.dense_rows(context, job, phase).set_index("alpha")
    r200 = frame[frame.candidates.eq(200)].set_index("alpha")
    assert len(ref) == len(r200) == len(grid)
    metrics = ["nDCG_binary", "APLT"]
    error = float(np.max(np.abs(r200[metrics].to_numpy() - ref.loc[r200.index, metrics].to_numpy())))
    assert error <= 1e-12, (phase, error)
    return frame


def evaluate(context, job):
    frame = pd.concat([curves(context, job, phase) for phase in ("validation", "test")], ignore_index=True)
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return frame


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.concat(C.run_jobs(evaluate, context, jobs, args.workers), ignore_index=True)
    assert len(frame) == 2 * len(jobs) * len(CANDIDATES) * len(C.RESIDUAL_GRID)
    C.write_tsv(frame, out / "curves_per_seed.tsv")
    C.means(frame, ["group", "model", "phase", "candidates", "alpha"], ["nDCG_binary", "APLT", "replaced_share"],
            out / "curves_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
