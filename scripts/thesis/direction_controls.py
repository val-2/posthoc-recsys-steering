"""Direction controls of the residual (section 5.4.4), test phase.

Each control replaces r_u = h_u - m_u with a direction d_u and keeps the step
p_u + alpha ||p_u|| d_u / ||d_u||, the dense alpha grid of the residual, the same 200 candidates
and the candidate mean m_u of R3 (t = 1):
  history            d_u = h_u
  neg_candidates     d_u = -m_u
  history_catalog    d_u = h_u - qbar, qbar the mean of all item vectors
  permuted_k         d_u = h_pi(u) - m_u, pi a random permutation of the users (5 seeds)
  mean_history       d_u = hbar - m_u, hbar the mean of the history centroids of all users
  residual           d_u = h_u - m_u (R3, must equal the dense grid)
nDCG@10 and APLT@10 with the WarpRec metric classes and the share of replaced items. No selection.

Input from the same run: dense_grid/curves_per_seed.tsv.
Outputs: direction_controls/curves_per_seed.tsv, curves_means.tsv (the five permutations are
averaged within each checkpoint first, then over the seeds).

    python -m scripts.thesis.direction_controls --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "direction_controls"
# 271828 is the permutation seed of the ablation in run_posthoc_discovery.py; four more follow it.
PERMUTATION_SEEDS = (271828, 271829, 271830, 271831, 271832)
DIRECTIONS = ["residual", "history", "neg_candidates", "history_catalog", "mean_history"] + [
    f"permuted_{s}" for s in PERMUTATION_SEEDS]


@torch.no_grad()
def evaluate(context, job):
    case = C.Case(context, job)
    grid = C.RESIDUAL_GRID
    catalog = case.items.mean(0)
    mean_history = case.profile.mean(0)
    permutations = {s: torch.from_numpy(np.random.default_rng(s).permutation(case.n_users)) for s in PERMUTATION_SEEDS}
    lists = {(d, a): np.empty((case.n_users, 10), dtype=np.int32) for d in DIRECTIONS for a in grid}
    for begin, ids, u, eligible, top, baseline in case.blocks():
        m = C.candidate_mean(top.values, case.items[top.indices], 1.0)
        h = case.profile[ids]
        directions = {"residual": h - m, "history": h, "neg_candidates": -m, "history_catalog": h - catalog,
                      "mean_history": mean_history - m}
        for s, perm in permutations.items():
            directions[f"permuted_{s}"] = case.profile[perm[torch.from_numpy(ids)]] - m
        for d, value in directions.items():
            delta = C.geometry.unit_step(value, u) @ case.items.T
            for a in grid:
                out = baseline[:, :10] if a == 0 else (eligible + a * delta).topk(20).indices[:, :10]
                lists[(d, a)][ids] = out.numpy()
    base = lists[("residual", 0.0)]
    np.testing.assert_array_equal(base, case.baseline_reference[:, :10])
    rows = []
    for (d, a), value in lists.items():
        C.check_lists(case, value)
        rows.append(dict(**C.job_key(job), direction=d, alpha=a, **case.fast_metrics(value),
                         replaced_share=C.replaced_share(case, value, base), users=len(case.valid)))
    frame = pd.DataFrame(rows)
    ref = C.dense_rows(context, job).set_index("alpha")
    res = frame[frame.direction.eq("residual")].set_index("alpha")
    metrics = ["nDCG_binary", "APLT"]
    error = float(np.max(np.abs(res[metrics].to_numpy() - ref.loc[res.index, metrics].to_numpy())))
    assert error <= 1e-12, error
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return frame


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.concat(C.run_jobs(evaluate, context, jobs, args.workers), ignore_index=True)
    assert len(frame) == len(jobs) * len(DIRECTIONS) * len(C.RESIDUAL_GRID)
    C.write_tsv(frame, out / "curves_per_seed.tsv")
    values = ["nDCG_binary", "APLT", "replaced_share"]
    frame["control"] = frame.direction.where(~frame.direction.str.startswith("permuted_"), "permuted")
    per_seed = frame.groupby(["group", "model", "seed", "control", "alpha"], as_index=False)[values].mean()
    C.means(per_seed, ["group", "model", "control", "alpha"], values, out / "curves_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
