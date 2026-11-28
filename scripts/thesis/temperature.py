"""Residual curves for each temperature multiplier t (section 5.4.3), validation and test.

t in {0.5, 1, 1.5, 2, 2.5, 3, 4} and uniform weights (the limit t -> infinity), on the same 200
candidates, history and step as R3; only the direction changes. Dense alpha grid of the residual
(`cases.RESIDUAL_GRID`). nDCG@10 and APLT@10 with the WarpRec metric classes and the share of
replaced top-10 items. No selection: the validation rows are only stored. Validation: train items
excluded, validation target; test: train and validation excluded, test target; history from train
in both. t = 1 is R3 and must equal the dense grid in both phases and the replaced share of
list_changes on test.

Inputs from the same run: dense_grid/curves_per_seed.tsv, list_changes/replaced_per_seed.tsv.
Outputs: temperature/curves_per_seed.tsv, curves_means.tsv.

    python -m scripts.thesis.temperature --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "temperature"
MULTIPLIERS = {"0.5": 0.5, "1": 1.0, "1.5": 1.5, "2": 2.0, "2.5": 2.5, "3": 3.0, "4": 4.0, "uniform": None}


@torch.no_grad()
def curves(context, job, phase):
    case = C.Case(context, job, phase)
    grid = C.RESIDUAL_GRID
    lists = {(t, a): np.empty((case.n_users, 10), dtype=np.int32) for t in MULTIPLIERS for a in grid}
    for begin, ids, u, eligible, top, baseline in case.blocks():
        q = case.items[top.indices]
        for t, multiplier in MULTIPLIERS.items():
            direction = case.profile[ids] - C.candidate_mean(top.values, q, multiplier)
            delta = C.geometry.unit_step(direction, u) @ case.items.T
            for a in grid:
                value = baseline[:, :10] if a == 0 else (eligible + a * delta).topk(20).indices[:, :10]
                lists[(t, a)][ids] = value.numpy()
    base = lists[("1", 0.0)]
    np.testing.assert_array_equal(base, case.baseline_reference[:, :10])
    rows = []
    for (t, a), value in lists.items():
        C.check_lists(case, value)
        rows.append(dict(**C.job_key(job), phase=phase, t=t, alpha=a, **case.fast_metrics(value),
                         replaced_share=C.replaced_share(case, value, base), users=len(case.valid)))
    frame = pd.DataFrame(rows)
    # t = 1 is R3: same nDCG and APLT as the dense grid.
    ref = C.dense_rows(context, job, phase).set_index("alpha")
    one = frame[frame.t.eq("1")].set_index("alpha")
    assert len(ref) == len(one) == len(grid)
    metrics = ["nDCG_binary", "APLT"]
    error = float(np.max(np.abs(one[metrics].to_numpy() - ref.loc[one.index, metrics].to_numpy())))
    assert error <= 1e-12, (phase, error)
    if phase == "test":
        changes = C.select(C.read_tsv(context.upstream("list_changes", "replaced_per_seed.tsv")), job)
        changes = changes[changes.method.eq("R3")].set_index("alpha")
        replaced_error = float(np.max(np.abs(one.replaced_share - changes.loc[one.index, "replaced_share"])))
        assert replaced_error <= 1e-12, replaced_error
    return frame


def evaluate(context, job):
    frame = pd.concat([curves(context, job, phase) for phase in ("validation", "test")], ignore_index=True)
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return frame


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.concat(C.run_jobs(evaluate, context, jobs, args.workers), ignore_index=True)
    assert len(frame) == 2 * len(jobs) * len(MULTIPLIERS) * len(C.RESIDUAL_GRID)
    C.write_tsv(frame, out / "curves_per_seed.tsv")
    C.means(frame, ["group", "model", "phase", "t", "alpha"], ["nDCG_binary", "APLT", "replaced_share"],
            out / "curves_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
