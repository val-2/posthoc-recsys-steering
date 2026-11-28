"""Dense grid of the residual variants R0-R3: nDCG@10 and APLT@10 along the strength alpha.

For every checkpoint, validation and test phases: the four residual variants of chapter 4
(R0-R3, `residual_stationarity.residual_block`) at every strength of `cases.GRIDS`. FP32 scoring,
FP64 WarpRec metric classes, metrics averaged over the users with a target in the phase. The
lists of the model without intervention (alpha = 0) must equal the saved ones. No ranking is saved.

Output: dense_grid/curves_per_seed.tsv.

    python -m scripts.thesis.dense_grid --run RUN [--datasets ...]
"""
import numpy as np
from scipy import sparse
import torch

from scripts.thesis import cases as C

BLOCK = "dense_grid"


@torch.no_grad()
def evaluate(context, job):
    frames, train = C.load_split(context, job["group"])
    users, items = C.load_embeddings(context, job)
    C.geometry.validate_vectors(users, items, train, job["tau"])
    profile = C.geometry.history_mean(train, items)
    tail = torch.tensor(context.dataset(job["group"])["partition"]["tail"], dtype=torch.long)
    rows = []
    points = [(m, a) for m in C.geometry.VARIANTS for a in C.GRIDS[m]]
    for phase in ("validation", "test"):
        observed = train if phase == "validation" else train + C.matrix(frames["validation"], train.shape)
        target = C.matrix(frames[phase], train.shape)
        assert not observed.multiply(target).nnz
        counts = np.diff(target.indptr)
        valid = np.flatnonzero(counts)
        scores_by_point = np.zeros((len(points), len(users), 2), dtype=np.float64)
        ndcg = C.nDCGRendle2020(k=10, num_users=len(users)).set_dtype(torch.float64)
        aplt = C.APLT(k=10, num_users=len(users),
                      item_interactions=torch.from_numpy(np.asarray(train.sum(0)).ravel()).double()).set_dtype(torch.float64)
        aplt.long_tail = tail.clone()
        reference = C.baseline_lists(context, job, phase)
        for begin in range(0, len(users), 128):
            u = users[begin:begin + 128]
            ids = np.arange(begin, begin + len(u))
            selected = counts[ids] > 0
            selected_ids = ids[selected]
            eligible, residuals = C.geometry.residual_block(u, items, profile[ids], observed, begin, job["tau"])
            baseline = eligible.topk(20).indices
            np.testing.assert_array_equal(baseline.numpy(), reference[ids])
            ideal = torch.from_numpy((np.arange(10)[None, :] < counts[selected_ids, None]).astype(np.float64))
            deltas = {m: C.geometry.unit_step(r, u) @ items.T for m, r in residuals.items()}
            for i, (method, alpha) in enumerate(points):
                ranks = baseline if alpha == 0 else (eligible + alpha * deltas[method]).topk(20).indices
                lists = ranks.numpy()[selected, :10]
                assert float(observed[selected_ids[:, None], lists].sum()) == 0
                if not len(selected_ids):
                    continue
                lookup = target[selected_ids[:, None], lists]
                hits = torch.from_numpy((lookup.toarray() if sparse.issparse(lookup)
                                         else np.asarray(lookup)).astype(np.float64))
                blocks = {"top_10_indices": torch.from_numpy(lists), "top_10_values": torch.zeros_like(hits)}
                scores_by_point[i, selected_ids, 0] = ndcg.compute_scores(preds=hits, target=ideal, top_k_rel=hits).numpy()
                scores_by_point[i, selected_ids, 1] = aplt.compute_scores(
                    preds=hits, target=ideal, top_k_rel=hits, **blocks).numpy()
        for (method, alpha), values in zip(points, scores_by_point):
            value = values[valid].mean(0)
            assert np.isfinite(value).all()
            rows.append(dict(**C.job_key(job), phase=phase, top_k=10, method=method, alpha=alpha,
                             **dict(zip(C.FAST_METRICS, value))))
        print("PHASE", job["group"], job["model"], job["seed"], phase, flush=True)
    return rows


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = C.pd.DataFrame([r for rows in C.run_jobs(evaluate, context, jobs, args.workers) for r in rows])
    assert len(frame) == len(jobs) * 2 * sum(map(len, C.GRIDS.values()))
    assert not frame.duplicated(C.KEYS).any()
    for method, grid in C.GRIDS.items():
        for _, group in frame[frame.method.eq(method)].groupby(C.KEYS[:5]):
            assert sorted(group.alpha) == grid
    C.write_tsv(frame, out / "curves_per_seed.tsv")
    C.means(frame, ["group", "model", "phase", "method", "alpha"], C.FAST_METRICS, out / "curves_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
