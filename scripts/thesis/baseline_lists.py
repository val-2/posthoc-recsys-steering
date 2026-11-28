"""Top-20 lists of the model without intervention and the validation check of every checkpoint.

For every checkpoint of the manifest, validation and test phases: FP32 scores of the user and item
embeddings, train items masked (train and validation items in the test phase), top-20 items. The
validation nDCG@10 of these lists (WarpRec nDCGRendle2020, FP64) is compared with the value stored
when the checkpoint was selected: tolerance 1e-12 for the softmax checkpoints, validated with the
same function, and 1e-5 for the BPR ones, whose trainers validate with their own code. Checkpoints
without a stored value are listed with an empty error. No training; the test labels only define
the users of the test phase.

The other blocks read these lists from the same run directory when they exist, otherwise from the
paths of the manifest, and require their recomputed baseline lists to be equal.

Outputs: baseline_lists/<group>/<model>/s<seed>/selected_rankings.npz (validation_baseline,
test_baseline) and baseline_lists/validation_check.tsv.

    python -m scripts.thesis.baseline_lists --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "baseline_lists"
TOLERANCE = {"softmax": 1e-12, "bpr": 1e-5}


@torch.no_grad()
def baseline(context, job):
    frames, train = C.load_split(context, job["group"])
    users, items = C.load_embeddings(context, job)
    C.geometry.validate_vectors(users, items, train, job["tau"])
    assert tuple(users.shape[:1]) + tuple(items.shape[:1]) == tuple(context.dataset(job["group"])["shape"])
    lists, ndcg = {}, None
    for phase in ("validation", "test"):
        observed = train if phase == "validation" else train + C.matrix(frames["validation"], train.shape)
        target = C.matrix(frames[phase], train.shape)
        assert not observed.multiply(target).nnz
        ranks = np.empty((len(users), 20), dtype=np.int32)
        for begin in range(0, len(users), 128):
            scores = users[begin:begin + 128] @ items.T
            C.geometry.mask_scores(scores, observed, begin)
            top = scores.topk(20)
            assert top.values.isfinite().all()
            ranks[begin:begin + len(scores)] = top.indices.numpy()
        lists[f"{phase}_baseline"] = ranks
        if phase == "validation":
            counts = np.diff(target.indptr)
            ids = np.flatnonzero(counts)
            ideal = torch.from_numpy((np.arange(10)[None, :] < counts[ids, None]).astype(np.float64))
            hits = torch.from_numpy(target[ids[:, None], ranks[ids, :10]].toarray().astype(np.float64))
            metric = C.nDCGRendle2020(k=10, num_users=len(users)).set_dtype(torch.float64)
            ndcg = float(metric.compute_scores(preds=hits, target=ideal, top_k_rel=hits).numpy().mean())
    directory = context.block(BLOCK) / job["group"] / job["model"] / f"s{job['seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "selected_rankings.npz", **lists)
    stored = job.get("validation_ndcg")
    error = None if stored is None else abs(ndcg - stored)
    if error is not None and error > TOLERANCE[job["loss"]]:
        raise AssertionError(f"validation nDCG differs from the stored one: {job} error {error}")
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return dict(**C.job_key(job), loss=job["loss"], validation_ndcg_stored=stored,
                validation_ndcg_recomputed=ndcg, validation_ndcg_error=error)


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.DataFrame(C.run_jobs(baseline, context, jobs, args.workers))
    assert len(frame) == len(jobs)
    C.write_tsv(frame, out / "validation_check.tsv")
    print(frame.to_string(), flush=True)


if __name__ == "__main__":
    main()
