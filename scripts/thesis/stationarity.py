"""Stationarity gap of MF-softmax: checkpoint selected on validation vs last epoch (tab:stazionarieta).

Is the gap from r = tau * rho * p explained by checkpoint selection (best validation epoch far
from the end of training) or by training that has not converged yet? For every MF-softmax
checkpoint, the selected weights (`checkpoint`, epoch `best_epoch`) and the weights of the last
epoch (`last_checkpoint`, epoch `last_epoch`) go through `residual_stationarity.diagnostics`:
median angle between the residual and the stationarity direction, and median epsilon. Training
loss and validation nDCG@10 at both epochs come from the training log of the manifest. No
training, no test target: only train histories and saved weights.

Outputs: stationarity/per_seed.tsv and summary.tsv.

    python -m scripts.thesis.stationarity --run RUN [--datasets ...]
"""
import numpy as np
import torch

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "stationarity"


@torch.no_grad()
def evaluate(context, job):
    _, train = C.load_split(context, job["group"], phases=("train",))
    training = pd.read_csv(context.path(job["training_log"]), sep="\t").set_index("epoch")
    assert training.index.max() == job["last_epoch"]
    assert abs(training.loc[job["best_epoch"], "nDCG_binary"] - job["validation_ndcg"]) <= 1e-15
    rows = []
    for name, key, epoch in (("best", "checkpoint", job["best_epoch"]), ("last", "last_checkpoint", job["last_epoch"])):
        state = torch.load(context.path(job[key]), map_location="cpu", weights_only=False)
        assert all(p["weight_decay"] == 0 for p in state["optimizer"]["param_groups"])
        users, items = C.load_embeddings(context, job, key)
        d = C.geometry.diagnostics(users, items, train, job["tau"], job["rho"])
        rows.append(dict(group=job["group"], seed=job["seed"], checkpoint=name, epoch=epoch,
                         training_loss=float(training.loc[epoch, "training_loss"]),
                         validation_ndcg=float(training.loc[epoch, "nDCG_binary"]),
                         angle_deg=float(np.degrees(np.arccos(np.clip(d.cosine.median(), -1, 1)))),
                         epsilon=float(d.epsilon.median())))
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return rows


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK, models=("mf_softmax",))
    frame = pd.DataFrame([r for rows in C.run_jobs(evaluate, context, jobs, args.workers) for r in rows])
    assert len(frame) == 2 * len(jobs)
    C.write_tsv(frame, out / "per_seed.tsv")
    summary = frame.groupby(["group", "checkpoint"]).agg(
        epoch=("epoch", "mean"), training_loss=("training_loss", "mean"),
        validation_ndcg=("validation_ndcg", "mean"), angle_deg=("angle_deg", "mean"),
        epsilon=("epsilon", "mean"), epsilon_sd=("epsilon", "std")).reset_index()
    C.write_tsv(summary, out / "summary.tsv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
