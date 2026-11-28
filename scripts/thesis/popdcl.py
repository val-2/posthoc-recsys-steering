"""PopDCL without steering on the final protocol, against the four models (sec. 5.3).

Evaluates the selected PopDCL checkpoints (best validation nDCG@10, five seeds per dataset) on the
test split, with the same evaluator, splits, partition, evaluated users and seen-item exclusion as
`curves`. PopDCL ranks by dot product (chapter 4, paragraph PopDCL; `PopDCL.predict`). No training.
The four models are read from `curves` (point without intervention and residual at the strength
chosen by `selection_cohorts`).

The PopDCL artifacts live under the root given by the manifest entry `popdcl` (`root`, `datasets`):
`plans.json` and `plan.json` (training plan), `groups/<dataset>/selection.json` (temperature chosen
on validation), `fits/<dataset>/<fit>/complete.json` (fit receipts; the checkpoint is
`runtime/workspace/<receipt path>/best.pt`) and `analysis/<dataset>/s<seed>/` (earlier evaluation:
`complete.json`, `baseline.tsv`; its lists, when kept, in the `analysis` folder of the training
workspace). Checks: temperature chosen on validation
only; hyperparameters of the table of chapter 4; checkpoint hashes; embeddings equal to the model
forward pass; validation nDCG@10 equal to the saved one and to the WarpRec evaluator; lists without
seen items; the same list and evaluation path reproduces the points without intervention of
`curves` (seed 42 of each model).

Inputs from the same run: curves/curves_per_seed.tsv, selection_cohorts/selection_per_seed.tsv and
global_per_seed.tsv.
Outputs: popdcl/popdcl_per_seed.tsv, popdcl_means.tsv, checks_per_seed.tsv, comparison_per_seed.tsv,
comparison.tsv.

    python -m scripts.thesis.popdcl --run RUN [--datasets ...]
"""

import numpy as np
import torch

from scripts.common import softmax_gpu_common as scg
from scripts.thesis import cases as C

pd = C.pd
BLOCK = "popdcl"
METRICS = list(C.adapter.METRICS)
SEEDS = C.SEEDS
# Table tab:iperparametri of chapter 4.
TEMPERATURE = {"ml100k_temporal": 0.09, "amazon_temporal": 0.22, "lastfm_provided": 0.27}
TABLE = {g: dict(embedding_size=64, learning_rate=1e-3, reg_weight=1e-5, n_layers=2, temperature=t)
         for g, t in TEMPERATURE.items()}
# Means of nDCG@10 and APLT@10 (five digits) of the first PopDCL evaluation; must not change.
HISTORICAL = {"ml100k_temporal": (0.11257, 0.03869), "lastfm_provided": (0.16278, 0.09086),
              "amazon_temporal": (0.03432, 0.05895)}


@torch.no_grad()
def test_lists(users, items, observed):
    """Top-10 lists as in `cases.Case.blocks` (dot product, seen items masked, topk(20)[:10])."""
    out = np.empty((len(users), 10), dtype=np.int32)
    for begin in range(0, len(users), 128):
        u = users[begin:begin + 128]
        eligible = u @ items.T
        C.geometry.mask_scores(eligible, observed, begin)
        top = eligible.topk(20)
        assert top.values.isfinite().all()
        out[begin:begin + len(u)] = top.indices[:, :10].numpy()
    return out


def six(frames, partition, lists, phase):
    kwargs = dict(validation=frames["validation"]) if phase == "test" else {}
    ev = C.adapter.WarpRecRankingEvaluator(frames["train"], frames[phase], partition=partition, **kwargs)
    r = ev.evaluate(lists)
    return r[r.cohort.eq("all")].iloc[0]


def check_selection(root, group):
    """Temperature chosen on validation only: 21 values, three finalists, three seeds."""
    rows = pd.DataFrame([C.read_json(p)["row"] for p in (root / "fits" / group).glob("*/complete.json")])
    first = rows[rows.seed.eq(42)]
    assert len(first) == 21
    top = first.nlargest(3, "validation_ndcg")["index"].tolist()
    mean = rows[rows.seed.isin([42, 123, 2026]) & rows["index"].isin(top)].groupby("index").validation_ndcg.agg(["mean", "count"])
    assert (mean["count"] == 3).all()
    chosen = C.read_json(root / "groups" / group / "selection.json")
    assert int(mean["mean"].idxmax()) == chosen["index"] and chosen["test_used"] is False
    assert chosen["temperature"] == TABLE[group]["temperature"]
    assert sorted(rows[rows["index"].eq(chosen["index"])].seed) == sorted(SEEDS)
    return chosen["index"]


def fit_folder(root, group, name, receipt):
    """Folder of one fit: fits/<dataset>/<fit>/ as run_popdcl_corrected writes it, or the archived copy
    of a run made in another workspace (runtime/workspace/<receipt path>)."""
    direct = root / "fits" / group / name
    return direct if (direct / "best.pt").exists() else root / "runtime/workspace" / receipt["row"]["path"]


@torch.no_grad()
def evaluate(context, task):
    from warprec.data.dataset import Dataset
    from warprec.recommenders.collaborative_filtering_recommender.graph_based.popdcl import PopDCL

    group, jobs = task["group"], task["jobs"]
    root = context.path(context.manifest["popdcl"]["root"])
    spec = context.dataset(group)
    plan = next(p for p in C.read_json(root / "plans.json") if p["group"] == group)
    recipe = C.read_json(root / "plan.json")["recipe"]
    # Same split files, catalogue and partition for PopDCL and the checkpoints of the four models.
    assert plan["inputs"] == spec["split_sha256"]
    assert plan["shape"] == spec["shape"] and plan["partition"] == spec["partition"]
    curves = C.read_tsv(context.upstream("curves", "curves_per_seed.tsv"))
    curves = curves[curves.group.eq(group)]
    frames, train = C.load_split(context, group)
    observed = train + C.matrix(frames["validation"], train.shape)
    target = C.matrix(frames["test"], train.shape)
    n_eval = int((np.diff(target.indptr) > 0).sum())
    assert set(curves.users) == {n_eval}
    index = check_selection(root, group)
    rename = lambda f: f[["uidx", "iidx", "rating"]].rename(columns={"uidx": "user_id", "iidx": "item_id"})  # noqa: E731
    data = Dataset(train_data=rename(frames["train"]), eval_data=rename(frames["validation"]),
                   rating_type="explicit", rating_label="rating", batch_size=256)
    validation = scg.validation_context(frames["validation"], train.shape, device="cpu")
    mask = scg.SeenItems(train, "cpu")
    rows, checks = [], []
    for seed in SEEDS:
        name = f"t{index:02d}_s{seed}"
        receipt = C.read_json(root / "fits" / group / name / "complete.json")
        fit = fit_folder(root, group, name, receipt)
        workspace = fit.parents[2]  # training workspace: fits/<dataset>/<fit>, analysis/<dataset>/s<seed>
        path = fit / "best.pt"
        digest = C.sha(path)
        assert receipt["passed"] and digest == receipt["files"]["best.pt"]
        analysis = C.read_json(root / "analysis" / group / f"s{seed}/complete.json")
        assert analysis["identity"]["checkpoint_sha256"] == digest
        state = torch.load(path, map_location="cpu", weights_only=False)
        for k, value in TABLE[group].items():
            assert state["params"][k] == value, (group, seed, k)
        assert state["params"]["batch_size"] == 2048 and recipe["epochs"] == 300 and recipe["patience"] == 60
        assert state["spec"]["seed"] == seed and state["spec"]["group"] == group
        assert int(state["state_dict"]["implementation_version"]) == 2
        model = PopDCL(state["params"], data.info(), data.train_set, seed=seed).to("cpu").eval()
        model.load_state_dict(state["state_dict"])
        users, items = state["users"], state["items"]
        assert users.shape == (train.shape[0], 64) and items.shape == (train.shape[1], 64)
        fu, fi = model.forward()
        torch.testing.assert_close(users, fu, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(items, fi[:model.n_items], rtol=1e-6, atol=1e-7)
        ids = torch.arange(32)  # predict() is the dot product of these vectors
        torch.testing.assert_close(model.predict(ids), users[ids] @ items.T, rtol=1e-6, atol=1e-7)
        val = scg.validation_ndcg(users, items, mask, validation)
        assert val == state["validation_ndcg"] == receipt["row"]["validation_ndcg"]
        val_eval = float(six(frames, spec["partition"], test_lists(users, items, train), "validation").nDCG_binary)
        assert abs(val_eval - val) <= 1e-12, (group, seed, val_eval, val)
        lists = test_lists(users, items, observed)
        assert (np.sort(lists, 1)[:, 1:] != np.sort(lists, 1)[:, :-1]).all()
        assert float(observed[np.repeat(np.arange(len(lists)), 10), lists.ravel()].sum()) == 0
        res = six(frames, spec["partition"], lists, "test")
        assert int(res.n_users) == n_eval
        old = C.read_tsv(root / "analysis" / group / f"s{seed}/baseline.tsv").set_index("top_k").loc[10]
        error = max(abs(float(res[m]) - float(old[m])) / max(abs(float(old[m])), 1e-300) for m in METRICS)
        archived = workspace / "analysis" / group / f"s{seed}/rankings.npz"
        equal = ""
        if archived.exists():
            assert C.sha(archived) == analysis["files"]["rankings.npz"]
            with np.load(archived) as z:
                equal = bool((z["baseline"][:, :10] == lists).all())
        rows.append(dict(group=group, model="popdcl", seed=seed, temperature=state["params"]["temperature"],
                         best_epoch=receipt["row"]["best_epoch"], last_epoch=receipt["row"]["last_epoch"],
                         validation_nDCG=val, **{m: float(res[m]) for m in METRICS}, users=int(res.n_users)))
        checks.append(dict(group=group, seed=seed, checkpoint=str(path.relative_to(context.artifacts)), sha256=digest,
                           validation_evaluator_error=abs(val_eval - val),
                           max_relative_error_vs_saved=error, lists_equal_saved=equal))
        print("DONE", group, seed, f"rel_err {error:.1e} lists_equal {equal}", flush=True)
    # The same list and evaluation path reproduces the points without intervention of `curves`.
    for job in jobs:
        if job["seed"] != 42:
            continue
        u, i = C.load_embeddings(context, job)
        r = six(frames, spec["partition"], test_lists(u, i, observed), "test")
        ref = C.select(curves, job)
        ref = ref[ref.method.eq("residual") & ref.param.eq(0)].iloc[0]
        for m in METRICS:
            np.testing.assert_allclose(float(r[m]), ref[m], rtol=1e-12, atol=0)
        print("PATH", group, job["model"], "equal to curves", flush=True)
    return rows, checks


def comparison(context, popdcl, jobs, groups, out):
    keys = pd.DataFrame([C.job_key(j) for j in jobs])
    b = C.read_tsv(context.upstream("curves", "curves_per_seed.tsv")).merge(keys)
    sel = C.read_tsv(context.upstream("selection_cohorts", "selection_per_seed.tsv")).merge(keys)
    glob = C.read_tsv(context.upstream("selection_cohorts", "global_per_seed.tsv")).merge(keys)
    res = b[b.method.eq("residual")]
    columns = ["group", "model", "seed", "config", "alpha"] + METRICS
    parts = [popdcl.assign(config="no_intervention", alpha=0.0)[columns]]
    neutral = res[res.param.eq(0)]
    assert len(neutral) == len(jobs)
    parts.append(neutral.assign(config="no_intervention", alpha=0.0)[columns])
    for rule in ("nDCG_rule", "APLT_rule"):
        s = sel[sel.rule.eq(rule)][["group", "model", "seed", "alpha"]]
        merged = s.merge(res, left_on=["group", "model", "seed", "alpha"], right_on=["group", "model", "seed", "param"])
        assert len(s) == len(merged) == len(jobs), "alpha outside the curves grid"
        parts.append(merged.assign(config=f"residual_{rule}")[columns])
        for config, frame in (("residual", merged), ("baseline", neutral)):
            g = glob[glob.rule.eq(rule)]
            assert set(g.config) == {"baseline", "residual"}
            g = g[g.config.eq(config)].merge(frame[["group", "model", "seed"] + METRICS], on=["group", "model", "seed"], suffixes=("_A", ""))
            assert len(g) == len(jobs)
            for m in METRICS:
                np.testing.assert_allclose(g[m], g[f"{m}_A"], rtol=1e-12, atol=1e-15)
    frame = pd.concat(parts, ignore_index=True)
    ref = popdcl.set_index(["group", "seed"])
    idx = pd.MultiIndex.from_frame(frame[["group", "seed"]])
    for m in ("nDCG_binary", "APLT"):
        frame[f"beats_{m}"] = frame[m].to_numpy() > ref[m].reindex(idx).to_numpy()
    frame["beats_both"] = frame.beats_nDCG_binary & frame.beats_APLT
    C.write_tsv(frame, out / "comparison_per_seed.tsv")
    table = frame.groupby(["group", "config", "model"], as_index=False).agg(
        **{m: (m, "mean") for m in METRICS}, alpha_mean=("alpha", "mean"), alpha_zero_seeds=("alpha", lambda a: int((a == 0).sum())),
        seeds_beating_popdcl_nDCG=("beats_nDCG_binary", "sum"), seeds_beating_popdcl_APLT=("beats_APLT", "sum"),
        seeds_beating_popdcl_both=("beats_both", "sum"))
    base = table[table.model.eq("popdcl")].set_index("group")
    for m, name in (("nDCG_binary", "nDCG"), ("APLT", "APLT")):
        table[f"{name}_pct_vs_popdcl"] = 100 * (table[m].to_numpy() / base[m].reindex(table.group).to_numpy() - 1)
    order = {k: i for i, k in enumerate(groups + ["popdcl"] + C.MODELS + ["no_intervention", "residual_nDCG_rule", "residual_APLT_rule"])}
    table = table.assign(is_model=table.model.ne("popdcl")).sort_values(
        ["group", "is_model", "config", "model"], key=lambda s: s.map(order) if s.dtype == object or str(s.dtype).startswith("str") else s,
        ignore_index=True).drop(columns="is_model")
    pairs = keys[["group", "model"]].drop_duplicates()
    assert len(table) == len(groups) + 3 * len(pairs) and not table.isna().any().any()
    C.write_tsv(table, out / "comparison.tsv")


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    groups = [g for g in context.manifest["popdcl"]["datasets"] if g in args.datasets]
    jobs = [j for j in jobs if j["group"] in groups]
    if not jobs:
        raise SystemExit(f"PopDCL covers only {context.manifest['popdcl']['datasets']}")
    tasks = [dict(group=g, jobs=[j for j in jobs if j["group"] == g]) for g in groups]
    assert all(t["jobs"] for t in tasks), "every PopDCL dataset needs the checkpoints of the four models"
    results = C.run_jobs(evaluate, context, tasks, args.workers)
    rows = pd.DataFrame([r for rows, _ in results for r in rows])
    checks = pd.DataFrame([r for _, rows in results for r in rows])
    C.write_tsv(rows, out / "popdcl_per_seed.tsv")
    C.write_tsv(checks, out / "checks_per_seed.tsv")
    means = rows.groupby(["group", "model"], as_index=False, sort=False)[["temperature", "validation_nDCG"] + METRICS].mean()
    sd = rows.groupby("group", sort=False)[["nDCG_binary", "APLT"]].std(ddof=1)
    means["nDCG_binary_sd"], means["APLT_sd"] = sd.nDCG_binary.to_numpy(), sd.APLT.to_numpy()
    for m, k in (("nDCG_binary", 0), ("APLT", 1)):
        means[f"historical_{m}"] = [HISTORICAL[g][k] for g in means.group]
        assert (means[m].round(5) == means[f"historical_{m}"]).all(), means[[m, f"historical_{m}"]]
    C.write_tsv(means, out / "popdcl_means.tsv")
    comparison(context, rows, jobs, groups, out)
    print("WROTE", out, flush=True)


if __name__ == "__main__":
    main()
