"""Where popularity sits in the embeddings, norm or direction (chapter 5).

For every checkpoint, with the embeddings, partition, training popularity phi(i) and vectors of
the curves block: v (additive raw, difference of the centroids on the original embeddings) and
v_hat (`popularity_axis`, unit difference of the centroids on the normalized embeddings).
Measures of the item norms, of the item directions, of v against v_hat, of the users, and the
split of the short-head score advantage into norm and direction. No lists, no evaluation.

The angular-plane block (normalized variant) measures c_1 = q_i . v_hat on the ORIGINAL
embeddings; the direction measure here is q_hat_i . v_hat. Both are stored: the `F_*` columns
reproduce the angular-plane values and are checked against them.

Per case (dataset, model): the means over the seeds, the APLT@10 ratios of the norm-changing
method (additive raw) and of the four norm-preserving ones at their reading points with nDCG@10
loss up to 5% (summary points), and the Spearman correlations between each measure and each
ratio over the cases (all cases, cases without MovieLens 100K) with the MF vs LightGCN pairs of
the same dataset and loss. The counts in the correlation column names follow the cases present.

Inputs from the same run: angular_plane/axes_per_seed.tsv, curves/curves_per_seed.tsv,
summary/points.tsv.
Outputs: norm_direction/per_seed.tsv, means.tsv, cases_with_aplt.tsv, correlations.tsv.

    python -m scripts.thesis.norm_direction --run RUN [--datasets ...]
"""
import numpy as np
from scipy import stats
import torch

from scripts.steering import item_steering_mvp as steering
from scripts.steering.run_popularity_axis_attenuation import popularity_axis
from scripts.thesis import cases as C

pd = C.pd
BLOCK = "norm_direction"
PRESERVING = ["additive_normalized", "angular_raw", "angular_normalized", "attenuation_norm_preserving"]
METHODS = ["additive_raw"] + PRESERVING
ORDER = {k: i for i, k in enumerate(C.DATASETS + ["bpr", "mf_softmax", "lightgcn", "lightgcn_softmax"])}
KEYS = ["group", "model"]


def auc(score, positive):
    ranks = stats.rankdata(score)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(x, y):
    return float(stats.spearmanr(x, y).statistic)


def user_measures(p, v, v_hat, prefix):
    norm = p.norm(dim=1)
    assert float(norm.min()) > 0
    out = {f"{prefix}_n": len(p)}
    for name, d in (("v", v), ("vhat", v_hat)):
        dot = p @ d
        out[f"{prefix}_share_dot_{name}_pos"] = float((dot > 0).double().mean())
        out[f"{prefix}_median_cos_{name}"] = float((dot / (norm * d.norm())).median())
    return out


@torch.no_grad()
def analyse(context, job):
    case = C.Case(context, job)
    items, head, tail, users = case.items, case.head, case.tail, case.users
    n = len(items)
    is_head = np.zeros(n, dtype=bool)
    is_head[head.numpy()] = True
    t = tail.numpy()
    assert case.counts_np.min() >= 1
    logphi = np.log(case.counts_np.astype(np.float64))
    axes = C.select(C.read_tsv(context.upstream("angular_plane", "axes_per_seed.tsv")), job).set_index("variant")
    b_users = C.select(C.read_tsv(context.upstream("curves", "curves_per_seed.tsv")), job).users.unique()
    assert list(b_users) == [len(case.valid)]  # evaluated users of the curves block
    assert (axes.n_items == n).all() and (axes.n_tail == len(t)).all()

    # Same calls as the curves block (lists_for).
    v32 = steering.compute_additive_steering_vector(items, head, tail, normalize_items=False)
    axis32 = popularity_axis(items, head, tail)
    v, axis, q, p = v32.double(), axis32.double(), items.double(), users.double()
    norm = q.norm(dim=1)
    q_hat = q / norm[:, None]
    mu_diff = q[head].mean(0) - q[tail].mean(0)
    mu_hat_diff = q_hat[head].mean(0) - q_hat[tail].mean(0)
    assert float((mu_diff - v).abs().max()) <= 1e-5
    assert float((mu_hat_diff / mu_hat_diff.norm() - axis).abs().max()) <= 1e-5
    # Against the angular plane: alpha * ||v|| is the stored shift of the long-tail centroid along b_1 = v/||v||.
    f_raw = axes.loc["raw"]
    if f_raw.additive_raw_alpha > 0:
        np.testing.assert_allclose(f_raw.additive_raw_centroid_b1 / f_raw.additive_raw_alpha, float(v.norm()), rtol=2e-5)

    nn = norm.numpy()
    row = dict(**C.job_key(job), n_items=n, n_tail=len(t))
    # 1. norms
    row.update(norm_spearman_all=spearman(nn, logphi), norm_spearman_tail=spearman(nn[t], logphi[t]),
               norm_auc=auc(nn, is_head), norm_ratio_head_tail=float(nn[is_head].mean() / nn[~is_head].mean()),
               norm_cv=float(nn.std() / nn.mean()), norm_mean=float(nn.mean()))
    # 2. direction
    coord_hat, coord = (q_hat @ axis).numpy(), (q @ axis).numpy()
    row.update(dir_spearman_all=spearman(coord_hat, logphi), dir_spearman_tail=spearman(coord_hat[t], logphi[t]),
               dir_auc=auc(coord_hat, is_head),
               F_spearman_b1_all=spearman(coord, logphi), F_spearman_b1_tail=spearman(coord[t], logphi[t]),
               F_auc_b1=auc(coord, is_head))
    f_norm = axes.loc["normalized"]
    errors = [abs(row[f"F_{k}"] - f_norm[k]) for k in ("spearman_b1_all", "spearman_b1_tail", "auc_b1")]
    row["F_max_error"] = max(errors)
    assert row["F_max_error"] <= 1e-6, errors
    # 3. the two directions
    row.update(cos_v_vhat=float(v @ axis / (v.norm() * axis.norm())),
               mu_hat_diff_norm=float(mu_hat_diff.norm()),
               mu_diff_norm_rel=float(v.norm()) / float(norm.mean()))
    # 4. users
    evaluated = p[torch.from_numpy(case.valid)]
    history = p[torch.from_numpy(np.flatnonzero(np.diff(case.train.tocsr().indptr)))]
    row.update(user_measures(evaluated, v, axis, "eval"))
    row.update(user_measures(history, v, axis, "hist"))
    # 5. short-head advantage in the scores, all catalog items, evaluated users
    q_cos = q_hat * norm.mean()
    gaps, gaps_cos = [], []
    for begin in range(0, len(evaluated), 512):
        u = evaluated[begin:begin + 512]
        for store, emb in ((gaps, q), (gaps_cos, q_cos)):
            s = u @ emb.T
            store.append(s[:, head].mean(1) - s[:, tail].mean(1))
    gap, gap_cos = torch.cat(gaps), torch.cat(gaps_cos)
    # By linearity gap = p.(mu_H - mu_T) and gap_cos = mean norm * p.(mu_hat_H - mu_hat_T).
    assert float((gap - evaluated @ mu_diff).abs().max()) <= 1e-9
    assert float((gap_cos - float(norm.mean()) * (evaluated @ mu_hat_diff)).abs().max()) <= 1e-9
    row.update(gap_mean=float(gap.mean()), gap_cos_mean=float(gap_cos.mean()),
               gap_norm_share=float(1 - gap_cos.mean() / gap.mean()),
               gap_pos_share=float((gap > 0).double().mean()), gap_cos_pos_share=float((gap_cos > 0).double().mean()))
    assert all(np.isfinite(x) for x in row.values() if not isinstance(x, str))
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return row


def assemble(frame, points):
    """Per-seed rows in a fixed order, case means, case table with the APLT ratios, correlations."""
    assert not frame.isna().any().any()
    frame = frame.sort_values(KEYS + ["seed"], key=lambda s: s.map(ORDER) if s.name in KEYS else s, ignore_index=True)
    means = frame.drop(columns="seed").groupby(KEYS, as_index=False, sort=False).mean()
    # The share is computed on the mean gaps of the case; the mean of the per-seed shares stays aside.
    means["gap_norm_share_seed_mean"] = means.gap_norm_share
    means["gap_norm_share"] = 1 - means.gap_cos_mean / means.gap_mean
    points = points[points.threshold.eq(0.95)]
    case = means.copy()
    for m in METHODS:
        sub = points[points.method.eq(m)].set_index(KEYS)
        idx = pd.MultiIndex.from_frame(case[KEYS])
        case[f"APLT_ratio_{m}"] = sub.APLT_ratio.reindex(idx).to_numpy()
        case[f"neutral_{m}"] = sub.is_neutral.reindex(idx).to_numpy()
    case["APLT_ratio_preserving_mean"] = case[[f"APLT_ratio_{m}" for m in PRESERVING]].mean(axis=1)
    assert not case.isna().any().any()
    measures = [c for c in means.columns if c not in KEYS + ["n_items", "n_tail", "eval_n", "hist_n", "F_max_error",
                                                             "norm_mean", "gap_mean", "gap_cos_mean", "gap_norm_share_seed_mean"]]
    targets = [f"APLT_ratio_{m}" for m in METHODS] + ["APLT_ratio_preserving_mean"]
    mf = case[case.model.isin(["bpr", "mf_softmax"])].sort_values(KEYS).reset_index(drop=True)
    lg = case[case.model.isin(["lightgcn", "lightgcn_softmax"])].sort_values(KEYS).reset_index(drop=True)
    assert len(mf) == len(lg) and (mf.group == lg.group).all(), "every dataset needs its MF and LightGCN models"
    others = case.group.ne("ml100k_temporal")
    n, n_others, pairs = len(case), int(others.sum()), len(mf)
    rows = []
    for c in measures:
        for tg in targets:
            dm, dt = mf[c] - lg[c], mf[tg] - lg[tg]
            rows.append({"measure": c, "target": tg, f"spearman_{n}": spearman(case[c], case[tg]),
                         f"spearman_no_ml100k_{n_others}": spearman(case.loc[others, c], case.loc[others, tg]),
                         f"pairs_same_sign_of_{pairs}": int((np.sign(dm) == np.sign(dt)).sum()),
                         f"mf_higher_measure_of_{pairs}": int((dm > 0).sum()),
                         f"mf_higher_aplt_of_{pairs}": int((dt > 0).sum())})
    return frame, means, case, pd.DataFrame(rows)


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.DataFrame(C.run_jobs(analyse, context, jobs, args.workers))
    assert len(frame) == len(jobs)
    points = C.read_tsv(context.upstream("summary", "points.tsv"))
    frame, means, case, correlations = assemble(frame, points)
    assert len(means) == len(frame.groupby(KEYS))
    C.write_tsv(frame, out / "per_seed.tsv")
    C.write_tsv(means, out / "means.tsv")
    C.write_tsv(case, out / "cases_with_aplt.tsv")
    C.write_tsv(correlations, out / "correlations.tsv")
    print("WROTE", len(frame), len(means), len(correlations), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
