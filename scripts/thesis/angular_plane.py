"""What the two axes of the angular steering plane encode (chapter 3, angular steering).

For every checkpoint and plane variant (raw, normalized), with the axes, partition and training
popularity phi(i) of the curves block (`item_steering_mvp.compute_angular_plane`):
- Spearman and Pearson correlation of log phi(i) with c_1 = q_i^T b_1 and c_2 = q_i^T b_2
  (all items and long-tail only); AUC of each coordinate for short-head vs long-tail;
- share of the variance of the centered embeddings along b_1 and b_2;
- for theta in {+30, -30, +90, -90} degrees, on the long-tail items: Delta c_1 = c'_1 - c_1,
  its decomposition c_1 (cos theta - 1) - c_2 sin theta, its correlation with log phi;
- shift of the long-tail centroid along b_1 and b_2 after the rotation, after angular steering
  at its reading point and after additive raw / normalized at their reading points (summary
  points, threshold 0.95).
No lists, no evaluation: only embeddings and training data. For the first seed, the plane
coordinates of every item before and after additive raw and angular raw (raw variant) are saved
for the plane figure: one row per item in plane_points.tsv, the reading points and angles of each
case in plane_points.json.

Input from the same run: summary/points.tsv.
Outputs: angular_plane/axes_per_seed.tsv, axes_means.tsv, plane_points.tsv, plane_points.json.

    python -m scripts.thesis.angular_plane --run RUN [--datasets ...]
"""
import numpy as np
from scipy import stats
import torch

from scripts.steering import item_steering_mvp as steering
from scripts.steering.run_popularity_axis_attenuation import popularity_axis
from scripts.thesis import cases as C

pd = C.pd
BLOCK = "angular_plane"
THETAS = (30.0, -30.0, 90.0, -90.0)
VARIANTS = {"raw": ("angular_raw", False), "normalized": ("angular_normalized", True)}
FIGURE_SEED = C.SEEDS[0]
FALLBACK_THETA = 30.0  # figure angle when the reading point of angular raw is the neutral point
SAMPLE_SEED = 20261125  # seed of the 200 long-tail items drawn with arrows in the figure
ORDER = {k: i for i, k in enumerate(C.DATASETS + ["mf_softmax", "lightgcn_softmax", "bpr", "lightgcn",
                                                  "raw", "normalized"])}


def auc(score, positive):
    """P(score of a short-head item > score of a long-tail item), ties count one half."""
    ranks = stats.rankdata(score)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reading(context, job):
    # The default pandas float parser (not round_trip), as for the tables of the thesis.
    p = pd.read_csv(context.upstream("summary", "points.tsv"), sep="\t")
    p = p[p.group.eq(job["group"]) & p.model.eq(job["model"]) & p.threshold.eq(0.95)].set_index("method")
    return {m: (float(p.loc[m, "param"]), bool(p.loc[m, "is_neutral"]))
            for m in ("additive_raw", "additive_normalized", "angular_raw", "angular_normalized")}


def centroid_shift(items, moved, tail, b1, b2):
    d = (moved[tail].double() - items[tail].double()).mean(0)
    return float(d @ b1), float(d @ b2)


@torch.no_grad()
def analyse(context, job):
    case = C.Case(context, job)
    items, head, tail = case.items, case.head, case.tail
    n = items.shape[0]
    is_head = np.zeros(n, dtype=bool)
    is_head[head.numpy()] = True
    t = tail.numpy()
    logphi = np.log(case.counts_np.astype(np.float64))
    assert case.counts_np.min() >= 1
    points = reading(context, job)
    v_raw = steering.compute_additive_steering_vector(items, head, tail, normalize_items=False)
    axis = popularity_axis(items, head, tail)
    tail_weights = torch.zeros(n, 1)
    tail_weights[tail] = 1.0
    additive = {}
    for method in ("additive_raw", "additive_normalized"):
        a = points[method][0]
        if method == "additive_raw":
            additive[method] = steering.apply_additive_transform(items, a, tail_weights, v_raw, "tail_only_additive")
        else:
            q = items.clone()
            q[tail] = torch.nn.functional.normalize(items[tail] + a * axis, dim=1) * items[tail].norm(dim=1, keepdim=True)
            additive[method] = q
    rows, figure = [], None
    for variant, (method, normalize) in VARIANTS.items():
        plane = steering.compute_angular_plane(items, head, tail, "item_pca_residual", normalize_items=normalize)
        b1, b2 = plane["b1"].double(), plane["b2"].double()
        ortho = max(abs(float(b1 @ b2)), abs(float(b1.norm()) - 1), abs(float(b2.norm()) - 1))
        assert ortho <= 1e-5, (variant, ortho)
        if variant == "normalized":
            assert torch.allclose(plane["b1"], axis, atol=1e-6)  # b_1 is the additive normalized direction
        q = items.double()
        c1, c2 = (q @ b1).numpy(), (q @ b2).numpy()
        x = steering.normalize_rows(items.float()).double() if normalize else q
        row = dict(**C.job_key(job), variant=variant, n_items=n, n_tail=len(t), orthonormality_error=ortho)
        # Variance shares on the centered embeddings (q) and on those the plane is built on (x).
        for name, emb in (("", q), ("_plane", x)):
            centred = emb - emb.mean(0)
            total = float(centred.square().sum())
            row[f"var_share_b1{name}"] = float((centred @ b1).square().sum()) / total
            row[f"var_share_b2{name}"] = float((centred @ b2).square().sum()) / total
            row[f"var_share_pc1{name}"] = float(torch.linalg.svdvals(centred)[0] ** 2) / total
        for k, c in (("b1", c1), ("b2", c2)):
            row[f"spearman_{k}_all"] = float(stats.spearmanr(logphi, c).statistic)
            row[f"pearson_{k}_all"] = float(stats.pearsonr(logphi, c).statistic)
            row[f"spearman_{k}_tail"] = float(stats.spearmanr(logphi[t], c[t]).statistic)
            row[f"pearson_{k}_tail"] = float(stats.pearsonr(logphi[t], c[t]).statistic)
            row[f"auc_{k}"] = auc(c, is_head)
            row[f"auc_{k}_max"] = max(row[f"auc_{k}"], 1 - row[f"auc_{k}"])
        row["spearman_b1_b2_tail"] = float(stats.spearmanr(c1[t], c2[t]).statistic)
        theta_read, neutral = points[method]
        name = "tail_only_angular_relative_raw" if variant == "raw" else "tail_only_angular_relative"
        checks = []
        for theta in THETAS + (0.0, theta_read):
            r = np.deg2rad(theta)
            a_term, b_term = c1[t] * (np.cos(r) - 1), -c2[t] * np.sin(r)
            dc1 = a_term + b_term
            dc2 = c1[t] * np.sin(r) + c2[t] * (np.cos(r) - 1)
            rotated, info = steering.apply_angular_transform(items, theta, plane["b1"], plane["b2"], name, tail)
            assert info["long_tail_selected_ratio"] == 1.0
            # The rotation written with the coordinates equals the embeddings rotated by the method code.
            expected = q.clone()
            expected[tail] += torch.from_numpy(dc1)[:, None] * b1 + torch.from_numpy(dc2)[:, None] * b2
            checks.append(float((rotated.double() - expected).abs().max()))
            shift = centroid_shift(items, rotated, tail, b1, b2)
            if theta == 0.0:
                assert np.all(dc1 == 0) and np.all(dc2 == 0)
                row["theta0_max_change"] = float((rotated.double() - q).abs().max())
                row["theta0_centroid_shift"] = max(abs(shift[0]), abs(shift[1]))
            if theta == theta_read:
                row.update(reading_theta=theta, reading_theta_neutral=neutral,
                           reading_centroid_b1=shift[0], reading_centroid_b2=shift[1])
            if theta in THETAS:
                p = f"t{theta:+.0f}"
                var_a, var_b = a_term.var(), b_term.var()
                row.update({
                    f"{p}_dc1_mean": float(dc1.mean()), f"{p}_dc1_sd": float(dc1.std()),
                    f"{p}_dc1_pos": float((dc1 > 0).mean()),
                    f"{p}_share_var_c2": float(var_b / (var_a + var_b)),
                    f"{p}_cross_term": float(2 * np.cov(a_term, b_term, bias=True)[0, 1] / dc1.var()),
                    f"{p}_spearman_dc1_logphi": float(stats.spearmanr(dc1, logphi[t]).statistic),
                    f"{p}_centroid_b1": shift[0], f"{p}_centroid_b2": shift[1]})
        row["rotation_max_error"] = max(checks)
        assert row["rotation_max_error"] <= 1e-5 and row["theta0_max_change"] <= 1e-5, row
        assert row["theta0_centroid_shift"] <= 1e-6, row
        for m, q_add in additive.items():
            s1, s2 = centroid_shift(items, q_add, tail, b1, b2)
            row.update({f"{m}_alpha": points[m][0], f"{m}_neutral": points[m][1],
                        f"{m}_centroid_b1": s1, f"{m}_centroid_b2": s2})
        rows.append(row)
        if variant == "raw" and job["seed"] == FIGURE_SEED:
            theta_fig = FALLBACK_THETA if neutral else theta_read
            rotated, _ = steering.apply_angular_transform(items, theta_fig, plane["b1"], plane["b2"],
                                                          "tail_only_angular_relative_raw", tail)
            moved = additive["additive_raw"].double()
            rng = np.random.default_rng(SAMPLE_SEED)
            figure = dict(c1=c1, c2=c2, is_head=is_head,
                          add_c1=(moved @ b1).numpy(), add_c2=(moved @ b2).numpy(),
                          ang_c1=(rotated.double() @ b1).numpy(), ang_c2=(rotated.double() @ b2).numpy(),
                          alpha=points["additive_raw"][0], alpha_neutral=points["additive_raw"][1],
                          theta=theta_fig, theta_reading=theta_read, theta_neutral=neutral,
                          sample=np.sort(rng.choice(t, size=min(200, len(t)), replace=False)))
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return rows, None if figure is None else plane_table(job, figure)


def plane_table(job, figure):
    """Rows of the plane figure (one per item) and the reading points of the case."""
    n = len(figure["c1"])
    sampled = np.zeros(n, dtype=bool)
    sampled[figure["sample"]] = True
    assert sampled.sum() == len(figure["sample"]) and not figure["is_head"][sampled].any()
    frame = pd.DataFrame(dict(group=job["group"], model=job["model"], seed=job["seed"], item=np.arange(n),
                              is_head=figure["is_head"], sampled=sampled, c1=figure["c1"], c2=figure["c2"],
                              additive_c1=figure["add_c1"], additive_c2=figure["add_c2"],
                              angular_c1=figure["ang_c1"], angular_c2=figure["ang_c2"]))
    meta = dict(group=job["group"], model=job["model"], seed=int(job["seed"]), variant="raw",
                sample_seed=SAMPLE_SEED, alpha=float(figure["alpha"]), alpha_neutral=bool(figure["alpha_neutral"]),
                theta=float(figure["theta"]), theta_reading=float(figure["theta_reading"]),
                theta_neutral=bool(figure["theta_neutral"]))
    return frame, meta


def assemble(frame):
    """Per-seed rows in a fixed order and their means per case and variant."""
    # The reading-point columns enter the rows at the angle of the reading point: fixed position.
    reading_columns = ["reading_theta", "reading_theta_neutral", "reading_centroid_b1", "reading_centroid_b2"]
    columns = [c for c in frame.columns if c not in reading_columns]
    at = columns.index("theta0_centroid_shift") + 1
    frame = frame[columns[:at] + reading_columns + columns[at:]]
    keys = ["group", "model", "variant"]
    numeric = [c for c in frame.columns if c not in keys + ["seed"] and frame[c].dtype.kind in "fi"]
    frame = frame.sort_values(["variant", "group", "model", "seed"],
                              key=lambda s: s.map(ORDER) if s.name != "seed" else s,
                              kind="stable", ignore_index=True)
    means = frame.groupby(keys, as_index=False, sort=False)[numeric].mean()
    # The sign of b_2 is arbitrary: mean absolute value of its correlations too.
    for c in [c for c in frame.columns if c.startswith(("spearman_b2", "pearson_b2"))]:
        means[f"{c}_abs"] = frame[c].abs().groupby([frame[k] for k in keys], sort=False).mean().to_numpy()
    return frame, means


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    results = C.run_jobs(analyse, context, jobs, args.workers)
    frame = pd.DataFrame([r for rows, _ in results for r in rows])
    assert len(frame) == 2 * len(jobs)
    frame, means = assemble(frame)
    C.write_tsv(frame, out / "axes_per_seed.tsv")
    C.write_tsv(means, out / "axes_means.tsv")
    planes = [p for _, p in results if p is not None]
    if planes:
        C.write_tsv(pd.concat([f for f, _ in planes], ignore_index=True), out / "plane_points.tsv")
        C.save_json(out / "plane_points.json", [m for _, m in planes])
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
