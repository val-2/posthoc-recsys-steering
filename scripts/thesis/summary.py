"""Summary of the post-hoc methods at an allowed nDCG@10 loss of 0 and 5% (chapter 5).

For each method and case (dataset, model), on the test curves averaged over the seeds: the
reading point is the parameter with the highest APLT@10 among those whose nDCG@10 is at least
`threshold` times the one of the model without intervention (ties: higher nDCG@10, then the
parameter closest to the neutral one); if no point improves APLT@10, the reading point is the
neutral one. At the reading point: ratios of the five exposure metrics to the neutral point,
change in nDCG@10, share of replaced items. Also: the best value of each other exposure metric
under the same constraint, medians over the cases (all, by dataset, by model) and pairwise wins
between methods. No model is evaluated. Works on any subset of datasets.

Input from the same run: curves/curves_means.tsv.
Outputs: summary/points, medians, medians_by_dataset, medians_by_model, pairwise, best_per_metric,
best_per_metric_medians (TSV) and checks.txt.

    python -m scripts.thesis.summary --run RUN
"""
import numpy as np

from scripts.thesis import cases as C

pd = C.pd
BLOCK = "summary"
METHODS = ["additive_raw", "additive_normalized", "angular_raw", "angular_normalized",
           "attenuation_simple", "attenuation_norm_preserving", "attenuation_covariance",
           "attenuation_covariance_b", "mmr", "xquad_binary", "xquad_smooth", "residual"]
MODELS = ["bpr", "mf_softmax", "lightgcn", "lightgcn_softmax"]
SIGN = {"APLT": 1, "ARP": -1, "ItemCoverage": 1, "Gini": -1, "PopREO": -1}  # +1: better when higher
SHARES = [1.0, 0.95]
EPS = 1e-12  # relative tolerance: absorbs the rounding of the means


def better(a, b, metric):
    """a strictly better than b, beyond rounding."""
    return SIGN[metric] * (a - b) > EPS * np.maximum(np.abs(a), np.abs(b))


def build(data, groups, models=MODELS):
    points, best_rows, ties = [], [], 0
    for method in METHODS:
        neutral = 1.0 if method == "mmr" else 0.0
        for group in groups:
            for model in models:
                df = data[(data.method == method) & (data.group == group) & (data.model == model)]
                assert df.param.is_unique
                base = df[df.param == neutral]
                assert len(base) == 1, (method, group, model)
                base = base.iloc[0]
                reaches = bool((df.nDCG_binary <= 0.95 * base.nDCG_binary * (1 + EPS)).any())
                for share in SHARES:
                    ok = df[df.nDCG_binary >= share * base.nDCG_binary * (1 - EPS)]
                    top = ok.APLT.max()
                    if better(top, base.APLT, "APLT"):
                        # equal APLT: higher nDCG, then the parameter closest to the neutral one
                        tied = ok[ok.APLT >= top * (1 - EPS)]
                        ties += len(tied) > 1
                        tied = tied.assign(dist=(tied.param - neutral).abs())
                        pt = tied.sort_values(["nDCG_binary", "dist"],
                                              ascending=[False, True]).iloc[0]
                    else:
                        pt = base
                    key = dict(method=method, group=group, model=model, threshold=share)
                    row = dict(key, param=pt.param, nDCG_base=base.nDCG_binary,
                               nDCG_point=pt.nDCG_binary,
                               nDCG_rel_change=pt.nDCG_binary / base.nDCG_binary - 1)
                    for m in SIGN:
                        row |= {f"{m}_base": base[m], f"{m}_point": pt[m],
                                f"{m}_ratio": pt[m] / base[m]}
                    row |= {"replaced_share": pt.replaced_share,
                            "is_neutral": pt.param == neutral,
                            "at_grid_end": pt.param != neutral
                            and pt.param in (df.param.min(), df.param.max()),
                            "reaches_5pct_loss": reaches}
                    points.append(row)
                    for m in list(SIGN)[1:]:
                        bp = ok.loc[(SIGN[m] * ok[m]).idxmax()]
                        best_rows.append(dict(key, metric=m, param=bp.param, base=base[m],
                                              best=bp[m], ratio=bp[m] / base[m],
                                              improved=better(bp[m], base[m], m),
                                              nDCG_rel_change=bp.nDCG_binary / base.nDCG_binary - 1))
    return pd.DataFrame(points), pd.DataFrame(best_rows), ties


def medians(points, by=None):
    rows = []
    keys = ["method", "threshold"] + ([by] if by else [])
    for k, part in points.groupby(keys, sort=False):
        row = dict(zip(keys, k), cases=len(part))
        for c in [f"{m}_ratio" for m in SIGN] + ["replaced_share"]:
            row |= {f"{c}_median": part[c].median(), f"{c}_min": part[c].min(),
                    f"{c}_max": part[c].max()}
        for m in SIGN:
            row[f"{m}_improved"] = int(better(part[f"{m}_point"], part[f"{m}_base"], m).sum())
        row |= {"neutral_points": int(part.is_neutral.sum()),
                "grid_end_points": int(part.at_grid_end.sum()),
                "cases_reaching_5pct_loss": int(part.reaches_5pct_loss.sum())}
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise(points):
    rows = []
    for share in SHARES:
        for m in SIGN:
            wide = points[points.threshold == share].pivot(
                index=["group", "model"], columns="method", values=f"{m}_point")
            rows += [dict(threshold=share, metric=m, first=a, second=b,
                          wins=int(better(wide[a], wide[b], m).sum()), cases=len(wide))
                     for a in METHODS for b in METHODS if a != b]
    return pd.DataFrame(rows)


def checks(points, tables, ties):
    log = []
    for c in [c for c in points if c.endswith("_base")]:
        spread = points.groupby(["group", "model"])[c].agg(np.ptp).max()
        log.append(f"largest spread between methods at the neutral point, {c}: {spread:.3g}")
    log.append(f"reading points with an APLT tie resolved: {ties}")
    for name, (table, rows) in tables.items():
        nan = int(table.isna().sum().sum())
        num = table.select_dtypes("number").to_numpy(float)
        log.append(f"{name}: {len(table)} rows (expected {rows}), missing {nan}, "
                   f"not finite {int((~np.isfinite(num)).sum())}")
        assert len(table) == rows and nan == 0 and np.isfinite(num).all(), name
    return "\n".join(log) + "\n"


def main(argv=None):
    args = C.parser(__doc__, datasets=False).parse_args(argv)
    context, _, out = C.setup(args, BLOCK)
    # The default pandas float parser (not round_trip), as for the tables of the thesis.
    data = pd.read_csv(context.upstream("curves", "curves_means.tsv"), sep="\t")
    groups = [g for g in C.DATASETS if g in set(data.group)]
    models = [m for m in MODELS if m in set(data.model)]
    # Every case has every method.
    assert data.groupby(["group", "model"]).method.nunique().eq(len(METHODS)).all()
    assert len(data.groupby(["group", "model"])) == len(groups) * len(models)
    points, best, ties = build(data, groups, models)
    best_med = best.groupby(["method", "threshold", "metric"], sort=False).agg(
        ratio_median=("ratio", "median"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
        improved=("improved", "sum"), cases=("ratio", "size")).reset_index()
    n, cases = len(METHODS), len(groups) * len(models)
    tables = {"points": (points, n * cases * 2), "medians": (medians(points), n * 2),
              "medians_by_dataset": (medians(points, "group"), n * 2 * len(groups)),
              "medians_by_model": (medians(points, "model"), n * 2 * len(models)),
              "pairwise": (pairwise(points), 2 * len(SIGN) * n * (n - 1)),
              "best_per_metric": (best, n * cases * 2 * 4), "best_per_metric_medians": (best_med, n * 2 * 4)}
    for name, (table, _) in tables.items():
        C.write_tsv(table, out / f"{name}.tsv")
    log = checks(points, tables, ties)
    (out / "checks.txt").write_text(log)
    print(log, end="")


if __name__ == "__main__":
    main()
