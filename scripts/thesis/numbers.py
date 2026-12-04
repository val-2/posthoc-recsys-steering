"""Every number of chapters 4 and 5, computed from the tables of the analysis blocks.

A case is a (dataset, model) pair and a run is a (dataset, model, seed) triple. Each quantity is a
function of one table of a block (its `source`), evaluated on the four datasets; counts, medians and
ranges are over the cases (or the runs where stated). Comparisons between two values use a relative
tolerance of 1e-12. Some quantities refer to MovieLens 1M only, as cited in the text.

Inputs: the block tables of a run directory or of results/thesis (same layout). Output: one TSV
(section, quantity, value, source). With --check, the values are compared with
<results>/numbers/numbers.tsv: text cells must be equal and numeric cells within 1e-12.

    python -m scripts.thesis.numbers --results results/thesis --out numbers.tsv
    python -m scripts.thesis.numbers --results results/thesis --check
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ML1M = "ml1m_temporal"
DATASETS = ["ml100k_temporal", ML1M, "amazon_temporal", "lastfm_provided"]
MODELS = ["bpr", "mf_softmax", "lightgcn", "lightgcn_softmax"]
COHORTS = ["niche", "intermediate", "mainstream"]
RULES = ["nDCG_rule", "APLT_rule"]
EPS = 1e-12
TOLERANCE = 1e-12
ROWS = []
RESULTS = None  # set by main()


def read(rel, round_trip=True):
    """A block table over the four datasets."""
    path = RESULTS / rel
    if not path.is_file():
        raise SystemExit(f"{path}: missing input")
    frame = pd.read_csv(path, sep="\t", **(dict(float_precision="round_trip") if round_trip else {}))
    if "group" in frame and not set(DATASETS) <= set(frame.group):
        raise SystemExit(f"{path}: the numbers need the four datasets {DATASETS}")
    return frame


def both(section, quantity, fn, frame, source, fmt="{:.4g}"):
    """One row: fn on the cases of `frame`, formatted with `fmt` unless it is text or an integer."""
    value = fn(frame)
    ROWS.append(dict(section=section, quantity=quantity, value=_fmt(value, fmt), source=source))
    return value


def _fmt(v, fmt):
    if isinstance(v, (str,)):
        return v
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return fmt.format(v)


def better(a, b, sign=1):
    return sign * (a - b) > EPS * np.maximum(np.abs(a), np.abs(b))


def cases(frame):
    return frame[["group", "model"]].drop_duplicates()


def label(group, model):
    return f"{group}/{model}"


# ---------------------------------------------------------------------------------------------
# Section 5.1 (RQ1): reading points of the summary block
# ---------------------------------------------------------------------------------------------
def section_b():
    S = "5.1"
    src = "summary/points.tsv"
    p = read("summary/points.tsv", round_trip=False)
    curves = read("curves/curves_means.tsv")
    p0, p5 = p[p.threshold.eq(1.0)], p[p.threshold.eq(0.95)]
    # Table tab:esp-confronto
    for method in p.method.unique():
        a, b = p0[p0.method.eq(method)], p5[p5.method.eq(method)]
        both(S, f"tab:esp-confronto {method} no-loss APLT median", lambda f: f.APLT_ratio.median(), a, src, "{:.2f}")
        both(S, f"tab:esp-confronto {method} no-loss cases APLT up",
             lambda f: int(better(f.APLT_point, f.APLT_base).sum()), a, src)
        for m in ("APLT", "ARP", "ItemCoverage", "Gini", "PopREO"):
            both(S, f"tab:esp-confronto {method} 5% {m} median", lambda f, m=m: f[f"{m}_ratio"].median(), b, src, "{:.2f}")
        both(S, f"tab:esp-confronto {method} 5% replaced % median", lambda f: 100 * f.replaced_share.median(), b, src, "{:.0f}")
        both(S, f"tab:esp-confronto {method} 5% gained per replaced (median, changed cases)",
             lambda f: ((f.APLT_point - f.APLT_base) / f.replaced_share)[f.replaced_share > 0].median(), b, src, "{:.2f}")
    # Additive steering paragraph
    raw0, raw5 = p0[p0.method.eq("additive_raw")], p5[p5.method.eq("additive_raw")]
    for g in DATASETS:
        r = raw5[raw5.group.eq(g)]
        ROWS.append(dict(section=S, quantity=f"additive raw 5% APLT ratio median on {g}",
                         value=f"{r.APLT_ratio.median():.2f}",
                         source=src))
        r0 = raw0[raw0.group.eq(g)]
        ROWS.append(dict(section=S, quantity=f"additive raw no-loss APLT ratio max on {g}",
                         value=f"{r0.APLT_ratio.max():.2f}", source=src))
    both(S, "additive raw 5%: APLT ratio median, datasets other than MovieLens 100K",
         lambda f: f[f.group.ne("ml100k_temporal")].APLT_ratio.median(), raw5, src, "{:.2f}")
    # alpha where raw loses 5%: first grid point with nDCG <= 0.95 base, per case
    def loss_alpha(f):
        out = []
        for (g, m), c in f[f.method.eq("additive_raw")].groupby(["group", "model"]):
            base = c[c.param.eq(0)].nDCG_binary.iloc[0]
            hit = c[c.nDCG_binary <= 0.95 * base].param
            out.append(f"{label(g, m)}={hit.min() if len(hit) else 'none'}")
        return "; ".join(out)
    ROWS.append(dict(section=S, quantity="additive raw: first alpha with >=5% nDCG loss, per case (MovieLens 1M)",
                     value=loss_alpha(curves[curves.group.eq(ML1M)]), source="curves/curves_means.tsv"))
    norm = p[p.method.eq("additive_normalized")]
    for g in DATASETS:
        for m in ("lightgcn", "lightgcn_softmax"):
            r = norm[norm.group.eq(g) & norm.model.eq(m) & norm.threshold.eq(0.95)]
            if g == ML1M:
                ROWS.append(dict(section=S, quantity=f"additive normalized 5% APLT ratio {g}/{m}",
                                 value=f"{r.APLT_ratio.iloc[0]:.3f}", source=src))
    # raw raises APLT in all cases (any point of the 5% window above base)
    both(S, "additive raw raises APLT (5% point above base), cases", lambda f: int(better(f.APLT_point, f.APLT_base).sum()), raw5, src)
    # pairwise at 5%
    wide = p5.pivot(index=["group", "model"], columns="method", values="APLT_point").reset_index()
    both(S, "5%: raw additive APLT > MMR and > xQuAD binary, cases",
         lambda f: int((better(f.additive_raw, f.mmr) & better(f.additive_raw, f.xquad_binary)).sum()), wide, src)
    both(S, "5%: xQuAD smooth APLT > raw additive, cases", lambda f: int(better(f.xquad_smooth, f.additive_raw).sum()), wide, src)
    both(S, "5%: raw additive APLT >= xQuAD smooth, cases (list)",
         lambda f: ", ".join(label(g, m) for g, m, x, y in zip(f.group, f.model, f.additive_raw, f.xquad_smooth) if not better(y, x)),
         wide, src)
    both(S, "5%: both angular variants below raw additive, cases",
         lambda f: int((better(f.additive_raw, f.angular_raw) & better(f.additive_raw, f.angular_normalized)).sum()), wide, src)
    # angular barely changes the lists: no angle replaces >5% and APLT at start
    def angular_static(f):
        out = []
        for (g, m), c in f[f.method.eq("angular_raw")].groupby(["group", "model"]):
            if c.replaced_share.max() < 0.05:
                out.append(label(g, m))
        return out
    static = angular_static(curves)
    ROWS.append(dict(section=S, quantity="angular raw: cases where no angle replaces >5% of items",
                     value=f"{len(static)} ({', '.join(x for x in static if x.startswith(ML1M)) or 'none on MovieLens 1M'})",
                     source="curves/curves_means.tsv"))
    for method in ("angular_raw", "angular_normalized"):
        r = p5[p5.method.eq(method) & p5.group.eq(ML1M)]
        ROWS.append(dict(section=S, quantity=f"{method} 5% APLT ratio median on MovieLens 1M",
                         value=f"{r.APLT_ratio.median():.2f}", source=src))
    # Other metrics for raw additive at 5%
    for m, sign in (("ARP", -1), ("ItemCoverage", 1), ("Gini", -1), ("PopREO", -1)):
        both(S, f"additive raw 5%: {m} improved, cases", lambda f, m=m, s=sign: int(better(f[f"{m}_point"], f[f"{m}_base"], s).sum()), raw5, src)
    r = raw5[raw5.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="additive raw 5% PopREO ratio on MovieLens 1M (per model)",
                     value=", ".join(f"{m}={v:.3f}" for m, v in zip(r.model, r.PopREO_ratio)), source=src))
    # Comparison paragraph: residual
    res0, res5 = p0[p0.method.eq("residual")], p5[p5.method.eq("residual")]
    both(S, "residual no-loss: cases APLT up", lambda f: int(better(f.APLT_point, f.APLT_base).sum()), res0, src)
    both(S, "residual no-loss: cases without APLT gain (list)",
         lambda f: ", ".join(label(g, m) for g, m, a, b in zip(f.group, f.model, f.APLT_point, f.APLT_base) if not better(a, b)) or "none",
         res0, src)
    np0 = p0[p0.method.eq("attenuation_norm_preserving")]
    both(S, "norm-preserving no-loss: cases APLT up", lambda f: int(better(f.APLT_point, f.APLT_base).sum()), np0, src)
    xs5 = p5[p5.method.eq("xquad_smooth")]
    both(S, "xQuAD smooth 5%: APLT ratio median", lambda f: f.APLT_ratio.median(), xs5, src, "{:.2f}")
    both(S, "residual 5%: ARP / Cov / Gini medians",
         lambda f: f"{f.ARP_ratio.median():.3f} / {f.ItemCoverage_ratio.median():.3f} / {f.Gini_ratio.median():.3f}", res5, src)
    for m, sign in (("ARP", -1), ("ItemCoverage", 1), ("Gini", -1)):
        col = f"{m}_ratio"
        med = p5.groupby("method")[col].median()
        best_method = (med * sign).idxmax()
        ROWS.append(dict(section=S, quantity=f"5%: method with best median {m}", value=best_method, source=src))
    for m, sign in (("APLT", 1), ("PopREO", -1)):
        col = f"{m}_ratio"
        ROWS.append(dict(section=S, quantity=f"5%: method with best median {m}",
                         value=(p5.groupby("method")[col].median() * sign).idxmax(), source=src))
    # Grids that do not cover the useful range : MovieLens 1M check
    end = curves[curves.group.eq(ML1M)].sort_values("param").groupby(["group", "model", "method"]).tail(1)
    low = end[end.replaced_share < 0.05]
    ROWS.append(dict(section=S, quantity="MovieLens 1M: methods whose last grid value replaces <5% of the items",
                     value="; ".join(f"{m}/{me} ({100 * r:.1f}%)" for m, me, r in zip(low.model, low.method, low.replaced_share)) or "none",
                     source="curves/curves_means.tsv"))
    raw_end = curves[curves.group.eq(ML1M) & curves.method.eq("additive_raw") & curves.param.eq(32.0)]
    base = curves[curves.group.eq(ML1M) & curves.method.eq("additive_raw") & curves.param.eq(0.0)].set_index("model")
    ROWS.append(dict(section=S, quantity="MovieLens 1M: additive raw at alpha = 32, replaced % and nDCG loss %",
                     value="; ".join(f"{m}: {100 * r:.0f}%, {100 * (1 - n / base.loc[m, 'nDCG_binary']):.0f}%"
                                                    for m, r, n in zip(raw_end.model, raw_end.replaced_share, raw_end.nDCG_binary)),
                     source="curves/curves_means.tsv"))
    first = curves[curves.group.eq(ML1M)]
    steps = []
    for (m, me), c in first.groupby(["model", "method"]):
        neutral = 1.0 if me == "mmr" else 0.0
        c = c.assign(dist=(c.param - neutral).abs()).sort_values("dist")
        b, s = c.iloc[0], c.iloc[1]
        steps.append((s.replaced_share, 1 - s.nDCG_binary / b.nDCG_binary))
    ROWS.append(dict(section=S, quantity="MovieLens 1M: first grid step, max replaced % and max nDCG loss %",
                     value=f"{100 * max(x for x, _ in steps):.1f}% / {100 * max(y for _, y in steps):.1f}%", source="curves/curves_means.tsv"))


# ---------------------------------------------------------------------------------------------
# Section 5.2 (RQ2): selection_cohorts, cohort_deciles, user_shares
# ---------------------------------------------------------------------------------------------
def section_a():
    S = "5.2"
    sel = read("selection_cohorts/selection_per_seed.tsv")
    glob = read("selection_cohorts/global_means.tsv")
    coh = read("selection_cohorts/cohorts_means.tsv")
    cps = read("selection_cohorts/cohorts_per_seed.tsv")
    dec = read("cohort_deciles/deciles_means.tsv")
    us = read("user_shares/user_shares_means.tsv")
    src = "selection_cohorts/selection_per_seed.tsv"
    for rule in RULES:
        s = sel[sel.rule.eq(rule)]
        both(S, f"{rule}: median selected alpha over runs", lambda f: f.alpha.median(), s, src, "{:.3g}")
        both(S, f"{rule}: largest selected alpha", lambda f: f.alpha.max(), s, src, "{:.3g}")
    w = sel.pivot_table(index=["group", "model", "seed"], columns="rule", values="alpha").reset_index()
    both(S, "runs where both rules select alpha = 0", lambda f: int(((f.nDCG_rule == 0) & (f.APLT_rule == 0)).sum()), w, src)
    zero = w[(w.nDCG_rule == 0) & (w.APLT_rule == 0)]
    both(S, "runs with alpha = 0 by case", lambda f: ", ".join(f"{label(g, m)}:{n}" for (g, m), n in f.groupby(["group", "model"]).size().items()),
         zero, src)
    # tab:punti-scelti rows for MovieLens 1M and change ranges
    piv = glob.pivot_table(index=["group", "model", "rule"], columns="config", values=["nDCG_binary", "APLT", "alpha"]).reset_index()
    piv.columns = ["_".join(c).strip("_") for c in piv.columns]
    piv["dn"] = 100 * (piv.nDCG_binary_residual / piv.nDCG_binary_baseline - 1)
    piv["da"] = 100 * (piv.APLT_residual / piv.APLT_baseline - 1)
    piv["alpha"] = piv.alpha_residual
    tab = piv[piv.group.eq(ML1M)]
    for m in MODELS:
        row = []
        for rule in RULES:
            r = tab[tab.model.eq(m) & tab.rule.eq(rule)].iloc[0]
            row.append(f"{r.alpha:.3f} & {r.dn:+.1f} & {r.da:+.1f}")
        ROWS.append(dict(section=S, quantity=f"tab:punti-scelti MovieLens 1M {m} (alpha, nDCG %, APLT %; nDCG rule & APLT rule)",
                         value=" & ".join(row), source="selection_cohorts/global_means.tsv"))
    for rule in RULES:
        r = piv[piv.rule.eq(rule)]
        both(S, f"{rule}: test nDCG change range %", lambda f: f"{f.dn.min():+.1f} .. {f.dn.max():+.1f}", r, "selection_cohorts/global_means.tsv")
        both(S, f"{rule}: max APLT increase %", lambda f: f.da.max(), r, "selection_cohorts/global_means.tsv", "{:.0f}")
        both(S, f"{rule}: cases with APLT increase", lambda f: int((f.da > 1e-9).sum()), r, "selection_cohorts/global_means.tsv")
    up = piv.pivot_table(index=["group", "model"], columns="rule", values="dn").reset_index()
    for rule in RULES:
        both(S, f"{rule}: cases with nDCG increase", lambda f, rule=rule: int((f[rule] > 1e-9).sum()), up,
             "selection_cohorts/global_means.tsv")
    both(S, "cases with nDCG increase under both rules at once", lambda f: int(((f.nDCG_rule > 1e-9) & (f.APLT_rule > 1e-9)).sum()), up,
         "selection_cohorts/global_means.tsv")
    positive = piv.groupby(["group", "model"]).alpha.max().reset_index()
    both(S, "cases with a positive selected strength (any rule)", lambda f: int((f.alpha > 0).sum()), positive, src)
    # Deciles
    srcd = "cohort_deciles/deciles_means.tsv"
    for c in COHORTS:
        d = dec[dec.cohort.eq(c)]
        both(S, f"{c}: first decile share of the list without intervention (mean over cases, %)",
             lambda f: 100 * f[f.config.eq("baseline")].d1.mean(), d, srcd, "{:.0f}")
        both(S, f"{c}: first decile share of the history (mean over cases, %)",
             lambda f: 100 * f[f.config.eq("history")].d1.mean(), d, srcd, "{:.0f}")
    wide = dec.pivot_table(index=["group", "model", "cohort"], columns="config", values="d1").reset_index()
    both(S, "list first decile > history first decile, all case x cohort", lambda f: f"{int((f.baseline > f.history).sum())} of {len(f)}", wide, srcd)
    for rule in RULES:
        for c in COHORTS:
            x = wide[wide.cohort.eq(c)]
            both(S, f"{rule} {c}: first decile decrease, mean over cases (pp)", lambda f: 100 * (f.baseline - f[rule]).mean(), x, srcd, "{:.1f}")
        both(S, f"{rule}: case x cohort with first decile decrease", lambda f: int((f.baseline - f[rule] > 1e-12).sum()), wide, srcd)
        both(S, f"{rule}: first decile below history (case x cohort)", lambda f: int((f[rule] < f.history).sum()), wide, srcd)
    # TV
    srcc = "selection_cohorts/cohorts_means.tsv"
    for c in COHORTS:
        x = coh[coh.cohort.eq(c) & coh.rule.eq("nDCG_rule")]
        both(S, f"{c}: TV without intervention, mean over cases", lambda f: f.tv_baseline.mean(), x, srcc, "{:.2f}")
    for rule in RULES:
        for c in COHORTS:
            x = coh[coh.cohort.eq(c) & coh.rule.eq(rule)]
            both(S, f"{rule} {c}: cases with TV decrease", lambda f: int((f.tv_residual < f.tv_baseline - 1e-15).sum()), x, srcc)
            both(S, f"{rule} {c}: TV reduction %, mean over cases", lambda f: 100 * (1 - f.tv_residual / f.tv_baseline).mean(), x, srcc, "{:.1f}")
    both(S, "run x cohort x rule: TV decreases / same / increases",
         lambda f: f"{int((f.tv_residual < f.tv_baseline).sum())} / {int((f.tv_residual == f.tv_baseline).sum())} / {int((f.tv_residual > f.tv_baseline).sum())} of {len(f)}",
         cps, "selection_cohorts/cohorts_per_seed.tsv")
    red = coh.assign(r=100 * (1 - coh.tv_residual / coh.tv_baseline))
    both(S, "largest TV reduction % (case, cohort, rule)", lambda f: f"{f.r.max():.1f} ({f.loc[f.r.idxmax(), 'group']}/{f.loc[f.r.idxmax(), 'model']}/{f.loc[f.r.idxmax(), 'cohort']}/{f.loc[f.r.idxmax(), 'rule']})",
         red, srcc)
    # nDCG per group (tab:ndcg-gruppi)
    ch = coh.assign(change=100 * (coh.nDCG_residual / coh.nDCG_baseline - 1))
    for rule in RULES:
        for c in COHORTS:
            x = ch[ch.cohort.eq(c) & ch.rule.eq(rule)]
            both(S, f"tab:ndcg-gruppi {rule} {c}: higher / lower / mean / min / max",
                 lambda f: f"{int((f.change > 1e-9).sum())} / {int((f.change < -1e-9).sum())} / {f.change.mean():+.1f} / {f.change.min():+.1f} / {f.change.max():+.1f}",
                 x, srcc)
    x = ch[ch.cohort.eq("niche") & ch.rule.eq("nDCG_rule") & ch.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="niche nDCG change % on MovieLens 1M, nDCG rule (per model)",
                     value=", ".join(f"{m}={v:+.2f}" for m, v in zip(x.model, x.change)), source=srcc))
    # User shares (tab:utenti-singoli)
    srcu = "user_shares/user_shares_means.tsv"
    for rule in RULES:
        for c in COHORTS:
            x = us[us.cohort.eq(c) & us.rule.eq(rule)]
            both(S, f"tab:utenti-singoli {rule} {c}: list changed / TV lower / TV higher / nDCG higher / nDCG lower (%)",
                 lambda f: " / ".join(f"{100 * f[k].mean():.0f}" for k in ("list_changed", "tv_down", "tv_up", "ndcg_up", "ndcg_down")), x, srcu)
        x = us[us.cohort.isin(COHORTS) & us.rule.eq(rule)]
        both(S, f"{rule}: case x cohort with more users closer than further (TV)", lambda f: int((f.tv_down > f.tv_up).sum()), x, srcu)
        for c in COHORTS:
            y = us[us.cohort.eq(c) & us.rule.eq(rule)]
            both(S, f"{rule} {c}: cases with more users nDCG higher than lower", lambda f: int((f.ndcg_up > f.ndcg_down).sum()), y, srcu)
        y = us[us.cohort.isin(COHORTS) & us.rule.eq(rule)]
        both(S, f"{rule}: users with same nDCG, mean over case x cohort (%)", lambda f: 100 * f.ndcg_same.mean(), y, srcu, "{:.0f}")
    a = us[us.cohort.eq("all") & us.rule.eq("nDCG_rule")]
    both(S, "users with nDCG 0 before and after, all users (%)", lambda f: 100 * f.ndcg_zero_both.mean(), a, srcu, "{:.0f}")
    ROWS.append(dict(section=S, quantity="users with nDCG 0 before and after, MovieLens 1M (%)",
                     value=f"{100 * a[a.group.eq(ML1M)].ndcg_zero_both.mean():.0f}", source=srcu))


# ---------------------------------------------------------------------------------------------
# Section 5.3 (RQ3): models without intervention and residual by encoder / loss
# ---------------------------------------------------------------------------------------------
def section_rq3():
    S = "5.3"
    curves = read("curves/curves_means.tsv")
    base = curves[curves.method.eq("residual") & curves.param.eq(0)]
    for m in MODELS:
        r = base[base.group.eq(ML1M) & base.model.eq(m)].iloc[0]
        ROWS.append(dict(section=S, quantity=f"tab:ris-modelli-base MovieLens 1M {m} (nDCG / APLT)",
                         value=f"{r.nDCG_binary:.4f} / {r.APLT:.4f}", source="curves/curves_means.tsv"))
    r = base[base.group.eq(ML1M)].set_index("model")
    ROWS.append(dict(section=S, quantity="MovieLens 1M: APLT of MF over LightGCN without intervention (BPR, softmax)",
                     value=f"{r.loc['bpr', 'APLT'] / r.loc['lightgcn', 'APLT']:.2f}, {r.loc['mf_softmax', 'APLT'] / r.loc['lightgcn_softmax', 'APLT']:.2f}",
                     source="curves/curves_means.tsv"))
    glob = read("selection_cohorts/global_means.tsv")
    piv = glob.pivot_table(index=["group", "model", "rule"], columns="config", values="APLT").reset_index()
    piv["gain"] = piv.residual / piv.baseline - 1
    w = piv.pivot_table(index=["group", "rule"], columns="model", values="gain").reset_index()
    w["lightgcn_over_mf_bpr"] = w.lightgcn > w.bpr
    w["lightgcn_over_mf_softmax"] = w.lightgcn_softmax > w.mf_softmax
    both(S, "LightGCN gains more than MF (dataset x rule x loss), count",
         lambda f: f"{int(f.lightgcn_over_mf_bpr.sum() + f.lightgcn_over_mf_softmax.sum())} of {2 * len(f)}", w, "selection_cohorts/global_means.tsv")
    w["bpr_over_softmax_mf"] = w.bpr > w.mf_softmax
    w["bpr_over_softmax_lgcn"] = w.lightgcn > w.lightgcn_softmax
    x = w[w.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="MovieLens 1M: APLT gain % at selected points (MF-BPR, MF-softmax, LightGCN-BPR, LightGCN-softmax) per rule",
                     value="; ".join(f"{r.rule}: {100 * r.bpr:.1f}, {100 * r.mf_softmax:.1f}, {100 * r.lightgcn:.1f}, {100 * r.lightgcn_softmax:.1f}" for r in x.itertuples()),
                     source="selection_cohorts/global_means.tsv"))


# ---------------------------------------------------------------------------------------------
# Section 5.4.1-5.4.3 (RQ4): stationarity, R0-R3, TV, temperature
# ---------------------------------------------------------------------------------------------
def section_rq4():
    S = "5.4"
    # The stationarity table of the text is the MovieLens 1M one.
    st = pd.read_csv(RESULTS / "stationarity/summary.tsv", sep="\t").query("group == @ML1M")
    sps = pd.read_csv(RESULTS / "stationarity/per_seed.tsv", sep="\t").query("group == @ML1M")
    for r in st.itertuples():
        ROWS.append(dict(section=S, quantity=f"tab:stazionarieta MovieLens 1M {r.checkpoint} (epoch, val nDCG, angle, eps)",
                         value=f"{r.epoch:.0f} & {r.validation_ndcg:.4f} & {r.angle_deg:.1f} & {r.epsilon:.2f}", source="stationarity/summary.tsv"))
    best = sps[sps.checkpoint.eq("best")]
    ROWS.append(dict(section=S, quantity="MovieLens 1M MF-softmax selected epochs per seed",
                     value=", ".join(str(e) for e in best.epoch), source="stationarity/per_seed.tsv"))
    angle = st[st.checkpoint.eq("best")].angle_deg.iloc[0]
    ROWS.append(dict(section=S, quantity="MovieLens 1M: sine of the selected-checkpoint angle (% of the step that is orthogonal)",
                     value=f"{100 * np.sin(np.radians(angle)):.0f}", source="stationarity/summary.tsv"))
    rep = read("list_changes/replaced_per_seed.tsv")
    rep = rep.groupby(["group", "model", "method", "alpha"], as_index=False).replaced_share.mean()
    r0 = rep[rep.group.eq(ML1M) & rep.model.eq("mf_softmax") & rep.method.eq("R0")].set_index("alpha").replaced_share
    ROWS.append(dict(section=S, quantity="tab:r0-sostituiti MovieLens 1M (angle; replaced at 0.1, 0.2, 0.4, 0.8)",
                     value=f"{angle:.1f} & " + " & ".join(f"{100 * r0.loc[a]:.1f}" for a in (0.1, 0.2, 0.4, 0.8)), source="list_changes/replaced_per_seed.tsv"))
    # R0-R3 on the dense grid, test, means over seeds
    dense = read("dense_grid/curves_per_seed.tsv")
    dense = dense[dense.phase.eq("test")]
    runs = dense
    means = dense.groupby(["group", "model", "method", "alpha"], as_index=False)[["nDCG_binary", "APLT"]].mean()
    means = means.merge(rep, on=["group", "model", "method", "alpha"])
    src = "dense_grid/curves_per_seed.tsv, list_changes/replaced_per_seed.tsv"

    def at(f, method, alpha, col):
        return f[f.method.eq(method) & f.alpha.eq(alpha)].set_index(["group", "model"])[col]

    def base(f, col):
        return f[f.method.eq("R3") & f.alpha.eq(0)].set_index(["group", "model"])[col]

    both(S, "alpha 0.2: cases where R0 and R1 both replace <15%",
         lambda f: int(((at(f, "R0", 0.2, "replaced_share") < .15) & (at(f, "R1", 0.2, "replaced_share") < .15)).sum()), means, src)
    both(S, "alpha 0.2: R2 and R3 replaced % range",
         lambda f: f"{100 * min(at(f, 'R2', 0.2, 'replaced_share').min(), at(f, 'R3', 0.2, 'replaced_share').min()):.0f} .. {100 * max(at(f, 'R2', 0.2, 'replaced_share').max(), at(f, 'R3', 0.2, 'replaced_share').max()):.0f}",
         means, src)
    x = means[means.group.eq(ML1M) & means.alpha.eq(0.2)].pivot(index="model", columns="method", values="replaced_share")
    ROWS.append(dict(section=S, quantity="MovieLens 1M: replaced % at alpha 0.2 (R0/R1/R2/R3)",
                     value="; ".join(f"{m}: " + "/".join(f"{100 * x.loc[m, v]:.0f}" for v in ("R0", "R1", "R2", "R3")) for m in x.index), source=src))
    both(S, "alpha 0.8: R1 nDCG > R0 nDCG, cases", lambda f: int(better(at(f, "R1", 0.8, "nDCG_binary"), at(f, "R0", 0.8, "nDCG_binary")).sum()), means, src)
    both(S, "alpha 0.8: R1 APLT < R0 APLT, cases", lambda f: int(better(at(f, "R0", 0.8, "APLT"), at(f, "R1", 0.8, "APLT")).sum()), means, src)

    def no_free(f, method):
        out = 0
        for (g, m), c in f[f.method.eq(method)].groupby(["group", "model"]):
            b = c[c.alpha.eq(0)].iloc[0]
            ok = c[c.alpha.gt(0) & (c.nDCG_binary >= b.nDCG_binary * (1 - EPS)) & better(c.APLT, b.APLT)]
            out += ok.empty
        return out
    for v, t in (("R0", 3), ("R1", 3), ("R2", 0), ("R3", 0)):
        both(S, f"{v}: cases with no alpha raising APLT without lowering nDCG (mean curve)", lambda f, v=v: no_free(f, v), means, src)
    both(S, "alpha 0.2: R2 replaces more and higher APLT than R1, cases",
         lambda f: int((better(at(f, "R2", 0.2, "replaced_share"), at(f, "R1", 0.2, "replaced_share")) & better(at(f, "R2", 0.2, "APLT"), at(f, "R1", 0.2, "APLT"))).sum()),
         means, src)
    both(S, "alpha 0.2: R2 APLT change % range", lambda f: f"{100 * (at(f, 'R2', 0.2, 'APLT') / base(f, 'APLT') - 1).min():+.0f} .. {100 * (at(f, 'R2', 0.2, 'APLT') / base(f, 'APLT') - 1).max():+.0f}", means, src)
    both(S, "alpha 0.2: R2 nDCG >= baseline, cases", lambda f: int((at(f, "R2", 0.2, "nDCG_binary") >= base(f, "nDCG_binary") * (1 - EPS)).sum()), means, src)

    def runs_free(f, method):
        n = 0
        tot = 0
        for _, c in f[f.method.eq(method)].groupby(["group", "model", "seed"]):
            b = c[c.alpha.eq(0)].iloc[0]
            ok = c[c.alpha.gt(0) & (c.nDCG_binary >= b.nDCG_binary * (1 - EPS)) & better(c.APLT, b.APLT)]
            n += not ok.empty
            tot += 1
        return f"{n} of {tot}"
    both(S, "R2: runs with an alpha raising APLT without lowering nDCG", lambda f: runs_free(f, "R2"), runs, src)
    both(S, "R3: runs with an alpha raising APLT without lowering nDCG", lambda f: runs_free(f, "R3"), runs, src)
    both(S, "alpha 0.2: R2 and R3 both raise APLT, cases", lambda f: int((better(at(f, "R2", 0.2, "APLT"), base(f, "APLT")) & better(at(f, "R3", 0.2, "APLT"), base(f, "APLT"))).sum()), means, src)
    both(S, "alpha 0.2: R3 APLT change % range", lambda f: f"{100 * (at(f, 'R3', 0.2, 'APLT') / base(f, 'APLT') - 1).min():+.0f} .. {100 * (at(f, 'R3', 0.2, 'APLT') / base(f, 'APLT') - 1).max():+.0f}", means, src)
    both(S, "alpha 0.2: R1 raises / lowers APLT, cases", lambda f: f"{int(better(at(f, 'R1', 0.2, 'APLT'), base(f, 'APLT')).sum())} / {int(better(base(f, 'APLT'), at(f, 'R1', 0.2, 'APLT')).sum())}", means, src)
    both(S, "alpha 0.2: R3 APLT > R2 APLT, cases", lambda f: int(better(at(f, "R3", 0.2, "APLT"), at(f, "R2", 0.2, "APLT")).sum()), means, src)
    both(S, "alpha 0.2: R3 nDCG < R2 nDCG, cases", lambda f: int(better(at(f, "R2", 0.2, "nDCG_binary"), at(f, "R3", 0.2, "nDCG_binary")).sum()), means, src)
    both(S, "alpha 0.2: R3 nDCG > R2 nDCG (list)", lambda f: ", ".join(label(*k) for k, v in better(at(f, "R3", 0.2, "nDCG_binary"), at(f, "R2", 0.2, "nDCG_binary")).items() if v), means, src)
    x = means[means.group.eq(ML1M) & means.alpha.eq(0.2)].set_index(["model", "method"])
    b0 = means[means.group.eq(ML1M) & means.alpha.eq(0) & means.method.eq("R3")].set_index("model")
    ROWS.append(dict(section=S, quantity="MovieLens 1M at alpha 0.2: nDCG % / APLT % for R0, R1, R2, R3",
                     value="; ".join(f"{m}: " + ", ".join(f"{v} {100 * (x.loc[(m, v), 'nDCG_binary'] / b0.loc[m, 'nDCG_binary'] - 1):+.1f}/{100 * (x.loc[(m, v), 'APLT'] / b0.loc[m, 'APLT'] - 1):+.0f}" for v in ("R0", "R1", "R2", "R3")) for m in MODELS),
                     source=src))
    # TV
    tv = read("calibration_tv/tv_per_seed.tsv")
    tvm = tv.groupby(["group", "model", "method", "alpha"], as_index=False).tv.mean()
    tvc = read("calibration_tv/tv_cohorts_means.tsv")
    srct = "calibration_tv/tv_per_seed.tsv"

    def tva(f, method, alpha):
        return f[f.method.eq(method) & f.alpha.eq(alpha)].set_index([c for c in ("group", "model", "seed", "cohort") if c in f])["tv"]

    both(S, "TV without intervention, range over cases", lambda f: f"{tva(f, 'R3', 0.0).min():.2f} .. {tva(f, 'R3', 0.0).max():.2f}", tvm, srct)
    for a in (0.1, 0.2):
        both(S, f"alpha {a}: R2 and R3 lower TV, cases", lambda f, a=a: int(((tva(f, "R2", a) < tva(f, "R2", 0.0)) & (tva(f, "R3", a) < tva(f, "R3", 0.0))).sum()), tvm, srct)
        both(S, f"alpha {a}: R2 and R3 lower TV, runs", lambda f, a=a: f"{int(((tva(f, 'R2', a) < tva(f, 'R2', 0.0)) & (tva(f, 'R3', a) < tva(f, 'R3', 0.0))).sum())} of {len(tva(f, 'R2', 0.0))}", tv, srct)
    red = lambda f, v, a: 100 * (1 - tva(f, v, a) / tva(f, v, 0.0))  # noqa: E731
    both(S, "alpha 0.2: TV reduction % range (R2, R3)", lambda f: f"{min(red(f, 'R2', .2).min(), red(f, 'R3', .2).min()):.0f} .. {max(red(f, 'R2', .2).max(), red(f, 'R3', .2).max()):.0f}", tvm, srct)
    for v in ("R0", "R1", "R2", "R3"):
        both(S, f"alpha 0.2: mean TV reduction % {v}", lambda f, v=v: red(f, v, .2).mean(), tvm, srct, "{:.1f}")
    for c in COHORTS:
        x = tvc[tvc.cohort.eq(c)]
        both(S, f"alpha 0.2 {c}: R2 and R3 lower TV, cases", lambda f: int(((tva(f, "R2", .2) < tva(f, "R2", 0.0)) & (tva(f, "R3", .2) < tva(f, "R3", 0.0))).sum()), x, "calibration_tv/tv_cohorts_means.tsv")
        both(S, f"alpha 0.2 {c}: mean TV reduction % (R2, R3)", lambda f: f"{red(f, 'R2', .2).mean():.1f}, {red(f, 'R3', .2).mean():.1f}", x, "calibration_tv/tv_cohorts_means.tsv")
    both(S, "alpha 0.2: R2 TV < R1 TV, cases", lambda f: int((tva(f, "R2", .2) < tva(f, "R1", .2)).sum()), tvm, srct)

    def r1_up_everywhere(f):
        out = []
        for (g, m), c in f[f.method.eq("R1")].groupby(["group", "model"]):
            b = c[c.alpha.eq(0)].tv.iloc[0]
            if (c[c.alpha.gt(0)].tv > b).all():
                out.append(label(g, m))
        return ", ".join(out) or "none"
    both(S, "R1 raises TV at every positive alpha (cases)", r1_up_everywhere, tvm, srct)

    def minimum(f, v):
        rows = []
        for (g, m), c in f[f.method.eq(v)].groupby(["group", "model"]):
            b = c[c.alpha.eq(0)].tv.iloc[0]
            k = c.loc[c.tv.idxmin()]
            rows.append((g, m, k.alpha, 100 * (1 - k.tv / b)))
        return pd.DataFrame(rows, columns=["group", "model", "alpha", "reduction"])
    for v in ("R2", "R3"):
        both(S, f"{v}: alpha of the TV minimum, range", lambda f, v=v: f"{minimum(f, v).alpha.min():.2f} .. {minimum(f, v).alpha.max():.2f}", tvm, srct)
        both(S, f"{v}: TV reduction at the minimum, range %", lambda f, v=v: f"{minimum(f, v).reduction.min():.0f} .. {minimum(f, v).reduction.max():.0f}", tvm, srct)
        both(S, f"alpha 0.8: {v} TV above baseline, cases", lambda f, v=v: int((tva(f, v, .8) > tva(f, v, 0.0)).sum()), tvm, srct)
    both(S, "R3 minimum at smaller alpha than R2, cases",
         lambda f: int((minimum(f, "R3").set_index(["group", "model"]).alpha < minimum(f, "R2").set_index(["group", "model"]).alpha).sum()), tvm, srct)
    x = minimum(tvm[tvm.group.eq(ML1M)], "R3")
    ROWS.append(dict(section=S, quantity="MovieLens 1M: R3 TV minimum (alpha, reduction %)",
                     value="; ".join(f"{r.model}: {r.alpha:.2f}, {r.reduction:.1f}" for r in x.itertuples()), source=srct))
    # Temperature table
    tm = read("personal_temperature/temperature_means.tsv")
    for r in tm[tm.group.eq(ML1M)].itertuples():
        ROWS.append(dict(section=S, quantity=f"tab:temperatura-effettiva MovieLens 1M {r.model} (tau, median tau_u, eff. cand. tau, tau_u)",
                         value=f"{r.tau:g} & {r.tau_u_median:.2f} & {r.effective_candidates_tau:.0f} & {r.effective_candidates_tau_u:.0f}",
                         source="personal_temperature/temperature_means.tsv"))
    both(S, "effective candidates with tau, range", lambda f: f"{f.effective_candidates_tau.min():.1f} .. {f.effective_candidates_tau.max():.0f}", tm, "personal_temperature/temperature_means.tsv")
    both(S, "effective candidates with tau_u, range", lambda f: f"{f.effective_candidates_tau_u.min():.0f} .. {f.effective_candidates_tau_u.max():.0f}", tm, "personal_temperature/temperature_means.tsv")
    both(S, "cases with median tau_u between 0.5 and 0.76 times tau", lambda f: int(((f.tau_u_median / f.tau).between(0.5, 0.765)).sum()), tm, "personal_temperature/temperature_means.tsv")
    both(S, "cases with median tau_u > tau (list)", lambda f: ", ".join(label(g, m) for g, m, a, b in zip(f.group, f.model, f.tau_u_median, f.tau) if a > b), tm, "personal_temperature/temperature_means.tsv")
    both(S, "cases where the floor sigma_min binds (share > 0)", lambda f: ", ".join(f"{label(g, m)} {100 * s:.0f}%" for g, m, s in zip(f.group, f.model, f.share_at_floor) if s > 0), tm, "personal_temperature/temperature_means.tsv")


# ---------------------------------------------------------------------------------------------
# Sections 5.4.3-5.4.4: temperature multiplier t, direction controls, 500 candidates
# ---------------------------------------------------------------------------------------------
def reading(curve, share):
    """Reading point of the summary block on one mean test curve (columns alpha, nDCG_binary, APLT)."""
    base = curve[curve.alpha.eq(0)].iloc[0]
    ok = curve[curve.nDCG_binary >= share * base.nDCG_binary * (1 - EPS)]
    top = ok.APLT.max()
    if not better(top, base.APLT):
        return base, base
    tied = ok[ok.APLT >= top * (1 - EPS)]
    return tied.sort_values(["nDCG_binary", "alpha"], ascending=[False, True]).iloc[0], base


def points(frame, key):
    rows = []
    for (g, m, k), c in frame.groupby(["group", "model", key]):
        for share in (1.0, 0.95):
            pt, base = reading(c, share)
            rows.append(dict(group=g, model=m, variant=k, threshold=share, alpha=pt.alpha, ratio=pt.APLT / base.APLT,
                             raised=bool(better(pt.APLT, base.APLT)), at_end=bool(pt.alpha == c.alpha.max() and pt.alpha > 0)))
    return pd.DataFrame(rows)


def section_cde():
    S = "5.4"
    # C: multiplier t
    c = read("temperature/curves_means.tsv")
    c = c[c.phase.eq("test")]
    pc = points(c, "t")
    src = "temperature/curves_means.tsv"
    order = ["0.5", "1", "1.5", "2", "2.5", "3", "4", "uniform"]
    pc["variant"] = pc.variant.astype(str)
    for share, name in ((1.0, "no loss"), (0.95, "5%")):
        x = pc[pc.threshold.eq(share)]
        ref = x[x.variant.eq("1")].set_index(["group", "model"]).ratio
        for t in order:
            y = x[x.variant.eq(t)]
            both(S, f"tab:temperatura-moltiplicatore {name} t={t}: median APLT ratio", lambda f: f.ratio.median(), y, src, "{:.2f}")
            if t != "1":
                both(S, f"tab:temperatura-moltiplicatore {name} t={t}: cases above t=1",
                     lambda f: int(better(f.set_index(["group", "model"]).ratio, ref.loc[f.set_index(["group", "model"]).index]).sum()), y, src)
            both(S, f"C {name} t={t}: cases raising APLT", lambda f: int(f.raised.sum()), y, src)
        both(S, f"C {name}: max reading points at the end of the grid (t>=2, uniform)",
             lambda f: int(f[f.variant.isin(["2", "2.5", "3", "4", "uniform"])].groupby("variant").at_end.sum().max()), x, src)
        both(S, f"C {name}: t=0.5 below t=1, cases",
             lambda f: int(better(f[f.variant.eq("1")].set_index(["group", "model"]).ratio, f[f.variant.eq("0.5")].set_index(["group", "model"]).ratio).sum()), x, src)
    a4 = c[c.alpha.eq(0.4)]
    both(S, "C alpha 0.4: t=0.5 replaces >50%, cases", lambda f: int((f[f.t.astype(str).eq("0.5")].replaced_share > .5).sum()), a4, src)
    both(S, "C alpha 0.4: uniform replaces <1/3, cases", lambda f: int((f[f.t.astype(str).eq("uniform")].replaced_share < 1 / 3).sum()), a4, src)
    # D: direction controls
    d = read("direction_controls/curves_means.tsv")
    pdd = points(d, "control")
    src = "direction_controls/curves_means.tsv"
    for share, name in ((1.0, "no loss"), (0.95, "5%")):
        x = pdd[pdd.threshold.eq(share)]
        res = x[x.variant.eq("residual")].set_index(["group", "model"]).ratio
        for k in ("residual", "history", "neg_candidates", "history_catalog", "permuted", "mean_history"):
            y = x[x.variant.eq(k)]
            both(S, f"tab:controlli-direzione {name} {k}: median APLT ratio", lambda f: f.ratio.median(), y, src, "{:.2f}")
            both(S, f"tab:controlli-direzione {name} {k}: raised", lambda f: int(f.raised.sum()), y, src)
            if k != "residual":
                both(S, f"tab:controlli-direzione {name} {k}: above residual",
                     lambda f: int(better(f.set_index(["group", "model"]).ratio, res.loc[f.set_index(["group", "model"]).index]).sum()), y, src)
        w = x.pivot_table(index=["group", "model"], columns="variant", values="ratio").reset_index()
        both(S, f"D {name}: residual > -m_u, cases", lambda f: int(better(f.residual, f.neg_candidates).sum()), w, src)
        both(S, f"D {name}: residual > permuted and > mean history, cases", lambda f: int((better(f.residual, f.permuted) & better(f.residual, f.mean_history)).sum()), w, src)
        both(S, f"D {name}: permuted < -m_u, cases", lambda f: int(better(f.neg_candidates, f.permuted).sum()), w, src)
        both(S, f"D {name}: residual is the only direction raising APLT in every case",
             lambda f: ", ".join(k for k, v in f.groupby("variant").raised.all().items() if v) or "none", x, src)
    a4 = d[d.alpha.eq(0.4)]
    for k in ("residual", "history", "neg_candidates", "history_catalog", "permuted", "mean_history"):
        both(S, f"tab:controlli-direzione alpha 0.4 {k}: median replaced %",
             lambda f: 100 * f[f.control.eq(k)].replaced_share.median(), a4, src, "{:.0f}")
    e8 = d[d.alpha.eq(0.8)]
    both(S, "D alpha 0.8: max replaced % for h_u and h_u - q", lambda f: 100 * f[f.control.isin(["history", "history_catalog"])].replaced_share.max(), e8, src, "{:.0f}")
    both(S, "D alpha 0.8: min replaced % for the residual", lambda f: 100 * f[f.control.eq("residual")].replaced_share.min(), e8, src, "{:.0f}")
    nd = d.groupby(["group", "model", "control"]).apply(lambda c: c.nDCG_binary.max() / c[c.alpha.eq(0)].nDCG_binary.iloc[0] - 1, include_groups=False).rename("gain").reset_index()
    best_dir = nd.loc[nd.groupby(["group", "model"]).gain.idxmax()]
    x = best_dir[best_dir.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="MovieLens 1M: direction with the largest nDCG increase (max over alpha) per model",
                     value="; ".join(f"{r.model}: {r.control} {100 * r.gain:+.1f}%" for r in x.itertuples()), source=src))
    # E: 500 candidates
    e = read("candidates/curves_means.tsv")
    e = e[e.phase.eq("test")]
    pe = points(e, "candidates")
    src = "candidates/curves_means.tsv"
    for share, name in ((1.0, "no loss"), (0.95, "5%")):
        x = pe[pe.threshold.eq(share)]
        w = x.pivot_table(index=["group", "model"], columns="variant", values="ratio").reset_index()
        r = x.pivot_table(index=["group", "model"], columns="variant", values="raised").reset_index()
        both(S, f"E {name}: median APLT ratio 500 vs 200", lambda f: f"{f[500].median():.2f} vs {f[200].median():.2f}", w, src)
        both(S, f"E {name}: 500 above 200, cases", lambda f: int(better(f[500], f[200]).sum()), w, src)
        both(S, f"E {name}: cases raising APLT with 200 and with 500", lambda f: int((f[200].astype(bool) & f[500].astype(bool)).sum()), r, src)
        for m in (200, 500):
            both(S, f"tab:candidati-m {name} M={m}: cases raising APLT", lambda f: int(f[m].astype(bool).sum()), r, src)
    a4 = e[e.alpha.eq(0.4)]
    for m in (200, 500):
        both(S, f"tab:candidati-m alpha 0.4 M={m}: median replaced %",
             lambda f: 100 * f[f.candidates.eq(m)].replaced_share.median(), a4, src, "{:.0f}")


# ---------------------------------------------------------------------------------------------
# Section 5.1, angular plane (F) and norm/direction (G)
# ---------------------------------------------------------------------------------------------
def section_fg():
    S = "5.1"
    f = read("angular_plane/axes_means.tsv")
    src = "angular_plane/axes_means.tsv"
    for m in MODELS:
        row = []
        for v in ("raw", "normalized"):
            r = f[f.group.eq(ML1M) & f.model.eq(m) & f.variant.eq(v)].iloc[0]
            row.append(f"{r.spearman_b1_all:.2f} & {r.spearman_b2_all_abs:.2f}")
        ROWS.append(dict(section=S, quantity=f"tab:esp-angolare-assi MovieLens 1M {m} (raw b1, b2; normalized b1, b2)",
                         value=" & ".join(row), source=src))
    both(S, "angular plane: b1 Spearman range", lambda x: f"{x.spearman_b1_all.min():.2f} .. {x.spearman_b1_all.max():.2f}", f, src)
    both(S, "angular plane: max |Spearman b2|", lambda x: x.spearman_b2_all_abs.max(), f, src, "{:.2f}")
    # share of long-tail items moving away from the short head along b1 at +-30 degrees, minimum over cases
    both(S, "angular plane: min share with dc1 > 0 at +-30 (all cases, both variants)",
         lambda x: min(x["t+30_dc1_pos"].min(), x["t-30_dc1_pos"].min()), f, src, "{:.2f}")
    both(S, "angular plane: min share with dc1 < 0 at +-30 (all cases, both variants)",
         lambda x: min((1 - x["t+30_dc1_pos"]).min(), (1 - x["t-30_dc1_pos"]).min()), f, src, "{:.2f}")
    g = read("norm_direction/cases_with_aplt.tsv")
    ROWS.append(dict(section=S, quantity="G MovieLens 1M: Spearman norm / direction per model",
                     value="; ".join(f"{r.model}: rho norm {r.norm_spearman_all:.2f}, rho direction {r.dir_spearman_all:.2f}, gap share of norm {100 * r.gap_norm_share:.1f}%, |mu_H-mu_T| hat {r.mu_hat_diff_norm:.3f}" for r in g[g.group.eq(ML1M)].itertuples()), source="norm_direction/cases_with_aplt.tsv"))


def section_b2():
    """Attenuation paragraph and remaining additive / angular sentences of 5.1."""
    S = "5.1"
    src = "summary/points.tsv"
    p = read("summary/points.tsv", round_trip=False)
    curves = read("curves/curves_means.tsv")
    ATT = ["attenuation_simple", "attenuation_norm_preserving", "attenuation_covariance", "attenuation_covariance_b"]
    p0, p5 = p[p.threshold.eq(1.0)], p[p.threshold.eq(0.95)]
    w0 = p0.pivot(index=["group", "model"], columns="method", values="APLT_point").reset_index()
    w5 = p5.pivot(index=["group", "model"], columns="method", values="APLT_point").reset_index()
    r5 = p5.pivot(index=["group", "model"], columns="method", values="APLT_ratio").reset_index()
    x = p0[p0.method.eq("attenuation_norm_preserving") & p0.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="norm-preserving no-loss APLT ratio on MovieLens 1M (per model)",
                     value=", ".join(f"{m}={v:.2f}" for m, v in zip(x.model, x.APLT_ratio)), source=src))
    both(S, "no loss: norm-preserving APLT > MMR, cases", lambda f: int(better(f.attenuation_norm_preserving, f.mmr).sum()), w0, src)
    both(S, "no loss: norm-preserving APLT > xQuAD smooth, cases", lambda f: int(better(f.attenuation_norm_preserving, f.xquad_smooth).sum()), w0, src)

    def all_lower(f):
        out = []
        for (g, m), c in f[f.method.isin(ATT)].groupby(["group", "model"]):
            base = c[c.param.eq(0)].APLT.iloc[0]
            if (c[c.param.gt(0)].APLT < base).all():
                out.append(f"{label(g, m)} (max drop {100 * (1 - c[c.param.gt(0)].APLT.min() / base):.0f}%)")
        return "; ".join(out) or "none"
    both(S, "cases where all four attenuations lower APLT at every strength", all_lower, curves, "curves/curves_means.tsv")
    x = p5[p5.method.eq("attenuation_norm_preserving") & p5.group.eq(ML1M)]
    ROWS.append(dict(section=S, quantity="norm-preserving 5% APLT ratio on MovieLens 1M (median; per model)",
                     value=f"{x.APLT_ratio.median():.2f}; " + ", ".join(f"{m}={v:.2f}" for m, v in zip(x.model, x.APLT_ratio)), source=src))
    both(S, "5%: norm-preserving has the most exposure among the four attenuations, cases",
         lambda f: int(np.all([better(f.attenuation_norm_preserving, f[o]) for o in ATT if o != "attenuation_norm_preserving"], axis=0).sum()), w5, src)
    att_up = r5[(r5[ATT] > 1 + 1e-12).any(axis=1)]
    both(S, "5%: cases in which attenuation raises exposure (any variant)", lambda f: len(f), att_up, src)
    both(S, "5%: covariance-aware > control on b, among those cases", lambda f: int(better(f.attenuation_covariance, f.attenuation_covariance_b).sum()),
         w5[w5.set_index(["group", "model"]).index.isin(att_up.set_index(["group", "model"]).index)], src)
    for m, sign in (("ARP", -1), ("ItemCoverage", 1), ("Gini", -1), ("PopREO", -1)):
        def improved(f, m=m, sign=sign):
            keys = att_up[att_up.group.isin(f.group.unique())].set_index(["group", "model"]).index
            g = f[f.method.isin(ATT)].set_index(["group", "model"])
            g = g[g.index.isin(keys)]
            return f"{int(better(g[f'{m}_point'], g[f'{m}_base'], sign).sum())} of {len(g)}"
        both(S, f"5%: attenuation variants x cases (where attenuation raises exposure) improving {m}", improved, p5, src)
    w = p5.pivot(index=["group", "model"], columns="method", values="ARP_ratio").reset_index()
    sub = w[w.set_index(["group", "model"]).index.isin(att_up.set_index(["group", "model"]).index)]
    both(S, "5%: norm-preserving ARP < raw additive ARP, among those cases", lambda f: f"{int((f.attenuation_norm_preserving < f.additive_raw).sum())} of {len(f)}", sub, src)
    both(S, "5%: ARP ratio medians norm-preserving vs raw additive (those cases)", lambda f: f"{f.attenuation_norm_preserving.median():.2f} vs {f.additive_raw.median():.2f}", sub, src)
    # additive normalized lowers APLT with LightGCN (any strength below base at all positive values?)
    for method in ("additive_normalized",):
        x = curves[curves.group.eq(ML1M) & curves.method.eq(method)]
        out = []
        for m, c in x.groupby("model"):
            base = c[c.param.eq(0)].APLT.iloc[0]
            out.append(f"{m}: max {c.APLT.max() / base:.2f}, min {c.APLT.min() / base:.2f}")
        ROWS.append(dict(section=S, quantity="MovieLens 1M additive normalized: APLT ratio range over the grid",
                         value="; ".join(out), source="curves/curves_means.tsv"))
    for method in ("angular_raw", "angular_normalized"):
        x = p5[p5.method.eq(method) & p5.group.eq(ML1M)]
        ROWS.append(dict(section=S, quantity=f"MovieLens 1M {method} 5%: APLT ratio and replaced % per model",
                         value=", ".join(f"{m}={v:.2f} ({100 * s:.1f}%)" for m, v, s in zip(x.model, x.APLT_ratio, x.replaced_share)), source=src))
    x = p5[p5.method.eq("additive_raw")]
    both(S, "additive raw 5%: ARP and Coverage medians (less popular %, coverage %)",
         lambda f: f"{100 * (1 - f.ARP_ratio.median()):.0f}% less popular, coverage +{100 * (f.ItemCoverage_ratio.median() - 1):.0f}%", x, src)


SECTIONS = ["b", "b2", "a", "rq3", "rq4", "cde", "fg"]


def compare(frame, reference):
    """Rows of `frame` that differ from `reference` (text equal, or numbers within TOLERANCE)."""
    merged = frame.astype(str).merge(reference, on=["section", "quantity"], how="outer", suffixes=("", "_ref"),
                                     indicator="presence")
    bad = []
    for r in merged.to_dict("records"):
        if r["presence"] != "both":
            where = "output" if r["presence"] == "right_only" else "reference"
            bad.append((r["section"], r["quantity"], f"missing in the {where}"))
            continue
        same = r["value"] == r["value_ref"]
        if not same:
            try:
                same = abs(float(r["value"]) - float(r["value_ref"])) <= TOLERANCE
            except ValueError:
                pass
        if not same or r["source"] != r["source_ref"]:
            bad.append((r["section"], r["quantity"],
                        f"{r['value']!r} [{r['source']}] vs {r['value_ref']!r} [{r['source_ref']}]"))
    return bad


def main(argv=None):
    global RESULTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="run directory or results/thesis")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="TSV to write")
    action.add_argument("--check", action="store_true", help="compare with <results>/numbers/numbers.tsv")
    args = p.parse_args(argv)
    RESULTS = args.results.resolve()
    ROWS.clear()
    for name in SECTIONS:
        globals()[f"section_{name}"]()
    frame = pd.DataFrame(ROWS)
    assert not frame.duplicated(["section", "quantity"]).any()
    if args.check:
        reference = pd.read_csv(RESULTS / "numbers/numbers.tsv", sep="\t", dtype=str, keep_default_na=False)
        bad = compare(frame, reference)
        for row in bad:
            print("DIFF", *row, sep="\t")
        print(f"{len(frame)} numbers, {len(bad)} differences from {RESULTS / 'numbers/numbers.tsv'}")
        sys.exit(1 if bad else 0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, sep="\t", index=False)
    print(f"{len(frame)} numbers written to {args.out}")


if __name__ == "__main__":
    main()
