"""Markdown tables of the norm/direction analysis and of the PopDCL comparison.

Reads only `--results DIR`, a run directory of `scripts.thesis` or the saved tables in
`results/thesis` (same layout):
- norm_direction/cases_with_aplt.tsv: per case, the measures of the item norms and directions and
  the APLT@10 ratios of the global methods at their reading points (two tables: main measures and
  details);
- norm_direction/correlations*.tsv: Spearman correlation of each measure with the APLT@10 ratios
  over the cases, and over the cases without MovieLens 100K; the case counts come from the column
  names (`spearman_<n>`, `spearman_no_ml100k_<n>`, `mf_higher_measure_of_<n>`);
- popdcl/popdcl_means.tsv and popdcl/comparison.tsv: PopDCL at its selected temperature, and the
  four models without intervention and with the residual at the two selected points against it.

Prints the tables, or writes norm_direction.md and popdcl.md into `--out`.

    python -m scripts.thesis.tables --results results/thesis [--out OUT]
"""
import argparse
from pathlib import Path
import re

import pandas as pd

G_NAMES = {"ml100k_temporal": "MovieLens 100K", "ml1m_temporal": "MovieLens 1M", "amazon_temporal": "Amazon",
           "lastfm_provided": "LastFM"}
H_NAMES = {"ml100k_temporal": "MovieLens 100K", "ml1m_temporal": "MovieLens 1M",
           "amazon_temporal": "Amazon Video Games", "lastfm_provided": "LastFM"}
MODELS = {"popdcl": "PopDCL", "bpr": "MF-BPR", "mf_softmax": "MF-softmax", "lightgcn": "LightGCN-BPR",
          "lightgcn_softmax": "LightGCN-softmax"}
CONFIGS = {"no_intervention": "no intervention", "residual_nDCG_rule": "residual, nDCG rule",
           "residual_APLT_rule": "residual, APLT rule"}

MAIN = [("norm_spearman_all", "ρ norm", ".2f"), ("dir_spearman_all", "ρ direction", ".2f"),
        ("cos_v_vhat", "cos(v, v̂)", ".3f"), ("eval_share_dot_vhat_pos", "users p·v̂>0", ".1%"),
        ("eval_share_dot_v_pos", "users p·v>0", ".1%"), ("gap_norm_share", "norm share of gap", ".1%"),
        ("mu_hat_diff_norm", "‖μ̂_H−μ̂_T‖", ".3f"), ("APLT_ratio_additive_raw", "additive raw", ".2f"),
        ("APLT_ratio_additive_normalized", "additive norm.", ".2f"), ("APLT_ratio_angular_raw", "angular raw", ".2f"),
        ("APLT_ratio_attenuation_norm_preserving", "att. norm-pres.", ".2f")]
DETAIL = [("norm_spearman_tail", "ρ norm LT", ".2f"), ("norm_auc", "AUC norm", ".3f"),
          ("norm_ratio_head_tail", "norm SH/LT", ".2f"), ("norm_cv", "CV norm", ".3f"),
          ("dir_spearman_tail", "ρ direction LT", ".2f"), ("dir_auc", "AUC direction", ".3f"),
          ("mu_diff_norm_rel", "‖μ_H−μ_T‖/norm", ".3f"), ("eval_median_cos_v", "med cos(p,v)", ".3f"),
          ("eval_median_cos_vhat", "med cos(p,v̂)", ".3f"), ("gap_mean", "gap", ".3f"),
          ("gap_cos_mean", "gap_cos", ".3f"), ("gap_pos_share", "gap>0", ".1%"),
          ("gap_cos_pos_share", "gap_cos>0", ".1%")]
CORRELATED = [("mu_hat_diff_norm", "‖μ̂_H−μ̂_T‖"), ("dir_spearman_all", "ρ direction"), ("dir_auc", "AUC direction"),
              ("cos_v_vhat", "cos(v, v̂)"), ("eval_share_dot_vhat_pos", "users p·v̂>0"),
              ("eval_share_dot_v_pos", "users p·v>0"), ("mu_diff_norm_rel", "‖μ_H−μ_T‖/norm"),
              ("eval_median_cos_vhat", "med cos(p,v̂)"), ("norm_ratio_head_tail", "norm SH/LT"),
              ("norm_cv", "CV norm"), ("gap_norm_share", "norm share of gap"), ("norm_auc", "AUC norm"),
              ("norm_spearman_all", "ρ norm"), ("norm_spearman_tail", "ρ norm LT")]
TARGETS = [("APLT_ratio_additive_normalized", "additive norm."), ("APLT_ratio_angular_raw", "angular raw"),
           ("APLT_ratio_angular_normalized", "angular norm."),
           ("APLT_ratio_attenuation_norm_preserving", "att. norm-pres."),
           ("APLT_ratio_preserving_mean", "mean of the four"), ("APLT_ratio_additive_raw", "additive raw")]


def read(results, block, name):
    return pd.read_csv(Path(results) / block / name, sep="\t", float_precision="round_trip")


def md(header, rows, labels=1):
    """Markdown table, the first `labels` columns left-aligned and the others right-aligned."""
    align = "| " + " | ".join(["---"] * labels + ["---:"] * (len(header) - labels)) + " |"
    return "\n".join(["| " + " | ".join(header) + " |", align] + ["| " + " | ".join(r) + " |" for r in rows])


def case_table(cases, columns):
    names = [f"{G_NAMES[g]} {MODELS[m]}" for g, m in zip(cases.group, cases.model)]
    return md(["case"] + [h for _, h, _ in columns],
              [[n] + [format(r[k], f) for k, _, f in columns] for n, (_, r) in zip(names, cases.iterrows())])


def correlation_table(frame):
    """Spearman over all cases / without MovieLens 100K, per measure and target."""
    every, without = [c for c in frame.columns if c.startswith("spearman_")]
    assert without.startswith("spearman_no_ml100k_"), frame.columns
    higher = next(c for c in frame.columns if c.startswith("mf_higher_measure_of_"))
    n_all, n_without, n_pairs = (re.search(r"(\d+)$", c).group(1) for c in (every, without, higher))
    p = frame.set_index(["measure", "target"])
    rows = []
    for key, label in CORRELATED:
        line = [label] + [f"{p.loc[(key, t), every]:+.2f} / {p.loc[(key, t), without]:+.2f}" for t, _ in TARGETS]
        line.append(f"{int(p.loc[(key, 'APLT_ratio_preserving_mean'), higher])}")
        rows.append(line)
    note = (f"Each cell: Spearman ρ over the {n_all} cases / over the {n_without} cases without MovieLens 100K. "
            f"Last column: model pairs (of {n_pairs}) where MF has the higher measure.")
    return note + "\n\n" + md(["measure"] + [h for _, h in TARGETS] + ["pairs with MF > LightGCN"], rows)


def norm_direction(results):
    cases = read(results, "norm_direction", "cases_with_aplt.tsv")
    parts = ["**Main measures**", case_table(cases, MAIN), "**Details**", case_table(cases, DETAIL)]
    for path in sorted((Path(results) / "norm_direction").glob("correlations*.tsv")):
        parts += [f"**Correlations with the APLT@10 ratios ({path.name})**",
                  correlation_table(read(results, "norm_direction", path.name))]
    return "\n\n".join(parts)


def popdcl(results):
    m = read(results, "popdcl", "popdcl_means.tsv")
    pop = md(["dataset", "τ", "nDCG@10 validation", "nDCG@10 (std. dev.)", "APLT@10 (std. dev.)",
              "historical nDCG@10 / APLT@10"],
             [[H_NAMES[r.group], f"{r.temperature:.2f}", f"{r.validation_nDCG:.5f}",
               f"{r.nDCG_binary:.5f} ({r.nDCG_binary_sd:.5f})", f"{r.APLT:.5f} ({r.APLT_sd:.5f})",
               f"{r.historical_nDCG_binary:.5f} / {r.historical_APLT:.5f}"] for _, r in m.iterrows()])
    t = read(results, "popdcl", "comparison.tsv")
    parts = ["**PopDCL**", pop]
    for g in t.group.drop_duplicates():
        rows = []
        for _, r in t[t.group.eq(g)].iterrows():
            me = r.model == "popdcl"
            rows.append([MODELS[r.model], "—" if me else CONFIGS[r.config], f"{r.nDCG_binary:.5f}", f"{r.APLT:.5f}",
                         f"{r.ARP:.1f}", f"{r.ItemCoverage:.0f}", f"{r.Gini:.3f}", f"{r.PopREO:.3f}",
                         "—" if me else f"{r.nDCG_pct_vs_popdcl:+.1f}%", "—" if me else f"{r.APLT_pct_vs_popdcl:+.1f}%",
                         "—" if me else f"{r.seeds_beating_popdcl_nDCG}", "—" if me else f"{r.seeds_beating_popdcl_APLT}",
                         "—" if me else f"{r.seeds_beating_popdcl_both}"])
        parts += [f"**{H_NAMES[g]}**", md(["model", "configuration", "nDCG@10", "APLT@10", "ARP", "Item Coverage", "Gini",
                                           "PopREO", "nDCG vs PopDCL", "APLT vs PopDCL", "seeds with higher nDCG",
                                           "seeds with higher APLT", "seeds with both"], rows, labels=2)]
    return "\n\n".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="run directory or results/thesis")
    p.add_argument("--out", type=Path, help="folder for norm_direction.md and popdcl.md (default: print)")
    args = p.parse_args(argv)
    tables = {"norm_direction": norm_direction(args.results), "popdcl": popdcl(args.results)}
    if args.out is None:
        print("\n\n".join(tables.values()))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        (args.out / f"{name}.md").write_text(text + "\n")
    print("WROTE", ", ".join(f"{n}.md" for n in tables), "to", args.out, flush=True)


if __name__ == "__main__":
    main()
