"""Comparison of the audience step with bonuses on the train popularity of the item.

The methods are fixed in advance: x093 (bonus graded on
the log train popularity, in units of the user temperature of A0), x094 (the
same bonus with one constant for every user) and x095 (the Popularity
Compensation of Zhu et al., WSDM 2021, with beta in 0, 0.25, 0.5, 0.75, 1).

``probe`` fixes the strength grids before any validation number. On every
checkpoint it ranks a fixed subset of users (every k-th user, at most about
2000) with the train items masked and measures, on a wide geometric range of
strengths, the share of the baseline top-10 that the bonus replaces. It uses
only the embeddings and the train interactions: no held-out item, nDCG or
APLT is read. ``grids`` turns the probe into the grids of the plan: for every
method, 0 and 80 geometric points from half the smallest strength that
replaces 1% of the top-10 to 1.5 times the largest strength that replaces 60%,
over the 60 checkpoints, with 4 significant digits.

``choose`` picks the variant of x095 with the highest S5 in validation.

The test of x093, x094 and the chosen variant of x095 is fixed in
``registry.TEST_CONTROLS``. ``select`` applies the rule of
``selected_points.py``: alpha* has the highest validation APLT@10 within a
validation nDCG@10 loss budget of 0, 1 or 5%, and the test is read at alpha*.
``coverage`` recomputes the test lists at every alpha* with
``selected_points.coverage_checkpoint``, which checks nDCG@10 and APLT@10
against the saved test curve. ``report`` reads the saved curves, the paired
comparisons, the cohort points and the selected points of both phases and
writes ``popularity_bonus/TABLES.md`` with its tables. These three steps choose
nothing on the test.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from scripts.exposure import aggregate_curves, harness, selected_points
from scripts.exposure.methods import _popularity

OUT = harness.OUT / "popularity_bonus"
PROBE = OUT / "grid_probe.tsv"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
STRENGTHS = 10.0 ** np.round(np.arange(-4, 4.0001, 0.125), 3)
SUBSET = 2000
NAMES = ("x093", "x094", *(f"x095_b{int(100 * b)}" for b in BETAS))
# Replaced shares that bound the grid and the margins outside them.
LOW, HIGH = 0.01, 0.6
LOW_MARGIN, HIGH_MARGIN = 2.0, 1.5
POINTS = 80


def probe_checkpoint(job: dict) -> pd.DataFrame:
    context, observed, _, _ = harness.load_context(job, "validation")
    stride = max(1, len(context.users) // SUBSET)
    rows = np.arange(0, len(context.users), stride)
    base = context.users[rows] @ context.items.T
    harness.mask_rows(base, observed, rows)
    baseline = base.topk(10).indices
    tau = base.topk(200).values.std(1, unbiased=False).clamp_min(0.05)
    graded = _popularity.graded_popularity(context)
    deltas = {
        "x093": tau[:, None] * graded[None, :],
        "x094": _popularity.mean_temperature(context) * graded[None, :].expand(len(rows), -1),
    }
    for beta in BETAS:
        deltas[f"x095_b{int(100 * beta)}"] = _popularity.popularity_compensation(
            context, rows, beta
        )
    records = []
    for name, delta in deltas.items():
        for strength in STRENGTHS:
            top = (base + float(strength) * delta).topk(10).indices
            kept = (top[:, :, None] == baseline[:, None, :]).any(2).sum(1)
            records.append(
                {
                    "method": name,
                    "group": job["group"],
                    "model": job["model"],
                    "seed": int(job["seed"]),
                    "strength": float(strength),
                    "replaced": float(1 - kept.double().mean() / 10),
                    "users": len(rows),
                }
            )
    return pd.DataFrame(records)


def probe() -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    jobs = harness.jobs()
    for done, job in enumerate(jobs, 1):
        started = time.monotonic()
        frames.append(probe_checkpoint(job))
        print(f"[{done}/{len(jobs)}] {job['group']}/{job['model']}/s{job['seed']} "
              f"{time.monotonic() - started:.1f}s", flush=True)
    harness.write_table(pd.concat(frames, ignore_index=True), PROBE)


def crossing(curve: pd.DataFrame, share: float) -> float:
    """Strength at which the replaced share first reaches ``share``, log-interpolated."""
    strength, replaced = curve["strength"].to_numpy(), curve["replaced"].to_numpy()
    above = np.flatnonzero(replaced >= share)
    if not len(above):
        raise ValueError(f"The probe never replaces {share:.0%} of the top-10")
    i = above[0]
    if i == 0:
        return float(strength[0])
    w = (share - replaced[i - 1]) / (replaced[i] - replaced[i - 1])
    return float(10 ** ((1 - w) * np.log10(strength[i - 1]) + w * np.log10(strength[i])))


def geometric_grid(lo: float, hi: float) -> list[float]:
    """The 80 nonzero strengths of a plan grid, 4 significant digits each."""
    return [float(f"{v:.4g}") for v in np.geomspace(lo, hi, POINTS)]


def grids() -> dict:
    frame = pd.read_csv(PROBE, sep="\t")
    result = {}
    for family in NAMES:
        part = frame[frame.method == family]
        lows, highs = [], []
        for _, curve in part.groupby(["group", "model", "seed"]):
            curve = curve.sort_values("strength")
            lows.append(crossing(curve, LOW))
            highs.append(crossing(curve, HIGH))
        lo = float(f"{min(lows) / LOW_MARGIN:.3g}")
        hi = float(f"{max(highs) * HIGH_MARGIN:.3g}")
        values = geometric_grid(lo, hi)
        if len(set(values)) != POINTS:
            raise ValueError(f"{family}: rounding merged grid points")
        result[family] = {
            "low": min(lows),
            "high": max(highs),
            "lo": lo,
            "hi": hi,
            "ratio": (hi / lo) ** (1 / (POINTS - 1)),
            "grid": (0.0, *values),
        }
        print(
            f"{family}: replaced {LOW:.0%} from {min(lows):.4g} (min), "
            f"{HIGH:.0%} up to {max(highs):.4g} (max); grid {lo:.3g}..{hi:.3g}, "
            f"ratio {result[family]['ratio']:.4f}"
        )
    return result


def check(group: str = "lastfm_provided", model: str = "bpr", seed: int = 7, users: int = 64) -> pd.DataFrame:
    """Check the helpers against a direct computation on one checkpoint.

    The Popularity Compensation is recomputed user by user in NumPy from the
    formulas of Section 6.1 of the paper, for every beta of the plan. The
    constant of x094 is compared with the shared temperature of x083
    (``audience_gradient_temperature`` with ``mode="shared"``), and g_i with
    its definition.
    """
    from scripts.exposure.methods._exposure import audience_gradient_temperature

    torch.set_num_threads(2)
    job = next(
        j for j in harness.jobs() if (j["group"], j["model"], int(j["seed"])) == (group, model, seed)
    )
    context, observed, _, _ = harness.load_context(job, "validation")
    rows = np.arange(0, len(context.users), max(1, len(context.users) // users))
    users_np = context.users.double().numpy()
    items_np = context.items.double().numpy()
    pop = context.counts.numpy()
    records = []
    for beta in BETAS:
        fast = _popularity.popularity_compensation(context, rows, beta).double().numpy()
        worst = 0.0
        for k, u in enumerate(rows):
            r_hat = items_np @ users_np[u]
            interacted = np.zeros(len(pop), dtype=bool)
            interacted[context.train[u].indices] = True
            free = len(pop) - interacted.sum()
            n_u = np.sqrt(np.sum((r_hat * ~interacted / free) ** 2))
            c_u = (1.0 / pop) * (r_hat * beta + 1 - beta)
            m_u = np.sqrt(np.sum((c_u * ~interacted / free) ** 2))
            direct = c_u * n_u / m_u
            worst = max(worst, float(np.abs(fast[k] - direct).max() / np.abs(direct).max()))
        records.append({"check": f"popularity_compensation beta={beta}", "users": len(rows), "max_relative_error": worst})
    _, info = audience_gradient_temperature(context, "shared")
    tau = _popularity.mean_temperature(context)
    records.append({"check": "mean_temperature vs x083 shared tau", "users": len(context.users),
                    "max_relative_error": abs(tau - info["tau"]) / info["tau"]})
    a0, _ = harness.load_method("x063_uniform_tail_bonus_control")
    graded_method, _ = harness.load_method("x093_graded_bonus_user_scale")
    block = np.arange(min(harness.BATCH_SIZE, len(context.users)))
    scores = context.users[block] @ context.items.T
    harness.mask_rows(scores, observed, block)
    tail = int(context.tail[0])
    tau_a0 = a0.block_delta(context, a0.prepare(context), block, scores.clone())[:, tail]
    state = graded_method.prepare(context)
    tau_x093 = graded_method.block_delta(context, state, block, scores.clone())[:, tail] / state["graded"][tail]
    records.append({"check": "x093 tau_u vs x063 tau_u", "users": len(block),
                    "max_relative_error": float(((tau_x093 - tau_a0).abs() / tau_a0).max())})
    logs = np.log1p(pop)
    graded = (logs.max() - logs) / (logs.max() - logs.min())
    records.append({"check": "graded_popularity", "users": 0,
                    "max_relative_error": float(np.abs(_popularity.graded_popularity(context).double().numpy() - graded).max())})
    frame = pd.DataFrame(records)
    frame.insert(0, "checkpoint", f"{group}/{model}/s{seed}")
    harness.write_table(frame, OUT / "checks.tsv")
    print(frame.to_string(index=False))
    return frame


# --------------------------------------------------------------------------
# Report


REFERENCES = {
    "A0": "x063_uniform_tail_bonus_control",
    "A1": "ref_item_additive_raw",
    "A4": "x067_fair_audience_alone",
    "x084": "x084_fair_audience_uniform_candidates",
}
GRADED = {"x093": "x093_graded_bonus_user_scale", "x094": "x094_graded_bonus_global_scale"}
VARIANTS = {beta: f"x095_popularity_compensation_b{int(100 * beta)}" for beta in BETAS}
LABELS = {"A0": "A0", "A1": "additive raw", "A4": "A4", "x084": "`x084`", "x093": "`x093`",
          "x094": "`x094`", "x095": "`x095`"}
GROUP_LABELS = {
    "amazon_temporal": "Amazon",
    "lastfm_provided": "LastFM",
    "ml100k_temporal": "MovieLens100K",
}
MODEL_LABELS = {
    "bpr": "MF-BPR",
    "mf_softmax": "MF-softmax",
    "lightgcn": "LightGCN-BPR",
    "lightgcn_softmax": "LightGCN-softmax",
}
COHORTS = ("niche", "intermediate", "mainstream")
COHORT_OUT = harness.OUT / "cohort_metrics"
KEY = ["group", "model", "seed"]


def number(value: float, digits: int) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def signed(value: float, digits: int) -> str:
    text = number(value, digits)
    return text if pd.isna(value) or text.startswith("−") else f"+{text}"


def choose() -> tuple[float, pd.DataFrame]:
    """The beta of x095 with the highest S5 in validation, the smaller on ties."""
    rows = []
    for beta, name in VARIANTS.items():
        _, summary = harness.summarize(name, "validation")
        rows.append({"beta": beta, "method": name, **summary})
    table = pd.DataFrame(rows)
    best = table.sort_values(["S5", "beta"], ascending=[False, True]).iloc[0]
    return float(best["beta"]), table


def compared(beta: float) -> dict:
    """Labels and names of the new methods, with the chosen variant of x095."""
    return {**GRADED, "x095": VARIANTS[beta]}


def saved(stem: str, phase: str):
    """Output of one table of the report: the test files carry the phase."""
    return OUT / (f"{stem}.tsv" if phase == "validation" else f"{stem}_test.tsv")


def gains(names: dict, phase: str) -> pd.DataFrame:
    """Relative and absolute APLT@10 gains at 0, 1 and 5% loss, seed-mean curves."""
    rows = []
    for label, name in names.items():
        mean = aggregate_curves.mean_curves(name, phase)
        reach = harness.curves(name, phase).groupby(KEY)["nDCG_binary"].agg(
            lambda s: 100 * (1 - s.min() / s.iloc[0]) >= 5
        )
        for (group, model), case in mean.groupby(["group", "model"], sort=False):
            case = case.sort_values("alpha")
            loss, gain, absolute = (case[c].to_numpy() for c in ("loss", "gain", "absolute"))
            row = {"label": label, "method": name, "group": group, "model": model,
                   "reaching5": int(reach.loc[group, model].sum())}
            for budget in (0, 1, 5):
                row[f"I{budget}"], row[f"abs{budget}"] = aggregate_curves.frontier(
                    loss, gain, absolute, budget
                )
            rows.append(row)
    return pd.DataFrame(rows)


def points5(new: dict, phase: str) -> pd.DataFrame:
    """Points at 5% nDCG@10 loss from cohort_metrics, with the cohort sizes."""
    folder = COHORT_OUT if phase == "validation" else COHORT_OUT / phase
    main = pd.read_csv(folder / "budget_points.tsv", sep="\t")
    added = pd.read_csv(COHORT_OUT / "addendum" / phase / "budget_points.tsv", sep="\t")
    parts = [main[main.method.isin(["baseline", "A0", "A1", "A4"])], added[added.method == "x084"]]
    for label, name in new.items():
        own = pd.read_csv(COHORT_OUT / "controls" / name / phase / "budget_points.tsv", sep="\t")
        if name.split("_")[0] != label:
            raise ValueError(f"{name}: unexpected label")
        parts.append(own[own.method == label])
    frame = pd.concat(parts, ignore_index=True)
    frame = frame[frame.budget == 5.0]
    sizes = pd.read_csv(folder / "cohort_sizes.tsv", sep="\t")
    sizes[KEY] = sizes["checkpoint"].str.extract(r"(.+)__(.+)__s(\d+)")
    sizes["seed"] = sizes["seed"].astype(int)
    sizes = sizes[[*KEY, *COHORTS]].rename(columns={c: f"n_{c}" for c in COHORTS})
    frame = frame.merge(sizes, on=KEY, validate="many_to_one")
    counts = frame.groupby("method").size()
    if (counts != 60).any():
        raise ValueError(f"Expected 60 points per method at 5%: {counts.to_dict()}")
    return frame


def niche(frame: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Share of the nDCG@10 loss borne by each cohort, as in loss_by_cohort.py."""
    base = frame[frame.method == "baseline"].set_index(KEY)
    rows = []
    for label in labels:
        part = frame[frame.method == label].set_index(KEY)
        b = base.loc[part.index]
        out = pd.DataFrame(index=part.index)
        for c in COHORTS:
            out[f"loss_{c}"] = part[f"n_{c}"] * (b[f"ndcg_{c}"] - part[f"ndcg_{c}"])
            out[f"rel_{c}"] = 100 * (part[f"ndcg_{c}"] / b[f"ndcg_{c}"] - 1)
        total = sum(out[f"loss_{c}"] for c in COHORTS)
        out["share_niche"] = out["loss_niche"] / total
        out["reached"] = part["reached"]
        out["label"] = label
        rows.append(out.reset_index())
    return pd.concat(rows, ignore_index=True)


def paired(phase: str) -> pd.DataFrame:
    frame = pd.read_csv(
        harness.OUT / "aggregations" / f"paired_{phase}_popularity_checkpoints.tsv", sep="\t"
    )
    return frame.set_index(["method", *KEY])


def pair_stats(
    checkpoints: pd.DataFrame, name: str, ref: str, budget: int, group: str | None, model: str | None = None
) -> dict:
    """Wins, ties and differences of the absolute APLT@10 gain at one loss budget."""
    column = f"abs{budget}"
    a = checkpoints.loc[name]
    for level, value in (("group", group), ("model", model)):
        if value is not None:
            a = a[a.index.get_level_values(level) == value]
    b = checkpoints.loc[ref].loc[a.index]
    tied = a[column] == b[column]
    if (a[column][tied] != 0).any():
        raise ValueError(f"{name} and {ref} tie at {budget}% with a nonzero gain")
    return {
        "n": len(a),
        "wins": int((a[column] > b[column]).sum()),
        "ties": int(tied.sum()),
        "diff": float((a[column] - b[column]).mean()),
        "rel": float(100 * (a[column] / b[column].where(b[column] != 0) - 1).mean()),
    }


def pair_cell(checkpoints: pd.DataFrame, name: str, ref: str, budget: int, group, model=None) -> str:
    r = pair_stats(checkpoints, name, ref, budget, group, model)
    text = f"{r['wins']}/{r['n']}" + (f" [{r['ties']}]" if r["ties"] else "")
    text += f", {signed(r['diff'], 4)}"
    if budget == 5:
        text += f" ({signed(r['rel'], 1)}%)"
    return text


def budget_title(budget: int) -> str:
    return f"{budget}% loss"


def phase_sections(phase: str, new: dict) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Every reading of the plan in one phase, as Markdown blocks."""
    names = {**REFERENCES, **new}
    table = gains(names, phase)
    by_group = table.groupby(["label", "group"], sort=False).agg(
        **{c: (c, "mean") for c in ("I0", "I1", "I5", "abs0", "abs1", "abs5")},
        reaching5=("reaching5", "sum"),
    )
    checkpoints = paired(phase)
    points = points5(new, phase)
    harness.write_table(points, saved("points_5", phase))
    shares = niche(points, ["A0", "A1", "A4", "x084", *new])
    harness.write_table(shares, saved("niche_5", phase))
    exposure_labels = ["A0", "A1", "A4", "x084", *new]
    groups = list(GROUP_LABELS)
    parts = [
        "### APLT@10 gains",
        "Relative (%) and absolute APLT@10 gain interpolated at the given nDCG@10 loss, mean per "
        "dataset of the seed-averaged curves of the four models. \"At 5%\" counts the checkpoints, "
        "out of 20, whose curve reaches 5% loss.",
    ]
    lines = ["| Dataset | Method | Rel. 0% | Rel. 1% | Rel. 5% | Abs. 0% | Abs. 1% | Abs. 5% | At 5% |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        for label in names:
            r = by_group.loc[(label, g)]
            lines.append(
                f"| {GROUP_LABELS[g]} | {LABELS[label]} | {number(r['I0'], 1)} | {number(r['I1'], 1)} | "
                f"{number(r['I5'], 1)} | {number(r['abs0'], 4)} | {number(r['abs1'], 4)} | "
                f"{number(r['abs5'], 4)} | {int(r['reaching5'])}/20 |"
            )
    parts.append("\n".join(lines))

    parts += [
        "### Paired comparisons",
        "Absolute APLT@10 gain on the curve of every checkpoint, from `paired_seeds.py` with tag "
        "`popularity`. Every cell gives the checkpoints in favour of the new method out of 20, the "
        "ties in square brackets if any, then the mean difference of the absolute gain against the "
        "reference. At 5% the mean relative difference follows in round brackets. The ties are all "
        "checkpoints where neither method gains.",
    ]
    for budget in (5, 1, 0):
        parts.append("#### " + budget_title(budget))
        lines = ["| Method | Against | Amazon | LastFM | MovieLens100K | Total |", "|---|---|---|---|---|---|"]
        for label, name in new.items():
            for ref, ref_name in REFERENCES.items():
                cells = [
                    pair_cell(checkpoints, name, ref_name, budget, g) for g in (*groups, None)
                ]
                lines.append(f"| {LABELS[label]} | {LABELS[ref]} | " + " | ".join(cells) + " |")
        parts.append("\n".join(lines))

    parts += [
        "### LastFM per model",
        "The same comparisons on LastFM, split by model: checkpoints in favour out of 5 seeds.",
    ]
    for budget in (5, 1, 0):
        parts.append("#### " + budget_title(budget) + ", LastFM")
        lines = ["| Method | Against | " + " | ".join(MODEL_LABELS.values()) + " |",
                 "|---|---|" + "---|" * len(MODEL_LABELS)]
        for label, name in new.items():
            for ref, ref_name in REFERENCES.items():
                cells = [
                    pair_cell(checkpoints, name, ref_name, budget, "lastfm_provided", m)
                    for m in MODEL_LABELS
                ]
                lines.append(f"| {LABELS[label]} | {LABELS[ref]} | " + " | ".join(cells) + " |")
        parts.append("\n".join(lines))

    parts += [
        "### Item exposure at 5% loss",
        "From `cohort_metrics.py`: lists recomputed at the two ends of the first segment of the curve "
        "that reaches 5% and interpolated. \"LT coverage\" is the fraction of the long-tail items that "
        "appear in the top-10 of at least one user, \"LT items\" their number, Gini the index of the "
        "appearances over the whole catalog (lower means more uniform exposure). \"Top 100\" is "
        "the part of the long-tail appearances that goes to the 100 most recommended long-tail items. "
        "Means over the 20 checkpoints. The last columns count the checkpoints where the coverage is "
        "above that of `x084` and of A0, and those where the Gini is below that of `x084`.",
    ]
    lines = ["| Dataset | Method | LT coverage % | LT items | Gini | Top 100 % | Above `x084` | Above A0 | Gini < `x084` |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    indexed = points.set_index(["method", *KEY])
    for g in groups:
        for label in exposure_labels:
            part = indexed.loc[label]
            part = part[part.index.get_level_values("group") == g]
            cells = [number(100 * part["lt_distinct_share"].mean(), 1), number(part["lt_distinct"].mean(), 0),
                     number(part["gini"].mean(), 3), number(100 * part["lt_top100_share"].mean(), 0)]
            for ref in ("x084", "A0"):
                if label == ref:
                    cells.append("–")
                    continue
                other = indexed.loc[ref].loc[part.index]
                cells.append(f"{int((part['lt_distinct_share'] > other['lt_distinct_share']).sum())}/20")
            other = indexed.loc["x084"].loc[part.index]
            cells.append("–" if label == "x084" else f"{int((part['gini'] < other['gini']).sum())}/20")
            lines.append(f"| {GROUP_LABELS[g]} | {LABELS[label]} | " + " | ".join(cells) + " |")
    parts.append("\n".join(lines))

    parts += [
        "### Who pays the loss at 5%",
        "Share of the nDCG@10 loss that falls on the niche cohort, computed on the losses summed over "
        "the 20 checkpoints as in `loss_by_cohort/`, and mean relative change of the nDCG@10 of the "
        "niche cohort. The last column counts the checkpoints where the niche cohort bears a larger "
        "share than with `x084`.",
    ]
    lines = ["| Dataset | Method | Niche share | Niche change % | Above `x084` |",
             "|---|---|---:|---:|---:|"]
    by_key = shares.set_index(["label", *KEY])
    for g in groups:
        for label in ["A0", "A1", "A4", "x084", *new]:
            part = by_key.loc[label]
            part = part[part.index.get_level_values("group") == g]
            share = part["loss_niche"].sum() / sum(part[f"loss_{c}"].sum() for c in COHORTS)
            more = "–" if label == "x084" else (
                f"{int((part['share_niche'] > by_key.loc['x084'].loc[part.index]['share_niche']).sum())}/20"
            )
            lines.append(
                f"| {GROUP_LABELS[g]} | {LABELS[label]} | {number(100 * share, 0)}% | "
                f"{number(part['rel_niche'].mean(), 1)} | {more} |"
            )
    parts.append("\n".join(lines))
    unreached = points[~points["reached"]].groupby(["method", "group"]).size()
    if len(unreached):
        parts.append(
            "Points that do not reach 5%, read at the last grid point: "
            + ", ".join(f"{m} on {GROUP_LABELS[g]} {n}/20" for (m, g), n in unreached.items())
            + "."
        )
    return parts, table, points


# --------------------------------------------------------------------------
# Strengths selected on validation and read on the test


def selection_names(beta: float) -> dict:
    """Names and labels of the references and of the new methods."""
    return {name: label for label, name in {**REFERENCES, **compared(beta)}.items()}


def run_select() -> None:
    """alpha* of the new methods with the rule of selected_points.py.

    The references are selected again from their saved curves and must give the
    published points.
    """
    beta, _ = choose()
    labels = selection_names(beta)
    points = selected_points.select(list(labels), labels)
    published = pd.read_csv(
        selected_points.OUT / "points.tsv", sep="\t", float_precision="round_trip"
    )
    keys = ["name", *KEY, "budget"]
    for name in REFERENCES.values():
        own = points[points.name == name].set_index(keys).sort_index().drop(columns="method")
        theirs = published[published.name == name].set_index(keys).sort_index().drop(columns="method")
        pd.testing.assert_frame_equal(own, theirs, check_exact=True)
    harness.write_table(points, OUT / "selected_points.tsv")
    interp = selected_points.equal_loss(list(labels), labels)
    pairs = tuple((new, ref) for new in compared(beta) for ref in REFERENCES)
    harness.write_table(
        selected_points.pair_table(points, interp, pairs), OUT / "selected_pairs.tsv"
    )


def run_coverage() -> None:
    """Test lists of the new methods at alpha*, one file per checkpoint."""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    harness.check_ranking_kernel()
    beta, _ = choose()
    points = pd.read_csv(OUT / "selected_points.tsv", sep="\t")
    points = points[points.name.isin(compared(beta).values())]
    folder = OUT / "selected_coverage"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = harness.jobs()
    for done, job in enumerate(jobs, 1):
        path = folder / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
        if path.exists():
            continue
        started = time.monotonic()
        harness.write_table(selected_points.coverage_checkpoint(job, points), path)
        print(f"[{done}/{len(jobs)}] {path.stem} {time.monotonic() - started:.1f}s", flush=True)


def selected_lists(new: dict) -> pd.DataFrame:
    """Recomputed lists at alpha*: the new methods here, the references as published."""
    frames = []
    for folder, names in (
        (OUT / "selected_coverage", new.values()),
        (selected_points.OUT / "coverage", REFERENCES.values()),
    ):
        files = sorted(folder.glob("*.tsv"))
        if len(files) != len(harness.jobs()):
            raise ValueError(f"{folder}: {len(files)} of {len(harness.jobs())} checkpoints")
        lists = pd.concat([pd.read_csv(p, sep="\t") for p in files], ignore_index=True)
        frames.append(lists[lists.name.isin(list(names))])
    return pd.concat(frames, ignore_index=True)


def selection_sections(new: dict) -> list[str]:
    points = pd.read_csv(OUT / "selected_points.tsv", sep="\t")
    pairs = pd.read_csv(OUT / "selected_pairs.tsv", sep="\t")
    lists = selected_lists(new)
    merged = points.merge(
        lists[["name", *KEY, "grid_index", "lt_distinct", "lt_distinct_share"]],
        on=["name", *KEY, "grid_index"],
        how="left",
        validate="many_to_one",
    )
    if merged["lt_distinct"].isna().any():
        raise ValueError("A selected point has no recomputed list")
    harness.write_table(merged, OUT / "selected_points_coverage.tsv")
    means = selected_points.dataset_means(points)
    cover = merged.groupby(["method", "group", "budget"], sort=False)[
        ["lt_distinct", "lt_distinct_share"]
    ].mean()
    means = means.join(cover, on=["method", "group", "budget"])
    harness.write_table(means, OUT / "selected_datasets.tsv")
    keyed = merged.set_index(["method", "budget", *KEY])
    parts = [
        "As in `selected_points/`: for every checkpoint α* is the point with the highest validation "
        "APLT@10 among those with a validation nDCG@10 loss within the budget. The test columns are "
        "read at α*. A0, additive raw, A4 and `x084` coincide with the published points. "
        "\"Above `x084`\" counts the checkpoints where the coverage at α* is above that of `x084`.",
    ]
    for budget in (5, 1, 0):
        parts.append(f"### Budget {budget}%")
        lines = [
            "| Method | Dataset | α* = 0 | Val. loss % | Test loss % | Over budget "
            "| Abs. test gain | Rel. test gain % | LT coverage % | LT items | Above `x084` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        reference = keyed.loc[("x084", float(budget))]["lt_distinct_share"]
        for label in [*REFERENCES, *new]:
            for g, group_label in GROUP_LABELS.items():
                r = means[
                    (means.method == label) & (means.group == g) & (means.budget == budget)
                ].iloc[0]
                own = keyed.loc[(label, float(budget))]["lt_distinct_share"]
                own = own[own.index.get_level_values("group") == g]
                more = "–" if label == "x084" else f"{int((own > reference.loc[own.index]).sum())}/20"
                lines.append(
                    f"| {LABELS[label]} | {group_label} | {int(r.zero_alpha)} | {number(r.val_loss, 2)} "
                    f"| {number(r.test_loss, 2)} | {int(r.over_budget)} | {number(r.test_abs, 4)} "
                    f"| {number(r.test_rel, 0)} | {number(100 * r.lt_distinct_share, 1)} "
                    f"| {number(r.lt_distinct, 0)} | {more} |"
                )
        parts.append("\n".join(lines))
    parts += [
        "### Paired comparisons at the chosen points",
        "Checkpoints out of 20 where the new method has the larger absolute APLT@10 gain. \"Val. "
        "at α*\" compares the validation at the chosen points, \"Test at α*\" the test at the same "
        "points, \"Test at equal loss\" the test interpolated at the same test loss. The differences "
        "are relative between the means of the two methods. \"Changes\" flags a change of side "
        "between the two test readings.",
    ]
    lines = [
        "| Comparison | Dataset | Budget | Val. at α* | Test at α* | Diff. test at α* % "
        "| Test at equal loss | Diff. at equal loss % | Changes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    count, relative = selected_points.count, selected_points.relative
    for r in pairs.itertuples():
        lines.append(
            f"| {LABELS[r.A]} against {LABELS[r.B]} | {GROUP_LABELS[r.group]} | {number(r.budget, 0)}% "
            f"| {count(r.val_wins, r.val_ties, r.n)} | {count(r.selected_wins, r.selected_ties, r.n)} "
            f"| {number(relative(r.selected_abs_A, r.selected_abs_B), 1)} "
            f"| {count(r.interp_wins, r.interp_ties, r.n)} "
            f"| {number(relative(r.interp_abs_A, r.interp_abs_B), 1)} "
            f"| {'**yes**' if r.changes else 'no'} |"
        )
    parts.append("\n".join(lines))
    return parts


# --------------------------------------------------------------------------


def phase_comparison(new: dict) -> list[str]:
    """Wins and mean differences against every reference, validation beside test."""
    checkpoints = {phase: paired(phase) for phase in ("validation", "test")}
    lines = [
        "| Method | Against | Dataset | 5% val. | 5% test | 1% val. | 1% test | 0% val. | 0% test |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, name in new.items():
        for ref, ref_name in REFERENCES.items():
            for g in (*GROUP_LABELS, None):
                cells = [
                    pair_cell(checkpoints[phase], name, ref_name, budget, g)
                    for budget in (5, 1, 0)
                    for phase in ("validation", "test")
                ]
                lines.append(
                    f"| {LABELS[label]} | {LABELS[ref]} | {GROUP_LABELS.get(g, 'Total')} | "
                    + " | ".join(cells) + " |"
                )
    return ["\n".join(lines)]


def report() -> None:
    beta, choice = choose()
    new = compared(beta)
    OUT.mkdir(parents=True, exist_ok=True)
    harness.write_table(choice, OUT / "beta_choice.tsv")
    variant_gains = gains({f"b{int(100 * b)}": n for b, n in VARIANTS.items()}, "validation")
    parts = [
        "# Comparison with bonuses on popularity",
        "Generated by `scripts/exposure/popularity_bonus.py report`. Methods and rules are in the "
        "docstring of the script, the test list in `registry.TEST_CONTROLS`. A0 is `x063`, "
        "A4 is `x067`, additive raw is `ref_item_additive_raw`. For `x095` the tables use the variant "
        f"chosen in validation, β = {number(beta, 2)}.",
        "## Choice of β for `x095`",
        "Validation only. $S_0$ and $S_5$ as in the evaluator. I5 is the relative APLT@10 gain "
        "interpolated at 5% loss, mean per dataset of the seed-averaged curves. \"Cases at 5%\" counts "
        "the dataset and model cases, out of 12, whose mean curve reaches 5% loss.",
    ]
    lines = ["| β | $S_0$ | $S_5$ | I5 Amazon | I5 LastFM | I5 MovieLens100K | Cases at 5% |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    vg = variant_gains.groupby(["label", "group"])["I5"].mean()
    for _, row in choice.iterrows():
        mark = " (chosen)" if row["beta"] == beta else ""
        key = f"b{int(100 * row['beta'])}"
        lines.append(
            f"| {number(row['beta'], 2)}{mark} | {number(row['S0'], 1)} | {number(row['S5'], 1)} | "
            + " | ".join(number(vg.loc[(key, g)], 0) for g in GROUP_LABELS)
            + f" | {int(row['cases_reaching_5'])}/12 |"
        )
    parts.append("\n".join(lines))
    validation, table, _ = phase_sections("validation", new)
    harness.write_table(pd.concat([table, variant_gains], ignore_index=True), saved("gains", "validation"))
    test, table, _ = phase_sections("test", new)
    harness.write_table(table, saved("gains", "test"))
    parts += [
        "## Validation and test compared",
        "Paired comparisons of `paired_seeds.py` in the two phases, at equal nDCG@10 loss of the phase. The "
        "cells have the format of the paired-comparison tables.",
        *phase_comparison(new),
        "## Validation",
        *validation,
        "## Test",
        *test,
        "## Points chosen in validation and read on the test",
        *selection_sections(new),
    ]
    text = "\n\n".join(parts)
    (OUT / "TABLES.md").write_text(text + "\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("probe", "grids", "check", "choose", "select", "coverage", "report")
    )
    args = parser.parse_args()
    if args.step == "check":
        check()
        return
    if args.step == "choose":
        beta, table = choose()
        print(table.to_string(index=False))
        print(f"chosen beta: {beta} ({VARIANTS[beta]})")
        return
    if args.step == "select":
        run_select()
        return
    if args.step == "coverage":
        run_coverage()
        return
    if args.step == "report":
        report()
        return
    if args.step == "probe":
        probe()
    grids()


if __name__ == "__main__":
    main()
