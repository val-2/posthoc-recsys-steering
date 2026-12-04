"""Test curves of every post-hoc method of chapter 3 along its parameter grid (chapter 5).

Grids of the steering-grid table of chapter 4. Methods, with the code they come from:
additive raw and angular from `item_steering_mvp` (normalization controls), additive normalized
and the four attenuations (simple, norm-preserving, covariance-aware a and b) with the arithmetic
of `run_popularity_axis_attenuation` and `run_covariance_aware_attenuation`, MMR and xQuAD
binary/smooth from `run_mmr_baseline` / `run_xquad_baseline` (batched here and checked list by
list against the original per-user functions on the first user batch), the residual R3 (t = 1)
with the kernels of `residual_stationarity`. Six metrics from the WarpRec evaluator
(`scripts/common/warprec_evaluation_adapter.py`), test phase, top-10. No training, no selection,
no list saved.

At the neutral parameter every method must give the lists of the model without intervention;
the residual rows must equal the R3 rows of the dense grid (nDCG@10 and APLT@10).

Input from the same run: dense_grid/curves_per_seed.tsv.
Outputs: curves/curves_per_seed.tsv, curves/curves_means.tsv.

    python -m scripts.thesis.curves --run RUN [--datasets ...]
"""
import sys
import types

import numpy as np
import torch

from scripts.thesis import cases as C

# run_mmr_baseline and run_xquad_baseline import plotly only for their interactive figures. Without
# plotly installed, empty placeholder modules stand in; no plotting code runs here.
try:
    import plotly.graph_objects  # noqa: F401
    import plotly.subplots  # noqa: F401
except ImportError:
    for _name in ("plotly", "plotly.graph_objects", "plotly.subplots"):
        sys.modules[_name] = types.ModuleType(_name)
    sys.modules["plotly.subplots"].make_subplots = None
from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.steering import run_covariance_aware_attenuation as covariance  # noqa: E402
from scripts.steering import run_mmr_baseline as mmr_reference  # noqa: E402
from scripts.steering import run_xquad_baseline as xquad_reference  # noqa: E402
from scripts.steering.run_popularity_axis_attenuation import attenuate_axis, popularity_axis  # noqa: E402

pd = C.pd
BLOCK = "curves"
EPS = steering.EPS
r = lambda x: round(x, 4)  # noqa: E731
GRIDS = {
    # Additive raw: 0..1 step 0.025, 1..3 step 0.05, 3..8 step 0.25, then 12, 16, 24, 32.
    "additive_raw": sorted({r(0.025 * i) for i in range(41)} | {r(1 + 0.05 * i) for i in range(41)}
                           | {r(3 + 0.25 * i) for i in range(21)} | {12.0, 16.0, 24.0, 32.0}),
    "additive_normalized": sorted({0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8} | {r(0.25 * i) for i in range(1, 13)}),
    "angular_raw": sorted([0.0] + [float(s * d) for d in (5, 10, 15, 20, 30, 45, 60, 90, 120, 150) for s in (1, -1)] + [180.0]),
    "angular_normalized": None,
    "attenuation_simple": [r(0.05 * i) for i in range(21)],
    "attenuation_norm_preserving": None,
    "attenuation_covariance": None,
    "attenuation_covariance_b": None,
    # Re-ranking: 0..0.7 step 0.1 with 0.55 and 0.65, then 0.7..1 step 0.01.
    "mmr": sorted({r(0.1 * i) for i in range(8)} | {0.55, 0.65} | {r(0.7 + 0.01 * i) for i in range(31)}),
    "xquad_binary": None,
    "xquad_smooth": None,
    "residual": list(C.RESIDUAL_GRID),
}
for _name, _source in (("angular_normalized", "angular_raw"), ("attenuation_norm_preserving", "attenuation_simple"),
                       ("attenuation_covariance", "attenuation_simple"), ("attenuation_covariance_b", "attenuation_simple"),
                       ("xquad_binary", "mmr"), ("xquad_smooth", "mmr")):
    GRIDS[_name] = GRIDS[_source]
assert GRIDS["additive_raw"] == sorted(GRIDS["additive_raw"])
# Value of the parameter that gives the lists of the model without intervention.
NEUTRAL = {m: (1.0 if m == "mmr" else 0.0) for m in GRIDS}
METRICS = list(C.adapter.METRICS)
ITEM_TRANSFORMS = ("additive_raw", "additive_normalized", "angular_raw", "angular_normalized",
                   "attenuation_norm_preserving")
RANK_ONE = ("attenuation_simple", "attenuation_covariance", "attenuation_covariance_b")


def mmr_batch(values, similarity, lam, k=10):
    """Batched copy of run_mmr_baseline.mmr_select; returns candidate positions."""
    rows = torch.arange(len(values))
    if lam >= 1.0 - EPS:
        return torch.arange(k).expand(len(values), k)
    low, high = values.min(1, keepdim=True).values, values.max(1, keepdim=True).values
    relevance = (values - low) / (high - low).clamp(min=EPS)
    available = torch.ones_like(values, dtype=torch.bool)
    selected, closest = [], None
    for step in range(k):
        scores = relevance.clone() if step == 0 else lam * relevance - (1.0 - lam) * closest
        scores = scores.masked_fill(~available, -torch.inf)
        nxt = scores.argmax(1)
        selected.append(nxt)
        available[rows, nxt] = False
        column = similarity[rows, :, nxt]
        closest = column if closest is None else torch.maximum(closest, column)
    return torch.stack(selected, 1)


def xquad_batch(values, candidates, categories, preference, lam, method, k=10):
    """Batched copy of run_xquad_baseline.xquad_select; returns candidate positions."""
    rows = torch.arange(len(values))
    if lam <= EPS:
        return torch.arange(k).expand(len(values), k)
    low, high = values.min(1, keepdim=True).values, values.max(1, keepdim=True).values
    relevance = (values - low) / (high - low).clamp(min=EPS)
    group = categories[candidates]
    counts = torch.zeros(len(values), 2)
    available = torch.ones_like(values, dtype=torch.bool)
    selected = []
    for step in range(k):
        if step == 0:
            coverage = torch.ones(len(values), 2)
        elif method == "xquad_binary":
            coverage = (counts <= 0).float()
        else:
            coverage = torch.pow(1.0 - counts / float(step), step)
        bonus = (group @ (preference * coverage)[:, :, None]).squeeze(-1)
        scores = (1.0 - lam) * relevance + lam * bonus
        scores = scores.masked_fill(~available, -torch.inf)
        nxt = scores.argmax(1)
        selected.append(nxt)
        counts += group[rows, nxt]
        available[rows, nxt] = False
    return torch.stack(selected, 1)


@torch.no_grad()
def lists_for(case, grids=GRIDS):
    """Top-10 lists of every method and parameter of `grids`, for all users (rows = uidx)."""
    users, items = case.users, case.items
    n_items = items.shape[0]
    head, tail = case.head, case.tail
    tail_weights = torch.zeros(n_items, 1)
    tail_weights[tail] = 1.0
    axis = popularity_axis(items, head, tail)  # normalized long-tail-to-short-head direction
    v_raw = steering.compute_additive_steering_vector(items, head, tail, normalize_items=False)
    planes = {name: steering.compute_angular_plane(items, head, tail, "item_pca_residual", normalize_items=flag)
              for name, flag in (("angular_raw", False), ("angular_normalized", True))}
    geom = covariance.geometry(items, case.counts, axis.double())
    x, c, w, d, bc = (geom[k] for k in ("x", "c", "w", "d", "bc"))
    centered_axis, centered_decoder = (x @ axis.double()).float(), (x @ w).float()
    unit_items = steering.normalize_rows(items.float())
    categories = xquad_reference.build_category_membership(n_items, head, tail)
    preference = xquad_reference.build_user_category_preferences(case.frames["train"], case.n_users, categories)
    out = {(m, p): np.empty((case.n_users, 10), dtype=np.int32) for m, g in grids.items() for p in g}
    out[("baseline", None)] = np.empty((case.n_users, 10), dtype=np.int32)
    reference_checks = 0
    for begin, ids, u, eligible, top, baseline in case.blocks():
        out_base = baseline[:, :10]
        out[("baseline", None)][ids] = out_base.numpy()
        pc = u.double() @ c
        factors = {"attenuation_simple": ((u.double() @ axis.double()).float(), centered_axis),
                   "attenuation_covariance_b": ((pc / bc).float(), centered_axis),
                   "attenuation_covariance": ((pc / d).float(), centered_decoder)}
        for method in RANK_ONE:
            factor, item_factor = factors[method]
            for lam in grids[method]:
                scores = eligible - lam * factor[:, None] * item_factor[None, :]
                out[(method, lam)][ids] = scores.topk(20).indices[:, :10].numpy()
        delta = case.residual_delta(ids, u, top, 1.0)
        for alpha in grids["residual"]:
            lists = out_base if alpha == 0 else (eligible + alpha * delta).topk(20).indices[:, :10]
            out[("residual", alpha)][ids] = lists.numpy()
        vectors = unit_items[top.indices]
        similarity = vectors @ vectors.transpose(1, 2)
        # At the neutral value the re-ranking returns the first 10 of the 200 candidates, which
        # equal the baseline list up to the order of items with identical scores: the neutral
        # point uses the baseline list, after checking that the score sequences are identical.
        assert torch.equal(top.values[:, :10], eligible.gather(1, out_base))
        for lam in grids["mmr"]:
            pos = mmr_batch(top.values, similarity, lam)
            out[("mmr", lam)][ids] = (out_base if lam == NEUTRAL["mmr"] else top.indices.gather(1, pos)).numpy()
        for method in ("xquad_binary", "xquad_smooth"):
            for lam in grids[method]:
                pos = xquad_batch(top.values, top.indices, categories, preference[ids], lam, method)
                out[(method, lam)][ids] = (out_base if lam == NEUTRAL[method] else top.indices.gather(1, pos)).numpy()
        if begin == 0:  # the batched re-ranking equals the original per-user functions
            for row, user in enumerate(ids):
                values, cand = top.values[row], top.indices[row]
                sim = unit_items[cand] @ unit_items[cand].T
                for lam in grids["mmr"]:  # neutral values use the baseline lists, checked above
                    if lam != NEUTRAL["mmr"]:
                        pos = mmr_reference.mmr_select(values, sim, lam, 10)
                        np.testing.assert_array_equal(cand[pos].numpy(), out[("mmr", lam)][user])
                        reference_checks += 1
                    for method in ("xquad_binary", "xquad_smooth"):
                        if lam == NEUTRAL[method]:
                            continue
                        pos = xquad_reference.xquad_select(values, categories[cand], preference[user], lam,
                                                           {"xquad_binary": "binary_xquad", "xquad_smooth": "smooth_xquad"}[method], 10)
                        np.testing.assert_array_equal(cand[pos].numpy(), out[(method, lam)][user])
                        reference_checks += 1
    for method in ITEM_TRANSFORMS:
        for p in grids[method]:
            if method == "additive_raw":
                q = steering.apply_additive_transform(items, p, tail_weights, v_raw, "tail_only_additive")
            elif method == "additive_normalized":
                q = items.clone()
                q[tail] = torch.nn.functional.normalize(items[tail] + p * axis, dim=1) * items[tail].norm(dim=1, keepdim=True)
            elif method.startswith("angular"):
                name = "tail_only_angular_relative_raw" if method == "angular_raw" else "tail_only_angular_relative"
                q, _ = steering.apply_angular_transform(items, p, planes[method]["b1"], planes[method]["b2"], name, tail)
            else:
                q = attenuate_axis(items, axis, p, True)
            for begin in range(0, case.n_users, 128):
                u = users[begin:begin + 128]
                scores = u @ q.T
                C.geometry.mask_scores(scores, case.observed, begin)
                top = scores.topk(20)
                assert top.values.isfinite().all()
                out[(method, p)][begin:begin + len(u)] = top.indices[:, :10].numpy()
            if p == NEUTRAL[method]:
                # The transform at the neutral value is the identity only up to rounding (additive
                # normalized rescales, angular removes and adds back the in-plane part), which can
                # swap two nearly tied items. The neutral point uses the original embeddings; at
                # most 0.1% of the users may have a different computed list.
                changed = (out[(method, p)] != out[("baseline", None)]).any(1)
                assert changed.mean() <= 0.001, (method, changed.sum())
                out[(method, p)] = out[("baseline", None)].copy()
    assert reference_checks or not case.n_users
    return out


def evaluate(context, job):
    case = C.Case(context, job)
    lists = lists_for(case)
    base = lists[("baseline", None)]
    np.testing.assert_array_equal(base, case.baseline_reference[:, :10])
    evaluator = case.evaluator()
    rows = []
    for (method, p), value in lists.items():
        if method == "baseline":
            continue
        C.check_lists(case, value)
        if p == NEUTRAL[method]:
            np.testing.assert_array_equal(value, base)  # no intervention gives the baseline lists
        result = evaluator.evaluate(value)
        result = result[result.cohort.eq("all")].iloc[0]
        rows.append(dict(**C.job_key(job), method=method, param=p,
                         **{m: float(result[m]) for m in METRICS}, replaced_share=C.replaced_share(case, value, base),
                         users=int(result.n_users)))
    frame = pd.DataFrame(rows)
    assert (frame.users == len(case.valid)).all()
    neutral = frame[[p == NEUTRAL[m] for m, p in zip(frame.method, frame.param)]]
    assert (neutral[METRICS].nunique() == 1).all()
    ref = C.dense_rows(context, job).set_index("alpha")
    res = frame[frame.method.eq("residual")].set_index("param")
    assert len(res) == len(ref) == len(C.RESIDUAL_GRID)
    error = float(np.max(np.abs(res[["nDCG_binary", "APLT"]].to_numpy() - ref.loc[res.index, ["nDCG_binary", "APLT"]].to_numpy())))
    assert error <= 1e-12, error
    print("DONE", job["group"], job["model"], job["seed"], flush=True)
    return frame


def main(argv=None):
    args = C.parser(__doc__).parse_args(argv)
    context, jobs, out = C.setup(args, BLOCK)
    frame = pd.concat(C.run_jobs(evaluate, context, jobs, args.workers), ignore_index=True)
    assert len(frame) == len(jobs) * sum(map(len, GRIDS.values()))
    assert not frame.duplicated(["group", "model", "seed", "method", "param"]).any()
    # Every point of a case has all the seeds of that case.
    seeds = frame.groupby(["group", "model", "method", "param"]).seed.nunique()
    assert seeds.groupby(level=["group", "model"]).nunique().eq(1).all()
    C.write_tsv(frame, out / "curves_per_seed.tsv")
    C.means(frame, ["group", "model", "method", "param"], METRICS + ["replaced_share"], out / "curves_means.tsv")
    print("WROTE", len(frame), "rows to", out, flush=True)


if __name__ == "__main__":
    main()
