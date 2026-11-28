#!/usr/bin/env python3
"""Separate targets, ranking masks and candidate contexts in the ML100K gap.

Cross frozen validation/test directions with both admissibility masks. Evaluate
test labels under either mask, and validation labels only under the train mask:
masking validation targets would invalidate their evaluation. No retraining or
parameter selection; crossed contexts are diagnostic, not deployment evidence.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.plots import plot_publication_temperature_tradeoffs as temp
from scripts.analysis.analyze_temperature_mechanism import independent_ndcg

OUT = temp.OUT / "context_gap_100k"
ALPHAS = (0.4, 0.8)


def diagnostic_configs():
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    for method in temp.METHODS:
        for alpha in (0.0, *ALPHAS):
            configs[f"{method}:{alpha:g}"] = {
                "method": method,
                "alpha": alpha,
                "noop": alpha == 0.0,
            }
    return configs


def target_checks(target, seen, n_users):
    ids = np.sort(target.uidx.unique())
    if not np.array_equal(ids, np.arange(n_users)):
        raise ValueError("Target comparison does not cover the same users")
    if np.asarray(seen[target.uidx.to_numpy(), target.iidx.to_numpy()]).sum():
        raise ValueError("Evaluation mask removes relevant target items")


def decompose_gap(values):
    """Exact accounting along every feasible one-factor-at-a-time path.

    Keys are (target phase, candidate phase, ranking mask). Validation targets
    cannot be evaluated after validation items are masked, hence three paths,
    not an unrestricted Shapley decomposition or a unique causal attribution.
    """
    start, end = (
        ("validation", "validation", "train"),
        ("test", "test", "train_validation"),
    )
    paths = {
        "targets_mask_candidates": [
            start,
            ("test", "validation", "train"),
            ("test", "validation", "train_validation"),
            end,
        ],
        "targets_candidates_mask": [
            start,
            ("test", "validation", "train"),
            ("test", "test", "train"),
            end,
        ],
        "candidates_targets_mask": [
            start,
            ("validation", "test", "train"),
            ("test", "test", "train"),
            end,
        ],
    }
    names = ("targets", "candidates", "mask")
    rows = []
    for path, steps in paths.items():
        contributions = {}
        for before, after in zip(steps, steps[1:]):
            changed = [index for index in range(3) if before[index] != after[index]]
            if len(changed) != 1:
                raise ValueError("More than one factor changed")
            contributions[names[changed[0]]] = values[after] - values[before]
        total = values[end] - values[start]
        if not np.isclose(sum(contributions.values()), total, atol=1e-12):
            raise ValueError("Gap contributions do not sum")
        rows.append({"path": path, **contributions, "gap": total})
    return rows


def factorial_gap(values):
    """Reference-based decomposition retaining candidate/mask interaction."""
    validation = values["validation", "validation", "train"]
    test00 = values["test", "validation", "train"]
    test10 = values["test", "test", "train"]
    test01 = values["test", "validation", "train_validation"]
    test11 = values["test", "test", "train_validation"]
    result = {
        "targets": test00 - validation,
        "candidates": test10 - test00,
        "mask": test01 - test00,
        "candidate_mask_interaction": test11 - test10 - test01 + test00,
        "gap": test11 - validation,
    }
    if not np.isclose(
        sum(v for key, v in result.items() if key != "gap"), result["gap"], atol=1e-12
    ):
        raise ValueError("Factorial decomposition does not sum")
    return result


def run_one(source):
    case = temp.TemperatureCase(source)
    out = OUT / source.name
    out.mkdir(parents=True, exist_ok=True)
    files = (
        "manifest.json",
        "checkpoint.pt",
        "train.tsv",
        "validation.tsv",
        "test.tsv",
    )
    hashes = {name: temp.old.digest(source / name) for name in files}
    targets = {
        phase: pd.read_csv(source / f"{phase}.tsv", sep="\t")
        for phase in ("validation", "test")
    }
    contexts = {}
    for phase in targets:
        case.make_context(phase)
        contexts[phase] = case.ctx
    masks = {
        "train": contexts["validation"]["seen"],
        "train_validation": contexts["test"]["seen"],
    }
    configs = diagnostic_configs()
    metrics, user_rows, geometry, exposure = [], [], [], []
    baselines = {}
    replay_error = 0.0
    previous = pd.read_csv(
        temp.OUT / "mechanism_100k" / source.name / "metrics.tsv", sep="\t"
    )
    val_ids = contexts["validation"]["top"][:, :200].numpy()
    test_ids = contexts["test"]["top"][:, :200].numpy()
    overlap = np.array([len(set(a) & set(b)) / 200 for a, b in zip(val_ids, test_ids)])
    for method in temp.METHODS:
        vectors = []
        for candidate_phase in targets:
            case.ctx = contexts[candidate_phase]
            d, _ = case.correction({"method": method, "alpha": 0.4}, 0, case.shape[0])
            vectors.append(d)
        geometry.append(
            {
                "method": method,
                "candidate_overlap": float(overlap.mean()),
                "candidate_items_replaced": float((200 * (1 - overlap)).mean()),
                "direction_cosine": float(F.cosine_similarity(*vectors).mean()),
                "direction_change_relative": float(
                    (
                        (vectors[1] - vectors[0]).norm(dim=1)
                        / vectors[0].norm(dim=1).clamp_min(1e-12)
                    ).mean()
                ),
            }
        )
    for candidate_phase, context in contexts.items():
        case.ctx = context.copy()
        d_before, _ = case.correction(
            {"method": "residual_t4", "alpha": 0.4}, 0, case.shape[0]
        )
        for mask_name, seen in masks.items():
            # Only the final admissibility mask changes; frozen means/top stay.
            case.ctx["seen"] = seen
            d_after, _ = case.correction(
                {"method": "residual_t4", "alpha": 0.4}, 0, case.shape[0]
            )
            if not torch.equal(d_before, d_after):
                raise ValueError("Ranking mask changed the frozen correction")
            ranks, _, _ = temp.study.recommend(
                case, configs, out, f"{candidate_phase}_{mask_name}"
            )
            if mask_name in baselines and not np.array_equal(
                ranks["baseline"], baselines[mask_name]
            ):
                raise ValueError("Candidate context changed the baseline")
            baselines[mask_name] = ranks["baseline"]
            for method in temp.METHODS:
                if not np.array_equal(ranks[f"{method}:0"], ranks["baseline"]):
                    raise ValueError("Alpha zero differs from the baseline")
            val_pairs = {
                (int(uid), int(item))
                for uid, item in zip(
                    targets["validation"].uidx, targets["validation"].iidx
                )
            }
            test_pairs = {
                (int(uid), int(item))
                for uid, item in zip(targets["test"].uidx, targets["test"].iidx)
            }
            for key in ("baseline", "residual_t4:0.4"):
                top = ranks[key][:, :10]
                val_hits = np.array(
                    [
                        sum((uid, int(item)) in val_pairs for item in row)
                        for uid, row in enumerate(top)
                    ]
                )
                test_hits = np.array(
                    [
                        sum((uid, int(item)) in test_pairs for item in row)
                        for uid, row in enumerate(top)
                    ]
                )
                exposure.append(
                    {
                        "candidate_phase": candidate_phase,
                        "mask": mask_name,
                        "config": key,
                        "validation_item_positions": int(val_hits.sum()),
                        "test_item_positions": int(test_hits.sum()),
                        "mean_validation_items": float(val_hits.mean()),
                        "mean_test_items": float(test_hits.mean()),
                    }
                )
            for target_phase, target in targets.items():
                if target_phase == "validation" and mask_name == "train_validation":
                    continue
                target_checks(target, seen, case.shape[0])
                for k in (10, 20):
                    baseline = independent_ndcg(ranks["baseline"], target, k)
                    for key, spec in configs.items():
                        ndcg = independent_ndcg(ranks[key], target, k)
                        delta = ndcg - baseline
                        gain = 100 * delta.mean() / baseline.mean()
                        row = {
                            "target_phase": target_phase,
                            "candidate_phase": candidate_phase,
                            "mask": mask_name,
                            "method": spec["method"],
                            "alpha": spec["alpha"],
                            "top_k": k,
                            "n_users": len(baseline),
                            "baseline_ndcg": baseline.mean(),
                            "steered_ndcg": ndcg.mean(),
                            "delta_ndcg": delta.mean(),
                            "ndcg_gain_pct": gain,
                            "helped_users": int((delta > 1e-12).sum()),
                            "hurt_users": int((delta < -1e-12).sum()),
                        }
                        metrics.append(row)
                        if (
                            spec["method"] == "residual_t4"
                            and spec["alpha"] == 0.4
                            and k == 10
                        ):
                            for uid in range(case.shape[0]):
                                user_rows.append(
                                    {
                                        **{
                                            col: row[col]
                                            for col in (
                                                "target_phase",
                                                "candidate_phase",
                                                "mask",
                                            )
                                        },
                                        "uidx": uid,
                                        "baseline_ndcg": baseline[uid],
                                        "steered_ndcg": ndcg[uid],
                                        "delta_ndcg": delta[uid],
                                    }
                                )
                        original_mask = (
                            "train"
                            if target_phase == "validation"
                            else "train_validation"
                        )
                        if (
                            candidate_phase == target_phase
                            and mask_name == original_mask
                        ):
                            old_row = previous[
                                previous.phase.eq(target_phase)
                                & previous.config.eq(key)
                                & previous.top_k.eq(k)
                            ].iloc[0]
                            error = abs(ndcg.mean() - old_row.nDCG_binary)
                            replay_error = max(replay_error, error)
                            if error > 1e-12:
                                raise ValueError(
                                    "Original phase result does not reproduce"
                                )
    data = pd.DataFrame(metrics)
    decompositions, factorial = [], []
    for (method, alpha, k), group in data.groupby(["method", "alpha", "top_k"]):
        for measure in ("ndcg_gain_pct", "delta_ndcg"):
            values = {
                (r.target_phase, r.candidate_phase, r.mask): getattr(r, measure)
                for r in group.itertuples()
            }
            for row in decompose_gap(values):
                decompositions.append(
                    {
                        "method": method,
                        "alpha": alpha,
                        "top_k": k,
                        "measure": measure,
                        **row,
                    }
                )
            factorial.append(
                {
                    "method": method,
                    "alpha": alpha,
                    "top_k": k,
                    "measure": measure,
                    **factorial_gap(values),
                }
            )
    for name, frame in [
        ("metrics", data),
        ("decomposition", pd.DataFrame(decompositions)),
        ("factorial", pd.DataFrame(factorial)),
        ("geometry", pd.DataFrame(geometry)),
        ("ranking_target_exposure", pd.DataFrame(exposure)),
        ("users_t4_a04", pd.DataFrame(user_rows)),
    ]:
        frame["seed"] = case.manifest["seed"]
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    if {name: temp.old.digest(source / name) for name in files} != hashes:
        raise ValueError("Frozen sources changed")
    temp.old.save_json(
        out / "checks.json",
        {
            "sources": hashes,
            "sources_unchanged": True,
            "no_training": True,
            "original_phase_max_ndcg_error": replay_error,
            "same_users": case.shape[0],
            "same_correction_across_masks": True,
            "baseline_independent_of_context": True,
            "no_masked_relevance": True,
            "alpha_zero_is_baseline": True,
            "diagnostic_only_no_parameter_selection": True,
        },
    )
    print("AUDITED", source.name, flush=True)


def summarize():
    for name in (
        "metrics",
        "decomposition",
        "factorial",
        "geometry",
        "ranking_target_exposure",
        "users_t4_a04",
    ):
        paths = sorted(OUT.glob(f"*/{name}.tsv"))
        if len(paths) != 5:
            raise ValueError("Expected five seeds")
        data = pd.concat([pd.read_csv(p, sep="\t") for p in paths], ignore_index=True)
        data.to_csv(OUT / f"{name}.tsv", sep="\t", index=False)
    metrics = pd.read_csv(OUT / "metrics.tsv", sep="\t")
    metrics.groupby(
        ["target_phase", "candidate_phase", "mask", "method", "alpha", "top_k"]
    )[["baseline_ndcg", "steered_ndcg", "delta_ndcg", "ndcg_gain_pct"]].agg(
        ["mean", "std"]
    ).to_csv(OUT / "summary.tsv", sep="\t")
    render_figure(metrics)


def render_figure(metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = [
        ("validation", "validation", "train"),
        ("test", "validation", "train"),
        ("test", "validation", "train_validation"),
        ("test", "test", "train_validation"),
    ]
    labels = [
        "Original\nvalidation",
        "Change relevant\nitems only",
        "Also exclude\nvalidation items",
        "Also change\ncandidate direction",
    ]
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    subset = metrics[
        metrics.method.eq("residual_t4") & metrics.alpha.eq(0.4) & metrics.top_k.eq(10)
    ]
    means, stds = [], []
    for target, candidate, mask in stages:
        values = subset[
            subset.target_phase.eq(target)
            & subset.candidate_phase.eq(candidate)
            & subset["mask"].eq(mask)
        ].ndcg_gain_pct
        means.append(values.mean())
        stds.append(values.std())
    bars = ax.bar(
        np.arange(4), means, color=["#b55151", "#7b8796", "#467d9d", "#185978"]
    )
    ax.errorbar(np.arange(4), means, yerr=stds, fmt="none", color="#242424", capsize=4)
    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean,
            f"{mean:+.2f}%",
            ha="center",
            va="bottom" if mean >= 0 else "top",
            fontsize=11,
        )
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(np.arange(4), labels)
    ax.set_ylabel("Binary nDCG@10 gain over the matched baseline (%)")
    ax.set_title(
        "MovieLens 100K BPR: separating the validation/test gap\n"
        "Temperature x4; alpha = 0.4; five frozen training seeds; bars = mean, errors = SD"
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "gap_stages.png", dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    sources = []
    for path in temp.curves.replicas():
        manifest = json.loads((path / "manifest.json").read_text())
        if (manifest["dataset"], manifest["split"], manifest["model"]) == (
            "movielens_100k",
            "temporal",
            "bpr",
        ):
            sources.append(path)
    if len(sources) != 5:
        raise ValueError("Expected five frozen ML100K BPR checkpoints")
    with torch.no_grad():
        for source in sources:
            run_one(source)
    summarize()


if __name__ == "__main__":
    main()
