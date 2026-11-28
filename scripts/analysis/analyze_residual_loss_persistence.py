"""Train-only profiles and repeated individual losses in frozen R0--R3 outputs.

Reuse user metrics, selections and the existing popularity-cohort definition.
No training, ranking, test selection, report replacement or new acceptance rule.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
from itertools import combinations
from pathlib import Path
import datetime
import hashlib
import json

import numpy as np
import pandas as pd
from scripts.analysis.run_popularity_decile_exposure import user_profile_groups

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/analysis/residual_stationarity_local_20261111"
USERS = SOURCE / "user_variability_20261112"
OUT = USERS / "loss_persistence"
SEEDS = (42, 123, 2026, 7, 99)
METHODS = ("R0", "R1", "R2", "R3")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pair_overlap(losses, eligible):
    """Overlap against an independence reference on a common at-risk population."""
    assert losses.shape == eligible.shape and losses.shape[0] == 2
    assert not (losses & ~eligible).any()
    a, b = losses
    common = eligible.all(axis=0)
    first, second = a & common, b & common
    n, na, nb = int(common.sum()), int(first.sum()), int(second.sum())
    observed = int((first & second).sum())
    expected = na * nb / n if n else np.nan
    return dict(
        users_at_risk_both=n,
        losses_first_common=na,
        losses_second_common=nb,
        losses_both_common=observed,
        expected_independent_overlap=expected,
        overlap_lift=observed / expected if expected > 0 else np.nan,
        second_loss_given_first=observed / na if na else np.nan,
        second_loss_reference=nb / n if n else np.nan,
        loss_union_all=int((a | b).sum()),
        loss_intersection_all=int((a & b).sum()),
        jaccard_all=float((a & b).sum() / (a | b).sum()) if (a | b).any() else np.nan,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = read(USERS / "complete.json")
    assert previous["passed"] and read(USERS / "verification.json")["passed"]
    assert (
        sha(USERS / "complete.json")
        == read(USERS / "verification.json")["complete_sha256"]
    )
    protected = {
        str(USERS / n): h
        for n, h in previous["files"].items()
        if n.startswith("users/")
    }
    assert len(protected) == 90
    analysis = read(SOURCE / "CPU_analysis_plan.json")
    recipe_path = (
        ROOT / "experiments/steering/softmax_retuned_report_20261109/plans.json"
    )
    assert sha(recipe_path) == analysis["sources"][str(recipe_path.relative_to(ROOT))]
    protected[str(recipe_path)] = sha(recipe_path)
    recipes = read(recipe_path)
    for path in (
        SOURCE / "CPU_analysis_plan.json",
        USERS / "complete.json",
        USERS / "verification.json",
    ):
        protected[str(path)] = sha(path)
    write_json(
        OUT / "plan.json",
        dict(
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            purpose=__doc__,
            seeds=list(SEEDS),
            methods=list(METHODS),
            cutoffs=[10, 20],
            loss_thresholds_ndcg_absolute=[0, 0.05],
            primary_metric="nDCG_binary",
            profiles="Existing train-only mean log-popularity thirds; activity thirds by train length, user index tie-break.",
            populations="Same target users across seeds; all-seed and active-only cohorts, active-only recurrence.",
            overlap_reference="Independent loss-set membership, conditional on baseline nDCG above the loss threshold in both seeds; descriptive, not a significance test.",
            test_used_for_selection=False,
            source_hashes={
                str(Path(__file__).relative_to(ROOT)): sha(__file__),
                "scripts/analysis/run_popularity_decile_exposure.py": sha(
                    ROOT / "scripts/analysis/run_popularity_decile_exposure.py"
                ),
            },
            parent_completion_sha256=sha(USERS / "complete.json"),
        ),
    )
    cohort_rows = []
    recurrence = []
    pairs = []
    frequencies = []
    contexts = {}
    cases = sorted({(j["group"], j["model"]) for j in analysis["jobs"]})
    for group, model in cases:
        arrays = []
        choices = []
        for seed in SEEDS:
            path = USERS / "users" / group / model / f"s{seed}.npz"
            assert sha(path) == protected[str(path)]
            with np.load(path, allow_pickle=False) as a:
                arrays.append({k: a[k].copy() for k in a.files})
            selection = (
                SOURCE / "CPU_analysis" / group / model / f"s{seed}" / "selection.json"
            )
            receipt = read(selection.parent / "complete.json")
            assert sha(selection) == receipt["files"]["selection.json"]
            protected[str(selection)] = sha(selection)
            choice = read(selection)
            assert choice["test_targets_loaded"] is False
            choices.append(choice["choices"])
        ids = arrays[0]["user_index"]
        assert all(np.array_equal(a["user_index"], ids) for a in arrays)
        base_model = "bpr" if model in ("bpr", "mf_softmax") else "lightgcn"
        key = (group, base_model)
        if key not in contexts:
            recipe = next(p for p in recipes if (p["group"], p["base_model"]) == key)
            path = ROOT / recipe["source"] / "train.tsv"
            assert sha(path) == recipe["inputs"]["train"]
            protected[str(path)] = sha(path)
            train = pd.read_csv(path, sep="\t")
            counts = np.bincount(train.iidx, minlength=recipe["shape"][1])
            tail = np.zeros(len(counts), bool)
            tail[recipe["partition"]["tail"]] = True
            profiles = user_profile_groups(train, counts, ids, tail)
            activity = np.empty(len(ids), dtype=object)
            order = np.lexsort((ids, profiles.n_train_items.to_numpy()))
            for name, rows in zip(
                ("short", "medium", "long"), np.array_split(order, 3)
            ):
                activity[rows] = name
            profiles["activity_group"] = activity
            contexts[key] = profiles
        profiles = contexts[key]
        assert np.array_equal(profiles.user_index, ids)
        dest = OUT / "users" / group / model
        dest.mkdir(parents=True, exist_ok=True)
        profiles.to_csv(dest / "train_profiles.tsv", sep="\t", index=False)
        for method in METHODS:
            alpha = np.array([c[method]["alpha"] for c in choices])
            active = alpha > 0
            m = int(active.sum())
            for k in (10, 20):
                values = {
                    metric: np.stack(
                        [
                            a[f"{method}_{k}_{metric}"] - a[f"baseline_{k}_{metric}"]
                            for a in arrays
                        ]
                    )
                    for metric in ("nDCG_binary", "PLT", "ARP")
                }
                before = np.stack([a[f"baseline_{k}_nDCG_binary"] for a in arrays])
                delta = values["nDCG_binary"]
                assert not delta[~active].any()
                user = profiles.copy()
                user["active_seeds"] = m
                user["baseline_ndcg_mean"] = before.mean(axis=0)
                user["delta_mean_all_seeds"] = delta.mean(axis=0)
                user["delta_mean_active"] = delta[active].mean(axis=0) if m else np.nan
                user["delta_sd_active"] = (
                    delta[active].std(axis=0, ddof=1) if m >= 2 else np.nan
                )
                for threshold, label in ((0, "any_loss"), (0.05, "loss_gt_005")):
                    losses = delta[active] < -threshold
                    eligible = before[active] > threshold
                    assert not (losses & ~eligible).any()
                    nloss = losses.sum(axis=0)
                    user[label + "_count"] = nloss
                    user[label + "_eligible_seeds"] = eligible.sum(axis=0)
                    anyloss = nloss > 0
                    recurrence.append(
                        dict(
                            group=group,
                            model=model,
                            method=method,
                            top_k=k,
                            loss_definition=label,
                            users=len(ids),
                            active_seeds=m,
                            any_loss_users=int(anyloss.sum()),
                            repeated_loss_users=int((nloss >= 2).sum()),
                            majority_active_loss_users=int((nloss > m / 2).sum())
                            if m
                            else 0,
                            all_active_loss_users=int((nloss == m).sum())
                            if m >= 2
                            else np.nan,
                            repeated_among_ever_lost=float(
                                (nloss >= 2).sum() / anyloss.sum()
                            )
                            if anyloss.any()
                            else np.nan,
                            mean_loss_rate_active=float(losses.mean()) if m else np.nan,
                        )
                    )
                    for count in range(m + 1):
                        frequencies.append(
                            dict(
                                group=group,
                                model=model,
                                method=method,
                                top_k=k,
                                loss_definition=label,
                                active_seeds=m,
                                loss_seed_count=count,
                                users=int((nloss == count).sum()),
                                share=float((nloss == count).mean()),
                            )
                        )
                    for first, second in combinations(np.flatnonzero(active), 2):
                        loss = delta[[first, second]] < -threshold
                        possible = before[[first, second]] > threshold
                        pairs.append(
                            dict(
                                group=group,
                                model=model,
                                method=method,
                                top_k=k,
                                loss_definition=label,
                                seed_first=SEEDS[first],
                                seed_second=SEEDS[second],
                                **pair_overlap(loss, possible),
                            )
                        )
                user.to_csv(
                    dest / f"{method}_k{k}.tsv.gz",
                    sep="\t",
                    index=False,
                    compression="gzip",
                )
                for si, seed in enumerate(SEEDS):
                    for axis, column in (
                        ("popularity", "user_group"),
                        ("activity", "activity_group"),
                    ):
                        for cohort in profiles[column].unique():
                            mask = profiles[column].eq(cohort).to_numpy()
                            d = delta[si, mask]
                            b = before[si, mask]
                            at_risk = b > 0
                            cohort_rows.append(
                                dict(
                                    group=group,
                                    model=model,
                                    method=method,
                                    top_k=k,
                                    seed=seed,
                                    alpha=alpha[si],
                                    active=bool(active[si]),
                                    axis=axis,
                                    cohort=cohort,
                                    users=int(mask.sum()),
                                    train_items_min=int(
                                        profiles.loc[mask, "n_train_items"].min()
                                    ),
                                    train_items_max=int(
                                        profiles.loc[mask, "n_train_items"].max()
                                    ),
                                    baseline_ndcg_mean=float(b.mean()),
                                    baseline_zero_share=float((b == 0).mean()),
                                    ndcg_delta_mean=float(d.mean()),
                                    ndcg_loss_share=float((d < 0).mean()),
                                    ndcg_loss_gt_005_share=float((d < -0.05).mean()),
                                    ndcg_loss_share_at_risk=float(
                                        (d[at_risk] < 0).mean()
                                    )
                                    if at_risk.any()
                                    else np.nan,
                                    ndcg_at_risk_users=int(at_risk.sum()),
                                    plt_delta_mean=float(
                                        values["PLT"][si, mask].mean()
                                    ),
                                    arp_delta_mean=float(
                                        values["ARP"][si, mask].mean()
                                    ),
                                )
                            )
        print("PROFILE_COMPLETE", group, model, flush=True)
    cohorts = pd.DataFrame(cohort_rows)
    rec = pd.DataFrame(recurrence)
    pair = pd.DataFrame(pairs)
    cohorts.to_csv(OUT / "cohorts_per_seed.tsv", sep="\t", index=False)
    summaries = []
    keys = ["group", "model", "method", "top_k", "axis", "cohort"]
    measures = [
        "users",
        "baseline_ndcg_mean",
        "baseline_zero_share",
        "ndcg_delta_mean",
        "ndcg_loss_share",
        "ndcg_loss_gt_005_share",
        "ndcg_loss_share_at_risk",
        "ndcg_at_risk_users",
        "plt_delta_mean",
        "arp_delta_mean",
    ]
    for scope, frame in (
        ("all_seeds", cohorts),
        ("active_seeds", cohorts[cohorts.active]),
    ):
        summary = frame.groupby(keys)[measures].agg(["mean", "std"])
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        summary["seeds"] = frame.groupby(keys).size()
        summaries.append(summary.reset_index().assign(scope=scope))
    pd.concat(summaries).to_csv(OUT / "cohort_summary.tsv", sep="\t", index=False)
    rec.to_csv(OUT / "recurrence.tsv", sep="\t", index=False)
    pair.to_csv(OUT / "seed_pair_overlap.tsv", sep="\t", index=False)
    pd.DataFrame(frequencies).to_csv(
        OUT / "recurrence_frequencies.tsv", sep="\t", index=False
    )
    assert len(rec) == 288 and len(cohorts) == 4320
    assert all(sha(n) == h for n, h in protected.items())
    write_json(
        OUT / "complete.json",
        dict(
            passed=True,
            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            cases=18,
            recurrence_summaries=len(rec),
            cohort_seed_rows=len(cohorts),
            seed_pair_rows=len(pair),
            source_sha256=sha(__file__),
            all_inputs_unchanged=True,
            protected_inputs=protected,
            outputs={
                str(p.relative_to(OUT)): sha(p)
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "complete.json"
            },
        ),
    )


if __name__ == "__main__":
    check = pair_overlap(
        np.array([[1, 0, 0, 0], [1, 0, 0, 0]], bool), np.ones((2, 4), bool)
    )
    assert check["overlap_lift"] == 4 and check["jaccard_all"] == 1
    main()
