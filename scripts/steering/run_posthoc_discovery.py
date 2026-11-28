#!/usr/bin/env python3
"""Train BPR baselines and compare post-hoc corrections estimated on training data.

The BPR loss pairs each positive with its own negative. The module also holds
helpers that later steering scripts reuse: ``load_train``, ``mask_scores`` and
``unit_step``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F

from scripts.steering import item_steering_mvp as original
from scripts.steering.run_covariance_aware_attenuation import (
    corrected_metrics_sparse,
    sparse_eval_context,
)
from scripts.steering.run_popularity_axis_attenuation import (
    attenuate_axis,
    popularity_axis,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/steering/posthoc_discovery"
ALPHAS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
FAMILIES = (
    "logpop_global",
    "logpop_personal",
    "additive_normalized",
    "norm_preserving",
    "profile_euclidean",
    "profile_metric",
    "moment_metric",
    "profile_protected",
    "profile_tail",
)
ABLATIONS = (
    "profile_euclidean",
    "profile_centroid",
    "profile_catalog_residual",
    "profile_shuffled",
    "profile_global_history",
    "profile_protected",
    "norm_preserving",
)
RELATIVE = {
    "nDCG_binary": "ndcg_gain_pct",
    "APLT": "aplt_gain_pct",
    "ItemCoverage": "coverage_gain_pct",
    "ARP": "arp_reduction_pct",
    "Gini": "gini_reduction_pct",
    "PopREO": "popreo_reduction_pct",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def pairwise_loss(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """One negative score per positive; reject accidental cross-batch broadcast."""
    if pos.ndim != 1 or neg.shape != pos.shape:
        raise ValueError("Paired BPR requires equal one-dimensional score vectors")
    return F.softplus(neg - pos).mean()


def batch_loss(objective: str, ue, pe, ne) -> torch.Tensor:
    """BPR loss of one mini-batch plus its L2 penalty, both from WarpRec."""
    from warprec.recommenders.losses import BPRLoss, EmbLoss

    pos, neg = (ue * pe).sum(1), (ue * ne).sum(1)
    if objective == "paired":
        ranking_loss = BPRLoss()(pos, neg)
    else:
        # Every positive against every negative of the batch, as the external
        # loss of the earlier checkout did by broadcasting.
        ranking_loss = BPRLoss()(pos, neg[None, :])
    return ranking_loss + 0.001 * EmbLoss("mean")(ue, pe, ne)


def prepare(args: argparse.Namespace, directory: Path) -> None:
    source = ROOT / "datasets" / f"{args.dataset}.tsv"
    settings = {
        "dataset": args.dataset,
        "split": args.split,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "objective": args.objective,
        "epochs": args.epochs,
        "embedding_dim": 64,
        "batch_size": 2048,
        "learning_rate": 0.001,
        "reg_weight": 0.001,
        "source_sha256": digest(source),
        "protocol": 1,
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if any(previous.get(key) != value for key, value in settings.items()):
            raise ValueError(
                "Existing run has different settings; use a distinct run ID"
            )
        return
    directory.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(source, sep="\t")
    if data.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            "Duplicate user-item interactions require an explicit protocol"
        )
    if not data.rating.gt(0).all():
        raise ValueError("The reused evaluator requires positive observed ratings")
    rng = np.random.default_rng(args.split_seed)
    parts: dict[str, list[pd.DataFrame]] = {
        name: [] for name in ("train", "validation", "test")
    }
    excluded_users = 0
    for _, group in data.groupby("user_id", sort=True):
        if len(group) < 3:
            excluded_users += 1
            continue
        if args.split == "temporal":
            group = group.sort_values(["timestamp", "item_id"], kind="stable")
        else:
            group = group.iloc[rng.permutation(len(group))]
        held = max(1, math.ceil(len(group) * 0.1))
        a, b = len(group) - 2 * held, len(group) - held
        if a < 1:
            raise ValueError("Empty train profile")
        for name, frame in zip(
            parts, (group.iloc[:a], group.iloc[a:b], group.iloc[b:])
        ):
            parts[name].append(frame)
    frames = {
        name: pd.concat(values, ignore_index=True) for name, values in parts.items()
    }
    users = sorted(frames["train"].user_id.unique().tolist())
    items = sorted(frames["train"].item_id.unique().tolist())
    umap, imap = (
        dict(zip(users, range(len(users)))),
        dict(zip(items, range(len(items)))),
    )
    sizes, removed = {}, {}
    for name, frame in frames.items():
        keep = frame.user_id.isin(umap) & frame.item_id.isin(imap)
        removed[name] = int((~keep).sum())
        frame = frame.loc[keep].copy()
        frame["uidx"] = frame.user_id.map(umap)
        frame["iidx"] = frame.item_id.map(imap)
        frame.to_csv(directory / f"{name}.tsv", sep="\t", index=False)
        sizes[name] = len(frame)
    settings.update(
        n_users=len(users),
        n_items=len(items),
        sizes=sizes,
        excluded_users=excluded_users,
        cold_interactions_removed=removed,
        temporal_ties="stable timestamp/item_id; weak chronological ordering",
        code_sha256_at_prepare=digest(Path(__file__)),
        split_sha256={name: digest(directory / f"{name}.tsv") for name in parts},
    )
    save_json(manifest_path, settings)
    print("prepared", directory.name, sizes, "cold", removed, flush=True)


def load_train(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    train = pd.read_csv(directory / "train.tsv", sep="\t")
    shape = manifest["n_users"], manifest["n_items"]
    seen = sparse.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train.uidx, train.iidx)), shape=shape
    )
    if (np.diff(seen.indptr) == 0).any():
        raise ValueError("User without train interactions")
    if (np.diff(seen.indptr) >= shape[1] - 20).any():
        raise ValueError("Insufficient unseen candidates for a full top-20 list")
    return manifest, train, seen


def mask_scores(scores: torch.Tensor, seen: sparse.csr_matrix, start: int) -> None:
    coo = seen[start : start + len(scores)].tocoo()
    scores[
        torch.from_numpy(coo.row.astype(np.int64)),
        torch.from_numpy(coo.col.astype(np.int64)),
    ] = -torch.inf


def ranks(
    users: torch.Tensor, items: torch.Tensor, seen: sparse.csr_matrix
) -> torch.Tensor:
    result = []
    for start in range(0, len(users), 256):
        scores = users[start : start + 256] @ items.T
        mask_scores(scores, seen, start)
        if not torch.isfinite(scores.topk(20).values).all():
            raise ValueError("Not enough finite recommendations")
        result.append(scores.topk(20).indices)
    return torch.cat(result)


def train_model(args: argparse.Namespace, directory: Path) -> None:
    checkpoint = directory / "checkpoint.pt"
    if checkpoint.exists():
        print("reusing checkpoint", directory.name, flush=True)
        return
    manifest, train, seen = load_train(directory)
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    context = sparse_eval_context(validation, *seen.shape, top_k=10)
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    head, tail = original.compute_head_tail(counts, 0.8)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    user_model = nn.Embedding(seen.shape[0], 64)
    item_model = nn.Embedding(seen.shape[1], 64)
    nn.init.xavier_normal_(user_model.weight)
    nn.init.xavier_normal_(item_model.weight)
    optimizer = torch.optim.Adam(
        list(user_model.parameters()) + list(item_model.parameters()), lr=0.001
    )
    uu, ii = train.uidx.to_numpy(), train.iidx.to_numpy()
    best_score, best_state, history = -math.inf, None, []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        us, ps = uu[order], ii[order]
        ns = rng.integers(0, seen.shape[1], size=len(train))
        bad = np.asarray(seen[us, ns]).ravel() > 0
        while bad.any():
            ns[bad] = rng.integers(0, seen.shape[1], size=int(bad.sum()))
            bad = np.asarray(seen[us, ns]).ravel() > 0
        epoch_loss = 0.0
        for start in range(0, len(train), 2048):
            u, p, n = (
                torch.from_numpy(x[start : start + 2048].astype(np.int64, copy=False))
                for x in (us, ps, ns)
            )
            loss = batch_loss(
                args.objective, user_model(u), item_model(p), item_model(n)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(u)
        if epoch % 5 == 0 or epoch == args.epochs:
            with torch.no_grad():
                recs = ranks(user_model.weight, item_model.weight, seen)[
                    context["valid"], :10
                ]
                metrics = corrected_metrics_sparse(
                    recs, context, counts, head, tail, *seen.shape
                )
            score = metrics["nDCG_binary"]
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": epoch_loss / len(train),
                    "validation_ndcg": score,
                    "seconds": time.monotonic() - started,
                }
            )
            pd.DataFrame(history).to_csv(
                directory / "training.tsv", sep="\t", index=False
            )
            if score > best_score:
                best_score = score
                best_state = {
                    "users": user_model.weight.detach().clone(),
                    "items": item_model.weight.detach().clone(),
                    "epoch": epoch,
                    "validation_ndcg": score,
                    "objective": args.objective,
                    "manifest": manifest,
                }
            print(
                directory.name,
                "epoch",
                epoch,
                "val nDCG",
                round(score, 6),
                "elapsed",
                round(time.monotonic() - started, 1),
                flush=True,
            )
    if best_state is None:
        raise RuntimeError("No checkpoint selected")
    torch.save(best_state, checkpoint)
    save_json(
        directory / "training_selection.json",
        {
            "epoch": best_state["epoch"],
            "validation_ndcg": best_score,
            "checkpoint_sha256": digest(checkpoint),
            "test_used": False,
            "trainer": "thesis-owned reference, not bitwise WarpRec",
        },
    )


def metric_direction(cov: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    d = cov.shape[-1]
    ridge = (0.1 * cov.diagonal(dim1=-2, dim2=-1).sum(-1) / d).clamp_min(1e-7)
    return torch.linalg.solve(
        cov + ridge[:, None, None] * torch.eye(d), vector.unsqueeze(-1)
    ).squeeze(-1)


def unit_step(direction: torch.Tensor, users: torch.Tensor, cap_only: bool = False):
    """Rescale each user's direction to the norm of that user's embedding.

    With ``cap_only`` the step is only shortened, so it never exceeds that norm.
    """
    scale = users.norm(dim=1) / direction.norm(dim=1).clamp_min(1e-12)
    if cap_only:
        scale = scale.clamp_max(1)
    return direction * scale[:, None]


def local_directions(users, items, scores, profile, profile_pop, item_pop):
    """Closed-form local controls; no held-out relevance is an input."""
    top = scores.topk(min(200, scores.shape[1]), dim=1)
    if not torch.isfinite(top.values).all():
        raise ValueError(
            "Fewer than 200 admissible candidates; revise declared protocol"
        )
    temperature = top.values.std(1, unbiased=False).clamp_min(0.05)
    probability = (top.values / temperature[:, None]).softmax(1)
    q = items[top.indices]
    mean = (probability[:, :, None] * q).sum(1)
    x = q - mean[:, None, :]
    y = item_pop[top.indices]
    mean_y = (probability * y).sum(1)
    cov = x.transpose(1, 2) @ (probability[:, :, None] * x)
    c = (probability[:, :, None] * x * (y - mean_y[:, None])[:, :, None]).sum(1)
    residual = profile - mean
    natural = metric_direction(cov, residual)
    w = metric_direction(cov, c)
    denominator = (c * w).sum(1)
    safe = denominator.clamp_min(1e-10)
    moment = w * (temperature * (profile_pop - mean_y) / safe)[:, None]
    protected = natural - w * ((c * natural).sum(1) / safe)[:, None]
    # A vanishing covariance has no identifiable moment direction.
    moment[denominator < 1e-10] = 0
    protected[denominator < 1e-10] = natural[denominator < 1e-10]
    euclidean = unit_step(residual, users)
    return {
        "profile_euclidean": euclidean,
        "profile_tail": euclidean,
        "profile_metric": unit_step(natural, users),
        "profile_protected": unit_step(protected, users),
        "moment_metric": unit_step(moment, users, cap_only=True),
        "personal_mismatch": (mean_y - profile_pop).clamp(-2, 2),
        "candidate_mean": mean,
        "temperature": temperature,
        "constraint_error": (c * protected).sum(1).abs(),
    }


def recommend_configs(
    users, items, seen, profile, profile_pop, item_pop, head, tail, configs
):
    axis = popularity_axis(items, head, tail)
    pieces = {name: [] for name in configs}
    prepared_items = {}
    for key, spec in configs.items():
        method, alpha = spec["method"], spec["alpha"]
        if method == "norm_preserving" and alpha != 0:
            prepared_items[key] = attenuate_axis(items, axis, alpha, True)
        elif method == "additive_normalized" and alpha != 0:
            transformed = items.clone()
            transformed[tail] = F.normalize(items[tail] + alpha * axis, dim=1) * items[
                tail
            ].norm(dim=1, keepdim=True)
            prepared_items[key] = transformed
    max_constraint_error = 0.0
    permutation = torch.from_numpy(
        np.random.default_rng(271828).permutation(len(users))
    )
    for start in range(0, len(users), 128):
        end = min(start + 128, len(users))
        u = users[start:end]
        base = u @ items.T
        mask_scores(base, seen, start)
        local = local_directions(
            u, items, base, profile[start:end], profile_pop[start:end], item_pop
        )
        max_constraint_error = max(
            max_constraint_error, float(local["constraint_error"].max())
        )
        for key, spec in configs.items():
            method, alpha = spec["method"], float(spec["alpha"])
            if alpha == 0 or method == "baseline":
                scores = base
            elif key in prepared_items:
                scores = u @ prepared_items[key].T
                mask_scores(scores, seen, start)
            elif method in ("logpop_global", "logpop_personal"):
                strength = local["temperature"] * alpha
                if method == "logpop_personal":
                    strength = strength * local["personal_mismatch"]
                scores = base - strength[:, None] * item_pop
            else:
                if method == "profile_centroid":
                    direction = unit_step(profile[start:end], u)
                elif method == "negative_only":
                    direction = unit_step(-local["candidate_mean"], u)
                elif method == "profile_catalog_residual":
                    direction = unit_step(profile[start:end] - items.mean(0), u)
                elif method == "profile_shuffled":
                    direction = unit_step(
                        profile[permutation[start:end]] - local["candidate_mean"], u
                    )
                elif method == "profile_global_history":
                    direction = unit_step(profile.mean(0) - local["candidate_mean"], u)
                else:
                    direction = local[method]
                delta = direction @ items.T
                if method == "profile_tail":
                    delta[:, head] = 0
                scores = base + alpha * delta
            top = scores.topk(20, dim=1)
            if not torch.isfinite(top.values).all():
                raise ValueError("Non-finite scores enter recommendations")
            pieces[key].append(top.indices)
    return {
        key: torch.cat(value) for key, value in pieces.items()
    }, max_constraint_error


def score_recommendations(
    recommendations, target, counts, head, tail, shape, profile_pop, item_pop
):
    rows = []
    for k in (10, 20):
        context = sparse_eval_context(target, *shape, top_k=k)
        valid = context["valid"]
        for key, ranks_all in recommendations.items():
            recs = ranks_all[valid, :k]
            metrics = corrected_metrics_sparse(
                recs, context, counts, head, tail, *shape
            )
            metrics["profile_logpop_gap"] = float(
                (item_pop[recs].mean(1) - profile_pop[valid]).abs().mean()
            )
            rows.append({"config": key, "top_k": k, "n_users": len(valid), **metrics})
    data = pd.DataFrame(rows)
    for k in (10, 20):
        select = data.top_k.eq(k)
        base = data[select & data.config.eq("baseline")].iloc[0]
        for metric, relative in RELATIVE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            denominator = float(base[metric])
            data.loc[select, relative] = (
                sign * 100 * (data.loc[select, metric] / denominator - 1)
                if denominator != 0
                else np.nan
            )
    return data


def choose(validation: pd.DataFrame, configs: dict, families=FAMILIES) -> dict:
    selected = {"baseline": {"method": "baseline", "alpha": 0.0}}
    for method in families:
        group = validation[
            (validation.top_k == 10) & (validation.method == method)
        ].copy()
        feasible = group[
            (group.ndcg_gain_pct >= 0)
            & (group.aplt_gain_pct > 0)
            & (group.coverage_gain_pct >= 0)
        ]
        candidates = feasible if len(feasible) else group
        winner = candidates.sort_values(
            ["nDCG_binary", "APLT", "ItemCoverage", "alpha"],
            ascending=[False, False, False, True],
            kind="stable",
        ).iloc[0]
        selected[str(winner["config"])] = {
            **configs[str(winner["config"])],
            "validation_joint_success": bool(len(feasible)),
            "validation_ndcg_gain_pct": float(winner.ndcg_gain_pct),
        }
    return selected


def evaluate(args: argparse.Namespace, directory: Path, phase: str) -> None:
    checkpoint_directory = directory
    ablation = args.suite == "ablation"
    if ablation:
        directory = directory / "ablation"
        directory.mkdir(exist_ok=True)
    families = ABLATIONS if ablation else FAMILIES
    output = directory / (
        "validation_metrics.tsv" if phase == "screen" else "test_metrics.tsv"
    )
    if output.exists():
        print("already evaluated", output, flush=True)
        return
    manifest, train, seen = load_train(checkpoint_directory)
    checkpoint = checkpoint_directory / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    users, items = state["users"].detach(), state["items"].detach()
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    head, tail = original.compute_head_tail(counts, 0.8)
    logpop = counts.clamp_min(1).log()
    item_pop = (logpop - logpop.mean()) / logpop.std(unbiased=False).clamp_min(1e-8)
    n_history = np.asarray(seen.sum(1)).ravel()
    profile = torch.from_numpy(
        np.asarray(seen @ items.numpy()) / n_history[:, None]
    ).float()
    profile_pop = torch.from_numpy(
        np.asarray(seen @ item_pop.numpy()).ravel() / n_history
    ).float()
    if phase == "screen":
        configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
        configs.update(
            {
                f"{method}:{alpha:g}": {"method": method, "alpha": alpha}
                for method in families
                for alpha in ALPHAS
            }
        )
        target = pd.read_csv(checkpoint_directory / "validation.tsv", sep="\t")
        save_json(directory / "grid.json", configs)
    else:
        selection = json.loads((directory / "selected.json").read_text())
        if selection["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError("Checkpoint changed after validation selection")
        configs = selection["configs"]
        validation = pd.read_csv(checkpoint_directory / "validation.tsv", sep="\t")
        known = sparse.csr_matrix(
            (
                np.ones(len(validation), dtype=np.float32),
                (validation.uidx, validation.iidx),
            ),
            shape=seen.shape,
        )
        seen = seen + known
        target = pd.read_csv(checkpoint_directory / "test.tsv", sep="\t")
    if np.asarray(seen[target.uidx.to_numpy(), target.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Target leakage into the observed mask")
    started = time.monotonic()
    with torch.no_grad():
        recommendations, error = recommend_configs(
            users, items, seen, profile, profile_pop, item_pop, head, tail, configs
        )
    for key, recs in recommendations.items():
        if recs.sort(1).values.diff(dim=1).eq(0).any():
            raise ValueError(f"Duplicate recommendation in {key}")
        repeated_users = np.repeat(np.arange(len(users)), 20)
        if np.asarray(seen[repeated_users, recs.numpy().ravel()]).sum() != 0:
            raise ValueError(f"Seen item recommended in {key}")
    data = score_recommendations(
        recommendations, target, counts, head, tail, seen.shape, profile_pop, item_pop
    )
    data["method"] = data.config.map(lambda key: configs[key]["method"])
    data["alpha"] = data.config.map(lambda key: configs[key]["alpha"])
    data.to_csv(output, sep="\t", index=False)
    if phase == "screen":
        selection = choose(data, configs, families)
        save_json(
            directory / "selected.json",
            {
                "configs": selection,
                "checkpoint_sha256": digest(checkpoint),
                "validation_sha256": digest(output),
                "test_evaluated": False,
                "criterion": "max validation nDCG with nonloss nDCG/coverage and positive APLT; fallback max nDCG",
            },
        )
    else:
        np.savez_compressed(
            directory / "test_recommendations.npz",
            **{key: recs.numpy() for key, recs in recommendations.items()},
        )
    save_json(
        directory / f"{phase}_checks.json",
        {
            "no_seen_recommendations": True,
            "no_duplicates": True,
            "no_target_overlap_with_seen": True,
            "max_local_constraint_error": error,
            "checkpoint_unchanged": digest(checkpoint),
            "seconds": time.monotonic() - started,
            "configurations": len(configs),
            "profiles": "train only",
            "candidate_mask": "train" if phase == "screen" else "train + validation",
        },
    )
    display = data[data.top_k.eq(10)]
    if phase == "screen":
        display = display[display.config.isin(selection)]
    print(phase, directory.name, flush=True)
    print(
        display[["config", "nDCG_binary", *RELATIVE.values()]].to_string(index=False),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("movielens_100k", "movielens_1m", "amazon_video_games_2014_5core"),
        default="movielens_100k",
    )
    parser.add_argument("--split", choices=("random", "temporal"), default="temporal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=20261006)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--objective", choices=("paired", "crossbatch"), default="paired"
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Separate a prospective protocol extension from existing outputs",
    )
    parser.add_argument("--suite", choices=("core", "ablation"), default="core")
    parser.add_argument(
        "--phase", choices=("prepare", "train", "screen", "test", "all"), default="all"
    )
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("epochs must be positive")
    if args.tag and not all(c.isalnum() or c in "_-" for c in args.tag):
        parser.error("tag must contain only letters, digits, hyphens or underscores")
    torch.set_num_threads(2)
    directory = (
        OUT
        / f"{args.dataset}_{args.split}_split{args.split_seed}_seed{args.seed}_{args.objective}"
    )
    if args.tag:
        directory = directory.with_name(directory.name + "_" + args.tag)
    prepare(args, directory)
    if args.phase in ("train", "all"):
        train_model(args, directory)
    if args.phase in ("screen", "all"):
        evaluate(args, directory, "screen")
    if args.phase in ("test", "all"):
        evaluate(args, directory, "test")


if __name__ == "__main__":
    main()
