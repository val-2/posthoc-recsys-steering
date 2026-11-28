"""Read-only CPU audit of frozen PopDCL fits against the authors' source.

No fitting, selection changes, test targets or historical output writes. Scoring
counterfactuals use the same saved parameters and validation targets only.
"""

import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from scripts.common import softmax_gpu_common as common
from warprec.recommenders.collaborative_filtering_recommender.graph_based.popdcl import (
    PopDCL,
)

OUT = common.ROOT / "experiments/analysis/popdcl_audit_20261109"
OLD = common.ROOT / "experiments/steering/norms_popdcl_gpu_20261030"


def authors_method(class_name, method):
    """Compile only one inspected method; relocate its .cuda() calls to CPU."""
    path = OUT / "reference/model.py"
    module = ast.parse(path.read_text())
    cls = next(
        n for n in module.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    node = deepcopy(
        next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
    )

    class CPU(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                assert not node.args and not node.keywords
                return node.func.value
            return node

    node = CPU().visit(node)
    scope = dict(torch=torch, F=F, np=np)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope[method]


def loss_check():
    """Compare actual author code, native loss, and its unclamped algebra."""
    forward = authors_method("PopDCL_LOSS_batch", "forward")
    mask = authors_method("PopDCL_LOSS_batch", "get_negative_mask")
    results = []
    for label, raw in [
        ("positive_scores", [[1.0, 0.1], [0.9, 0.3], [0.8, 0.5]]),
        ("mixed_scores", [[1.0, 0.1], [-0.9, 0.3], [0.2, -0.8]]),
    ]:
        u = F.normalize(torch.tensor(raw, dtype=torch.float64), dim=1).requires_grad_()
        i = F.normalize(
            torch.tensor(raw, dtype=torch.float64).roll(1, 0), dim=1
        ).requires_grad_()
        ids = torch.arange(3)
        omega = torch.tensor([0.07, 0.1, 0.2], dtype=torch.float64)
        user_sum = torch.tensor([20.0, 30.0, 40.0], dtype=torch.float64)
        pop = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
        obj = SimpleNamespace(
            temperature=0.27, omega_plus=omega, item_pop=pop, user_pop_sum=user_sum
        )
        un, inn = F.normalize(u, dim=1), F.normalize(i, dim=1)
        native = PopDCL._compute_popdcl_loss(obj, un, inn, ids, ids)
        host = SimpleNamespace(
            batch_size=3,
            Tau=0.27,
            decay=0.0,
            compute=lambda: (u, i),
            embed_user=lambda x: u[x],
            embed_item=lambda x: i[x],
            get_negative_mask=lambda size: mask(None, size),
        )
        official, _ = forward(host, ids, ids, omega / (1 - omega), pop, user_sum)
        scores = un @ inn.T
        diag = scores.diag()
        mplus = torch.sigmoid(pop / user_sum * (scores.sum(1) - diag) / 2)
        neg = ~torch.eye(3, dtype=torch.bool)
        minus = (
            omega[:, None]
            / (1 - omega[:, None])
            * torch.exp((diag[:, None] - scores) / 0.27)
        )
        # The author's clamp changes the negative score, but M- was computed
        # before clamping. Its algebraic form avoids division by a tiny score.
        logits = (scores.clamp_min(1e-7) - minus) / 0.27
        logits = logits.masked_fill(~neg, -torch.inf)
        pos = (diag - mplus) / 0.27
        ref = (torch.logsumexp(torch.cat([pos[:, None], logits], 1), 1) - pos).mean()
        torch.testing.assert_close(official, ref, rtol=1e-12, atol=1e-12)
        gn = torch.autograd.grad(native, (u, i), retain_graph=True)
        go = torch.autograd.grad(official, (u, i), retain_graph=True)
        gr = torch.autograd.grad(ref, (u, i))
        for a, b in zip(go, gr):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)
        error = max(float((a - b).abs().max()) for a, b in zip(gn, go))
        if label == "positive_scores":
            torch.testing.assert_close(native, official, rtol=1e-12, atol=1e-12)
            assert error < 1e-10
        else:
            assert abs(float(native - official)) > 1e-5 and error > 1e-5
        results.append(
            dict(
                fixture=label,
                native_loss=float(native.detach()),
                authors_loss=float(official.detach()),
                max_gradient_difference=error,
                negative_score_fraction=float((scores[neg] < 0).double().mean()),
            )
        )
    common.save(
        OUT / "loss_check.json",
        dict(
            passed=True,
            device="cpu",
            dtype="float64",
            reference_method="AST-extracted official forward; only .cuda() removed",
            fixtures=results,
        ),
    )


def histories():
    rows = []
    for path in sorted(OLD.glob("fits/*/*/complete.json")):
        complete = common.read(path)
        for name, digest in complete["files"].items():
            source = path.parent / name
            if source.exists():
                assert common.sha(source) == digest, source
        hist = pd.read_csv(path.parent / "training.tsv", sep="\t")
        best = hist.loc[hist.validation_ndcg.idxmax()]
        row = complete["row"]
        assert int(best.epoch) == row["best_epoch"]
        assert np.isclose(
            best.validation_ndcg, row["validation_ndcg"], rtol=0, atol=1e-15
        )
        rows.append(
            dict(**row, checkpoints=len(hist), hit_cap=row["last_epoch"] == 300)
        )
    assert len(rows) == 116
    pd.DataFrame(rows).to_csv(OUT / "history_audit.tsv", sep="\t", index=False)
    return rows


@torch.no_grad()
def replay():
    manifest = common.read(OLD / "plan.json")
    rows, batch_rows = [], []
    for group in manifest["popdcl_groups"]:
        plan = dict(next(p for p in manifest["plans"] if p["group"] == group))
        # The frozen production plan records absolute server paths. Relocate
        # their workspace suffix, retaining every split digest unchanged.
        if "/workspace/" in plan["source"]:
            plan["source"] = plan["source"].split("/workspace/", 1)[1]
        frames, train = common.source_data(plan)  # train and validation only
        shape = train.shape
        adj = sparse.bmat([[None, train], [train.T, None]], format="csr")
        degree = np.asarray(adj.sum(1)).ravel()
        inv = np.zeros_like(degree)
        inv[degree > 0] = degree[degree > 0] ** -0.5
        adj = (sparse.diags(inv) @ adj @ sparse.diags(inv)).tocoo()
        graph = torch.sparse_coo_tensor(
            np.stack([adj.row, adj.col]), adj.data, adj.shape
        ).coalesce()
        selected = common.read(OLD / "groups" / group / "selection.json")
        context = common.validation_context(frames["validation"], shape, device="cpu")
        seen = common.SeenItems(train, "cpu")
        for seed in manifest["popdcl"]["final_seeds"]:
            fit = OLD / "fits" / group / f"t{selected['index']:02d}_s{seed}"
            state = torch.load(
                fit / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            assert (
                common.sha(fit / "checkpoint.pt")
                == common.read(fit / "complete.json")["files"]["checkpoint.pt"]
            )
            sd = state["state_dict"]
            initial = torch.cat(
                [sd["user_embedding.weight"], sd["item_embedding.weight"][:-1]]
            )
            layers = [initial]
            for _ in range(2):
                layers.append(torch.sparse.mm(graph, layers[-1]))
            mean = torch.stack(layers).mean(0)
            users, items = mean.split(shape)
            # CPU scatter/reduction may differ slightly from the CUDA export.
            eu = float((F.normalize(users, dim=1) - state["users"]).abs().max())
            ei = float((F.normalize(items, dim=1) - state["items"]).abs().max())
            assert max(eu, ei) < 2e-6
            exported = common.validation_ndcg(
                state["users"], state["items"], seen, context
            )
            assert abs(exported - state["validation_ndcg"]) < 1e-10
            for name, embedding in [
                ("mean", mean),
                ("last_inference_only", layers[-1]),
            ]:
                u, i = embedding.split(shape)
                for score, a, b in [
                    ("cosine", F.normalize(u, dim=1), F.normalize(i, dim=1)),
                    ("dot", u, i),
                ]:
                    val = common.validation_ndcg(a, b, seen, context)
                    rows.append(
                        dict(
                            group=group,
                            seed=seed,
                            encoder=name,
                            scoring=score,
                            validation_ndcg=val,
                            saved_validation_ndcg=state["validation_ndcg"],
                            epoch=state["epoch"],
                            forward_max_error=max(eu, ei),
                        )
                    )
            # Fixed random interaction batch: how often the author's clamp is
            # active at the saved checkpoint, without tuning on these values.
            rng = np.random.default_rng(42)
            coo = train.tocoo()
            indices = rng.choice(train.nnz, min(2048, train.nnz), replace=False)
            ub = F.normalize(users[coo.row[indices]], dim=1)
            ib = F.normalize(items[coo.col[indices]], dim=1)
            scores = ub @ ib.T
            neg = ~torch.eye(len(indices), dtype=torch.bool)
            batch_rows.append(
                dict(
                    group=group,
                    seed=seed,
                    negative_score_fraction=float((scores[neg] < 0).double().mean()),
                    mean_user_norm=float(users.norm(dim=1).double().mean()),
                    mean_item_norm=float(items.norm(dim=1).double().mean()),
                    item_norm_q05=float(items.norm(dim=1).quantile(0.05)),
                    item_norm_q95=float(items.norm(dim=1).quantile(0.95)),
                )
            )
            print(group, seed, "validation replay", exported, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "validation_replay.tsv", sep="\t", index=False)
    pd.DataFrame(batch_rows).to_csv(
        OUT / "checkpoint_diagnostics.tsv", sep="\t", index=False
    )
    summary = (
        frame.groupby(["group", "encoder", "scoring"])
        .validation_ndcg.agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(OUT / "validation_summary.tsv", sep="\t", index=False)
    common.save(
        OUT / "cpu_audit.json",
        dict(
            passed=True,
            test_used=False,
            models=20,
            counterfactuals_per_model=4,
            no_training=True,
            sources={
                str(p.relative_to(common.ROOT)): common.sha(p)
                for p in [Path(__file__), OLD / "plan.json", OUT / "reference.json"]
            },
            caveat="last_inference_only changes forward on old weights; it is not a retrained original encoder",
        ),
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    loss_check()
    histories()
    replay()
