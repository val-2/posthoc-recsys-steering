#!/usr/bin/env python3
"""Export missing frozen-runtime lists into the new statistics workspace only.

The legacy branch runs in the original Torch CPU environment. Its existing
item-curve evaluator is wrapped to retain the lists it otherwise discards;
all transformations and score arithmetic remain in the original kernel.
The SASRec branch reuses CUDA kernels with the original last-100 history.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scripts import script_path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy(job, output, local_items=False, source_override=None):
    os.environ["GRID32_ANALYSIS_PROFILE"] = "neo_cpu"
    kernel = Path(job["kernel_dir"])
    if local_items:
        from scripts.steering import refresh_grid32_report_curves as c
    else:
        # The archived kernel is a flat copy of the scripts, so its
        # modules are imported from that folder and not from this checkout.
        sys.path.insert(0, str(kernel))
        import refresh_grid32_report_curves as c

    torch.set_num_threads(2 if local_items else 4)
    torch.set_num_interop_threads(1)
    directory = Path(job["source"])
    if local_items:
        directory = Path(__file__).resolve().parents[2] / job["local_item_source"]
    if source_override is not None:
        directory = Path(source_override)
    assert sha(directory / "checkpoint.pt") == job["checkpoint_sha256"]
    case = c.temperature.TemperatureCase(directory)
    case.head = torch.tensor(job["partition"]["head"])
    case.tail = torch.tensor(job["partition"]["tail"])
    with torch.no_grad():
        case.make_context("test", job["kappa"])
    saved = {}
    if not local_items:
        configs = {"baseline": dict(method="baseline", alpha=0.0)}
        for config in job["configs"]:
            method, alpha = config.split(":")
            if method.startswith("residual"):
                configs[config] = dict(method=method, alpha=float(alpha))
        with torch.no_grad():
            ranks, _, _ = c.study.recommend(case, configs, output.parent, "test")
        saved.update(ranks)
    controls = [key for key in job["configs"] if not key.startswith("residual")]
    if controls and (not local_items or job["group"] == "lastfm_provided"):
        original = c.study.evaluate_rankings

        def retain(*args, **kwargs):
            saved.update(args[1])
            return original(*args, **kwargs)

        c.study.evaluate_rankings = retain
        try:
            target = c.pd.read_csv(directory / "test.tsv", sep="\t")
            with torch.no_grad():
                c.previous.item_curves(case, target, output.parent)
        finally:
            c.study.evaluate_rankings = original
    (np.savez_compressed if local_items else np.savez)(output, **saved)
    return {
        name: sha(script_path(name) if local_items else kernel / name)
        for name in (
            "refresh_grid32_report_curves.py",
            "refresh_optimized_report_curves.py",
            "plot_publication_temperature_tradeoffs.py",
            "run_publication_study.py",
            "plot_posthoc_six_methods.py",
        )
    }


def sasrec(job, output, workspace):
    root = Path(workspace)
    # The SASRec runs used the flat scripts of their own training workspace.
    sys.path.insert(0, str(root / "scripts"))
    import run_sasrec_gpu_pilot as pilot
    import analyze_sasrec_temperature as temperature

    common = pilot.common
    pilot.initialize()
    _, frames, train, _, _, _, window = pilot.prepared()
    observed = train + common.matrix(frames["validation"], train.shape)
    assert sha(job["checkpoint"]) == job["checkpoint_sha256"]
    state = torch.load(job["checkpoint"], map_location="cuda", weights_only=False)
    with torch.no_grad():
        ranks, _ = common.generate_curves(
            state["users"], state["items"], train, observed, job["partition"]
        )
        saved = {
            key: val.cpu().numpy().astype(np.int32)
            for key, val in ranks.items()
            if key == "baseline"
            or (key.startswith("six/") and "profile_euclidean" not in key)
        }
        batches = temperature.temperature_batches(
            state["users"], state["items"], window, observed
        )
        for method in common.TEMPERATURES:
            for alpha in common.six.PROFILE[1:]:
                value = torch.cat(
                    [
                        (base + (alpha * steps[method]) @ state["items"].T)
                        .topk(20)
                        .indices
                        for base, steps in batches
                    ]
                )
                saved[f"{method}:{alpha:g}"] = value.cpu().numpy().astype(np.int32)
    np.savez(output, **saved)
    return {
        str(Path(m.__file__).relative_to(root)): sha(m.__file__)
        for m in (pilot, temperature, common)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("job")
    parser.add_argument("output")
    parser.add_argument("--local-items", action="store_true")
    parser.add_argument("--source")
    parser.add_argument(
        "--sasrec-workspace",
        type=Path,
        help="training workspace of the SASRec runs (required for SASRec jobs)",
    )
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    job = next(j for j in plan["jobs"] if j["id"] == args.job)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists(), "Refusing to overwrite ranking export"
    if job["kind"] == "sasrec" and args.sasrec_workspace is None:
        parser.error("SASRec jobs need --sasrec-workspace")
    files = (
        sasrec(job, output, args.sasrec_workspace)
        if job["kind"] == "sasrec"
        else legacy(job, output, args.local_items, args.source)
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                job=job,
                sha256=sha(output),
                kernel_hashes=files,
                torch=torch.__version__,
                device="cuda" if job["kind"] == "sasrec" else "cpu",
            ),
            indent=2,
        )
        + "\n"
    )
