"""Pure extraction of the existing two-policy validation selection rules.

The historical runner imports CPU-only runtime setup. Keep its source frozen;
reuse these exact three function bodies on CUDA without importing that setup.
No metric formulas, model code or experimental ranges are changed here.
"""

import numpy as np
import pandas as pd

POLICIES = ("aplt", "ndcg")
DENOMINATOR = 20000
MAX_TICK = 16000


def ranked_points(frame, policy):
    """Exact lexicographic comparisons; never introduce a loss tolerance."""
    if policy not in POLICIES:
        raise ValueError("Unknown selection policy")
    if frame.tick.duplicated().any() or not frame.tick.eq(0).any():
        raise ValueError("Missing baseline or duplicated alpha")
    if not np.isfinite(frame[["nDCG_binary", "APLT"]]).all().all():
        raise ValueError("Nonfinite selection metric")
    base = frame[frame.tick.eq(0)].iloc[0]
    if policy == "aplt":
        eligible = frame[
            frame.nDCG_binary.ge(base.nDCG_binary) & frame.APLT.gt(base.APLT)
        ]
        if eligible.empty:
            return frame[frame.tick.eq(0)]
        columns = ["APLT", "nDCG_binary", "tick"]
    else:
        eligible = frame
        columns = ["nDCG_binary", "APLT", "tick"]
    return eligible.sort_values(columns, ascending=[False, False, True], kind="stable")


def refinement_ticks(frame, previous_step, next_step):
    """Both policies see the union, including every sampled feasibility change."""
    if previous_step <= next_step or previous_step % next_step:
        raise ValueError("Invalid refinement steps")
    intervals = []
    for policy in POLICIES:
        for tick in ranked_points(frame, policy).tick.head(5):
            intervals.append(
                (
                    max(0, int(tick) - previous_step),
                    min(MAX_TICK, int(tick) + previous_step),
                )
            )
    ordered = frame.sort_values("tick")
    baseline = float(frame[frame.tick.eq(0)].nDCG_binary.iloc[0])
    ticks = ordered.tick.to_numpy(dtype=int)
    feasible = ordered.nDCG_binary.to_numpy() >= baseline
    for index in np.flatnonzero(feasible[1:] != feasible[:-1]):
        intervals.append((int(ticks[index]), int(ticks[index + 1])))
    result = set()
    for left, right in intervals:
        result.update(
            range(
                ((left + next_step - 1) // next_step) * next_step, right + 1, next_step
            )
        )
        result.update((left, right))
    return sorted(result - set(frame.tick.astype(int)))


def selections(frame):
    winners = {policy: ranked_points(frame, policy).iloc[0] for policy in POLICIES}
    base = frame[frame.tick.eq(0)].iloc[0]
    return {
        policy: dict(
            tick=int(win.tick),
            alpha=int(win.tick) / DENOMINATOR,
            noop=bool(win.tick == 0),
            validation_ndcg=float(win.nDCG_binary),
            validation_aplt=float(win.APLT),
            baseline_ndcg=float(base.nDCG_binary),
            baseline_aplt=float(base.APLT),
        )
        for policy, win in winners.items()
    }
