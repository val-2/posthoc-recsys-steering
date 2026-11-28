"""x031 with short-head norm compression where the decorrelation is off.

Long-tail. As in x031, each long-tail item moves by alpha L along G_i/||G_i||,
with G_i the derivative of the alpha-fair long-tail share
Psi = -sum_u tau_u (1/P_u - 1) and L = ||mu_H - mu_T||.

Short-head. Where the gate of x025 is on, the short-head is decorrelated from
log popularity with lambda = min(2 alpha, 1), as in x031. Where it is off, the
short-head norms scale by 1 - rho alpha, as in x032, whose derivative is
dPsi/dlambda = sum_u P_u^-1 sum_{j in C_u cap I_H} pi_uj s_uj with this
objective. The two short-head mechanisms serve the same objective: the gate
picks the decorrelation where the popularity component explains the
amplification, the compression elsewhere.

Coupling. rho is the ratio between the first-order gains of the two
mechanisms, rho = (L sum_i ||G_i||) / (dPsi/dlambda), so along the path the
long-tail step and the compression raise Psi at the same rate. It is computed
per checkpoint from train data and needs no tuning. On the seed 42 it ranges
from 0.17 to 0.66, and at the strength where x031 reaches 5% loss it gives a
compression close to the one where x032 alone reaches it. The compression is
capped at lambda = 1.
"""

from scripts.exposure.methods._exposure import (
    audience_gradient_fair,
    head_compression_derivative,
    head_decorrelated_scores,
    head_decorrelation_scalars,
    scaled_rows,
    train_list_tail_share,
)
from scripts.exposure.methods._shared import raw_direction

NAME = "x035_fair_audience_head_compression"
FAMILY = "exposure"
DESCRIPTION = "x031 with short-head norm compression at the first-order matched rate where the gate is off"
GRID = (
    *(round(i * 0.025, 3) for i in range(41)),
    *(round(1 + i * 0.05, 2) for i in range(1, 41)),
)
LINEAR = False
RATE = 2.0


def prepare(context):
    scalars = head_decorrelation_scalars(context)
    data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
    gate = train_list_tail_share(context, scalars, 1.0) >= data_share
    gradient = audience_gradient_fair(context, candidates=200, exponent=2.0)
    length = raw_direction(context).norm()
    step = scaled_rows(gradient, length)
    rho = float(length * gradient.norm(dim=1).sum()) / head_compression_derivative(
        context, exponent=2.0
    )
    return {
        "scalars": scalars,
        "step": step,
        "gate": gate,
        "rho": rho,
        "head": (~context.tail_mask).to(context.items.dtype),
        "cache": None,
    }


def block_scores(context, state, rows, scores, strength):
    if strength == 0:
        return scores
    cache = state["cache"]
    if (
        cache is None
        or len(cache["rows"]) != len(rows)
        or not (cache["rows"] == rows).all()
    ):
        users = context.users[rows]
        cache = {
            "rows": rows.copy(),
            "base": users @ context.items.T,
            "tail": users @ state["step"].T,
            "user_c": users.double() @ state["scalars"]["c"],
        }
        state["cache"] = cache
    base = cache["base"]
    if state["gate"]:
        attenuation = min(RATE * strength, 1.0)
        base = head_decorrelated_scores(
            state["scalars"], base, cache["user_c"], attenuation
        )
    else:
        compression = min(state["rho"] * strength, 1.0)
        base = base * (1 - compression * state["head"])[None, :]
    return base + strength * cache["tail"]
