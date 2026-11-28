"""Linear attenuation of the popularity coordinate: covariance-aware attenuation: reads the coordinate on w = Sigma^-1 c and moves along c/d (Section 3.2.3).

Each item becomes q'_i = q_i - lambda ((q_i - mean q)^T r) s / den, where r is
the reading direction and s the shift. For user u the score changes by
-lambda (p_u^T s / den) ((q_i - mean q)^T r), a rank-one update of the score
matrix, so the score increment per unit strength is the product of a user
factor and an item factor. The quantities come from the thesis implementation
of the covariance-aware attenuation, with log train popularity as target.
"""

from scripts.exposure.methods._shared import LAMBDAS, axis_geometry

NAME = "ref_attenuation_covariance"
FAMILY = "exposure"
DESCRIPTION = "reference: attenuation reading w, shift c/(c^T w)"
GRID = LAMBDAS
LINEAR = True
KEY = "covariance_aware"


def prepare(context):
    axis, geom = axis_geometry(context)
    x, c, w, d, bc = (geom[key] for key in ("x", "c", "w", "d", "bc"))
    item_factor = (x @ (w if KEY == "covariance_aware" else axis.double())).float()
    return {"axis": axis.double(), "c": c, "d": d, "bc": bc, "item_factor": item_factor}


def block_delta(context, state, rows, scores):
    users = context.users[rows].double()
    if KEY == "axis_original":
        factor = (users @ state["axis"]).float()
    elif KEY == "axis_matched":
        factor = ((users @ state["c"]) / state["bc"]).float()
    else:
        factor = ((users @ state["c"]) / state["d"]).float()
    return -factor[:, None] * state["item_factor"][None, :]
