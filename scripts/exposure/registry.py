"""Method lists of the exposure search, in the order in which the scripts read them.

Method names are the file names in ``methods/``. Methods named ``xNNN_...`` are exploratory
methods of the exposure search, numbered in the order they were tried; ``ref_...`` are the
reference steering methods and ``lit_...`` the literature baselines.
"""

from __future__ import annotations

# The twelve methods compared on validation and test (the ablation ladder A0-A4 with softmax
# weights, the reference methods and the controls).
FINAL_METHODS = (
    "x063_uniform_tail_bonus_control",
    "ref_item_additive_raw",
    "x069_unweighted_audience_alone",
    "x068_log_audience_alone",
    "x067_fair_audience_alone",
    "ref_attenuation_norm_preserve",
    "ref_calib_residual_r3",
    "ref_user_dense",
    "x001_tail_mass_gradient",
    "x048_oracle_head_decorrelation",
    "x057_oracle_decorrelation_fair",
    "x082_negative_candidates_control",
)

# The audience step, added after the final methods: uniform weights on the candidates.
ADDENDUM = ("x084_fair_audience_uniform_candidates",)

# Changes of one part of the audience-step formula, compared with x084 (formula_ablation.py).
FORMULA_CONTROLS = (
    "x085_log_audience_uniform_candidates",
    "x086_fair_audience_uniform_unit_users",
    "x087_audience_uniform_unweighted",
    "x088_fair_audience_uniform_gradient_length",
    "x089_fair_audience_uniform_100",
    "x090_fair_audience_uniform_400",
    "x091_fair_audience_uniform_all_candidates",
    "x092_fair_audience_uniform_all_items",
)

# Popularity-bonus controls that are also evaluated on the test.
TEST_CONTROLS = (
    "x093_graded_bonus_user_scale",
    "x094_graded_bonus_global_scale",
    "x095_popularity_compensation_b0",
)

# Labels of the final methods in the cohort tables (cohort_metrics.py).
COHORT_ABLATION = (
    ("A0", "x063_uniform_tail_bonus_control"),
    ("A1", "ref_item_additive_raw"),
    ("A2", "x069_unweighted_audience_alone"),
    ("A3", "x068_log_audience_alone"),
    ("A4", "x067_fair_audience_alone"),
    ("R3", "ref_calib_residual_r3"),
    ("user", "x001_tail_mass_gradient"),
)
COHORT_FINAL = (
    *COHORT_ABLATION,
    ("att_norm", "ref_attenuation_norm_preserve"),
    ("dense", "ref_user_dense"),
    ("x048", "x048_oracle_head_decorrelation"),
    ("x057", "x057_oracle_decorrelation_fair"),
    ("x082", "x082_negative_candidates_control"),
)
COHORT_ADDENDUM = (("x084", "x084_fair_audience_uniform_candidates"),)

# Methods evaluated on the transfer groups (transfer/evaluate.py); the last one is gated.
TRANSFER_METHODS = (
    "x063_uniform_tail_bonus_control",
    "ref_item_additive_raw",
    "x069_unweighted_audience_alone",
    "x068_log_audience_alone",
    "x067_fair_audience_alone",
    "ref_attenuation_norm_preserve",
    "ref_calib_residual_r3",
    "x048_oracle_head_decorrelation",
    "x057_oracle_decorrelation_fair",
)
TRANSFER_GATED = "x057_oracle_decorrelation_fair"

# Methods whose lists coverage_curves.py recomputes, with their labels.
COVERAGE_METHODS = {
    "x084_fair_audience_uniform_candidates": "x084",
    "x095_popularity_compensation_b0": "x095",
    "x063_uniform_tail_bonus_control": "A0",
    "ref_item_additive_raw": "A1",
}
# Methods of the 5% table that have no curve in coverage_curves.py.
COVERAGE_TABLE_ONLY = {
    "ref_calib_residual_r3": "R3",
    "x093_graded_bonus_user_scale": "x093",
    "x094_graded_bonus_global_scale": "x094",
}
COVERAGE_RANDOM_ONLY = {"x067_fair_audience_alone": "A4"}

# Ablation ladder of the audience step with uniform candidate weights (audience_ablation.py).
AUDIENCE_LADDER = {
    "A0": "x063_uniform_tail_bonus_control",
    "A1": "ref_item_additive_raw",
    "A2": "x087_audience_uniform_unweighted",
    "A3": "x085_log_audience_uniform_candidates",
    "x084": "x084_fair_audience_uniform_candidates",
}


def all_method_names() -> list[str]:
    """Every method named in the lists above, each once."""
    every = (*FINAL_METHODS, *ADDENDUM, *FORMULA_CONTROLS, *TEST_CONTROLS, *TRANSFER_METHODS,
             *(name for _, name in (*COHORT_ABLATION, *COHORT_FINAL, *COHORT_ADDENDUM)),
             *COVERAGE_METHODS, *COVERAGE_TABLE_ONLY, *COVERAGE_RANDOM_ONLY, *AUDIENCE_LADDER.values())
    return sorted(set(every))


def check() -> None:
    """The lists agree with each other."""
    if sorted(name for _, name in COHORT_FINAL) != sorted(FINAL_METHODS):
        raise ValueError("COHORT_FINAL and FINAL_METHODS differ")
    if [name for _, name in COHORT_ADDENDUM] != list(ADDENDUM):
        raise ValueError("COHORT_ADDENDUM and ADDENDUM differ")
    if not set(TRANSFER_METHODS) <= set(FINAL_METHODS) or TRANSFER_GATED not in TRANSFER_METHODS:
        raise ValueError("TRANSFER_METHODS must be final methods")
    every = (*FINAL_METHODS, *ADDENDUM, *FORMULA_CONTROLS, *TEST_CONTROLS)
    if len(every) != len(set(every)):
        raise ValueError("A method appears in two lists")
    if not set(AUDIENCE_LADDER.values()) <= set(every):
        raise ValueError("AUDIENCE_LADDER uses an unlisted method")
