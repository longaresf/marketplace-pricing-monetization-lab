"""Power calculations and causal estimators for randomized promotions."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sample_size_per_arm(
    *,
    standard_deviation: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Approximate equal-arm sample size for a two-sided difference in means."""
    if standard_deviation <= 0 or mde <= 0:
        raise ValueError("standard_deviation and mde must be positive")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    normal = NormalDist()
    z_alpha = normal.inv_cdf(1 - alpha / 2)
    z_power = normal.inv_cdf(power)
    return int(np.ceil(2 * (z_alpha + z_power) ** 2 * standard_deviation**2 / mde**2))


def minimum_detectable_effect(
    *,
    sample_size_per_arm: int,
    standard_deviation: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Return the absolute detectable difference for equal-sized experiment arms."""
    if sample_size_per_arm < 2 or standard_deviation <= 0:
        raise ValueError(
            "sample_size_per_arm must be >= 2 and standard_deviation positive"
        )
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha and power must be in (0, 1)")
    normal = NormalDist()
    return float(
        (normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power))
        * standard_deviation
        * np.sqrt(2 / sample_size_per_arm)
    )


def estimate_ate(
    frame: pd.DataFrame, *, treatment: str, outcome: str
) -> dict[str, float | int]:
    """Estimate randomized-treatment ATE with a Welch standard error and CI."""
    treated = frame.loc[frame[treatment] == 1, outcome].dropna().astype(float)
    control = frame.loc[frame[treatment] == 0, outcome].dropna().astype(float)
    if len(treated) < 2 or len(control) < 2:
        raise ValueError(
            "both treatment and control groups need at least two observations"
        )
    effect = float(treated.mean() - control.mean())
    standard_error = float(
        np.sqrt(treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control))
    )
    return {
        "ate": effect,
        "standard_error": standard_error,
        "ci_lower": effect - 1.96 * standard_error,
        "ci_upper": effect + 1.96 * standard_error,
        "treated_n": len(treated),
        "control_n": len(control),
    }


def estimate_ipw_ate(
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: list[str],
) -> float:
    """Estimate ATE using stabilized inverse propensity weights."""
    if not covariates:
        raise ValueError("at least one covariate is required for propensity estimation")
    clean = frame[[treatment, outcome, *covariates]].dropna().copy()
    treatment_values = clean[treatment].astype(int)
    if treatment_values.nunique() != 2:
        raise ValueError("treatment must contain both 0 and 1")
    propensity_model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1_000, random_state=42)
    )
    propensity_model.fit(clean[covariates], treatment_values)
    propensity = np.clip(
        propensity_model.predict_proba(clean[covariates])[:, 1], 0.01, 0.99
    )
    treated = treatment_values.to_numpy() == 1
    prevalence = float(treatment_values.mean())
    weights = np.where(
        treated, prevalence / propensity, (1 - prevalence) / (1 - propensity)
    )
    outcome_values = clean[outcome].to_numpy(dtype=float)
    treated_mean = np.average(outcome_values[treated], weights=weights[treated])
    control_mean = np.average(outcome_values[~treated], weights=weights[~treated])
    return float(treated_mean - control_mean)


def estimate_cate_t_learner(
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: list[str],
) -> pd.DataFrame:
    """Fit a simple T-learner and return individual conditional uplift scores."""
    clean = frame[[treatment, outcome, *covariates]].dropna().copy()
    treated = clean[clean[treatment] == 1]
    control = clean[clean[treatment] == 0]
    if len(treated) < 2 or len(control) < 2:
        raise ValueError("T-learner requires at least two observations in each arm")

    def fit_arm(data: pd.DataFrame) -> LinearRegression:
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(data[covariates], data[outcome])
        return model

    treated_model = fit_arm(treated)
    control_model = fit_arm(control)
    features = clean[covariates]
    result = clean[[treatment, outcome]].copy()
    result["cate"] = treated_model.predict(features) - control_model.predict(features)
    return result
