"""Tests for pricing scenario logic."""

import numpy as np
import pandas as pd
import pytest

from src.models.elasticity import (
    estimate_category_elasticity,
    find_optimal_take_rate,
    simulate_take_rate,
)


def test_simulation_reports_gmv_and_margin_and_finds_best_scenario() -> None:
    scenarios = simulate_take_rate(
        baseline_gmv=10_000,
        baseline_orders=100,
        base_price=100,
        elasticity=-1.2,
        take_rates=np.array([0.1, 0.15]),
        shipping_subsidies=np.array([0, 5]),
    )
    assert len(scenarios) == 4
    assert {"gmv", "net_margin", "take_rate"}.issubset(scenarios.columns)
    best = find_optimal_take_rate(scenarios)
    assert best["net_margin"] == scenarios["net_margin"].max()


def test_simulation_rejects_nonnegative_elasticity() -> None:
    with pytest.raises(ValueError, match="elasticity must be negative"):
        simulate_take_rate(
            baseline_gmv=1_000,
            baseline_orders=10,
            base_price=100,
            elasticity=0,
        )


def test_category_elasticity_returns_empty_for_no_valid_observations() -> None:
    frame = pd.DataFrame(
        {
            "product_category_name": ["a"],
            "order_purchase_timestamp": [pd.Timestamp("2024-01-01")],
            "price": [0],
            "freight_value": [2],
        }
    )
    assert estimate_category_elasticity(frame).empty


def test_category_estimator_compares_sklearn_and_lightgbm() -> None:
    rng = np.random.default_rng(42)
    n_rows = 960
    frame = pd.DataFrame(
        {
            "product_category_name": "category_a",
            "order_purchase_timestamp": pd.date_range(
                "2022-01-01", periods=n_rows, freq="D"
            ),
            "price": rng.lognormal(mean=4, sigma=0.8, size=n_rows),
            "freight_value": rng.uniform(5, 35, n_rows),
        }
    )
    result = estimate_category_elasticity(frame)
    assert len(result) == 1
    assert np.isfinite(result.loc[0, "elasticity"])
    assert np.isfinite(result.loc[0, "sklearn_rmse"])
    assert np.isfinite(result.loc[0, "lightgbm_rmse"])
