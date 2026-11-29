"""Price elasticity estimation and take-rate / shipping subsidy simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class ElasticityResult:
    """Category elasticity estimates and out-of-sample model comparison."""

    category: str
    elasticity: float
    standard_error: float
    p_value: float
    observations: int
    sklearn_rmse: float | None


def estimate_category_elasticity(
    mart: pd.DataFrame, *, min_observations: int = 12
) -> pd.DataFrame:
    """Estimate log-log demand elasticity with freight and month controls.

    Item counts are aggregated by category, month, and price band, so the
    dependent variable represents observed item demand rather than an Olist
    line-item quantity that is almost always one.
    """
    required = {
        "product_category_name",
        "order_purchase_timestamp",
        "price",
        "freight_value",
    }
    missing = required.difference(mart.columns)
    if missing:
        raise ValueError(f"mart missing columns: {', '.join(sorted(missing))}")
    frame = mart.copy()
    frame["order_purchase_timestamp"] = pd.to_datetime(
        frame["order_purchase_timestamp"], errors="coerce"
    )
    frame = frame.dropna(
        subset=["product_category_name", "order_purchase_timestamp", "price"]
    )
    frame = frame[(frame["price"] > 0) & (frame["freight_value"] >= 0)]
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "category",
                "elasticity",
                "standard_error",
                "p_value",
                "observations",
                "sklearn_rmse",
                "lightgbm_rmse",
            ]
        )

    frame["month"] = frame["order_purchase_timestamp"].dt.month.astype(str)
    frame["price_band"] = pd.qcut(
        frame["price"], q=min(8, frame["price"].nunique()), duplicates="drop"
    )
    grouped = (
        frame.groupby(["product_category_name", "month", "price_band"], observed=True)
        .agg(
            demand=("price", "size"),
            price=("price", "mean"),
            freight_value=("freight_value", "mean"),
        )
        .reset_index()
    )
    grouped["log_demand"] = np.log(grouped["demand"].astype(float))
    grouped["log_price"] = np.log(grouped["price"])
    grouped["freight_ratio"] = grouped["freight_value"] / grouped["price"]

    results: list[dict[str, float | int | str | None]] = []
    for category, data in grouped.groupby("product_category_name", observed=True):
        if len(data) < min_observations or data["log_price"].nunique() < 3:
            continue
        try:
            model = smf.ols(
                "log_demand ~ log_price + freight_ratio + C(month)", data=data
            ).fit(cov_type="HC3")
            elasticity = float(model.params.get("log_price", np.nan))
            standard_error = float(model.bse.get("log_price", np.nan))
            p_value = float(model.pvalues.get("log_price", np.nan))
            sklearn_rmse, lightgbm_rmse = _model_demand_rmse(data)
        except (ValueError, np.linalg.LinAlgError):
            continue
        results.append(
            {
                "category": str(category),
                "elasticity": elasticity,
                "standard_error": standard_error,
                "p_value": p_value,
                "observations": len(data),
                "sklearn_rmse": sklearn_rmse,
                "lightgbm_rmse": lightgbm_rmse,
            }
        )
    return pd.DataFrame(results)


def _model_demand_rmse(data: pd.DataFrame) -> tuple[float | None, float | None]:
    """Compare sklearn and LightGBM on the same held-out observations."""
    if len(data) < 8:
        return None, None
    features = data[["price", "freight_ratio", "month"]]
    target = data["log_demand"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42
    )
    transform = ColumnTransformer(
        [
            ("numeric", StandardScaler(), ["price", "freight_ratio"]),
            (
                "month",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["month"],
            ),
        ]
    )
    sklearn_model = make_pipeline(
        transform, HistGradientBoostingRegressor(max_iter=80, random_state=42)
    )
    sklearn_model.fit(x_train, y_train)
    sklearn_rmse = float(
        np.sqrt(mean_squared_error(y_test, sklearn_model.predict(x_test)))
    )
    lightgbm_transform = ColumnTransformer(
        [
            ("numeric", StandardScaler(), ["price", "freight_ratio"]),
            (
                "month",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["month"],
            ),
        ]
    )
    x_train_lgbm = lightgbm_transform.fit_transform(x_train)
    x_test_lgbm = lightgbm_transform.transform(x_test)
    lightgbm_model = LGBMRegressor(
        n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42, verbosity=-1
    )
    lightgbm_model.fit(x_train_lgbm, y_train)
    lightgbm_rmse = float(
        np.sqrt(mean_squared_error(y_test, lightgbm_model.predict(x_test_lgbm)))
    )
    return sklearn_rmse, lightgbm_rmse


def simulate_take_rate(
    *,
    baseline_gmv: float,
    baseline_orders: float,
    base_price: float,
    elasticity: float,
    take_rates: np.ndarray | None = None,
    shipping_subsidies: np.ndarray | None = None,
    base_take_rate: float = 0.12,
    pass_through: float = 0.5,
    processing_fee_rate: float = 0.025,
) -> pd.DataFrame:
    """Simulate GMV and contribution margin under price and subsidy changes."""
    if baseline_gmv <= 0 or baseline_orders <= 0 or base_price <= 0:
        raise ValueError(
            "baseline_gmv, baseline_orders, and base_price must be positive"
        )
    if elasticity >= 0:
        raise ValueError("elasticity must be negative for this demand simulator")
    if not 0 <= pass_through <= 1:
        raise ValueError("pass_through must be between 0 and 1")
    if not 0 <= base_take_rate < 1:
        raise ValueError("base_take_rate must be in [0, 1)")
    rates = np.asarray(
        take_rates if take_rates is not None else np.linspace(0.05, 0.25, 21),
        dtype=float,
    )
    subsidies = np.asarray(
        shipping_subsidies if shipping_subsidies is not None else np.linspace(0, 10, 6),
        dtype=float,
    )
    if np.any((rates < 0) | (rates >= 1)) or np.any(subsidies < 0):
        raise ValueError(
            "take rates must be in [0, 1) and subsidies cannot be negative"
        )

    rows = []
    base_orders_value = baseline_gmv / baseline_orders
    for rate in rates:
        buyer_price = base_price * (
            1 + pass_through * (rate - base_take_rate) / (1 - base_take_rate)
        )
        demand_factor = (buyer_price / base_price) ** elasticity
        orders = baseline_orders * demand_factor
        gmv = baseline_gmv * demand_factor * (buyer_price / base_price)
        for subsidy in subsidies:
            net_margin = gmv * (rate - processing_fee_rate) - orders * subsidy
            rows.append(
                {
                    "take_rate": float(rate),
                    "shipping_subsidy_per_order": float(subsidy),
                    "orders": float(orders),
                    "average_order_value": float(
                        base_orders_value * buyer_price / base_price
                    ),
                    "gmv": float(gmv),
                    "net_margin": float(net_margin),
                }
            )
    return pd.DataFrame(rows)


def find_optimal_take_rate(simulation: pd.DataFrame) -> pd.Series:
    """Return the scenario with maximum net margin from a simulation table."""
    if simulation.empty or "net_margin" not in simulation:
        raise ValueError("simulation must contain at least one net_margin result")
    return simulation.loc[simulation["net_margin"].idxmax()]
