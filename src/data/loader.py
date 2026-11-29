"""Load Olist source files or create a deterministic, schema-compatible sample."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.config import OLIST_FILES, RANDOM_SEED, RAW_DATA_DIR

REQUIRED_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "orders": (
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ),
    "order_items": (
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "shipping_limit_date",
        "price",
        "freight_value",
    ),
    "payments": (
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    ),
    "products": (
        "product_id",
        "product_category_name",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ),
}

CATEGORIES: Final[tuple[str, ...]] = (
    "bed_bath_table",
    "computers_accessories",
    "health_beauty",
    "sports_leisure",
    "furniture_decor",
    "housewares",
    "watches_gifts",
    "toys",
    "telephony",
    "fashion_bags_accessories",
)


def load_olist_data(
    raw_dir: str | Path = RAW_DATA_DIR,
    *,
    seed: int = RANDOM_SEED,
    n_orders: int = 2_500,
) -> dict[str, pd.DataFrame]:
    """Load the four Olist CSVs, or generate a deterministic offline dataset.

    A partial set of source files is treated as an input error rather than
    silently mixing real and synthetic data.
    """
    directory = Path(raw_dir)
    paths = {name: directory / filename for name, filename in OLIST_FILES.items()}
    present = {name: path.exists() for name, path in paths.items()}

    if not any(present.values()):
        return make_synthetic_data(seed=seed, n_orders=n_orders)
    missing = [OLIST_FILES[name] for name, exists in present.items() if not exists]
    if missing:
        raise FileNotFoundError(
            f"Incomplete Olist dataset in {directory}; missing: {', '.join(missing)}"
        )

    data = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, expected in REQUIRED_COLUMNS.items():
        missing_columns = set(expected).difference(data[name].columns)
        if missing_columns:
            raise ValueError(
                f"{OLIST_FILES[name]} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
    return data


def make_synthetic_data(
    *, seed: int = RANDOM_SEED, n_orders: int = 2_500
) -> dict[str, pd.DataFrame]:
    """Create relational source tables with the exact Olist column contracts."""
    if n_orders < 2:
        raise ValueError("n_orders must be at least 2")

    rng = np.random.default_rng(seed)
    n_products = max(250, n_orders // 3)
    product_ids = np.array([f"product_{index:05d}" for index in range(n_products)])
    seller_ids = np.array([f"seller_{index:04d}" for index in range(120)])
    products = pd.DataFrame(
        {
            "product_id": product_ids,
            "product_category_name": rng.choice(CATEGORIES, n_products),
            "product_name_lenght": rng.integers(10, 70, n_products),
            "product_description_lenght": rng.integers(100, 2_000, n_products),
            "product_photos_qty": rng.integers(1, 8, n_products),
            "product_weight_g": rng.integers(100, 12_000, n_products),
            "product_length_cm": rng.integers(10, 100, n_products),
            "product_height_cm": rng.integers(2, 80, n_products),
            "product_width_cm": rng.integers(5, 80, n_products),
        }
    )

    start = pd.Timestamp("2017-01-01")
    purchase_dates = (
        start
        + pd.to_timedelta(rng.integers(0, 730, n_orders), unit="D")
        + pd.to_timedelta(rng.integers(0, 86_400, n_orders), unit="s")
    )
    order_ids = np.array([f"order_{index:06d}" for index in range(n_orders)])
    approval_dates = purchase_dates + pd.to_timedelta(
        rng.integers(1, 180, n_orders), unit="m"
    )
    carrier_dates = approval_dates + pd.to_timedelta(
        rng.integers(1, 4, n_orders), unit="D"
    )
    delivery_dates = carrier_dates + pd.to_timedelta(
        rng.integers(1, 14, n_orders), unit="D"
    )
    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "customer_id": [f"customer_{index:06d}" for index in range(n_orders)],
            "order_status": rng.choice(
                ["delivered", "shipped", "canceled"], n_orders, p=[0.94, 0.04, 0.02]
            ),
            "order_purchase_timestamp": purchase_dates,
            "order_approved_at": approval_dates,
            "order_delivered_carrier_date": carrier_dates,
            "order_delivered_customer_date": delivery_dates,
            "order_estimated_delivery_date": delivery_dates
            + pd.to_timedelta(rng.integers(1, 6, n_orders), unit="D"),
        }
    )

    item_counts = rng.choice([1, 2, 3], n_orders, p=[0.72, 0.23, 0.05])
    item_order_indices = np.repeat(np.arange(n_orders), item_counts)
    item_n = len(item_order_indices)
    item_prices = np.round(rng.lognormal(mean=4.0, sigma=0.8, size=item_n), 2)
    freight = np.round(rng.uniform(5, 35, item_n), 2)
    item_purchase_dates = purchase_dates[item_order_indices]
    order_items = pd.DataFrame(
        {
            "order_id": order_ids[item_order_indices],
            "order_item_id": np.concatenate(
                [np.arange(1, count + 1) for count in item_counts]
            ),
            "product_id": rng.choice(product_ids, item_n),
            "seller_id": rng.choice(seller_ids, item_n),
            "shipping_limit_date": item_purchase_dates
            + pd.to_timedelta(rng.integers(1, 7, item_n), unit="D"),
            "price": item_prices,
            "freight_value": freight,
        }
    )

    payment_types = rng.choice(
        ["credit_card", "boleto", "voucher", "debit_card"],
        n_orders,
        p=[0.72, 0.18, 0.07, 0.03],
    )
    order_totals = np.bincount(
        item_order_indices, weights=item_prices + freight, minlength=n_orders
    )
    installments = np.where(
        payment_types == "credit_card", rng.integers(1, 13, n_orders), 1
    )
    payments = pd.DataFrame(
        {
            "order_id": order_ids,
            "payment_sequential": 1,
            "payment_type": payment_types,
            "payment_installments": installments,
            "payment_value": np.round(order_totals, 2),
        }
    )

    return {
        "orders": orders.loc[:, REQUIRED_COLUMNS["orders"]],
        "order_items": order_items.loc[:, REQUIRED_COLUMNS["order_items"]],
        "payments": payments.loc[:, REQUIRED_COLUMNS["payments"]],
        "products": products.loc[:, REQUIRED_COLUMNS["products"]],
    }
