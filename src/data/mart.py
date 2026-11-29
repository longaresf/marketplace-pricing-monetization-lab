"""Build an order-item analytics mart from Olist-compatible source tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data.loader import load_olist_data


def build_mart(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join item, order, and product data while preserving item-level grain."""
    mart = (
        data["order_items"]
        .merge(
            data["orders"][["order_id", "order_status", "order_purchase_timestamp"]],
            on="order_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            data["products"][["product_id", "product_category_name"]],
            on="product_id",
            how="left",
            validate="many_to_one",
        )
    )
    mart["order_purchase_timestamp"] = pd.to_datetime(
        mart["order_purchase_timestamp"], errors="coerce"
    )
    mart["product_category_name"] = mart["product_category_name"].fillna("unknown")
    mart["month"] = mart["order_purchase_timestamp"].dt.to_period("M").astype(str)
    mart["gmv"] = mart["price"] + mart["freight_value"]
    return mart


def create_mart(
    raw_dir: str | Path = RAW_DATA_DIR,
    output_path: str | Path = PROCESSED_DATA_DIR / "order_item_mart.csv",
) -> pd.DataFrame:
    """Load local or synthetic source data, write the mart, and return it."""
    mart = build_mart(load_olist_data(raw_dir))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mart.to_csv(destination, index=False)
    return mart


if __name__ == "__main__":
    result = create_mart()
    print(f"Wrote {len(result):,} order items to {PROCESSED_DATA_DIR}")
