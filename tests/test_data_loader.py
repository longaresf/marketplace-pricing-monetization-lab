"""Tests for source loading and mart grain."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import REQUIRED_COLUMNS, load_olist_data, make_synthetic_data
from src.data.mart import build_mart


def test_synthetic_source_schema_and_seed_are_deterministic() -> None:
    first = make_synthetic_data(seed=42, n_orders=40)
    second = make_synthetic_data(seed=42, n_orders=40)
    assert {name: tuple(frame.columns) for name, frame in first.items()} == {
        name: columns for name, columns in REQUIRED_COLUMNS.items()
    }
    pd.testing.assert_frame_equal(first["orders"], second["orders"])
    pd.testing.assert_frame_equal(first["order_items"], second["order_items"])


def test_missing_source_files_use_synthetic_fallback(tmp_path: Path) -> None:
    data = load_olist_data(tmp_path, n_orders=20)
    assert len(data["orders"]) == 20
    assert set(data) == set(REQUIRED_COLUMNS)


def test_partial_real_dataset_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "olist_orders_dataset.csv").touch()
    with pytest.raises(FileNotFoundError, match="Incomplete Olist dataset"):
        load_olist_data(tmp_path)


def test_mart_preserves_item_grain_and_computes_gmv() -> None:
    data = make_synthetic_data(seed=42, n_orders=30)
    mart = build_mart(data)
    assert len(mart) == len(data["order_items"])
    assert (mart["gmv"] == mart["price"] + mart["freight_value"]).all()
    assert mart["product_category_name"].notna().all()
