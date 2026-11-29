"""Payment mix, installment, AOV, and processing-fee analysis."""

from __future__ import annotations

import pandas as pd

DEFAULT_PROCESSING_FEES = {
    "credit_card": 0.029,
    "boleto": 0.015,
    "voucher": 0.025,
    "debit_card": 0.018,
}


def analyze_payments(
    payments: pd.DataFrame,
    *,
    absorbed_share: float = 1.0,
    fee_rates: dict[str, float] | None = None,
) -> dict[str, object]:
    """Summarize method mix and financial exposure to absorbed processing fees."""
    if not 0 <= absorbed_share <= 1:
        raise ValueError("absorbed_share must be between 0 and 1")
    required = {"order_id", "payment_type", "payment_installments", "payment_value"}
    missing = required.difference(payments.columns)
    if missing:
        raise ValueError(f"payments missing columns: {', '.join(sorted(missing))}")

    rates = fee_rates or DEFAULT_PROCESSING_FEES
    frame = payments.copy()
    frame["payment_value"] = pd.to_numeric(frame["payment_value"], errors="coerce")
    frame = frame.dropna(subset=["payment_value", "order_id", "payment_type"])
    order_totals = frame.groupby("order_id")["payment_value"].sum()
    value_by_method = frame.groupby("payment_type")["payment_value"].sum()
    order_count_by_method = frame.groupby("payment_type")["order_id"].nunique()
    total_value = float(value_by_method.sum())
    mix = pd.DataFrame(
        {
            "payment_value": value_by_method,
            "value_share": value_by_method / total_value if total_value else 0.0,
            "orders": order_count_by_method,
        }
    ).fillna(0.0)
    installment_distribution = (
        frame.groupby("payment_installments")["order_id"]
        .nunique()
        .sort_index()
        .to_dict()
    )
    fees = sum(
        float(value) * rates.get(str(method), 0.0)
        for method, value in value_by_method.items()
    )
    absorbed_fees = fees * absorbed_share
    return {
        "payment_mix": mix,
        "installment_distribution": installment_distribution,
        "aov": float(order_totals.mean()) if not order_totals.empty else 0.0,
        "gross_payment_value": total_value,
        "processing_fees": float(fees),
        "absorbed_processing_fees": float(absorbed_fees),
        "net_after_absorbed_fees": float(total_value - absorbed_fees),
    }
