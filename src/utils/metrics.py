"""Small business-metric helpers."""

from __future__ import annotations


def net_marketplace_margin(
    *,
    gmv: float,
    take_rate: float,
    shipping_subsidy: float,
    payment_fees: float,
) -> float:
    """Calculate contribution after commission, shipping subsidies, and fees."""
    if gmv < 0 or shipping_subsidy < 0 or payment_fees < 0:
        raise ValueError("gmv, shipping_subsidy, and payment_fees cannot be negative")
    if not 0 <= take_rate <= 1:
        raise ValueError("take_rate must be between 0 and 1")
    return gmv * take_rate - shipping_subsidy - payment_fees
