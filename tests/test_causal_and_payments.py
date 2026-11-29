"""Tests for causal estimators and payment economics."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.payments import analyze_payments
from src.models.causal_uplift import (
    estimate_ate,
    estimate_cate_t_learner,
    estimate_ipw_ate,
    minimum_detectable_effect,
    sample_size_per_arm,
)


def test_power_calculations_are_inverse_relationships() -> None:
    n = sample_size_per_arm(standard_deviation=20, mde=5, alpha=0.05, power=0.8)
    mde = minimum_detectable_effect(
        sample_size_per_arm=n, standard_deviation=20, alpha=0.05, power=0.8
    )
    assert n > 100
    assert mde <= 5


def test_ate_ipw_and_t_learner_on_randomized_sample() -> None:
    rng = np.random.default_rng(42)
    n = 400
    treatment = rng.integers(0, 2, n)
    covariate = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": 2 + 3 * treatment + covariate + rng.normal(0, 0.2, n),
            "covariate": covariate,
        }
    )
    ate = estimate_ate(frame, treatment="treatment", outcome="outcome")
    ipw = estimate_ipw_ate(
        frame, treatment="treatment", outcome="outcome", covariates=["covariate"]
    )
    cate = estimate_cate_t_learner(
        frame, treatment="treatment", outcome="outcome", covariates=["covariate"]
    )
    assert ate["ate"] == pytest.approx(3, abs=0.1)
    assert ipw == pytest.approx(3, abs=0.15)
    assert cate["cate"].mean() == pytest.approx(3, abs=0.2)


def test_payment_mix_and_partial_fee_absorption() -> None:
    payments = pd.DataFrame(
        {
            "order_id": ["a", "b", "c"],
            "payment_type": ["credit_card", "boleto", "credit_card"],
            "payment_installments": [3, 1, 1],
            "payment_value": [100.0, 50.0, 150.0],
        }
    )
    result = analyze_payments(payments, absorbed_share=0.5)
    assert result["aov"] == pytest.approx(100)
    assert result["gross_payment_value"] == pytest.approx(300)
    assert result["absorbed_processing_fees"] == pytest.approx(
        (250 * 0.029 + 50 * 0.015) * 0.5
    )
    assert result["payment_mix"].loc["credit_card", "value_share"] == pytest.approx(
        250 / 300
    )


def test_payment_analysis_rejects_invalid_absorption_rate() -> None:
    with pytest.raises(ValueError, match="absorbed_share"):
        analyze_payments(pd.DataFrame(), absorbed_share=1.2)
