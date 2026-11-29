"""Interactive dashboard for marketplace pricing and experiment analysis."""

import pandas as pd
import streamlit as st

from src.analytics.payments import analyze_payments
from src.data.loader import load_olist_data
from src.data.mart import build_mart
from src.models.causal_uplift import estimate_ate, sample_size_per_arm
from src.models.elasticity import find_optimal_take_rate, simulate_take_rate

st.set_page_config(page_title="Marketplace Monetization Lab", layout="wide")
st.title("Marketplace Pricing & Monetization Lab")
st.caption("Offline-ready Olist analysis with deterministic synthetic fallback.")

data = load_olist_data()
mart = build_mart(data)
st.info(
    f"Analyzing {len(mart):,} order items across "
    f"{mart['product_category_name'].nunique():,} product categories."
)

st.header("Take-rate and shipping subsidy simulator")
left, right = st.columns(2)
with left:
    baseline_gmv = st.number_input("Baseline GMV", min_value=1.0, value=100_000.0)
    baseline_orders = st.number_input("Baseline orders", min_value=1.0, value=1_000.0)
    base_price = st.number_input("Baseline order value", min_value=1.0, value=100.0)
with right:
    elasticity = st.slider(
        "Demand elasticity", min_value=-3.0, max_value=-0.1, value=-1.2
    )
    pass_through = st.slider("Take-rate price pass-through", 0.0, 1.0, 0.5)
    subsidy = st.slider("Shipping subsidy per order", 0.0, 30.0, 5.0)

simulation = simulate_take_rate(
    baseline_gmv=baseline_gmv,
    baseline_orders=baseline_orders,
    base_price=base_price,
    elasticity=elasticity,
    shipping_subsidies=pd.Series([subsidy]).to_numpy(),
    pass_through=pass_through,
)
best = find_optimal_take_rate(simulation)
st.metric("Best simulated net margin", f"{best['net_margin']:,.2f}")
st.line_chart(simulation.set_index("take_rate")[["gmv", "net_margin"]])

st.header("Payment mix and processing-fee exposure")
payment = analyze_payments(data["payments"], absorbed_share=0.5)
payment_col1, payment_col2, payment_col3 = st.columns(3)
payment_col1.metric("Payment AOV", f"R$ {payment['aov']:,.2f}")
payment_col2.metric(
    "Fees at 50% absorption", f"R$ {payment['absorbed_processing_fees']:,.2f}"
)
payment_col3.metric("Payment value", f"R$ {payment['gross_payment_value']:,.2f}")
st.dataframe(payment["payment_mix"], use_container_width=True)

st.header("Experiment planning and example A/B readout")
mde = st.number_input("Absolute MDE", min_value=0.1, value=5.0)
standard_deviation = st.number_input(
    "Outcome standard deviation", min_value=0.1, value=40.0
)
required_n = sample_size_per_arm(standard_deviation=standard_deviation, mde=mde)
st.write(f"Required sample size per arm: **{required_n:,}**")

if st.button("Generate illustrative randomized experiment"):
    experiment = pd.DataFrame(
        {
            "treatment": [0] * 500 + [1] * 500,
            "net_margin": [1.0] * 500 + [1.08] * 500,
        }
    )
    st.json(estimate_ate(experiment, treatment="treatment", outcome="net_margin"))
    st.caption("Illustrative data only; replace with a pre-registered randomized test.")
