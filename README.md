# Marketplace Pricing & Monetization Lab

![Marketplace Pricing & Monetization Lab Banner](docs/banner.png)

## Business Impact & Problem Solved

Multi-seller marketplaces and e-commerce platforms constantly balance gross
merchandise volume (GMV) against net contribution margin. Across-the-board
discounts, uncalibrated seller commissions (*take rates*), and unmeasured payment
processing subsidies can erode unit economics without generating incremental
demand.

**Marketplace Pricing & Monetization Lab** unifies econometric price-elasticity
modeling, payment funnel economics, and causal experimentation in an auditable,
reproducible decision-support platform. Pricing, growth, and commercial analytics
teams can simulate take-rate changes, quantify installment and payment-fee
absorption, and evaluate promotional uplift before rolling out monetization
changes.

> **Scope note:** This is an offline-ready experimentation and decision-support
> architecture for pricing, monetization, and growth analytics. Observational
> Olist coefficients are descriptive unless validated through randomized
> experimentation. When Kaggle files are not supplied, the pipeline runs
> deterministically on seeded synthetic data (`seed=42`) containing no real
> customer or corporate records.

## System Architecture

```text
data/raw/*.csv (Olist Kaggle CSVs or deterministic seed=42 fallback)
       │
       ▼
src/data/loader.py & src/data/mart.py ──► Schema validation & order-item mart
       │
       ├──► src/models/elasticity.py     (Log-log OLS HC3, model benchmarks,
       │                                   take-rate and shipping optimizer)
       ├──► src/analytics/payments.py    (Payment mix, installments, fee analysis)
       ├──► src/models/causal_uplift.py  (Power/MDE, ATE, IPW, T-Learner CATE)
       └──► src/utils/metrics.py         (GMV, take-rate revenue, contribution)
                    │
                    ├──► app/main.py     (Streamlit dashboard — port 8501)
                    └──► api/main.py     (FastAPI service — port 8000)
```

## Features

- **Category price elasticity and take-rate optimization**
  ([src/models/elasticity.py](src/models/elasticity.py)): Estimates category-level
  elasticity using log-log OLS with HC3 robust standard errors, freight controls,
  and monthly seasonality. Benchmarks against scikit-learn and LightGBM, then
  simulates commission and shipping-subsidy trade-offs between GMV and net
  margin.
- **Payment funnel and fee sensitivity**
  ([src/analytics/payments.py](src/analytics/payments.py)): Analyzes payment
  method mix, average order value (AOV), and installment distributions across
  credit card, boleto, voucher, and debit card. Quantifies margin impact under
  partial or full payment-processing fee absorption.
- **Causal uplift and A/B experimentation**
  ([src/models/causal_uplift.py](src/models/causal_uplift.py)): Provides
  statistical power, sample-size, and Minimum Detectable Effect (MDE)
  calculations, alongside ATE, Inverse Probability Weighting (IPW), and
  T-Learner CATE estimators.
- **Interactive and programmatic interfaces**
  ([app/main.py](app/main.py), [api/main.py](api/main.py)): Includes a Streamlit
  dashboard for scenario simulation and a FastAPI service exposing `/health`
  and `/simulate-pricing`.
- **Offline and Kaggle modes**
  ([src/data/loader.py](src/data/loader.py)): Runs offline using a relational,
  deterministic synthetic dataset or ingests the four Olist CSV files from
  `data/raw/`.
- **Executive decision framing**
  ([docs/executive_decision_memo.md](docs/executive_decision_memo.md)): Connects
  analytical results to hypotheses, guardrail metrics, GMV-versus-margin
  trade-offs, and rollout recommendations.

## Quick Start

### Option 1: Docker Compose (recommended)

```bash
docker compose up --build dashboard api
```

- Dashboard: <http://localhost:8501>
- API documentation: <http://localhost:8000/docs>

Run the automated test suite in Docker:

```bash
docker compose --profile test run --rm tests
```

### Option 2: Local Python (3.11+)

Create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and build the local mart:

```bash
python -m pip install -r requirements.txt
python -m src.data.mart
```

Launch the dashboard and API in separate terminals:

```bash
streamlit run app/main.py
```

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Optional: Kaggle Dataset

The default pipeline runs offline without API keys. To use real records from
Kaggle's [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
download the dataset using your Kaggle account and place these files in
`data/raw/`:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_products_dataset.csv`

Then run `python -m src.data.mart` or start the Docker services. The loader
validates required columns and raises an explicit error if only some of the
files are present.

## Data Contracts & Modeling Assumptions

### Source data

| Dataset | Grain and purpose | Key fields |
| --- | --- | --- |
| `olist_orders_dataset.csv` | One row per order; lifecycle and purchase timestamps | `order_id`, `customer_id`,<br>`order_status`, `order_purchase_timestamp` |
| `olist_order_items_dataset.csv` | One row per order item; price, freight, and seller mapping | `order_id`, `order_item_id`, `product_id`,<br>`seller_id`, `price`, `freight_value` |
| `olist_products_dataset.csv` | One row per product; catalog and category taxonomy | `product_id`, `product_category_name` |
| `olist_order_payments_dataset.csv` | One row per payment; method, installments, and value | `order_id`, `payment_sequential`,<br>`payment_type`, `payment_installments`, `payment_value` |

All four CSV files belong in `data/raw/`.

### API contracts

| Method and endpoint | Inputs | Response |
| --- | --- | --- |
| `GET /health` | None | `{"status": "ok"}` |
| `GET /simulate-pricing` | `baseline_gmv`, `baseline_orders`, `base_price`,<br>`elasticity`, `base_take_rate`, `pass_through` | Simulated scenario grid and optimal scenario |

Olist transaction data is observational and does not provide complete marketplace
costs or randomized price assignments. Treat model estimates as descriptive
unless validated experimentally.

## Testing & Quality

Run the local checks with:

```bash
ruff check .
pytest -q
docker compose config
```

The [GitHub Actions workflow](.github/workflows/ci.yml) runs Ruff, the Pytest
suite, and Docker Compose configuration validation on every push and pull
request targeting `main`.

## Executive Decision Memo

Read the [Executive Decision Memo](docs/executive_decision_memo.md) for the
business context, hypotheses, experiment design, guardrail metrics, illustrative
GMV-versus-margin scenario, and recommendations.

## Author

**Francisco Longares** — Data Scientist & AI Solutions Developer — `longaresf`
