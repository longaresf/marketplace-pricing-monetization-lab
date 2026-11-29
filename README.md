# Marketplace Pricing & Monetization Lab

![Banner](docs/banner.png)

A reproducible, offline-ready analytics lab for marketplace pricing, payment
economics, and causal experimentation. It combines Olist's public Brazilian
e-commerce tables with a deterministic synthetic fallback, plus a Streamlit
dashboard, FastAPI service, and containerized test runner.

## Business impact

- Evaluate price-demand relationships by product category with log-log OLS,
  HC3 robust errors, freight controls, and monthly seasonality.
- Compare GMV with contribution after commission, shipping subsidies, and
  payment processing fees.
- Plan randomized tests with sample-size and MDE calculations, then estimate
  ATE, IPW, and T-learner CATE.
- Keep synthetic development data clearly distinct from real-data business
  conclusions.

## Architecture

```text
Olist CSVs (or deterministic local sample)
                 |
                 v
       src/data/loader.py ---> src/data/mart.py
                 |                    |
        +--------+---------+----------+
        |                  |          |
        v                  v          v
  Elasticity &        Payments    Causal uplift
  take-rate models    analytics   & experiment tools
        |                  |          |
        +------------------+----------+
                           |
                   +-------+-------+
                   |               |
             Streamlit UI       FastAPI
               :8501             :8000
                           |
                   pytest / CI
```

## Data contracts

Place the four public Kaggle Olist files in `data/raw/`:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_products_dataset.csv`

The loader validates required columns and reads those four files. If none are
present, it creates deterministic, relational Olist-schema tables (`seed=42`).
A partial set of real files is an explicit error. The mart is at order-item
grain, joins order status and purchase timestamp with product category, and
derives item GMV as price plus freight. Payment analytics remain at payment
record grain; order-level AOV sums payment records by order.

Olist source data is observational and does not contain complete marketplace
costs or randomized price assignments. Treat model coefficients as descriptive
unless validated experimentally.

## Local setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
ruff check .
pytest -q
python -m src.data.mart
```

Run the dashboard and API in separate terminals:

```bash
streamlit run app/main.py
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Dashboard: <http://localhost:8501> · API docs: <http://localhost:8000/docs>

## Docker Compose

```bash
docker compose up --build dashboard api
docker compose --profile test run --rm tests
docker compose config
```

The dashboard and API expose ports `8501` and `8000`; all services mount
`./data:/app/data`. The `tests` service is opt-in under the `test` profile.

## Kaggle data (optional)

Download the four CSVs from
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
using your own Kaggle account, then copy them into `data/raw/`. No network
download or credentials are required by the application.

## Executive decision

Read the [Executive Decision Memo](docs/executive_decision_memo.md) for
hypotheses, experiment design, guardrails, an explicitly illustrative GMV vs.
margin scenario, and rollout recommendations.
