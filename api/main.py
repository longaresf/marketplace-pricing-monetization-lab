"""FastAPI endpoints for health and pricing scenario simulation."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, Query

from src.models.elasticity import find_optimal_take_rate, simulate_take_rate

app = FastAPI(
    title="Marketplace Pricing Monetization Lab",
    description="Local pricing and monetization scenario API.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return a lightweight liveness response."""
    return {"status": "ok"}


@app.get("/simulate-pricing")
def simulate_pricing(
    baseline_gmv: Annotated[float, Query(gt=0)] = 100_000,
    baseline_orders: Annotated[float, Query(gt=0)] = 1_000,
    base_price: Annotated[float, Query(gt=0)] = 100,
    elasticity: Annotated[float, Query(lt=0)] = -1.2,
    base_take_rate: Annotated[float, Query(ge=0, lt=1)] = 0.12,
    pass_through: Annotated[float, Query(ge=0, le=1)] = 0.5,
) -> dict[str, object]:
    """Return a simulated grid and the highest-margin scenario."""
    scenarios = simulate_take_rate(
        baseline_gmv=baseline_gmv,
        baseline_orders=baseline_orders,
        base_price=base_price,
        elasticity=elasticity,
        base_take_rate=base_take_rate,
        pass_through=pass_through,
    )
    best = find_optimal_take_rate(scenarios)
    return {
        "scenarios": scenarios.to_dict(orient="records"),
        "optimal_scenario": best.to_dict(),
    }
