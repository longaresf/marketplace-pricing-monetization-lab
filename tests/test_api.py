"""API contract tests."""

import asyncio

import httpx

from api.main import app


def get(path: str, *, params: dict[str, int | float] | None = None) -> httpx.Response:
    """Issue a request through the ASGI app without starting a server."""

    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get(path, params=params)

    return asyncio.run(request())


def test_health_endpoint() -> None:
    response = get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_simulate_pricing_response_contract() -> None:
    response = get(
        "/simulate-pricing",
        params={"baseline_gmv": 10000, "baseline_orders": 100, "elasticity": -1.1},
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["scenarios"]) == 126
    assert {"gmv", "net_margin"}.issubset(payload["optimal_scenario"])


def test_simulate_pricing_validates_positive_gmv() -> None:
    response = get("/simulate-pricing", params={"baseline_gmv": 0})
    assert response.status_code == 422
