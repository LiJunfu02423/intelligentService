from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from mcp.repositories import JSONLCommerceRepository


def create_mock_commerce_app() -> FastAPI:
    repo = JSONLCommerceRepository()
    app = FastAPI(title="mockCommerce", version="0.1.0")
    app.state.repository = repo

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/products")
    def products(
        query: str = "",
        category: str | None = None,
        skill_level: str | None = None,
        limit: int = Query(default=3, ge=1, le=20),
    ) -> dict:
        return {
            "items": app.state.repository.search_products(
                query=query,
                category=category,
                skill_level=skill_level,
                limit=limit,
            )
        }

    @app.get("/prices/{product_id}")
    def price(product_id: str) -> dict:
        item = app.state.repository.get_price(product_id)
        if not item:
            raise HTTPException(status_code=404, detail="price not found")
        return item

    @app.get("/inventory/{product_id}")
    def inventory(product_id: str) -> dict:
        item = app.state.repository.get_inventory(product_id)
        if not item:
            raise HTTPException(status_code=404, detail="inventory not found")
        return item

    @app.get("/orders/{order_id}")
    def order(order_id: str) -> dict:
        item = app.state.repository.get_order(order_id)
        if not item:
            raise HTTPException(status_code=404, detail="order not found")
        return item

    @app.get("/logistics/{order_id}")
    def logistics(order_id: str) -> dict:
        item = app.state.repository.get_logistics(order_id)
        if not item:
            raise HTTPException(status_code=404, detail="logistics not found")
        return item

    @app.get("/policies/{issue_type}")
    def policy(issue_type: str) -> dict:
        item = app.state.repository.get_policy(issue_type)
        if not item:
            raise HTTPException(status_code=404, detail="policy not found")
        return item

    return app


app = create_mock_commerce_app()
