from __future__ import annotations

import argparse
import json
import os
from typing import Any

import httpx
from fastapi.testclient import TestClient


def run_inprocess_smoke() -> dict[str, Any]:
    from api.main import create_app
    from core.config import Settings

    client = TestClient(create_app(settings=Settings(api_auth_mode="disabled")))
    health = client.get("/health")
    health.raise_for_status()
    chat = client.post(
        "/chat",
        json={
            "message": "新手预算1000以内推荐网球拍",
            "user_id": "user-123",
            "locale": "zh",
            "metadata": {"debug": True},
        },
    )
    chat.raise_for_status()
    monitor = client.get("/monitor")
    monitor.raise_for_status()
    metrics = client.get("/metrics")
    metrics.raise_for_status()
    return {
        "health": health.json(),
        "chat": chat.json(),
        "monitor": monitor.json(),
        "metrics": metrics.text,
    }


def run_http_smoke(base_url: str, api_token: str, timeout_s: float = 5.0) -> dict[str, Any]:
    if not api_token:
        raise ValueError("远程 smoke 必须提供具备 chat、debug、ops 角色的 API token")
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_token}"}
    with httpx.Client(timeout=timeout_s) as client:
        health = client.get(f"{base}/health")
        health.raise_for_status()
        chat = client.post(
            f"{base}/chat",
            headers=headers,
            json={"message": "新手预算1000以内推荐网球拍", "locale": "zh", "metadata": {"debug": True}},
        )
        chat.raise_for_status()
        monitor = client.get(f"{base}/monitor", headers=headers)
        monitor.raise_for_status()
        metrics = client.get(f"{base}/metrics", headers=headers)
        metrics.raise_for_status()
    return {
        "health": health.json(),
        "chat": chat.json(),
        "monitor": monitor.json(),
        "metrics": metrics.text,
    }


def validate_smoke(result: dict[str, Any]) -> None:
    if result["health"].get("status") != "ok":
        raise SystemExit("health check failed")
    if result["chat"].get("route") != "product_recommendation":
        raise SystemExit("chat route check failed")
    if not result["chat"].get("tool_results"):
        raise SystemExit("chat tool results missing")
    if result["monitor"].get("service_status") != "ok":
        raise SystemExit("monitor check failed")
    if "chat_requests_total" not in result["metrics"]:
        raise SystemExit("metrics check failed")
    if "sk-" in json.dumps(result, ensure_ascii=False):
        raise SystemExit("secret leak detected")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-token", default=os.getenv("API_SMOKE_TOKEN", ""))
    args = parser.parse_args()
    result = run_http_smoke(args.base_url, args.api_token) if args.base_url else run_inprocess_smoke()
    validate_smoke(result)
    print(json.dumps({"status": "ok", "route": result["chat"]["route"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
