from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings


def test_ops_can_ack_resolve_and_apply_audited_monitor_penalty(tmp_path):
    app = create_app(
        settings=Settings(
            api_auth_mode="disabled",
            catalog_backend="disabled",
            monitor_db_path=str(tmp_path / "alerts.sqlite3"),
        )
    )
    alert, _ = app.state.alert_store.create_or_refresh(
        {
            "kind": "subgraph_health",
            "route": "product_qa",
            "metric": "subgraph_stats",
            "title": "子图 product_qa 健康度下降",
            "severity": "warning",
            "value": {"success_rate": 0.5},
            "threshold": {"success_rate": 0.85},
            "message": "只包含监控摘要。",
        },
        cooldown_s=0,
    )
    client = TestClient(app)

    assert client.post(f"/monitor/alerts/{alert['id']}/ack", json={"reason": "值班确认"}).json()["status"] == "acknowledged"
    feedback = client.post(
        "/monitor/feedback",
        json={"route": "product_qa", "penalty": 0.4, "reason": "人工暂时降权", "alert_id": alert["id"]},
    )
    assert feedback.status_code == 200
    assert feedback.json()["new_penalty"] == 0.4
    assert app.state.runner.subgraph_registry.stats_snapshot()["product_qa"]["monitor_penalty"] == 0.4
    instances = app.state.runner.business_agent_registry.stats_snapshot()["product_qa"]["instances"]
    assert {item["monitor_penalty"] for item in instances.values()} == {0.4}

    resolved = client.post(f"/monitor/alerts/{alert['id']}/resolve", json={"reason": "依赖已恢复"})
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"
    assert client.get("/monitor").json()["active_alerts"] == []
    alerts = client.get("/monitor/alerts?status=resolved").json()["alerts"]
    assert [item["id"] for item in alerts] == [alert["id"]]


def test_ops_can_read_sanitized_monitor_trace(tmp_path):
    app = create_app(
        settings=Settings(
            api_auth_mode="disabled",
            catalog_backend="disabled",
            monitor_db_path=str(tmp_path / "monitor.sqlite3"),
        )
    )
    app.state.trace_store.record(
        trace_id="trace-ops-1",
        http_status=200,
        metadata={
            "primary_route": "product_qa",
            "business_agents": {"executed": [{"route": "product_qa", "agent_id": "product-qa-default", "success": True}]},
            "spans": [],
            "message": "不得泄漏",
        },
    )
    client = TestClient(app)

    response = client.get("/monitor/traces/trace-ops-1")

    assert response.status_code == 200
    assert response.json()["route"] == "product_qa"
    assert "不得泄漏" not in response.text
