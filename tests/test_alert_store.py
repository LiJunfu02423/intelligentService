import threading
import time

from monitor.alert_manager import AlertManager
from monitor.alert_store import AlertStore


def _alert() -> dict:
    return {
        "kind": "subgraph_health",
        "route": "product_qa",
        "metric": "subgraph_stats",
        "title": "子图 product_qa 健康度下降",
        "severity": "warning",
        "value": {"success_rate": 0.5},
        "threshold": {"success_rate": 0.85},
        "message": "只包含监控摘要。",
    }


def test_alert_store_persists_lifecycle_and_deduplicates_within_cooldown(tmp_path):
    path = tmp_path / "alerts.sqlite3"
    store = AlertStore(path)

    first, should_dispatch = store.create_or_refresh(_alert(), cooldown_s=60)
    duplicate, duplicate_should_dispatch = store.create_or_refresh(_alert(), cooldown_s=60)

    assert should_dispatch is True
    assert duplicate_should_dispatch is False
    assert duplicate["id"] == first["id"]
    assert store.acknowledge(first["id"], operator="oncall", reason="已确认") ["status"] == "acknowledged"

    reopened = AlertStore(path)
    assert reopened.get(first["id"])["status"] == "acknowledged"
    assert reopened.resolve(first["id"], operator="oncall", reason="已恢复")["status"] == "resolved"


def test_alert_store_records_operator_penalty_feedback(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    alert, _ = store.create_or_refresh(_alert(), cooldown_s=0)

    feedback = store.set_route_penalty(
        route="product_qa",
        penalty=0.4,
        operator="oncall",
        reason="工具依赖异常，暂时降权",
        alert_id=alert["id"],
    )

    assert feedback["old_penalty"] is None
    assert feedback["new_penalty"] == 0.4
    assert store.active_penalty_overrides() == {"product_qa": 0.4}
    assert store.list_events(alert["id"])[-1]["event_type"] == "penalty_override"


def test_unknown_alert_does_not_write_penalty_override(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")

    try:
        store.set_route_penalty(
            route="product_qa",
            penalty=0.4,
            operator="oncall",
            reason="invalid alert id",
            alert_id="missing",
        )
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")

    assert store.active_penalty_overrides() == {}


def test_webhook_delivery_failure_is_persisted_without_losing_the_alert(tmp_path, monkeypatch):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    manager = AlertManager(webhook_urls=["https://monitor.invalid/hook"], store=store)

    def fail_post(*args, **kwargs):
        raise RuntimeError("webhook down")

    monkeypatch.setattr("monitor.alert_manager.httpx.post", fail_post)
    dispatched = manager.dispatch([_alert()])
    manager.flush_delivery_jobs()

    assert dispatched[0]["delivery_status"] == "pending"
    persisted = store.get(dispatched[0]["id"])
    assert persisted["delivery_status"] == "failed"
    assert persisted["delivery_error"] == "webhook down"


def test_webhook_delivery_does_not_block_monitor_dispatch(tmp_path, monkeypatch):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    manager = AlertManager(webhook_urls=["https://monitor.invalid/hook"], store=store)
    release = threading.Event()

    def slow_post(*args, **kwargs):
        release.wait(timeout=2)
        raise RuntimeError("webhook down")

    monkeypatch.setattr("monitor.alert_manager.httpx.post", slow_post)
    started = time.perf_counter()
    dispatched = manager.dispatch([_alert()])
    elapsed = time.perf_counter() - started

    assert elapsed < 0.2
    assert dispatched[0]["delivery_status"] == "pending"
    release.set()
    manager.flush_delivery_jobs()
    assert store.get(dispatched[0]["id"])["delivery_status"] == "failed"


def test_alert_store_strips_unapproved_context_fields(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    alert, _ = store.create_or_refresh(
        {
            **_alert(),
            "context": {
                "backend_name": "official",
                "user_message": "用户原文不能入库",
                "tool_result": {"token": "secret"},
            },
        },
        cooldown_s=0,
    )

    assert alert["context"] == {"backend_name": "official"}


def test_alert_manager_persists_structured_protocol_context_without_request_payload(tmp_path):
    store = AlertStore(tmp_path / "alerts.sqlite3")
    manager = AlertManager(store=store)

    alert = manager.dispatch(
        [_alert()],
        context={
            "backend_name": "official",
            "structured_llm_schema_invalid_rate": 0.04,
            "structured_llm_protocol_invalid_rate": 0.06,
            "user_message": "不得写入用户原文",
            "api_key": "不得写入密钥",
        },
    )[0]

    assert alert["context"] == {
        "backend_name": "official",
        "structured_llm_schema_invalid_rate": 0.04,
        "structured_llm_protocol_invalid_rate": 0.06,
    }
